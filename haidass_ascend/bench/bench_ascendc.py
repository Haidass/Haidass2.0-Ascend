import argparse
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from ..kernels.ascendc import (
    haidass_decode_qkv_post_ascendc,
    haidass_decode_qkv_post_bf16_ascendc,
    haidass_decode_qkv_post_kvcache_bf16_ascendc,
    haidass_ngram_lookup_ascendc,
    haidass_packed_qkv_post_fwd_ascendc,
)
from .bench_decode import PARITY_PROMPTS, measure, verify_parity, write_report


def _rms(value, weight, eps):
    return value * torch.rsqrt(value.square().mean(-1, keepdim=True) + eps) * weight


def _rope(value, cos, sin):
    cos = cos.unsqueeze(-2)
    sin = sin.unsqueeze(-2)
    left, right = value[..., :32].chunk(2, -1)
    return torch.cat((left * cos - right * sin, left * sin + right * cos, value[..., 32:]), -1)


def _post(raw, previous1, previous2, canon, q_weight, k_weight, cos, sin,
          v0, value_mix, m1, m2, eps, first_layer):
    combined = (
        raw + raw * canon[:, 0]
        + previous1 * m1 * canon[:, 1]
        + previous2 * m2 * canon[:, 2]
    )
    shape = (*raw.shape[:-1], 3, 8, 64)
    q, k, v = combined.view(shape).unbind(-3)
    q = _rope(_rms(q, q_weight, eps), cos, sin)
    k = _rope(_rms(k, k_weight, eps), cos, sin)
    saved_v0 = v
    if not first_layer:
        v = value_mix[0] * v + value_mix[1] * v0
        saved_v0 = v0
    return torch.stack((q, k, v), dim=-3).reshape_as(raw), saved_v0


def _diff(actual, expected):
    return (actual.float() - expected.float()).abs().max().item()


def _timing(function, iterations):
    for _ in range(3):
        function()
    torch.npu.synchronize()
    started = time.perf_counter()
    for _ in range(iterations):
        function()
    torch.npu.synchronize()
    return (time.perf_counter() - started) * 1e6 / iterations


def _inputs(batch, tokens, device):
    generator = torch.Generator(device="cpu").manual_seed(20261216)
    def make(*shape, scale=0.1):
        return (torch.randn(*shape, generator=generator) * scale).to(device)
    raw = make(batch, tokens, 1536)
    previous1 = make(batch, tokens, 1536)
    previous2 = make(batch, tokens, 1536)
    canon = make(1536, 3, scale=0.05)
    q_weight = 1 + make(8, 64, scale=0.02)
    k_weight = 1 + make(8, 64, scale=0.02)
    positions = torch.arange(tokens).view(1, tokens, 1).expand(batch, tokens, 16)
    frequency = torch.exp(-torch.arange(16) * (torch.log(torch.tensor(10000.0)) / 16))
    angles = positions.cpu() * frequency.view(1, 1, 16)
    cos = angles.cos().float().to(device)
    sin = angles.sin().float().to(device)
    m1 = (positions[..., 0] >= 1).float().to(device)
    m2 = (positions[..., 0] >= 2).float().to(device)
    v0 = make(batch, tokens, 8, 64)
    value_mix = torch.tensor([0.8, 0.2], device=device)
    return raw, previous1, previous2, canon, q_weight, k_weight, cos, sin, v0, value_mix, m1, m2


@torch.inference_mode()
def verify_qkv(device, iterations):
    eps = 1e-6
    results = {}
    for name, batch, tokens in (("decode", 4, 1), ("packed", 2, 32)):
        raw, p1, p2, canon, qw, kw, cos, sin, v0, mix, m1, m2 = _inputs(batch, tokens, device)
        if name == "packed":
            padded = F.pad(raw, (0, 0, 2, 0))
            p1, p2 = padded[:, 1:-1], padded[:, :-2]
        for first_layer in (True, False):
            native_v0 = v0.clone()
            expected, expected_v0 = _post(
                raw, p1, p2, canon, qw, kw, cos, sin, v0, mix,
                m1.unsqueeze(-1), m2.unsqueeze(-1), eps, first_layer,
            )
            if name == "decode":
                history = torch.cat((p2, p1), dim=1).contiguous()
                native_history = history.clone()
                actual = haidass_decode_qkv_post_ascendc(
                    raw, native_history, canon, qw, kw, cos, sin, native_v0,
                    mix, m1, m2, eps, first_layer,
                )
                expected_history = torch.cat((p1, raw), dim=1)
                history_diff = _diff(native_history, expected_history)
            else:
                actual = haidass_packed_qkv_post_fwd_ascendc(
                    raw, canon, qw, kw, cos, sin, native_v0, mix, m1, m2,
                    eps, first_layer,
                )
                history_diff = 0.0
            key = f"{name}_{'first' if first_layer else 'residual'}"
            results[key] = {
                "max_abs_diff": _diff(actual, expected),
                "history_max_abs_diff": history_diff,
                "v0_max_abs_diff": _diff(native_v0, expected_v0),
            }
            results[key]["passed"] = max(results[key].values()) < 1e-4

        if name == "decode":
            history = torch.cat((p2, p1), dim=1).contiguous()
            def eager():
                output, _ = _post(raw, p1, p2, canon, qw, kw, cos, sin, v0, mix,
                                  m1.unsqueeze(-1), m2.unsqueeze(-1), eps, False)
                return output, torch.cat((p1, raw), dim=1)
            def native():
                return haidass_decode_qkv_post_ascendc(
                    raw, history, canon, qw, kw, cos, sin, v0, mix, m1, m2, eps, False
                )
        else:
            padded = F.pad(raw, (0, 0, 2, 0))
            def eager():
                return _post(raw, padded[:, 1:-1], padded[:, :-2], canon, qw, kw,
                             cos, sin, v0, mix, m1.unsqueeze(-1), m2.unsqueeze(-1),
                             eps, False)
            def native():
                return haidass_packed_qkv_post_fwd_ascendc(
                    raw, canon, qw, kw, cos, sin, v0, mix, m1, m2, eps, False
                )
        results[f"{name}_micro"] = {
            "batch": batch,
            "tokens": tokens,
            "ascendc_us_per_call": _timing(native, iterations),
            "pytorch_eager_us_per_call": _timing(eager, iterations),
        }
        results[f"{name}_micro"]["speedup"] = (
            results[f"{name}_micro"]["pytorch_eager_us_per_call"]
            / results[f"{name}_micro"]["ascendc_us_per_call"]
        )
    return results


@torch.inference_mode()
def verify_decode_kvcache_bf16(device):
    batch, max_len = 53, 16
    raw, p1, p2, canon, qw, kw, cos, sin, v0, mix, m1, m2 = _inputs(
        batch, 1, device
    )
    raw = raw.bfloat16()
    history = torch.cat((p2, p1), dim=1).bfloat16().contiguous()
    canon = canon.t().contiguous().bfloat16()
    qw, kw, v0, mix = qw.bfloat16(), kw.bfloat16(), v0.bfloat16(), mix.bfloat16()
    m1, m2 = m1.fill_(1), m2.fill_(1)
    table_positions = torch.arange(32)[:, None]
    frequency = torch.exp(-torch.arange(16) * (torch.log(torch.tensor(10000.0)) / 16))
    angles = table_positions * frequency
    cos_table = angles.cos().float().to(device)
    sin_table = angles.sin().float().to(device)
    eps = 1e-6
    cases = []
    for first_layer in (True, False):
        for position in (0, 7, max_len - 1):
            baseline_history = history.clone()
            fused_history = history.clone()
            baseline_v0 = v0.clone()
            fused_v0 = v0.clone()
            step_pos = torch.tensor([position], dtype=torch.int64, device=device)
            rope_pos = (torch.arange(batch, device=device) + position).remainder(32)
            selected_cos = cos_table[rope_pos].view(batch, 1, 16)
            selected_sin = sin_table[rope_pos].view(batch, 1, 16)
            combined = haidass_decode_qkv_post_bf16_ascendc(
                raw, baseline_history, canon, qw, kw, selected_cos, selected_sin,
                baseline_v0, mix, m1, m2, eps, first_layer,
            )
            q, k, v = combined.view(batch, 1, 3, 8, 64).unbind(2)
            k = k.transpose(1, 2).contiguous()
            v = v.transpose(1, 2).contiguous()
            expected_q = q.transpose(1, 2).contiguous()
            k_cache = torch.randn(
                (batch, 8, max_len, 64), device=device
            ).bfloat16()
            v_cache = torch.randn(
                (batch, 8, max_len, 64), device=device
            ).bfloat16()
            expected_k = k_cache.clone()
            expected_v = v_cache.clone()
            expected_k.index_copy_(2, step_pos, k)
            expected_v.index_copy_(2, step_pos, v)
            actual_q = haidass_decode_qkv_post_kvcache_bf16_ascendc(
                raw, fused_history, canon, qw, kw, cos_table, sin_table, fused_v0,
                mix, m1, m2, rope_pos, k_cache, v_cache, step_pos, eps, first_layer,
            )
            case = {
                "batch": batch,
                "first_layer": first_layer,
                "step_pos": position,
                "q_shape": list(actual_q.shape),
                "q_exact": torch.equal(actual_q, expected_q),
                "history_exact": torch.equal(fused_history, baseline_history),
                "v0_exact": torch.equal(fused_v0, baseline_v0),
                "k_cache_exact": torch.equal(k_cache, expected_k),
                "v_cache_exact": torch.equal(v_cache, expected_v),
            }
            case["passed"] = (
                actual_q.shape == (batch, 8, 1, 64)
                and all(value for key, value in case.items() if key.endswith("_exact"))
            )
            cases.append(case)
    return {
        "passed": all(case["passed"] for case in cases),
        "cases": cases,
        "step_pos_dtype": "int64",
        "step_pos_device": str(step_pos.device),
        "head_slice_bytes": 128,
        "head_stride_bytes": max_len * 128,
        "aligned_32_bytes": (max_len * 128) % 32 == 0,
    }


@torch.inference_mode()
def verify_ngram(device, iterations):
    vocab = 17
    ngram = SimpleNamespace(
        V=vocab,
        bigram_keys=torch.tensor([vocab + 2, 2 * vocab + 3, 4 * vocab + 5], device=device),
        bigram_rows=torch.tensor([10, 20, 30], device=device),
        trigram_keys=torch.tensor([vocab + 2, (vocab + 2) * vocab + 3], device=device),
        trigram_rows=torch.tensor([100, 200], device=device),
        table=torch.arange(256 * 64, dtype=torch.float32, device=device).view(256, 64) / 1000,
    )
    tail = torch.tensor([[0, 1], [2, 4], [7, 7], [2, 4]], device=device)
    bounds = torch.tensor([[True, False], [False, True], [False, False], [False, True]], device=device)
    token = torch.tensor([[2], [5], [9], [5]], device=device)
    boundary = torch.tensor([[False], [False], [True], [False]], device=device)
    actual = haidass_ngram_lookup_ascendc(ngram, tail, bounds, token, boundary)
    current = token[:, 0]
    previous = tail[:, 1]
    previous2 = tail[:, 0]
    missing = torch.full_like(current, -1)
    bq = torch.where(~boundary[:, 0], previous * vocab + current, missing)
    tq = torch.where(
        ~(boundary[:, 0] | bounds[:, 1]),
        (previous2 * vocab + previous) * vocab + current, missing,
    )
    def rows(keys, values, query):
        index = torch.searchsorted(keys, query.clamp_min(0)).clamp_max(keys.numel() - 1)
        return torch.where(keys[index] == query, values[index], torch.zeros_like(query))
    bigram = rows(ngram.bigram_keys, ngram.bigram_rows, bq)
    trigram = rows(ngram.trigram_keys, ngram.trigram_rows, tq)
    expected_rows = torch.where(trigram != 0, trigram, bigram)
    expected = F.embedding(expected_rows, ngram.table)
    result = {
        "max_abs_diff": _diff(actual, expected),
        "expected_rows": expected_rows.cpu().tolist(),
    }
    result["passed"] = result["max_abs_diff"] == 0

    count = 210938
    ngram.bigram_keys = torch.arange(count, device=device, dtype=torch.int64) * 3 + 17
    ngram.bigram_rows = torch.arange(count, device=device, dtype=torch.int64) % 256
    ngram.trigram_keys = torch.arange(23437, device=device, dtype=torch.int64) * 5 + 23
    ngram.trigram_rows = torch.arange(23437, device=device, dtype=torch.int64) % 256
    batch = 256
    tail = torch.randint(0, vocab, (batch, 2), device=device)
    token = torch.randint(0, vocab, (batch, 1), device=device)
    bounds = torch.zeros((batch, 2), dtype=torch.bool, device=device)
    boundary = torch.zeros((batch, 1), dtype=torch.bool, device=device)
    native = lambda: haidass_ngram_lookup_ascendc(ngram, tail, bounds, token, boundary)
    def eager():
        current = token[:, 0]
        previous = tail[:, 1]
        previous2 = tail[:, 0]
        bq = previous * vocab + current
        tq = (previous2 * vocab + previous) * vocab + current
        trigram = rows(ngram.trigram_keys, ngram.trigram_rows, tq)
        bigram = rows(ngram.bigram_keys, ngram.bigram_rows, bq)
        selected = torch.where(trigram != 0, trigram, bigram)
        return F.embedding(selected, ngram.table)
    result["micro"] = {
        "batch": batch,
        "bigram_keys": count,
        "trigram_keys": 23437,
        "ascendc_us_per_call": _timing(native, iterations),
        "pytorch_eager_us_per_call": _timing(eager, iterations),
    }
    result["micro"]["speedup"] = result["micro"]["pytorch_eager_us_per_call"] / result["micro"]["ascendc_us_per_call"]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="/mnt/data1/mzy/haidass2_chat_20261213/base")
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 16, 100, 256])
    parser.add_argument("--cap", type=int, default=96)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--kernel-only", action="store_true")
    parser.add_argument("--e2e-only", action="store_true")
    parser.add_argument("--no-graph", action="store_true")
    parser.add_argument("--report", default="docs/haidass/ascendc_pr1_bench.json")
    args = parser.parse_args()

    import torch_npu  # noqa: F401
    torch.npu.set_device(args.device)
    root = Path(__file__).resolve().parents[2]
    artifacts = sorted(root.glob("haidass_ascend_c*.so"))
    report = {
        "status": "running",
        "device": args.device,
        "soc": "Ascend910_9382",
        "npu_arch": "dav-2201",
        "artifacts": [
            {"path": str(path), "bytes": path.stat().st_size,
             "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for path in artifacts
        ],
        "baseline": {"batch": 100, "tokens_per_second": 2074.3183904834746},
    }
    try:
        if not args.e2e_only:
            report["qkv"] = verify_qkv(args.device, args.iterations)
            report["ngram"] = verify_ngram(args.device, args.iterations)
            print("KERNELS", json.dumps({"qkv": report["qkv"], "ngram": report["ngram"]}), flush=True)
            gates = [value["passed"] for key, value in report["qkv"].items() if not key.endswith("micro")]
            gates.append(report["ngram"]["passed"])
            if not all(gates):
                raise AssertionError("kernel parity gate failed")
        if not args.kernel_only:
            from ..infer.ascendc_engine import Engine
            engine = Engine(args.checkpoint, device=args.device, use_graph=not args.no_graph)
            report["parity"] = verify_parity(engine)
            print("PARITY", json.dumps(report["parity"]), flush=True)
            if not report["parity"]["passed"]:
                raise AssertionError("end-to-end parity gate failed")
            report["benchmarks"] = []
            for batch in args.batches:
                histories = [PARITY_PROMPTS[i % len(PARITY_PROMPTS)] for i in range(batch)]
                speed = measure(engine, histories, args.cap, args.warmups)
                speed["speedup_vs_baseline"] = speed["tokens_per_second"] / 2074.3183904834746
                report["benchmarks"].append(speed)
                print("SPEED", json.dumps(speed), flush=True)
                if not speed["passed"]:
                    raise AssertionError("graph replay gate failed")
                engine.release()
        report["status"] = "passed"
        report["verified"] = True
    except Exception as error:
        report["status"] = "failed"
        report["verified"] = False
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        write_report(args.report, report)


if __name__ == "__main__":
    main()
