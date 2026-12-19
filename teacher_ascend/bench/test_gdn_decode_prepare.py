#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtypes", default="bf16,fp32")
    parser.add_argument("--batches", default="1,2,4,8,16,32,64,96")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--accuracy-only", action="store_true")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[2] / "docs/teacher/gdn_standalone.json")
    return parser.parse_args()


def main():
    args = parse_args()
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = "0"
    os.environ.setdefault("VLLM_USE_MODELSCOPE", "false")
    os.environ.pop("ASCEND_LAUNCH_BLOCKING", None)

    import torch
    import torch_npu
    from vllm.model_executor.layers.fla.ops.l2norm import l2norm_fwd
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import fused_gdn_gating

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from teacher_ascend.kernels.gdn import extension

    torch_npu.npu.set_compile_mode(jit_compile=False)
    torch.manual_seed(20261219)
    device = torch.device("npu:0")
    ext = extension()

    def rearrange(mixed_qkv):
        query, key, value = torch.split(mixed_qkv, [2048, 2048, 6144], dim=-1)
        fused = torch.cat([query.reshape(-1), key.reshape(-1), value.reshape(-1)], dim=0)
        tokens = mixed_qkv.shape[0]
        query = fused[:tokens * 2048].view(1, tokens, 16, 128)
        key = fused[tokens * 2048:tokens * 4096].view(1, tokens, 16, 128)
        value = fused[tokens * 4096:].view(1, tokens, 48, 128).contiguous()
        return query, key, value

    def reference(mixed_qkv, a, b, a_log, dt_bias):
        a = a.contiguous()
        b = b.contiguous()
        query, key, value = rearrange(mixed_qkv)
        query = l2norm_fwd(query)
        key = l2norm_fwd(key)
        g, beta = fused_gdn_gating(a_log, a, b, dt_bias)
        tokens = mixed_qkv.shape[0]
        cu_seqlens = torch.arange(tokens + 1, dtype=torch.int32, device=device)
        actual = torch.cat([cu_seqlens[:1], cu_seqlens[1:] - cu_seqlens[:-1]])
        return query.squeeze(0), key.squeeze(0), value.squeeze(0), g.squeeze(0), beta.squeeze(0), actual

    def inputs(tokens, dtype, edge):
        mixed = torch.randn(tokens, 10240, dtype=torch.float32)
        ba = torch.randn(tokens, 96, dtype=torch.float32)
        if edge:
            for token in range(min(tokens, 8)):
                mode = token % 4
                qk = torch.cat([mixed[token, :2048], mixed[token, 2048:4096]])
                if mode == 0:
                    qk.zero_()
                elif mode == 1:
                    qk.fill_(1e-6)
                elif mode == 2:
                    qk.fill_(100.0)
                else:
                    qk.normal_(0, 20)
                mixed[token, :2048] = qk[:2048]
                mixed[token, 2048:4096] = qk[2048:]
            for token, value in enumerate((-100.0, -20.0, 0.0, 20.0, 100.0)):
                if token < tokens:
                    ba[token, 48:] = value
        a_log = torch.linspace(-4.0, 1.0, 48, dtype=torch.float32)
        dt_bias = torch.linspace(-1.0, 1.0, 48, dtype=torch.float32)
        mixed = mixed.to(dtype).to(device)
        ba = ba.to(dtype).to(device)
        b, a = ba.chunk(2, dim=-1)
        return mixed, a, b, a_log.to(device), dt_bias.to(dtype).to(device)

    def compare(actual, expected):
        names = ("query", "key", "value", "g", "beta", "actual_seq_lengths")
        metrics = {}
        maximum = 0.0
        for name, got, want in zip(names, actual, expected):
            got_cpu = got.cpu()
            want_cpu = want.cpu()
            if got_cpu.dtype.is_floating_point:
                diff = (got_cpu.float() - want_cpu.float()).abs()
                max_abs = diff.max().item() if diff.numel() else 0.0
                maximum = max(maximum, max_abs)
                int_dtype = torch.int16 if got_cpu.dtype == torch.bfloat16 else torch.int32
                bitwise = 100.0 * (got_cpu.view(int_dtype) == want_cpu.view(int_dtype)).float().mean().item()
            else:
                max_abs = (got_cpu - want_cpu).abs().max().item()
                maximum = max(maximum, float(max_abs))
                bitwise = 100.0 * (got_cpu == want_cpu).float().mean().item()
            metrics[name] = {"max_abs_diff": max_abs, "bitwise_equal_pct": bitwise}
        return maximum, metrics

    def measure(fn, values):
        for _ in range(args.warmup):
            fn(*values)
        torch.npu.synchronize()
        samples = []
        for _ in range(args.repeats):
            start = time.perf_counter()
            for _ in range(args.iterations):
                fn(*values)
            torch.npu.synchronize()
            samples.append((time.perf_counter() - start) * 1e6 / args.iterations)
        return {"median_us": statistics.median(samples), "min_us": min(samples), "max_us": max(samples), "samples_us": samples}

    batches = [int(item) for item in args.batches.split(",") if item]
    dtypes = [item.strip() for item in args.dtypes.split(",") if item.strip()]
    result = {
        "device": "physical die 0 via ASCEND_RT_VISIBLE_DEVICES=0",
        "batch_sizes": batches,
        "timing": {"iterations": args.iterations, "warmup": args.warmup, "repeats": args.repeats, "method": "host wall around asynchronous call loop followed by torch.npu.synchronize"},
        "dtypes": {},
    }
    failed = []
    for dtype_name in dtypes:
        if dtype_name not in ("bf16", "fp32"):
            raise ValueError(dtype_name)
        dtype = torch.bfloat16 if dtype_name == "bf16" else torch.float32
        threshold = 1e-3 if dtype_name == "bf16" else 1e-5
        fused_fn = ext.gdn_decode_prepare if dtype_name == "bf16" else ext.gdn_decode_prepare_fp32
        dtype_result = {"threshold_max_abs_diff": threshold, "cases": [], "timing": []}
        for tokens in batches:
            for edge in (False, True):
                values = inputs(tokens, dtype, edge)
                expected = reference(*values)
                actual = fused_fn(*values)
                torch.npu.synchronize()
                maximum, per_output = compare(actual, expected)
                case = {"batch": tokens, "edge_cases": edge, "max_abs_diff": maximum, "outputs": per_output, "passed": maximum < threshold}
                dtype_result["cases"].append(case)
                if not case["passed"]:
                    failed.append({"dtype": dtype_name, **case})
                print(json.dumps({"accuracy": dtype_name, "batch": tokens, "edge": edge, "max_abs_diff": maximum, "passed": case["passed"]}), flush=True)
            if not args.accuracy_only:
                values = inputs(tokens, dtype, False)
                baseline = measure(reference, values)
                fused = measure(fused_fn, values)
                baseline_us = baseline["median_us"]
                fused_us = fused["median_us"]
                timing = {"batch": tokens, "baseline": baseline, "fused": fused, "saved_us": baseline_us - fused_us, "speedup": baseline_us / fused_us}
                dtype_result["timing"].append(timing)
                print(json.dumps({"timing": dtype_name, **timing}), flush=True)
        result["dtypes"][dtype_name] = dtype_result
    result["passed"] = not failed
    result["failures"] = failed
    root = Path(__file__).resolve().parent
    for name in ("gdn_decode_prepare.cpp", "gdn_decode_prepare_fp32.cpp"):
        result.setdefault("sha256", {})[name] = hashlib.sha256((root / name).read_bytes()).hexdigest()
    extension_path = Path(ext.__file__)
    result["sha256"][extension_path.name] = hashlib.sha256(extension_path.read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "passed": result["passed"], "failures": len(failed)}, indent=2), flush=True)
    if failed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
