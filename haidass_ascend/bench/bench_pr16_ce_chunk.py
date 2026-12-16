import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import time

import torch
import torch.nn.functional as F
import torch_npu

from ..kernels.chunked_ce import chunked_linear_cross_entropy


CHUNKS = (256, 512, 1024, 2048, 4096)
ROWS = 13568
ASSISTANT_TOKENS = 13559
WIDTH = 512
VOCAB = 36864


def write_report(path, report):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(path)


def cosine(actual, expected):
    actual = actual.float()
    expected = expected.float()
    denominator = actual.square().sum().sqrt() * expected.square().sum().sqrt()
    if denominator.item() == 0:
        return 1.0 if torch.equal(actual, expected) else 0.0
    return ((actual * expected).sum() / denominator).item()


def gradient_metrics(actual, expected):
    return {
        "max_abs_diff": (actual.float() - expected.float()).abs().max().item(),
        "cosine": cosine(actual, expected),
        "finite": bool(actual.isfinite().all().item() and expected.isfinite().all().item()),
    }


def full_parity(chunk, device):
    generator = torch.Generator(device="cpu").manual_seed(20261216)
    rows = 1027
    hidden = (0.1 * torch.randn(rows, WIDTH, generator=generator)).to(device)
    weight = (0.02 * torch.randn(VOCAB, WIDTH, generator=generator)).to(device)
    target = torch.randint(VOCAB, (rows,), generator=generator).to(device)
    target[::17] = -100
    valid = int((target != -100).sum())
    native_hidden = hidden.detach().clone().requires_grad_(True)
    native_weight = weight.detach().clone().requires_grad_(True)
    expected_hidden = hidden.detach().clone().requires_grad_(True)
    expected_weight = weight.detach().clone().requires_grad_(True)
    with torch.autocast("npu", dtype=torch.bfloat16):
        native = chunked_linear_cross_entropy(
            native_hidden, native_weight, target, chunk
        ) / valid
        expected = F.cross_entropy(
            F.linear(expected_hidden, expected_weight).float(), target,
            ignore_index=-100, reduction="sum",
        ) / valid
    native.backward()
    expected.backward()
    row = {
        "rows": rows,
        "valid_targets": valid,
        "chunk": chunk,
        "native_loss": native.item(),
        "expected_loss": expected.item(),
        "loss_abs_diff": abs(native.item() - expected.item()),
        "d_hidden": gradient_metrics(native_hidden.grad, expected_hidden.grad),
        "d_weight": gradient_metrics(native_weight.grad, expected_weight.grad),
    }
    row["passed"] = (
        row["loss_abs_diff"] < 1e-5
        and all(row[name]["finite"] and row[name]["cosine"] >= 0.99999
                for name in ("d_hidden", "d_weight"))
    )
    return row


def timed_iteration(hidden, weight, target, valid, chunk, measured):
    hidden.grad = None
    weight.grad = None
    forward_start = forward_end = backward_start = backward_end = None
    if measured:
        forward_start = torch.npu.Event(enable_timing=True)
        forward_end = torch.npu.Event(enable_timing=True)
        backward_start = torch.npu.Event(enable_timing=True)
        backward_end = torch.npu.Event(enable_timing=True)
        forward_start.record()
    with torch.autocast("npu", dtype=torch.bfloat16):
        loss = chunked_linear_cross_entropy(hidden, weight, target, chunk) / valid
    if measured:
        forward_end.record()
        backward_start.record()
    loss.backward()
    if measured:
        backward_end.record()
    loss_value = loss.detach()
    loss = None
    return loss_value, (forward_start, forward_end, backward_start, backward_end)


def benchmark_chunk(chunk, hidden, weight, target, valid, warmups, steps):
    hidden = hidden.detach().clone().requires_grad_(True)
    weight = weight.detach().clone().requires_grad_(True)
    for _ in range(warmups):
        timed_iteration(hidden, weight, target, valid, chunk, False)
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats()
    events = []
    wall_started = time.perf_counter()
    for _ in range(steps):
        loss_value, event = timed_iteration(hidden, weight, target, valid, chunk, True)
        events.append(event)
    torch.npu.synchronize()
    wall_seconds = time.perf_counter() - wall_started
    peak_hbm_gib = torch.npu.max_memory_allocated() / 2**30
    forward_ms = [start.elapsed_time(end) for start, end, _, _ in events]
    backward_ms = [end.elapsed_time(finish) for _, _, end, finish in events]
    total_ms = [forward + backward for forward, backward in zip(forward_ms, backward_ms)]
    row = {
        "chunk": chunk,
        "padded_rows": hidden.size(0),
        "assistant_tokens": valid,
        "warmup_iterations": warmups,
        "measured_iterations": steps,
        "loss": loss_value.item(),
        "forward_ms": forward_ms,
        "backward_ms": backward_ms,
        "total_ms": total_ms,
        "forward_ms_mean": sum(forward_ms) / steps,
        "backward_ms_mean": sum(backward_ms) / steps,
        "total_ms_mean": sum(total_ms) / steps,
        "wall_seconds": wall_seconds,
        "event_tokens_per_second": valid * steps / (sum(total_ms) / 1000),
        "wall_tokens_per_second": valid * steps / wall_seconds,
        "peak_hbm_gib": peak_hbm_gib,
    }
    return row, loss_value.item(), hidden.grad.cpu(), weight.grad.cpu()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--chunks", default=",".join(map(str, CHUNKS)))
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--report", default="/artifacts/ce_chunk_isolated.json")
    args = parser.parse_args()
    if args.device != "npu:0" or int(os.environ.get("HAIDASS_PHYSICAL_DIE", "0")) != 0:
        raise ValueError("PR16 verification is restricted to physical Die 0 / npu:0")
    if os.environ.get("ASCEND_RT_VISIBLE_DEVICES") is not None:
        raise ValueError("ASCEND_RT_VISIBLE_DEVICES must be unset")
    chunks = [int(value) for value in args.chunks.split(",")]
    if not chunks or any(chunk <= 0 for chunk in chunks):
        raise ValueError("chunks must be positive")
    torch.npu.set_device(args.device)
    root = Path(__file__).resolve().parents[2]
    artifact = next(root.glob("haidass_ascend_c*.so"))
    report = {
        "status": "running",
        "verified": False,
        "pr": "16",
        "device": args.device,
        "physical_die": 0,
        "execution": "synchronous",
        "ascend_rt_visible_devices": None,
        "artifact": {
            "path": str(artifact),
            "bytes": artifact.stat().st_size,
            "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
        },
        "shape": {
            "padded_rows": ROWS,
            "assistant_tokens": ASSISTANT_TOKENS,
            "hidden_size": WIDTH,
            "vocab": VOCAB,
        },
    }
    write_report(args.report, report)
    try:
        parity = {}
        for chunk in chunks:
            parity[str(chunk)] = full_parity(chunk, args.device)
            print("PR16_CE_FULL_PARITY", json.dumps(parity[str(chunk)]), flush=True)
        report["full_logit_parity"] = parity
        del parity
        gc.collect()
        torch.npu.empty_cache()
        generator = torch.Generator(device="cpu").manual_seed(20261217)
        hidden = (0.1 * torch.randn(ROWS, WIDTH, generator=generator)).to(args.device)
        weight = (0.02 * torch.randn(VOCAB, WIDTH, generator=generator)).to(args.device)
        target = torch.full((ROWS,), -100, dtype=torch.long)
        target[:ASSISTANT_TOKENS] = torch.randint(
            VOCAB, (ASSISTANT_TOKENS,), generator=generator
        )
        target = target.to(args.device)
        runs = {}
        reference = None
        for chunk in chunks:
            row, loss, grad_hidden, grad_weight = benchmark_chunk(
                chunk, hidden, weight, target, ASSISTANT_TOKENS, args.warmups, args.steps
            )
            if reference is None:
                reference = (loss, grad_hidden, grad_weight)
            reference_loss, reference_hidden, reference_weight = reference
            row["chunk_256_reference"] = {
                "loss_abs_diff": abs(loss - reference_loss),
                "d_hidden": gradient_metrics(grad_hidden, reference_hidden),
                "d_weight": gradient_metrics(grad_weight, reference_weight),
            }
            row["passed"] = (
                row["chunk_256_reference"]["loss_abs_diff"] < 1e-5
                and all(row["chunk_256_reference"][name]["finite"]
                        and row["chunk_256_reference"][name]["cosine"] >= 0.99999
                        for name in ("d_hidden", "d_weight"))
            )
            runs[str(chunk)] = row
            print("PR16_CE_BENCHMARK", json.dumps(row), flush=True)
            del grad_hidden, grad_weight
            gc.collect()
        report["runs"] = runs
        fastest = min(runs.values(), key=lambda row: row["total_ms_mean"])
        baseline = runs[str(chunks[0])]
        report["fastest"] = {
            "chunk": fastest["chunk"],
            "total_ms_mean": fastest["total_ms_mean"],
            "speedup_vs_chunk_256": baseline["total_ms_mean"] / fastest["total_ms_mean"],
            "improvement_percent_vs_chunk_256": 100 * (
                baseline["total_ms_mean"] - fastest["total_ms_mean"]
            ) / baseline["total_ms_mean"],
        }
        report["passed"] = (
            all(row["passed"] for row in report["full_logit_parity"].values())
            and all(row["passed"] for row in runs.values())
        )
        if not report["passed"]:
            raise AssertionError("PR16 CE verification failed")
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
