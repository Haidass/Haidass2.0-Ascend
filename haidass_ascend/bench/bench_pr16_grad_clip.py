import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
import torch_npu
from core import build


def write_report(path, report):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(path)


def optimizer_groups(model, params):
    embedding = model.model.embed_tokens.weight
    table = model.model.ngram.table
    groups = [
        {"params": [p for p in params if p.ndim >= 2 and p is not embedding and p is not table], "weight_decay": 0.05},
        {"params": [p for p in params if p.ndim < 2 or p is embedding], "weight_decay": 0.0},
    ]
    if table.requires_grad:
        groups.append({"params": [table], "weight_decay": 0.0, "lr_scale": 0.1})
    return groups


def reset_grads(params, base_grads):
    for parameter, gradient in zip(params, base_grads):
        parameter.grad = gradient.detach().clone()


def measure(model, params, base_grads, mode, warmups, steps):
    reset_grads(params, base_grads)
    optimizer = torch_npu.optim.NpuFusedAdamW(
        optimizer_groups(model, params), lr=2e-5, betas=(0.9, 0.95), eps=1e-8
    )
    events = []
    norms = []
    for iteration in range(warmups + steps):
        if iteration:
            for parameter, gradient in zip(params, base_grads):
                parameter.grad.copy_(gradient)
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        if mode == "fused":
            norm = optimizer.clip_grad_norm_fused_(1.0)
        else:
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, foreach=True)
        end.record()
        events.append((start, end))
        norms.append(norm.detach())
    torch.npu.synchronize()
    milliseconds = [start.elapsed_time(end) for start, end in events[warmups:]]
    norm_values = [norm.item() for norm in norms]
    gradients = [parameter.grad.detach().cpu() for parameter in params]
    return {
        "mode": mode,
        "warmup_calls": warmups,
        "measured_calls": steps,
        "milliseconds": milliseconds,
        "ms_mean": sum(milliseconds) / steps,
        "grad_norms": norm_values,
        "measured_grad_norms": norm_values[warmups:],
        "final_grad_norm": norm_values[-1],
        "finite": all(parameter.grad.isfinite().all().item() for parameter in params),
    }, gradients


def global_cosine(actual, expected):
    dot = sum((a * e).sum() for a, e in zip(actual, expected))
    actual_norm = sum(a.square().sum() for a in actual)
    expected_norm = sum(e.square().sum() for e in expected)
    return (dot / (actual_norm * expected_norm).sqrt()).item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--checkpoint", default="/job/base")
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--report", default="/artifacts/grad_clip_isolated.json")
    args = parser.parse_args()
    if args.device != "npu:0" or int(os.environ.get("HAIDASS_PHYSICAL_DIE", "0")) != 0:
        raise ValueError("PR16 verification is restricted to physical Die 0 / npu:0")
    if os.environ.get("ASCEND_RT_VISIBLE_DEVICES") is not None:
        raise ValueError("ASCEND_RT_VISIBLE_DEVICES must be unset")
    torch.npu.set_device(args.device)
    root = Path(__file__).resolve().parents[2]
    artifact = next(root.glob("haidass_ascend_c*.so"))
    checkpoint = Path(args.checkpoint)
    if checkpoint.is_dir():
        checkpoint = checkpoint / "model.safetensors"
    report = {
        "status": "running",
        "verified": False,
        "pr": "16",
        "device": args.device,
        "physical_die": 0,
        "execution": "synchronous",
        "ascend_rt_visible_devices": None,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "artifact": {
            "path": str(artifact),
            "bytes": artifact.stat().st_size,
            "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
        },
        "api_available": hasattr(torch_npu.optim.NpuFusedAdamW, "clip_grad_norm_fused_"),
        "max_norm": 1.0,
        "norm_type": 2,
    }
    write_report(args.report, report)
    try:
        if not report["api_available"]:
            raise RuntimeError("NpuFusedAdamW.clip_grad_norm_fused_ is unavailable")
        model = build(ckpt=str(checkpoint)).to(args.device)
        params = [parameter for parameter in model.parameters() if parameter.requires_grad]
        report["trainable_tensors"] = len(params)
        if len(params) != 344:
            raise AssertionError(f"expected 344 trainable tensors, got {len(params)}")
        torch.manual_seed(20261216)
        base_grads = [torch.randn_like(parameter) for parameter in params]
        raw_norm = torch.stack([gradient.square().sum() for gradient in base_grads]).sum().sqrt()
        base_grads = [gradient * (2.0 / raw_norm) for gradient in base_grads]
        foreach, foreach_grads = measure(
            model, params, base_grads, "foreach", args.warmups, args.steps
        )
        fused, fused_grads = measure(
            model, params, base_grads, "fused", args.warmups, args.steps
        )
        norm_abs_diffs = [abs(a - b) for a, b in zip(foreach["measured_grad_norms"], fused["measured_grad_norms"])]
        max_grad_abs_diff = max(
            (actual - expected).abs().max().item()
            for actual, expected in zip(fused_grads, foreach_grads)
        )
        grad_cosine = global_cosine(fused_grads, foreach_grads)
        report["foreach"] = foreach
        report["fused"] = fused
        report["parity"] = {
            "max_grad_norm_abs_diff": max(norm_abs_diffs),
            "grad_norm_abs_diffs": norm_abs_diffs,
            "required_exclusive_max": 1e-4,
            "scaled_grad_max_abs_diff": max_grad_abs_diff,
            "scaled_grad_global_cosine": grad_cosine,
            "finite_gradients": fused["finite"] and foreach["finite"],
        }
        report["comparison"] = {
            "reduction_ms": foreach["ms_mean"] - fused["ms_mean"],
            "reduction_percent": 100 * (foreach["ms_mean"] - fused["ms_mean"]) / foreach["ms_mean"],
            "speedup": foreach["ms_mean"] / fused["ms_mean"],
            "fused_below_1_5_ms": fused["ms_mean"] < 1.5,
        }
        report["passed"] = (
            report["parity"]["max_grad_norm_abs_diff"] < 1e-4
            and report["parity"]["finite_gradients"]
            and grad_cosine >= 0.999999
            and fused["ms_mean"] < foreach["ms_mean"]
        )
        if not report["passed"]:
            raise AssertionError("PR16 grad-clip verification failed")
        report["status"] = "passed"
        report["verified"] = True
    except Exception as error:
        report["status"] = "failed"
        report["verified"] = False
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        write_report(args.report, report)
        print("PR16_GRAD_CLIP", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
