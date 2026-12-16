import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import torch
import torch_npu

from ..kernels.ascendc import (
    fused_residual_rms_norm,
    haidass_residual_rms_norm_train_bwd_ascendc,
    haidass_residual_rms_norm_train_fwd_ascendc,
)
from .bench_decode import write_report


WIDTH = 512
EPS = 1e-6
FWD_UB_BYTES = 67936
BWD_UB_BYTES = 94496


def _cosine(actual, expected):
    actual = actual.float()
    expected = expected.float()
    numerator = (actual * expected).sum()
    denominator = actual.square().sum().sqrt() * expected.square().sum().sqrt()
    if denominator.item() == 0:
        return 1.0 if torch.equal(actual, expected) else 0.0
    return (numerator / denominator).item()


def _inputs(rows, dtype, device):
    generator = torch.Generator(device="cpu").manual_seed(20261216 + rows)
    residual = torch.randn(rows, WIDTH, generator=generator).to(device)
    update = torch.randn(rows, WIDTH, generator=generator).to(device)
    weight = (1 + 0.02 * torch.randn(WIDTH, generator=generator)).to(device)
    d_norm = torch.randn(rows, WIDTH, generator=generator).to(device)
    d_upstream = torch.randn(rows, WIDTH, generator=generator).to(device)
    residual[0].zero_()
    update[0].zero_()
    if dtype == torch.bfloat16:
        update = update.bfloat16()
        d_norm = d_norm.bfloat16()
    return residual, update, weight, d_norm, d_upstream


def _reference(residual, update, weight, d_norm, d_upstream):
    sum_ref = residual + update.float()
    inv_ref = torch.rsqrt(sum_ref.square().mean(-1) + EPS)
    norm_ref = torch_npu.npu_rms_norm(sum_ref, weight, EPS)[0].bfloat16()
    grad = d_norm.float()
    weighted = grad * weight
    dot = (weighted * sum_ref).sum(-1, keepdim=True)
    inv_column = inv_ref.unsqueeze(-1)
    d_sum_ref = (
        weighted * inv_column
        - sum_ref * (inv_column * inv_column * inv_column) * (dot / WIDTH)
        + d_upstream
    )
    d_weight_ref = (grad * sum_ref * inv_column).sum(0)
    norm_float_ref = sum_ref * inv_column * weight
    return sum_ref, norm_ref, inv_ref, norm_float_ref, d_sum_ref, d_weight_ref


def _metrics(native, expected, dtype):
    sum_out, norm_out, inv_rms = native[:3]
    d_sum, d_weight = native[-2:]
    sum_ref, norm_ref, inv_ref, norm_float_ref, d_sum_ref, d_weight_ref = expected
    bf16_norm_diff = (norm_out.float() - norm_ref.float()).abs().max().item()
    norm_diff = bf16_norm_diff
    if dtype == torch.float32:
        norm_diff = (native[3] - norm_float_ref).abs().max().item()
    return {
        "sum_max_diff": (sum_out - sum_ref).abs().max().item(),
        "norm_max_diff": norm_diff,
        "bf16_norm_max_diff": bf16_norm_diff,
        "inv_rms_max_diff": (inv_rms - inv_ref).abs().max().item(),
        "d_sum_max_diff": (d_sum - d_sum_ref).abs().max().item(),
        "d_sum_cosine": _cosine(d_sum, d_sum_ref),
        "d_weight_max_diff": (d_weight - d_weight_ref).abs().max().item(),
        "d_weight_cosine": _cosine(d_weight, d_weight_ref),
        "finite": all(
            tensor.isfinite().all().item()
            for tensor in native
        ),
    }


def _repeat_diff(native, first):
    return max(
        (actual.float() - initial.float()).abs().max().item()
        for actual, initial in zip(native, first)
    )


def verify_case(rows, dtype, repetitions, device):
    residual, update, weight, d_norm, d_upstream = _inputs(rows, dtype, device)
    expected = _reference(residual, update, weight, d_norm, d_upstream)
    first = None
    results = []
    for repetition in range(repetitions):
        fwd = haidass_residual_rms_norm_train_fwd_ascendc(
            residual, update, weight, EPS
        )
        bwd = haidass_residual_rms_norm_train_bwd_ascendc(
            d_norm, d_upstream, fwd[0], fwd[2], weight
        )
        native = (*fwd, *bwd)
        row = {"repetition": repetition, **_metrics(native, expected, dtype)}
        if first is None:
            first = tuple(tensor.detach().clone() for tensor in native)
            row["repeat_max_abs_diff"] = 0.0
        else:
            row["repeat_max_abs_diff"] = _repeat_diff(native, first)
        norm_tolerance = 0.015625 if dtype == torch.bfloat16 else 1e-5
        norm_passed = (
            row["norm_max_diff"] <= norm_tolerance
            if dtype == torch.bfloat16
            else row["norm_max_diff"] < norm_tolerance
        )
        row["passed"] = (
            row["sum_max_diff"] < 1e-5
            and norm_passed
            and row["bf16_norm_max_diff"] <= 0.015625
            and row["d_sum_cosine"] >= 0.99999
            and row["d_weight_cosine"] >= 0.99999
            and row["finite"]
            and row["repeat_max_abs_diff"] == 0.0
        )
        results.append(row)
    return {
        "rows": rows,
        "update_and_grad_dtype": str(dtype).replace("torch.", ""),
        "repetitions": repetitions,
        "failures": sum(not row["passed"] for row in results),
        "results": results,
        "passed": all(row["passed"] for row in results),
    }


def verify_autograd(device):
    residual, update, weight, d_norm, d_upstream = _inputs(257, torch.bfloat16, device)
    native_inputs = [
        residual.detach().clone().requires_grad_(True),
        update.detach().clone().requires_grad_(True),
        weight.detach().clone().requires_grad_(True),
    ]
    expected_inputs = [
        residual.detach().clone().requires_grad_(True),
        update.detach().clone().requires_grad_(True),
        weight.detach().clone().requires_grad_(True),
    ]
    native = fused_residual_rms_norm(*native_inputs, EPS)
    expected_sum = expected_inputs[0] + expected_inputs[1].float()
    expected_norm = torch_npu.npu_rms_norm(
        expected_sum, expected_inputs[2], EPS
    )[0].bfloat16()
    torch.autograd.backward(native, (d_upstream, d_norm))
    torch.autograd.backward((expected_sum, expected_norm), (d_upstream, d_norm))
    gradients = {}
    for name, actual, expected in zip(
        ("d_residual", "d_update", "d_weight"), native_inputs, expected_inputs
    ):
        gradients[name] = {
            "dtype": str(actual.grad.dtype).replace("torch.", ""),
            "max_abs_diff": (actual.grad.float() - expected.grad.float()).abs().max().item(),
            "cosine": _cosine(actual.grad, expected.grad),
            "finite": actual.grad.isfinite().all().item(),
        }
    return {
        "rows": 257,
        "sum_max_diff": (native[0] - expected_sum).abs().max().item(),
        "norm_max_diff": (native[1].float() - expected_norm.float()).abs().max().item(),
        "gradients": gradients,
        "passed": all(
            row["finite"] and row["cosine"] >= 0.99999
            for row in gradients.values()
        ),
    }


def benchmark_pairs(device, calls, warmups):
    residual, update, weight, d_norm, d_upstream = _inputs(16384, torch.bfloat16, device)

    def run(native):
        parameters = [
            residual.detach().clone().requires_grad_(True),
            update.detach().clone().requires_grad_(True),
            weight.detach().clone().requires_grad_(True),
        ]
        for _ in range(calls):
            for parameter in parameters:
                parameter.grad = None
            if native:
                outputs = fused_residual_rms_norm(*parameters, EPS)
            else:
                sum_out = parameters[0] + parameters[1].float()
                norm_out = torch_npu.npu_rms_norm(
                    sum_out, parameters[2], EPS
                )[0].bfloat16()
                outputs = (sum_out, norm_out)
            torch.autograd.backward(outputs, (d_upstream, d_norm))

    def measure(native):
        for _ in range(warmups):
            run(native)
        torch.npu.synchronize()
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        wall_started = time.perf_counter()
        run(native)
        end.record()
        torch.npu.synchronize()
        return {
            "npu_event_ms": start.elapsed_time(end),
            "wall_ms": (time.perf_counter() - wall_started) * 1000,
        }

    eager = measure(False)
    fused = measure(True)
    return {
        "rows": 16384,
        "width": WIDTH,
        "calls": calls,
        "warmup_rounds": warmups,
        "eager": eager,
        "fused": fused,
        "speedup": eager["npu_event_ms"] / fused["npu_event_ms"],
        "reduction_ms": eager["npu_event_ms"] - fused["npu_event_ms"],
        "reduction_percent": 100 * (eager["npu_event_ms"] - fused["npu_event_ms"]) / eager["npu_event_ms"],
        "passed": fused["npu_event_ms"] < eager["npu_event_ms"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--calls", type=int, default=62)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--report", default="/tmp/haidass_pr15_residual_rms_isolated.json")
    parser.add_argument("--parity-only", action="store_true")
    args = parser.parse_args()
    if args.device != "npu:0" or int(os.environ.get("HAIDASS_PHYSICAL_DIE", "0")) != 0:
        raise ValueError("PR15 verification is restricted to physical Die 0 / npu:0")
    if os.environ.get("ASCEND_RT_VISIBLE_DEVICES") is not None:
        raise ValueError("ASCEND_RT_VISIBLE_DEVICES must be unset")
    torch.npu.set_device(args.device)
    root = Path(__file__).resolve().parents[2]
    artifact = next(root.glob("haidass_ascend_c*.so"))
    report = {
        "status": "running",
        "verified": False,
        "pr": "15",
        "device": args.device,
        "physical_die": 0,
        "execution": "synchronous",
        "ascend_rt_visible_devices": None,
        "artifact": {
            "path": str(artifact),
            "bytes": artifact.stat().st_size,
            "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
        },
        "width": WIDTH,
        "eps": EPS,
        "ub": {
            "forward_bytes": FWD_UB_BYTES,
            "backward_bytes": BWD_UB_BYTES,
            "reduction_bytes": 4096,
            "limit_bytes": 140 * 1024,
            "hardware_limit_bytes": 192 * 1024,
        },
    }
    write_report(args.report, report)
    try:
        cases = {}
        for rows in (16384, 257):
            for dtype in (torch.bfloat16, torch.float32):
                name = f"rows_{rows}_{str(dtype).replace('torch.', '')}"
                cases[name] = verify_case(rows, dtype, args.repetitions, args.device)
                print("RESIDUAL_RMS_CASE", name, json.dumps(cases[name]), flush=True)
        report["cases"] = cases
        report["stress"] = {
            "repetitions_per_case": args.repetitions,
            "total_repetitions": sum(case["repetitions"] for case in cases.values()),
            "failures": sum(case["failures"] for case in cases.values()),
        }
        report["stress"]["passed"] = report["stress"]["failures"] == 0
        report["autograd"] = verify_autograd(args.device)
        print("RESIDUAL_RMS_AUTOGRAD", json.dumps(report["autograd"]), flush=True)
        if not args.parity_only:
            report["micro_benchmark"] = benchmark_pairs(
                args.device, args.calls, args.warmups
            )
            print("RESIDUAL_RMS_BENCHMARK", json.dumps(report["micro_benchmark"]), flush=True)
        report["passed"] = (
            report["stress"]["passed"]
            and report["autograd"]["passed"]
            and FWD_UB_BYTES <= 140 * 1024
            and BWD_UB_BYTES <= 140 * 1024
            and (args.parity_only or report["micro_benchmark"]["passed"])
        )
        if not report["passed"]:
            raise AssertionError("PR15 isolated verification failed")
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
