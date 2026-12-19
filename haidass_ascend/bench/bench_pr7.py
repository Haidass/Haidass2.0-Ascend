import argparse
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch

from ..kernels.ascendc import (
    haidass_head_gate_bf16_ascendc,
    haidass_residual_rms_norm_bf16_ascendc,
)
from .bench_ascendc import verify_decode_kvcache_bf16
from .bench_decode import write_report


@torch.inference_mode()
def verify_native_fusions(device):
    import torch_npu

    generator = torch.Generator(device="cpu").manual_seed(20261216)
    rows = 257
    attention = torch.randn(rows, 8, 64, generator=generator).bfloat16().to(device)
    gate = torch.randn(rows, 8, generator=generator).bfloat16().to(device)
    actual_gate = haidass_head_gate_bf16_ascendc(attention, gate)
    expected_gate = (
        attention.float() * gate.float().sigmoid().unsqueeze(-1)
    ).bfloat16()
    gate_diff = (actual_gate.float() - expected_gate.float()).abs().max().item()

    residual = torch.randn(rows, 512, generator=generator).bfloat16().to(device)
    update = torch.randn(rows, 512, generator=generator).bfloat16().to(device)
    weight = (1 + 0.02 * torch.randn(512, generator=generator)).bfloat16().to(device)
    actual_sum, actual_norm = haidass_residual_rms_norm_bf16_ascendc(
        residual, update, weight, 1e-5
    )
    expected_sum = residual + update
    expected_norm = torch_npu.npu_rms_norm(expected_sum, weight, 1e-5)[0]
    sum_exact = torch.equal(actual_sum, expected_sum)
    norm_diff = (actual_norm.float() - expected_norm.float()).abs().max().item()
    result = {
        "head_gate": {
            "rows": rows,
            "shape": list(actual_gate.shape),
            "max_abs_diff": gate_diff,
            "finite": bool(torch.isfinite(actual_gate.float()).all().item()),
            "passed": gate_diff <= 0.0078125,
        },
        "residual_rms_norm": {
            "rows": rows,
            "sum_exact": sum_exact,
            "norm_max_abs_diff": norm_diff,
            "finite": bool(torch.isfinite(actual_norm.float()).all().item()),
            "passed": sum_exact and norm_diff <= 0.015625,
        },
    }
    result["passed"] = all(
        value["passed"] for key, value in result.items() if key != "passed"
    )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pr", default="7")
    parser.add_argument("--checkpoint", default="/job/base")
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--batches", type=int, nargs="+", default=[16, 100, 256, 512, 1024])
    parser.add_argument("--cap", type=int, default=96)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument("--report", default="docs/haidass/ascendc_pr7_decode_bench.json")
    parser.add_argument("--profile-batches", type=int, nargs="+", default=[])
    args = parser.parse_args()

    import torch_npu  # noqa: F401
    from ..infer.ascendc_engine import _benchmark_mode, _profile_native

    torch.npu.set_device(args.device)
    root = Path(__file__).resolve().parents[2]
    artifacts = sorted(root.glob("haidass_ascend_c*.so"))
    report = {
        "status": "running",
        "verified": False,
        "pr": args.pr,
        "requested_device": "/dev/davinci0",
        "physical_die": int(os.environ.get("HAIDASS_PHYSICAL_DIE", "0")),
        "device": args.device,
        "ascend_rt_visible_devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        "docker_image": "tile-acc-910:cann9.2.0-beta.2",
        "soc": "Ascend910_9382",
        "npu_arch": "dav-2201",
        "checkpoint": args.checkpoint,
        "batches": args.batches,
        "cap": args.cap,
        "warmups": args.warmups,
        "seed": args.seed,
        "temperature": 0.8,
        "top_p": 0.95,
        "baseline_tokens_per_second": 2074.3183904834746,
        "target_tokens_per_second": 50000,
        "artifacts": [
            {
                "path": str(path),
                "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            for path in artifacts
        ],
    }
    try:
        if report["physical_die"] != 0 or args.device != "npu:0":
            raise ValueError(f"PR{args.pr} verification is restricted to physical Die 0 / npu:0")
        if report["ascend_rt_visible_devices"] is not None:
            raise ValueError("ASCEND_RT_VISIBLE_DEVICES must be unset")
        report["native_fusions"] = verify_native_fusions(args.device)
        report["device_rope_and_kv_cache_fusion"] = verify_decode_kvcache_bf16(args.device)
        print("NATIVE_FUSIONS", json.dumps(report["native_fusions"]), flush=True)
        print("DEVICE_ROPE", json.dumps(report["device_rope_and_kv_cache_fusion"]), flush=True)
        if not report["native_fusions"]["passed"]:
            raise AssertionError("native elementwise fusion parity gate failed")
        if not report["device_rope_and_kv_cache_fusion"]["passed"]:
            raise AssertionError("device RoPE/KV-cache fusion parity gate failed")
        mode_args = SimpleNamespace(
            checkpoint=args.checkpoint,
            device=args.device,
            native_bf16=True,
            bf16_linear=False,
            attention=None,
            seed=args.seed,
            batches=args.batches,
            cap=args.cap,
            warmups=args.warmups,
        )
        report["native_bf16"] = _benchmark_mode(mode_args, False, True)
        for key in ("greedy_benchmarks", "stochastic_rollout_benchmarks"):
            for benchmark in report["native_bf16"][key]:
                benchmark["speedup_vs_baseline"] = (
                    benchmark["tokens_per_second"] / report["baseline_tokens_per_second"]
                )
                print(f"PR{args.pr}_SPEED", json.dumps(benchmark), flush=True)
        greedy = report["native_bf16"]["greedy_benchmarks"]
        best = max(greedy, key=lambda value: value["tokens_per_second"])
        report["best_greedy"] = best
        report["throughput_target_met"] = best["tokens_per_second"] > 50000
        if args.profile_batches:
            profile_args = SimpleNamespace(
                checkpoint=args.checkpoint,
                device=args.device,
                profile_batches=args.profile_batches,
            )
            profiles = _profile_native(profile_args)
            report["decode_profiles"] = {"native_bf16": profiles}
            report["standalone_kv_cache_write_eliminated"] = all(
                profile["categories"]["kv_cache_write"]["ms"] == 0.0
                for profile in profiles
            )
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
