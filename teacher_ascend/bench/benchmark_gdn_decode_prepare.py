#!/usr/bin/env python3
import argparse
from functools import partial
import json
import os
from pathlib import Path
import statistics
import time

os.environ.setdefault("ASCEND_RT_VISIBLE_DEVICES", "0")
os.environ.setdefault("VLLM_USE_MODELSCOPE", "false")
os.environ.pop("ASCEND_LAUNCH_BLOCKING", None)

import torch
import torch_npu  # noqa: F401
import vllm_ascend  # noqa: F401
import vllm_ascend.ops  # noqa: F401
from vllm.model_executor.layers.fla.ops.l2norm import l2norm_fwd
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.utils import enable_custom_op

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from teacher_ascend.kernels.gdn import gdn_decode_prepare

NAMES = ("query", "key", "value", "g", "beta", "actual_seq_lengths")


def rearrange_mixed_qkv(mixed_qkv, k_heads, v_heads):
    tokens = mixed_qkv.shape[0]
    q_dim = k_heads * 128
    k_dim = q_dim
    v_dim = v_heads * 128
    query, key, value = torch.split(mixed_qkv, [q_dim, k_dim, v_dim], dim=-1)
    fused = torch.cat([query.reshape(-1), key.reshape(-1), value.reshape(-1)], dim=0)
    q_size = tokens * q_dim
    k_size = tokens * k_dim
    query = fused[:q_size].view(1, tokens, k_heads, 128)
    key = fused[q_size:q_size + k_size].view(1, tokens, k_heads, 128)
    value = fused[q_size + k_size:].view(1, tokens, v_heads, 128).contiguous()
    return query, key, value


def eager_prepare(mixed_qkv, a, b, a_log, dt_bias, k_heads, v_heads):
    tokens = mixed_qkv.shape[0]
    query, key, value = rearrange_mixed_qkv(mixed_qkv, k_heads, v_heads)
    g, beta = DeviceOperator.fused_gdn_gating(
        a_log, a.contiguous(), b.contiguous(), dt_bias,
    )
    cu_seqlens = torch.arange(tokens + 1, dtype=torch.int32, device=mixed_qkv.device)
    actual_seq_lengths = torch.cat([cu_seqlens[:1], cu_seqlens[1:] - cu_seqlens[:-1]])
    query = l2norm_fwd(query)
    key = l2norm_fwd(key)
    return (
        query.squeeze(0), key.squeeze(0), value.squeeze(0),
        g.squeeze(0), beta.squeeze(0), actual_seq_lengths,
    )


def bf16_ulp_distance(reference, candidate):
    left = reference.cpu().contiguous().view(torch.int16).to(torch.int32) & 0xffff
    right = candidate.cpu().contiguous().view(torch.int16).to(torch.int32) & 0xffff
    left_ordered = torch.where(left & 0x8000 != 0, 0x8000 - (left & 0x7fff), 0x8000 + left)
    right_ordered = torch.where(right & 0x8000 != 0, 0x8000 - (right & 0x7fff), 0x8000 + right)
    return (left_ordered - right_ordered).abs().max().item()


def compare(expected, actual):
    result = {}
    for name, reference, candidate in zip(NAMES, expected, actual):
        if reference.dtype.is_floating_point:
            left = reference.float()
            right = candidate.float()
            difference = (left - right).abs()
            denominator = left.abs().clamp_min(1e-12)
            item = {
                "max_abs_diff": difference.max().item(),
                "mean_abs_diff": difference.mean().item(),
                "max_rel_diff": (difference / denominator).max().item(),
                "bitwise_equal_pct": 100.0 * (reference == candidate).double().mean().item(),
            }
            if name in ("query", "key", "beta"):
                item["max_ulp_distance"] = bf16_ulp_distance(reference, candidate)
                item["within_one_bf16_ulp"] = item["max_ulp_distance"] <= 1
            elif name == "g":
                item["allclose_requested"] = torch.allclose(
                    left, right, rtol=2e-5, atol=2e-6,
                )
        else:
            item = {
                "max_abs_diff": (reference.long() - candidate.long()).abs().max().item(),
                "exact": torch.equal(reference, candidate),
            }
        if name == "value":
            item["exact"] = torch.equal(reference, candidate)
        result[name] = item
    result["requested_max_abs_threshold"] = 1e-3
    result["all_requested_checks_pass"] = (
        result["value"]["exact"]
        and result["actual_seq_lengths"]["exact"]
        and all(
            result[name]["max_abs_diff"] < result["requested_max_abs_threshold"]
            for name in ("query", "key", "g", "beta")
        )
    )
    return result


def synchronize():
    torch.npu.synchronize()


def measure(call, args, warmup, iterations, repetitions):
    for _ in range(warmup):
        call(*args)
    synchronize()
    wall_samples = []
    event_samples = []
    for _ in range(repetitions):
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        synchronize()
        wall_start = time.perf_counter()
        start.record()
        for _ in range(iterations):
            call(*args)
        end.record()
        synchronize()
        wall_samples.append((time.perf_counter() - wall_start) * 1e6 / iterations)
        event_samples.append(start.elapsed_time(end) * 1000.0 / iterations)
    return {
        "wall_us_median": statistics.median(wall_samples),
        "wall_us_samples": wall_samples,
        "event_us_median": statistics.median(event_samples),
        "event_us_samples": event_samples,
        "iterations_per_repetition": iterations,
        "repetitions": repetitions,
    }


def inputs_for(tokens, k_heads, v_heads, edge_case=False):
    generator = torch.Generator(device="npu")
    generator.manual_seed(20261219 + tokens)
    mixed_qkv = torch.randn(
        (tokens, (2 * k_heads + v_heads) * 128), generator=generator,
        dtype=torch.float32, device="npu",
    ).bfloat16()
    ba = torch.randn(
        (tokens, 2 * v_heads), generator=generator, dtype=torch.float32, device="npu",
    ).bfloat16()
    a_log = (-4.0 + 6.0 * torch.rand(
        (v_heads,), generator=generator, dtype=torch.float32, device="npu",
    ))
    dt_bias = (4.0 * torch.rand(
        (v_heads,), generator=generator, dtype=torch.float32, device="npu",
    ) - 2.0).bfloat16()
    b, a = ba.chunk(2, dim=-1)
    if edge_case:
        rows = min(tokens, 5)
        mixed_qkv[:rows] = 0
        if tokens >= 2:
            mixed_qkv[1] = 1e-4
        if tokens >= 3:
            mixed_qkv[2] = 100.0
        edge_values = torch.tensor(
            [-100.0, -20.0, 0.0, 20.0, 100.0], dtype=torch.bfloat16, device="npu",
        )
        a[:rows] = edge_values[:rows, None] - dt_bias[None, :]
    return mixed_qkv, a, b, a_log, dt_bias


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", default="1,2,4,8,16,32,64,96")
    parser.add_argument("--k-heads", type=int, default=16)
    parser.add_argument("--v-heads", type=int, default=48)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[2] / "docs/teacher/gdn_standalone.json")
    args = parser.parse_args()
    enable_custom_op()
    torch.npu.set_device(0)
    report = {
        "device": torch.npu.get_device_name(0),
        "visible_devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "k_heads": args.k_heads,
        "v_heads": args.v_heads,
        "reference": "rearrange_mixed_qkv + DeviceOperator.fused_gdn_gating + actual_seq_lengths sub/cat + 2x l2norm_fwd + contiguous value",
        "cases": {},
    }
    for tokens in (int(item) for item in args.sizes.split(",")):
        for edge_case in (False, True):
            inputs = inputs_for(tokens, args.k_heads, args.v_heads, edge_case=edge_case)
            expected = eager_prepare(*inputs, k_heads=args.k_heads, v_heads=args.v_heads)
            actual = gdn_decode_prepare(*inputs)
            synchronize()
            comparison = compare(expected, actual)
            label = f"batch_{tokens}{'_edge' if edge_case else '_random'}"
            print(label, json.dumps(comparison), flush=True)
            case = {"accuracy": comparison}
            if not edge_case:
                eager_fn = partial(eager_prepare, k_heads=args.k_heads, v_heads=args.v_heads)
                eager = measure(eager_fn, inputs, args.warmup, args.iterations, args.repetitions)
                fused = measure(gdn_decode_prepare, inputs, args.warmup, args.iterations, args.repetitions)
                case["eager"] = eager
                case["fused"] = fused
                case["wall_speedup"] = eager["wall_us_median"] / fused["wall_us_median"]
                case["event_speedup"] = eager["event_us_median"] / fused["event_us_median"]
                case["wall_saved_us"] = eager["wall_us_median"] - fused["wall_us_median"]
            report["cases"][label] = case
            del inputs, expected, actual
    report["all_requested_accuracy_checks_pass"] = all(
        case["accuracy"]["all_requested_checks_pass"] for case in report["cases"].values()
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "all_requested_accuracy_checks_pass": report["all_requested_accuracy_checks_pass"]}, indent=2))


if __name__ == "__main__":
    main()
