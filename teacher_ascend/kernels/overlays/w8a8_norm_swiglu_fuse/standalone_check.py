#!/usr/bin/env python3
import argparse
import gc
import json
import os
from pathlib import Path
import traceback


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batches", default="1,8,32,96")
    return parser.parse_args()


def main():
    args = parse_args()
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = "0"
    os.environ.pop("ASCEND_LAUNCH_BLOCKING", None)
    import torch
    import torch_npu
    import vllm_ascend.ops  # noqa: F401
    from vllm_ascend.utils import enable_custom_op

    if not enable_custom_op():
        raise RuntimeError("vllm_ascend_C custom operators could not be registered")
    torch_npu.npu.set_compile_mode(jit_compile=False)
    device = torch.device("npu:0")
    batches = [int(value) for value in args.batches.split(",")]
    result = {
        "model": "Qwen3.8-27B-w8a8",
        "device": "physical die 0",
        "dtype": "bfloat16",
        "batches": batches,
        "requirements": {
            "int8_output": "bitwise exact",
            "fp32_scale_max_abs_diff": 0.0,
            "residual_or_x_out": "bitwise exact",
            "aclgraph": "capture succeeds and replay matches the eager baseline",
        },
        "schemas": {
            name: str(getattr(torch.ops.npu, name).default._schema)
            for name in ("npu_add_rms_norm_dynamic_quant", "npu_swiglu_quant")
        },
        "native_constraints": {
            "npu_add_rms_norm_dynamic_quant": "BF16/FP16; gamma length equals the final dimension; five outputs",
            "npu_swiglu_quant": "input tail dimension must be even and <= 8192; dynamic mode is quant_mode=1",
            "model_swiglu_input_tail_dimension": 34816,
        },
        "candidates": {},
    }

    def cpu(value):
        return value.detach().cpu()

    def compare(quantized, scale, baseline_quantized, baseline_scale, extra=None, baseline_extra=None):
        quantized_cpu = cpu(quantized)
        baseline_quantized_cpu = cpu(baseline_quantized)
        scale_cpu = cpu(scale).float()
        baseline_scale_cpu = cpu(baseline_scale).float()
        comparison = {
            "int8_exact": bool(torch.equal(quantized_cpu, baseline_quantized_cpu)),
            "int8_mismatch_count": int((quantized_cpu != baseline_quantized_cpu).sum().item()),
            "fp32_scale_max_abs_diff": float((scale_cpu - baseline_scale_cpu).abs().max().item()),
            "fp32_scale_bitwise_exact": bool(torch.equal(scale_cpu.view(torch.int32), baseline_scale_cpu.view(torch.int32))),
        }
        if extra is not None:
            extra_cpu = cpu(extra)
            baseline_extra_cpu = cpu(baseline_extra)
            comparison["x_out_bitwise_exact"] = bool(torch.equal(
                extra_cpu.view(torch.int16), baseline_extra_cpu.view(torch.int16)
            ))
        comparison["passed"] = (
            comparison["int8_exact"]
            and comparison["fp32_scale_max_abs_diff"] == 0.0
            and comparison.get("x_out_bitwise_exact", True)
        )
        return comparison

    def error_record(error):
        return {
            "type": type(error).__name__,
            "message": str(error)[:4000],
            "traceback": traceback.format_exc(limit=3),
        }

    def run_candidate(name, batch, make_inputs, baseline_fn, fused_fn, has_x_out):
        case = {
            "batch": batch,
            "numeric_passed": False,
            "aclgraph_capture_passed": False,
            "aclgraph_replay_passed": False,
            "passed": False,
        }
        try:
            inputs = make_inputs(batch, 20261220 + batch)
            baseline_outputs = baseline_fn(*inputs)
            fused_outputs = fused_fn(*inputs)
            torch.npu.synchronize()
            case["eager"] = compare(
                fused_outputs[0], fused_outputs[1], baseline_outputs[0], baseline_outputs[1],
                fused_outputs[2] if has_x_out else None,
                baseline_outputs[2] if has_x_out else None,
            )
            case["numeric_passed"] = case["eager"]["passed"]
            del baseline_outputs, fused_outputs
        except Exception as error:
            case["eager_error"] = error_record(error)
            print(json.dumps({"candidate": name, **case}, default=str), flush=True)
            return case

        graph = None
        try:
            for _ in range(2):
                fused_fn(*inputs)
            torch.npu.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                graph_outputs = fused_fn(*inputs)
            case["aclgraph_capture_passed"] = True

            replay_inputs = make_inputs(batch, 20261221 + batch)
            for original, updated in zip(inputs, replay_inputs):
                original.copy_(updated)
            baseline_outputs = baseline_fn(*inputs)
            torch.npu.synchronize()
            baseline_cpu = tuple(cpu(value) for value in baseline_outputs)
            graph.replay()
            torch.npu.synchronize()
            case["replay"] = compare(
                graph_outputs[0], graph_outputs[1], baseline_cpu[0], baseline_cpu[1],
                graph_outputs[2] if has_x_out else None,
                baseline_cpu[2] if has_x_out else None,
            )
            case["aclgraph_replay_passed"] = case["replay"]["passed"]
            del baseline_outputs, baseline_cpu, graph_outputs, replay_inputs
        except Exception as error:
            case["aclgraph_error"] = error_record(error)
        finally:
            del graph, inputs
            gc.collect()
        case["passed"] = (
            case["numeric_passed"]
            and case["aclgraph_capture_passed"]
            and case["aclgraph_replay_passed"]
        )
        print(json.dumps({"candidate": name, **case}, default=str), flush=True)
        return case

    def norm_inputs(batch, seed):
        torch.manual_seed(seed)
        x1 = torch.randn(batch, 5120, dtype=torch.float32).bfloat16().to(device)
        x2 = torch.randn(batch, 5120, dtype=torch.float32).bfloat16().to(device)
        weight = (0.2 * torch.randn(5120, dtype=torch.float32)).bfloat16().to(device)
        gamma = (1.0 + weight).contiguous()
        return x1, x2, gamma

    def norm_baseline(x1, x2, gamma):
        norm, _, x_out = torch.ops._C_ascend.npu_add_rms_norm_bias(
            x1, x2, gamma, None, 1e-6
        )
        quantized, scale = torch_npu.npu_dynamic_quant(norm, dst_type=torch.int8)
        return quantized, scale, x_out

    def norm_fused(x1, x2, gamma):
        quantized, _, x_out, scale, _ = torch_npu.npu_add_rms_norm_dynamic_quant(
            x1,
            x2,
            gamma,
            beta=None,
            epsilon=1e-6,
            output_mask=[True, False],
            y_dtype=torch.int8,
        )
        return quantized, scale, x_out

    def swiglu_inputs(batch, seed):
        torch.manual_seed(seed)
        return (torch.randn(batch, 34816, dtype=torch.float32).bfloat16().to(device),)

    def swiglu_baseline(x):
        activated = torch_npu.npu_swiglu(x)
        quantized, scale = torch_npu.npu_dynamic_quant(activated, dst_type=torch.int8)
        return quantized, scale

    def swiglu_fused(x):
        return torch_npu.npu_swiglu_quant(
            x,
            activate_left=False,
            quant_mode=1,
            dst_type=torch.int8,
        )

    for name, make_inputs, baseline_fn, fused_fn, has_x_out in (
        ("add_rms_norm_dynamic_quant", norm_inputs, norm_baseline, norm_fused, True),
        ("swiglu_dynamic_quant", swiglu_inputs, swiglu_baseline, swiglu_fused, False),
    ):
        candidate = {"cases": []}
        for batch in batches:
            candidate["cases"].append(run_candidate(
                name, batch, make_inputs, baseline_fn, fused_fn, has_x_out
            ))
        candidate["passed"] = all(case["passed"] for case in candidate["cases"])
        candidate["e2e_eligible"] = candidate["passed"]
        result["candidates"][name] = candidate

    result["completed"] = True
    result["passing_candidates"] = [
        name for name, candidate in result["candidates"].items() if candidate["passed"]
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "completed": True,
        "passing_candidates": result["passing_candidates"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
