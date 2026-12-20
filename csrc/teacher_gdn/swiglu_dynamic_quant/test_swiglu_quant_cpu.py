#!/usr/bin/env python3
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import time


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--npu", action="store_true", help="explicitly enable the post-Stage-13 NPU test")
    parser.add_argument("--die", default="0")
    parser.add_argument("--batches")
    parser.add_argument("--width", type=int)
    parser.add_argument("--modes", default="bf16,fp32")
    parser.add_argument("--skip-model-shape-check", action="store_true")
    parser.add_argument("--skip-graph", action="store_true")
    parser.add_argument("--accuracy-only", action="store_true")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def cpu_reference(x, bf16_intermediate, native_silu=False):
    import torch

    gate, up = x.float().chunk(2, dim=-1)
    if native_silu:
        h = torch.nn.functional.silu(gate) * up
    else:
        h = gate / (1.0 + torch.exp(-gate)) * up
    if bf16_intermediate:
        h = h.bfloat16().float()
    absmax = h.abs().amax(dim=-1)
    scale = torch.where(absmax == 0, torch.ones_like(absmax), absmax / 127.0)
    quantized = torch.round(h / scale.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
    return quantized, scale


def make_input(torch, rows, width, seed):
    torch.manual_seed(seed)
    x = torch.randn(rows, width, dtype=torch.float32).bfloat16()
    half = width // 2
    edge_values = (0.0, 1e-6, -1e-6, 20.0, -20.0, 100.0, -100.0, 1.0)
    for row in range(min(rows, len(edge_values))):
        value = edge_values[row]
        x[row, :half].fill_(value)
        x[row, half:].fill_(edge_values[-row - 1])
    return x


def compare(torch, actual, expected):
    y, scale = (value.detach().cpu() for value in actual)
    expected_y, expected_scale = (value.detach().cpu() for value in expected)
    scale_delta = (scale - expected_scale).abs()
    dequant = y.float() * scale.unsqueeze(-1)
    expected_dequant = expected_y.float() * expected_scale.unsqueeze(-1)
    return {
        "int8_exact": bool(torch.equal(y, expected_y)),
        "int8_mismatch_count": int((y != expected_y).sum().item()),
        "fp32_scale_max_abs_diff": float(scale_delta.max().item()),
        "fp32_scale_bitwise_exact": bool(torch.equal(
            scale.view(torch.int32), expected_scale.view(torch.int32)
        )),
        "dequantized_max_abs_diff": float((dequant - expected_dequant).abs().max().item()),
    }


def run_cpu(torch, batches, width, modes, model_shape_check):
    cases = []
    shapes = [(batch, width) for batch in batches]
    if model_shape_check and (1, 34816) not in shapes:
        shapes.append((1, 34816))
    for rows, columns in shapes:
        for mode in modes:
            x = make_input(torch, rows, columns, 20261220 + rows + columns)
            bf16_intermediate = mode == "bf16"
            actual = cpu_reference(x, bf16_intermediate)
            expected = cpu_reference(x, bf16_intermediate, native_silu=True)
            metrics = compare(torch, actual, expected)
            case = {
                "batch": rows,
                "input_width": columns,
                "mode": mode,
                **metrics,
                "passed": metrics["int8_exact"] and metrics["fp32_scale_bitwise_exact"],
            }
            cases.append(case)
            print(json.dumps(case), flush=True)
    return cases


def load_extension(torch, root):
    path = root / "swiglu_dynamic_quant_ext.cpython-312-aarch64-linux-gnu.so"
    if not path.is_file():
        raise FileNotFoundError(f"build the extension first: {path}")
    spec = importlib.util.spec_from_file_location("swiglu_dynamic_quant_ext", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_npu(torch, torch_npu, root, batches, width, modes, args):
    if width != 34816:
        raise ValueError("the compiled NPU operator requires --width 34816")
    if any(batch < 1 or batch > 4096 for batch in batches):
        raise ValueError("NPU batches must be in [1, 4096]")
    torch_npu.npu.set_compile_mode(jit_compile=False)
    extension = load_extension(torch, root)
    device = torch.device("npu:0")

    def native(x):
        activated = torch_npu.npu_swiglu(x)
        return torch_npu.npu_dynamic_quant(activated, dst_type=torch.int8)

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
        return {
            "median_us": statistics.median(samples),
            "min_us": min(samples),
            "max_us": max(samples),
            "samples_us": samples,
        }

    cases = []
    for batch in batches:
        for mode in modes:
            bf16_intermediate = mode == "bf16"
            x = make_input(torch, batch, width, 20261220 + batch).to(device)

            def fused(value):
                return extension.swiglu_dynamic_quant(value, bf16_intermediate)

            expected = native(x)
            actual = fused(x)
            torch.npu.synchronize()
            eager = compare(torch, actual, expected)
            case = {
                "batch": batch,
                "input_width": width,
                "mode": mode,
                "acceptance_required": bf16_intermediate,
                "eager": eager,
                "numeric_passed": eager["int8_exact"] and eager["fp32_scale_bitwise_exact"],
            }
            del expected, actual
            if not args.skip_graph:
                try:
                    for _ in range(2):
                        fused(x)
                    torch.npu.synchronize()
                    graph = torch.npu.NPUGraph()
                    with torch.npu.graph(graph):
                        graph_outputs = fused(x)
                    updated = make_input(torch, batch, width, 20261221 + batch).to(device)
                    x.copy_(updated)
                    expected = native(x)
                    torch.npu.synchronize()
                    graph.replay()
                    torch.npu.synchronize()
                    replay = compare(torch, graph_outputs, expected)
                    case["aclgraph_capture_passed"] = True
                    case["aclgraph_replay"] = replay
                    case["aclgraph_replay_passed"] = (
                        replay["int8_exact"] and replay["fp32_scale_bitwise_exact"]
                    )
                    if not args.accuracy_only:
                        case["graph_timing"] = measure(lambda value: graph.replay(), (x,))
                    del graph, graph_outputs, updated, expected
                except Exception as error:
                    case["aclgraph_capture_passed"] = False
                    case["aclgraph_replay_passed"] = False
                    case["aclgraph_error"] = f"{type(error).__name__}: {error}"[:4000]
            if not args.accuracy_only:
                baseline_timing = measure(native, (x,))
                fused_timing = measure(fused, (x,))
                case["timing"] = {
                    "baseline": baseline_timing,
                    "fused": fused_timing,
                    "saved_us": baseline_timing["median_us"] - fused_timing["median_us"],
                    "speedup": baseline_timing["median_us"] / fused_timing["median_us"],
                }
            case["passed"] = case["numeric_passed"] and (
                args.skip_graph or case.get("aclgraph_replay_passed", False)
            )
            cases.append(case)
            print(json.dumps(case), flush=True)
            del x
    return cases


def main():
    args = parse_args()
    root = Path(__file__).resolve().parent
    if args.npu:
        os.environ["ASCEND_RT_VISIBLE_DEVICES"] = args.die
        os.environ.pop("ASCEND_LAUNCH_BLOCKING", None)
    else:
        os.environ["ASCEND_RT_VISIBLE_DEVICES"] = ""
    import torch

    batches = ([int(value) for value in args.batches.split(",")] if args.batches else
               ([1, 8, 32, 96, 509, 3462, 4096] if args.npu else [1, 2, 7, 48, 96, 4096]))
    width = args.width or (34816 if args.npu else 256)
    if width < 2 or width % 2:
        raise ValueError("width must be a positive even number")
    modes = [value.strip() for value in args.modes.split(",") if value.strip()]
    if not modes or any(mode not in ("bf16", "fp32") for mode in modes):
        raise ValueError("modes must be bf16, fp32, or bf16,fp32")

    if args.npu:
        import torch_npu
        cases = run_npu(torch, torch_npu, root, batches, width, modes, args)
        acceptance_failures = [case for case in cases if case["acceptance_required"] and not case["passed"]]
    else:
        cases = run_cpu(torch, batches, width, modes, not args.skip_model_shape_check)
        acceptance_failures = [case for case in cases if not case["passed"]]

    result = {
        "npu_executed": args.npu,
        "device": f"physical die {args.die} via ASCEND_RT_VISIBLE_DEVICES" if args.npu else "CPU",
        "contract": {
            "input": "[B,34816] BF16; gate=x[:,:17408], up=x[:,17408:]",
            "output": "y=[B,17408] INT8, scale=[B] FP32",
            "scale": "absmax/127, or 1 when absmax is zero",
            "rounding": "round-to-nearest-even, clamped to [-127,127]",
            "max_batch": 4096,
        },
        "cases": cases,
        "acceptance_failures": acceptance_failures,
        "passed": not acceptance_failures,
        "timing": {
            "iterations": args.iterations,
            "warmup": args.warmup,
            "repeats": args.repeats,
        },
    }
    for name in ("swiglu_dynamic_quant.cpp", "swiglu_extension.cpp"):
        source = root / name
        if source.is_file():
            result.setdefault("sha256", {})[name] = hashlib.sha256(source.read_bytes()).hexdigest()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({
        "npu_executed": args.npu,
        "cases": len(cases),
        "acceptance_failures": len(acceptance_failures),
        "passed": result["passed"],
        "output": str(args.output) if args.output else None,
    }, indent=2), flush=True)
    if acceptance_failures:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
