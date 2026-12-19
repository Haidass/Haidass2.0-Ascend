import argparse
import hashlib
import json
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from ..kernels.packed_qkv_autograd import packed_qkv_post
from .bench_decode import write_report


def _rms(value, weight, eps):
    return value * torch.rsqrt(value.square().mean(-1, keepdim=True) + eps) * weight


def _rope(value, cos, sin):
    cos = cos.unsqueeze(-2)
    sin = sin.unsqueeze(-2)
    left, right = value[..., :32].chunk(2, -1)
    return torch.cat((left * cos - right * sin, left * sin + right * cos, value[..., 32:]), -1)


def _reference(raw, canon, q_weight, k_weight, cos, sin, v0, value_mix,
               m1, m2, eps, first_layer):
    padded = F.pad(raw, (0, 0, 2, 0))
    combined = (
        raw + raw * canon[:, 0]
        + padded[:, 1:-1] * m1 * canon[:, 1]
        + padded[:, :-2] * m2 * canon[:, 2]
    )
    q, k, v = combined.view(*raw.shape[:-1], 3, 8, 64).unbind(-3)
    q = _rope(_rms(q, q_weight, eps), cos, sin)
    k = _rope(_rms(k, k_weight, eps), cos, sin)
    state = v if first_layer else v0
    if not first_layer:
        v = value_mix[0] * v + value_mix[1] * v0
    return q.reshape(-1, 8, 64), k.reshape(-1, 8, 64), v.reshape(-1, 8, 64), state


def _inputs(batch, tokens, device):
    generator = torch.Generator(device="cpu").manual_seed(20261216)

    def make(*shape, scale=0.1):
        return (torch.randn(*shape, generator=generator) * scale).to(device)

    raw = make(batch, tokens, 1536)
    canon = make(1536, 3, scale=0.05)
    q_weight = 1 + make(64, scale=0.02)
    k_weight = 1 + make(64, scale=0.02)
    document_starts = (
        (0, 1, 37, 509, 1021),
        (0, 127, 511, 1000, 1531),
        (0, 2, 255, 767, 1279),
        (0, 63, 639, 1215, 1791),
    )
    positions = torch.empty(batch, tokens, dtype=torch.long)
    timeline = torch.arange(tokens).view(1, tokens)
    for index in range(batch):
        starts = document_starts[index % len(document_starts)]
        boundaries = torch.zeros(tokens, dtype=torch.bool)
        valid_starts = [start for start in starts if start < tokens]
        boundaries[torch.tensor(valid_starts)] = True
        positions[index] = timeline[0] - torch.where(
            boundaries, timeline[0], 0
        ).cummax(0).values
    angles = positions.unsqueeze(-1) * torch.exp(
        -torch.arange(16) * (torch.log(torch.tensor(10000.0)) / 16)
    )
    cos = angles.cos().float().to(device)
    sin = angles.sin().float().to(device)
    m1 = (positions >= 1).float().unsqueeze(-1).to(device)
    m2 = (positions >= 2).float().unsqueeze(-1).to(device)
    v0 = make(batch, tokens, 8, 64)
    value_mix = torch.tensor([0.8, 0.2], device=device)
    grad_output = make(batch, tokens, 1536)
    grad_state = make(batch, tokens, 8, 64)
    return raw, canon, q_weight, k_weight, cos, sin, v0, value_mix, m1, m2, grad_output, grad_state


def _leaf(value):
    return value.detach().clone().requires_grad_(True)


def _cosine(actual, expected):
    numerator = (actual * expected).sum()
    denominator = actual.square().sum().sqrt() * expected.square().sum().sqrt()
    if denominator.item() == 0:
        equal = torch.equal(actual, expected)
        return 1.0 if equal else 0.0
    return (numerator / denominator).item()


def _parity_case(inputs, first_layer, eps, native):
    raw, canon, q_weight, k_weight, cos, sin, v0, value_mix = (
        _leaf(value) for value in inputs[:8]
    )
    m1, m2, grad_output, grad_state = inputs[8:]
    function = packed_qkv_post if native else _reference
    q, k, v, state = function(
        raw, canon, q_weight, k_weight, cos, sin, v0, value_mix,
        m1, m2, eps, first_layer,
    )
    parameters = (raw, canon, q_weight, k_weight, value_mix, v0)
    grad_q, grad_k, grad_v = grad_output.view(-1, 3, 8, 64).unbind(1)
    gradients = torch.autograd.grad(
        (q, k, v, state), parameters,
        (grad_q, grad_k, grad_v, grad_state), allow_unused=True,
    )
    return (q, k, v, state), gradients


def verify_parity(device, batch, tokens, eps):
    inputs = _inputs(batch, tokens, device)
    results = {}
    gradient_names = ("d_raw", "d_canon_w", "d_q_norm_w", "d_k_norm_w", "d_value_mix", "d_v0")
    for first_layer in (True, False):
        native_outputs, native_gradients = _parity_case(inputs, first_layer, eps, True)
        expected_outputs, expected_gradients = _parity_case(inputs, first_layer, eps, False)
        output_diff = max(
            (native - expected).abs().max().item()
            for native, expected in zip(native_outputs[:3], expected_outputs[:3])
        )
        state_diff = (native_outputs[3] - expected_outputs[3]).abs().max().item()
        gradients = {}
        native_flat = []
        expected_flat = []
        max_gradient_diff = 0.0
        for name, native, expected in zip(gradient_names, native_gradients, expected_gradients):
            if native is None:
                native = torch.zeros_like(expected)
            if expected is None:
                expected = torch.zeros_like(native)
            difference = (native - expected).abs().max().item()
            cosine = _cosine(native, expected)
            gradients[name] = {"max_abs_diff": difference, "cosine": cosine}
            native_flat.append(native.reshape(-1))
            expected_flat.append(expected.reshape(-1))
            max_gradient_diff = max(max_gradient_diff, difference)
        grad_cosine = _cosine(torch.cat(native_flat), torch.cat(expected_flat))
        key = "layer_0" if first_layer else "layer_residual"
        results[key] = {
            "batch": batch,
            "tokens": tokens,
            "documents_per_sequence": (inputs[8][..., 0] == 0).sum(dim=1).cpu().tolist(),
            "norm_weight_values": inputs[2].numel(),
            "max_abs_diff": output_diff,
            "v0_max_abs_diff": state_diff,
            "grad_max_abs_diff": max_gradient_diff,
            "grad_cosine": grad_cosine,
            "gradients": gradients,
        }
        results[key]["passed"] = (
            output_diff < 1e-4 and state_diff < 1e-4
            and max_gradient_diff < 1e-4 and grad_cosine >= 0.99999
            and all(
                gradient["max_abs_diff"] < 1e-4 and gradient["cosine"] >= 0.99999
                for gradient in gradients.values()
            )
        )
        print("PARITY", key, json.dumps(results[key]), flush=True)
        del native_outputs, expected_outputs, native_gradients, expected_gradients
        del native_flat, expected_flat
    return results


def _stack_inputs(inputs, layers):
    trainables = []
    layer_inputs = []
    for _ in range(layers):
        values = [_leaf(value) for value in inputs[:4]]
        values += [_leaf(inputs[6]), _leaf(inputs[7])]
        trainables.extend(values)
        layer_inputs.append(values)
    return layer_inputs, trainables


def benchmark_stack(device, batch, tokens, layers, warmups, iterations, eps):
    inputs = _inputs(batch, tokens, device)
    layer_inputs, trainables = _stack_inputs(inputs, layers)
    grad_output = inputs[10]

    def run(native):
        for parameter in trainables:
            parameter.grad = None
        v0 = None
        losses = []
        for index, (raw, canon, q_weight, k_weight, v0_input, value_mix) in enumerate(layer_inputs):
            first_layer = index == 0
            if not first_layer:
                v0_input = v0
            function = packed_qkv_post if native else _reference
            q, k, v, v0 = function(
                raw, canon, q_weight, k_weight, inputs[4], inputs[5], v0_input,
                value_mix, inputs[8], inputs[9], eps, first_layer,
            )
            grad_q, grad_k, grad_v = grad_output.view(-1, 3, 8, 64).unbind(1)
            losses.extend(((q * grad_q).sum(), (k * grad_k).sum(), (v * grad_v).sum()))
        torch.autograd.backward(losses)

    def timing(native):
        for _ in range(warmups):
            run(native)
        torch.npu.synchronize()
        started = time.perf_counter()
        for _ in range(iterations):
            run(native)
        torch.npu.synchronize()
        return (time.perf_counter() - started) * 1000 / iterations

    ascendc_ms = timing(True)
    eager_ms = timing(False)
    return {
        "batch": batch,
        "tokens": tokens,
        "layers": layers,
        "warmups": warmups,
        "iterations": iterations,
        "ascendc_ms_per_call": ascendc_ms,
        "pytorch_eager_ms_per_call": eager_ms,
        "ascendc_ms_per_layer": ascendc_ms / layers,
        "pytorch_eager_ms_per_layer": eager_ms / layers,
        "speedup": eager_ms / ascendc_ms,
        "pr3_ms_per_layer": 3.5636830800813772,
        "target_ms_per_layer": 2.8,
        "target_eager_speedup": 1.6,
        "beats_pr3": ascendc_ms / layers < 3.5636830800813772,
        "stretch_target_met": ascendc_ms / layers < 2.8 and eager_ms / ascendc_ms >= 1.6,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--layers", type=int, default=31)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument("--eps", type=float, default=1e-6)
    parser.add_argument("--parity-only", action="store_true")
    parser.add_argument("--report", default="docs/haidass/ascendc_pr2_train_bench.json")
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
        "dtype": "float32",
        "artifacts": [
            {"path": str(path), "bytes": path.stat().st_size,
             "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for path in artifacts
        ],
    }
    write_report(args.report, report)
    try:
        report["parity"] = verify_parity(args.device, args.batch, args.tokens, args.eps)
        if not all(case["passed"] for case in report["parity"].values()):
            raise AssertionError("training kernel parity gate failed")
        if not args.parity_only:
            report["benchmark"] = benchmark_stack(
                args.device, args.batch, args.tokens, args.layers,
                args.warmups, args.iterations, args.eps,
            )
            print("BENCHMARK", json.dumps(report["benchmark"]), flush=True)
            if not report["benchmark"]["beats_pr3"]:
                raise AssertionError("training kernel did not beat PR #3")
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
