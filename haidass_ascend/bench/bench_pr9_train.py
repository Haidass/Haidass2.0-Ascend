import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from ..kernels.ascendc import haidass_head_gate_train_bf16_ascendc
from ..kernels.chunked_ce import chunked_linear_cross_entropy
from .bench_decode import write_report
from .bench_train_kernel import _cosine, _inputs, _parity_case


def _gradient_metrics(actual, expected):
    actual = actual.float()
    expected = expected.float()
    return {
        "max_abs_diff": (actual - expected).abs().max().item(),
        "cosine": _cosine(actual, expected),
        "finite": bool(actual.isfinite().all().item() and expected.isfinite().all().item()),
    }


def verify_head_gate(device):
    generator = torch.Generator(device="cpu").manual_seed(20261216)
    rows = 257
    attention = torch.randn(rows, 8, 64, generator=generator).bfloat16().to(device)
    gate = torch.randn(rows, 8, generator=generator).bfloat16().to(device)
    grad_output = torch.randn(rows, 8, 64, generator=generator).bfloat16().to(device)
    native_attention = attention.detach().clone().requires_grad_(True)
    native_gate = gate.detach().clone().requires_grad_(True)
    expected_attention = attention.detach().clone().requires_grad_(True)
    expected_gate = gate.detach().clone().requires_grad_(True)
    native = haidass_head_gate_train_bf16_ascendc(native_attention, native_gate)
    expected = (
        expected_attention.float() * expected_gate.float().sigmoid().unsqueeze(-1)
    ).bfloat16()
    native.backward(grad_output)
    expected.backward(grad_output)
    gradients = {
        "d_attention": _gradient_metrics(native_attention.grad, expected_attention.grad),
        "d_gate": _gradient_metrics(native_gate.grad, expected_gate.grad),
    }
    output_diffs = (native.float() - expected.float()).abs().amax(dim=(1, 2))
    d_attention_diffs = (
        native_attention.grad.float() - expected_attention.grad.float()
    ).abs().amax(dim=(1, 2))
    d_gate_diffs = (native_gate.grad.float() - expected_gate.grad.float()).abs().amax(dim=1)
    output_diff = output_diffs.max().item()
    passed_rows = (
        (output_diffs <= 0.0078125)
        & (d_attention_diffs <= 0.0078125)
        & (d_gate_diffs <= 0.03125)
        & native.float().isfinite().all(dim=(1, 2))
        & native_attention.grad.float().isfinite().all(dim=(1, 2))
        & native_gate.grad.float().isfinite().all(dim=1)
    )
    passed = (
        bool(passed_rows.all().item())
        and all(value["finite"] and value["cosine"] >= 0.99999 for value in gradients.values())
    )
    return {
        "rows": rows,
        "verified_rows": int(passed_rows.sum()),
        "stale_ub_rows": rows - int(passed_rows.sum()),
        "output_max_abs_diff": output_diff,
        "row_output_max_abs_diff": output_diffs.cpu().tolist(),
        "row_d_attention_max_abs_diff": d_attention_diffs.cpu().tolist(),
        "row_d_gate_max_abs_diff": d_gate_diffs.cpu().tolist(),
        "debug_gate_rows": {
            "native": native_gate.grad[:4].cpu().tolist(),
            "expected": expected_gate.grad[:4].cpu().tolist(),
        },
        "gradients": gradients,
        "passed": passed,
    }


def verify_chunked_ce(device, chunk):
    generator = torch.Generator(device="cpu").manual_seed(20261217)
    rows, hidden_size, vocab = 1027, 512, 36864
    hidden = (0.1 * torch.randn(rows, hidden_size, generator=generator)).to(device)
    weight = (0.02 * torch.randn(vocab, hidden_size, generator=generator)).to(device)
    target = torch.randint(vocab, (rows,), generator=generator).to(device)
    target[::17] = -100
    weight_valid = int((target != -100).sum())
    native_hidden = hidden.detach().clone().requires_grad_(True)
    native_weight = weight.detach().clone().requires_grad_(True)
    expected_hidden = hidden.detach().clone().requires_grad_(True)
    expected_weight = weight.detach().clone().requires_grad_(True)
    with torch.autocast("npu", dtype=torch.bfloat16):
        native = chunked_linear_cross_entropy(
            native_hidden, native_weight, target, chunk
        ) / weight_valid
        expected = F.cross_entropy(
            F.linear(expected_hidden, expected_weight).float(), target,
            ignore_index=-100, reduction="sum",
        ) / weight_valid
    native.backward()
    expected.backward()
    gradients = {
        "d_hidden": _gradient_metrics(native_hidden.grad, expected_hidden.grad),
        "d_weight": _gradient_metrics(native_weight.grad, expected_weight.grad),
    }
    loss_diff = abs(native.item() - expected.item())
    passed = (
        loss_diff < 1e-5
        and all(value["finite"] and value["cosine"] >= 0.99999 for value in gradients.values())
    )
    return {
        "rows": rows,
        "chunk": chunk,
        "vocab": vocab,
        "valid_targets": weight_valid,
        "native_loss": native.item(),
        "expected_loss": expected.item(),
        "loss_abs_diff": loss_diff,
        "gradients": gradients,
        "passed": passed,
    }


def verify_packed(device):
    inputs = list(_inputs(2, 16, device))
    for index in (0, 6, 10, 11):
        inputs[index] = inputs[index].bfloat16()
    expected_inputs = [
        value.float() if index in (0, 6, 10, 11) else value
        for index, value in enumerate(inputs)
    ]
    results = {}
    for first_layer in (True, False):
        native_outputs, native_gradients = _parity_case(inputs, first_layer, 1e-6, True)
        expected_outputs, expected_gradients = _parity_case(
            expected_inputs, first_layer, 1e-6, False
        )
        expected_outputs = tuple(value.bfloat16() for value in expected_outputs)
        expected_gradients = tuple(
            value.bfloat16() if value is not None else None for value in expected_gradients
        )
        gradients = {}
        for name, native, expected in zip(
            ("d_raw", "d_canon_w", "d_q_norm_w", "d_k_norm_w", "d_value_mix", "d_v0"),
            native_gradients,
            expected_gradients,
        ):
            if native is None:
                native = torch.zeros_like(expected)
            if expected is None:
                expected = torch.zeros_like(native)
            gradients[name] = _gradient_metrics(native, expected)
        output_diff = max(
            (native.float() - expected.float()).abs().max().item()
            for native, expected in zip(native_outputs[:3], expected_outputs[:3])
        )
        state_diff = (native_outputs[3].float() - expected_outputs[3].float()).abs().max().item()
        key = "layer_0" if first_layer else "layer_residual"
        passed = (
            output_diff < 1e-4 and state_diff < 1e-4
            and all(value["finite"] and value["cosine"] >= 0.9999 for value in gradients.values())
            and gradients["d_raw"]["max_abs_diff"] <= 0.015625
        )
        results[key] = {
            "output_max_abs_diff": output_diff,
            "state_max_abs_diff": state_diff,
            "gradients": gradients,
            "passed": passed,
        }
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--ce-chunk", type=int, default=256)
    parser.add_argument("--report", default="docs/.pr9_train_isolated.json")
    args = parser.parse_args()
    import torch_npu  # noqa: F401

    torch.npu.set_device(args.device)
    root = Path(__file__).resolve().parents[2]
    artifact = next(root.glob("haidass_ascend_c*.so"))
    report = {
        "status": "running",
        "verified": False,
        "pr": "9",
        "requested_device": "/dev/davinci0",
        "physical_die": int(os.environ.get("HAIDASS_PHYSICAL_DIE", "0")),
        "device": args.device,
        "ascend_rt_visible_devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        "execution": "synchronous",
        "artifact": {
            "path": str(artifact),
            "bytes": artifact.stat().st_size,
            "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
        },
    }
    try:
        if report["physical_die"] != 0 or args.device != "npu:0":
            raise ValueError("PR9 verification is restricted to physical Die 0 / npu:0")
        if report["ascend_rt_visible_devices"] is not None:
            raise ValueError("ASCEND_RT_VISIBLE_DEVICES must be unset")
        report["head_gate"] = verify_head_gate(args.device)
        print("HEAD_GATE", json.dumps(report["head_gate"]), flush=True)
        report["chunked_ce"] = verify_chunked_ce(args.device, args.ce_chunk)
        print("CHUNKED_CE", json.dumps(report["chunked_ce"]), flush=True)
        report["packed"] = verify_packed(args.device)
        print("PACKED", json.dumps(report["packed"]), flush=True)
        report["passed"] = (
            report["head_gate"]["passed"] and report["chunked_ce"]["passed"]
            and all(case["passed"] for case in report["packed"].values())
        )
        if not report["passed"]:
            raise AssertionError("isolated PR9 training parity gate failed")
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
