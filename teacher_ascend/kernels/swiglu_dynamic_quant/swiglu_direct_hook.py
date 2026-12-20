import sys

import torch
import torch_npu
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.model_executor.layers.activation import SiluAndMul
from vllm_ascend.quantization.methods.w8a8_dynamic import AscendW8A8DynamicLinearMethod


def _dynamic_quant_method(layer):
    wrapper = layer.quant_method
    method = getattr(wrapper, "quant_method", wrapper)
    if isinstance(method, AscendW8A8DynamicLinearMethod):
        return method
    return None


def _has_smooth_scale(layer):
    return any(
        getattr(layer, name, None) is not None
        for name in (
            "aclnn_input_scale",
            "aclnn_input_scale_reciprocal",
            "aclnn_input_offset",
            "input_scale",
            "input_offset",
            "smooth_scale",
            "smooth_scales",
            "activation_scale",
        )
    )


def _weights_ready(layer):
    chunk_size = getattr(layer, "_chunk_size", 0)
    if isinstance(chunk_size, int) and chunk_size > 0:
        return all(
            hasattr(layer, name)
            for name in ("weight_1", "weight_1_scale", "weight_2", "weight_2_scale")
        )
    return hasattr(layer, "weight") and hasattr(layer, "weight_scale")


_guard_diagnostic_emitted = False


def _can_use_direct_path(mlp, gate_up):
    global _guard_diagnostic_emitted
    down_proj = mlp.down_proj
    method = _dynamic_quant_method(down_proj)
    is_2d = gate_up.ndim == 2
    guards = (
        ("gate_up.ndim == 2", is_2d),
        ("gate_up.shape[1] == 34816", is_2d and gate_up.shape[1] == 34816),
        ("gate_up.dtype == torch.bfloat16", gate_up.dtype == torch.bfloat16),
        ("isinstance(mlp.act_fn, SiluAndMul)", isinstance(mlp.act_fn, SiluAndMul)),
        ("mlp.expert_gate is None", getattr(mlp, "expert_gate", None) is None),
        ("dynamic_quant_method is not None", method is not None),
        ("method.act_quant_type == torch.int8", method is not None and method.act_quant_type == torch.int8),
        ("down_proj.custom_op is None", getattr(down_proj, "custom_op", None) is None),
        ("down_proj.input_is_parallel", getattr(down_proj, "input_is_parallel", True)),
        ("not _has_smooth_scale(down_proj)", not _has_smooth_scale(down_proj)),
        ("_weights_ready(down_proj)", _weights_ready(down_proj)),
    )
    failed = [name for name, passed in guards if not passed]
    if failed and is_2d and gate_up.shape[1] == 34816 and not _guard_diagnostic_emitted:
        _guard_diagnostic_emitted = True
        print(
            f"PHASE5_SWIGLU_DIRECT_GUARD_FAILED shape={tuple(gate_up.shape)} "
            f"failed={','.join(failed)}",
            file=sys.stderr,
            flush=True,
        )
    return not failed


def _direct_down_proj(down_proj, gate_up):
    quantized_x, pertoken_scale = torch.ops.haidass_teacher.swiglu_dynamic_quant(gate_up, True)
    need_unsqz = False
    if pertoken_scale.dim() == 2:
        need_unsqz = True
        quantized_x = quantized_x.squeeze(dim=1)
        pertoken_scale = pertoken_scale.squeeze(dim=1)

    tp_rank = getattr(down_proj, "tp_rank", 0)
    skip_bias_add = getattr(down_proj, "skip_bias_add", False)
    bias = None if tp_rank > 0 or skip_bias_add else down_proj.bias
    chunk_size = getattr(down_proj, "_chunk_size", 0)
    if isinstance(chunk_size, int) and chunk_size > 0:
        bias_1 = bias[:chunk_size] if bias is not None else None
        bias_2 = bias[chunk_size:] if bias is not None else None
        output = torch.cat(
            [
                torch_npu.npu_quant_matmul(
                    quantized_x,
                    down_proj.weight_1,
                    down_proj.weight_1_scale,
                    pertoken_scale=pertoken_scale,
                    bias=bias_1,
                    output_dtype=gate_up.dtype,
                ),
                torch_npu.npu_quant_matmul(
                    quantized_x,
                    down_proj.weight_2,
                    down_proj.weight_2_scale,
                    pertoken_scale=pertoken_scale,
                    bias=bias_2,
                    output_dtype=gate_up.dtype,
                ),
            ],
            dim=-1,
        )
    else:
        output = torch_npu.npu_quant_matmul(
            quantized_x,
            down_proj.weight,
            down_proj.weight_scale,
            pertoken_scale=pertoken_scale,
            bias=bias,
            output_dtype=gate_up.dtype,
        )
    if need_unsqz:
        output = output.unsqueeze(dim=1)
    if getattr(down_proj, "reduce_results", True) and getattr(down_proj, "tp_size", 1) > 1:
        output = tensor_model_parallel_all_reduce(output)
    return output


def install(mlp_cls):
    if getattr(mlp_cls.forward, "_phase5_swiglu_direct_hook", False):
        return
    stock_forward = mlp_cls.forward

    def forward(self, x):
        if getattr(self, "expert_gate", None) is not None:
            return stock_forward(self, x)
        gate_up, _ = self.gate_up_proj(x)
        if _can_use_direct_path(self, gate_up):
            return _direct_down_proj(self.down_proj, gate_up)
        out = self.act_fn(gate_up)
        out, _ = self.down_proj(out)
        return out

    forward._phase5_swiglu_direct_hook = True
    mlp_cls.forward = forward


def install_module(module, mlp_class_name):
    install(getattr(module, mlp_class_name))
