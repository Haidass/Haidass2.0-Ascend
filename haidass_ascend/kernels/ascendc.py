import importlib.util
from pathlib import Path
import sys

import torch


_EXTENSION = None


def _extension():
    global _EXTENSION
    if _EXTENSION is not None:
        return _EXTENSION
    root = Path(__file__).resolve().parents[2]
    artifacts = sorted(root.glob("haidass_ascend_c*.so"))
    if not artifacts:
        raise RuntimeError("haidass_ascend_c is not built; run scripts/build_ascendc.sh")
    spec = importlib.util.spec_from_file_location("haidass_ascend_c", artifacts[0])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[spec.name] = module
    _EXTENSION = module
    return module


def _dense(tensor):
    return tensor if tensor.is_contiguous() else tensor.contiguous()


def _qk_weight(tensor):
    return tensor.repeat(8) if tensor.numel() == 64 else _dense(tensor)


def haidass_decode_qkv_post_ascendc(
    raw, history, canon, q_norm, k_norm, cos, sin, v0, value_mix,
    m1, m2, eps, first_layer,
):
    if not history.is_contiguous() or not v0.is_contiguous():
        raise ValueError("history and v0 must be contiguous because the kernel updates them")
    output = _extension().haidass_decode_qkv_post_ascendc(
        _dense(raw).view(-1, 1536), history, _dense(canon), _qk_weight(q_norm),
        _qk_weight(k_norm), _dense(cos).view(-1, 16), _dense(sin).view(-1, 16),
        v0, _dense(value_mix), _dense(m1).view(-1), _dense(m2).view(-1),
        float(eps), bool(first_layer),
    )
    return output.view_as(raw)


def haidass_decode_qkv_post_bf16_ascendc(
    raw, history, canon, q_norm, k_norm, cos, sin, v0, value_mix,
    m1, m2, eps, first_layer,
):
    if not history.is_contiguous() or not v0.is_contiguous():
        raise ValueError("history and v0 must be contiguous because the kernel updates them")
    output = _extension().haidass_decode_qkv_post_bf16_ascendc(
        _dense(raw).view(-1, 1536), history, _dense(canon), _qk_weight(q_norm),
        _qk_weight(k_norm), _dense(cos).view(-1, 16), _dense(sin).view(-1, 16),
        v0, _dense(value_mix), _dense(m1).view(-1), _dense(m2).view(-1),
        float(eps), bool(first_layer),
    )
    return output.view_as(raw)


def haidass_decode_qkv_post_kvcache_bf16_ascendc(
    raw, history, canon, q_norm, k_norm, cos_table, sin_table, v0, value_mix,
    m1, m2, rope_pos, k_cache, v_cache, step_pos, eps, first_layer,
):
    if not all(tensor.is_contiguous() for tensor in (history, v0, k_cache, v_cache)):
        raise ValueError("history, v0, and K/V caches must be contiguous")
    if rope_pos.dtype != torch.int64 or rope_pos.numel() != raw.shape[0] or rope_pos.device != raw.device:
        raise ValueError("rope_pos must contain one int64 position per row on the same NPU")
    if step_pos.dtype != torch.int64 or step_pos.numel() != 1 or step_pos.device != raw.device:
        raise ValueError("step_pos must be a one-element int64 tensor on the same NPU")
    return _extension().haidass_decode_qkv_post_kvcache_bf16_ascendc(
        _dense(raw).view(-1, 1536), history, _dense(canon), _qk_weight(q_norm),
        _qk_weight(k_norm), _dense(cos_table), _dense(sin_table),
        v0, _dense(value_mix), _dense(m1).view(-1), _dense(m2).view(-1),
        _dense(rope_pos).view(-1), k_cache, v_cache, step_pos,
        float(eps), bool(first_layer),
    )


def haidass_head_gate_bf16_ascendc(attention, gate_logits):
    return _extension().haidass_head_gate_bf16_ascendc(
        _dense(attention), _dense(gate_logits)
    )


class HaidassHeadGateTrainFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attention, gate_logits):
        attention = _dense(attention)
        gate_logits = _dense(gate_logits)
        output = _extension().haidass_head_gate_bf16_ascendc(attention, gate_logits)
        ctx.save_for_backward(attention, gate_logits)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        attention, gate_logits = ctx.saved_tensors
        gradients = _extension().haidass_head_gate_bwd_bf16_ascendc(
            attention, gate_logits, _dense(grad_output)
        )
        return gradients[0], gradients[1]


def haidass_head_gate_train_bf16_ascendc(attention, gate_logits):
    return HaidassHeadGateTrainFn.apply(attention, gate_logits)


def haidass_residual_rms_norm_bf16_ascendc(residual, update, weight, eps):
    return _extension().haidass_residual_rms_norm_bf16_ascendc(
        _dense(residual), _dense(update), _dense(weight), float(eps)
    )


def haidass_packed_qkv_post_fwd_ascendc(
    raw, canon, q_norm, k_norm, cos, sin, v0, value_mix, m1, m2,
    eps, first_layer,
):
    if not v0.is_contiguous():
        raise ValueError("v0 must be contiguous because the kernel updates layer-zero state")
    return _extension().haidass_packed_qkv_post_fwd_ascendc(
        _dense(raw), _dense(canon).t().contiguous(), _qk_weight(q_norm),
        _qk_weight(k_norm), _dense(cos).view(-1, 16), _dense(sin).view(-1, 16),
        v0, _dense(value_mix), _dense(m1).view(-1), _dense(m2).view(-1),
        float(eps), bool(first_layer),
    )


def haidass_packed_qkv_post_bwd_ascendc(
    raw, canon, q_norm, k_norm, cos, sin, v0, value_mix, m1, m2,
    grad_output, eps, first_layer,
):
    gradients = _extension().haidass_packed_qkv_post_bwd_ascendc(
        _dense(raw), _dense(canon).t().contiguous(), _dense(q_norm), _dense(k_norm),
        _dense(cos).view(-1, 16), _dense(sin).view(-1, 16), _dense(v0),
        _dense(value_mix), _dense(m1).view(-1), _dense(m2).view(-1),
        _dense(grad_output), float(eps), bool(first_layer),
    )
    return (gradients[0], gradients[1].t().contiguous(), *gradients[2:])


def haidass_packed_qkv_post_fwd_bf16_ascendc(
    raw, canon, q_norm, k_norm, cos, sin, v0, value_mix, m1, m2,
    eps, first_layer,
):
    if not v0.is_contiguous():
        raise ValueError("v0 must be contiguous because the kernel updates layer-zero state")
    return _extension().haidass_packed_qkv_post_fwd_bf16_ascendc(
        _dense(raw), _dense(canon).t().contiguous(), _qk_weight(q_norm),
        _qk_weight(k_norm), _dense(cos).view(-1, 16), _dense(sin).view(-1, 16),
        v0, _dense(value_mix), _dense(m1).view(-1), _dense(m2).view(-1),
        float(eps), bool(first_layer),
    )


def haidass_packed_qkv_post_bwd_bf16_ascendc(
    raw, canon, q_norm, k_norm, cos, sin, v0, value_mix, m1, m2,
    grad_output, eps, first_layer,
):
    gradients = _extension().haidass_packed_qkv_post_bwd_bf16_ascendc(
        _dense(raw), _dense(canon).t().contiguous(), _dense(q_norm), _dense(k_norm),
        _dense(cos).view(-1, 16), _dense(sin).view(-1, 16), _dense(v0),
        _dense(value_mix), _dense(m1).view(-1), _dense(m2).view(-1),
        _dense(grad_output), float(eps), bool(first_layer),
    )
    return (gradients[0], gradients[1].t().contiguous(), *gradients[2:])


def haidass_ngram_lookup_ascendc(
    ngram, tail, bounds, token, boundary,
):
    return _extension().haidass_ngram_lookup_ascendc(
        _dense(tail).view(-1, 2), _dense(bounds).view(-1, 2),
        _dense(token).view(-1), _dense(boundary).view(-1),
        ngram.bigram_keys, ngram.bigram_rows, ngram.trigram_keys,
        ngram.trigram_rows, ngram.table, int(ngram.V),
    )


class HaidassNgramLookupFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tail, bounds, token, boundary, bigram_keys, bigram_rows,
                trigram_keys, trigram_rows, table, vocab):
        output, selected = _extension().haidass_ngram_lookup_train_ascendc(
            _dense(tail).view(-1, 2), _dense(bounds).view(-1, 2),
            _dense(token).view(-1), _dense(boundary).view(-1),
            bigram_keys, bigram_rows, trigram_keys, trigram_rows, table,
            int(vocab),
        )
        ctx.save_for_backward(selected)
        ctx.table_shape = table.shape
        return output

    @staticmethod
    def backward(ctx, grad_output):
        selected, = ctx.saved_tensors
        grad_table = None
        if ctx.needs_input_grad[8]:
            grad_table = grad_output.new_zeros(ctx.table_shape)
            grad_table.index_add_(0, selected, _dense(grad_output))
        return None, None, None, None, None, None, None, None, grad_table, None


def haidass_ngram_lookup_train_ascendc(ngram, tail, bounds, token, boundary):
    return HaidassNgramLookupFn.apply(
        tail, bounds, token, boundary, ngram.bigram_keys, ngram.bigram_rows,
        ngram.trigram_keys, ngram.trigram_rows, ngram.table, int(ngram.V),
    )


__all__ = [
    "haidass_decode_qkv_post_ascendc",
    "haidass_decode_qkv_post_bf16_ascendc",
    "haidass_decode_qkv_post_kvcache_bf16_ascendc",
    "haidass_head_gate_bf16_ascendc",
    "haidass_head_gate_train_bf16_ascendc",
    "haidass_residual_rms_norm_bf16_ascendc",
    "haidass_packed_qkv_post_fwd_ascendc",
    "haidass_packed_qkv_post_bwd_ascendc",
    "haidass_packed_qkv_post_fwd_bf16_ascendc",
    "haidass_packed_qkv_post_bwd_bf16_ascendc",
    "haidass_ngram_lookup_ascendc",
    "haidass_ngram_lookup_train_ascendc",
]
