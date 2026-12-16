import torch

from .ascendc import _dense, _extension


class HaidassPackedQKVPostFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, raw, canon, q_norm, k_norm, cos, sin, v0, value_mix,
                m1, m2, eps, first_layer):
        ctx.input_dtypes = (
            raw.dtype, canon.dtype, q_norm.dtype, k_norm.dtype, value_mix.dtype,
            None if v0 is None else v0.dtype,
        )
        ctx.native_bf16 = raw.dtype == torch.bfloat16
        raw = _dense(raw) if ctx.native_bf16 else _dense(raw).float()
        canon = _dense(canon).float().t().contiguous()
        q_norm = _dense(q_norm).float()
        k_norm = _dense(k_norm).float()
        ctx.shared_q_norm = q_norm.numel() == 64
        ctx.shared_k_norm = k_norm.numel() == 64
        if ctx.shared_q_norm:
            q_norm = q_norm.repeat(8)
        if ctx.shared_k_norm:
            k_norm = k_norm.repeat(8)
        cos = _dense(cos).float().view(-1, 16)
        sin = _dense(sin).float().view(-1, 16)
        value_mix = _dense(value_mix).float()
        m1 = _dense(m1).float().view(-1)
        m2 = _dense(m2).float().view(-1)
        ctx.has_v0 = v0 is not None
        if v0 is None:
            if not first_layer:
                raise ValueError("v0 is required after layer zero")
            v0 = torch.empty(
                (*raw.shape[:-1], 512), dtype=raw.dtype, device=raw.device
            )
        else:
            v0 = _dense(v0).to(raw.dtype) if ctx.native_bf16 else _dense(v0).float()
        state = torch.empty_like(v0) if first_layer else v0
        forward = (
            _extension().haidass_packed_qkv_post_fwd_bf16_ascendc
            if ctx.native_bf16 else _extension().haidass_packed_qkv_post_fwd_ascendc
        )
        q, k, v, inv_rms = forward(
            raw, canon, q_norm, k_norm, cos, sin, state, value_mix,
            m1, m2, float(eps), bool(first_layer),
        )
        ctx.save_for_backward(
            raw, canon, q_norm, k_norm, cos, sin, state, inv_rms, value_mix, m1, m2
        )
        ctx.eps = float(eps)
        ctx.first_layer = bool(first_layer)
        ctx.set_materialize_grads(False)
        return q, k, v, state

    @staticmethod
    def backward(ctx, grad_q, grad_k, grad_v, grad_state):
        raw, canon, q_norm, k_norm, cos, sin, state, inv_rms, value_mix, m1, m2 = (
            ctx.saved_tensors
        )

        def prepare(grad):
            if grad is None:
                return torch.zeros(
                    (raw.numel() // 1536, 8, 64), dtype=raw.dtype, device=raw.device
                )
            return _dense(grad).to(raw.dtype) if ctx.native_bf16 else _dense(grad).float()

        grad_q = prepare(grad_q)
        grad_k = prepare(grad_k)
        grad_v = prepare(grad_v)
        if ctx.first_layer and grad_state is not None:
            grad_v = grad_v + grad_state.view(-1, 8, 64).to(grad_v.dtype)
        backward = (
            _extension().haidass_packed_qkv_post_bwd_bf16_ascendc
            if ctx.native_bf16 else _extension().haidass_packed_qkv_post_bwd_ascendc
        )
        gradients = backward(
            raw, canon, q_norm, k_norm, cos, sin, state, inv_rms, value_mix, m1, m2,
            grad_q, grad_k, grad_v, ctx.eps, ctx.first_layer,
        )
        d_raw, d_canon, d_q_norm, d_k_norm, d_value_mix, d_v0 = gradients
        raw_dtype, canon_dtype, q_dtype, k_dtype, mix_dtype, v0_dtype = ctx.input_dtypes
        d_raw = d_raw.to(raw_dtype)
        d_canon = d_canon.to(canon_dtype).t().contiguous()
        d_q_norm = d_q_norm.to(q_dtype)
        d_k_norm = d_k_norm.to(k_dtype)
        d_value_mix = d_value_mix.to(mix_dtype)
        if ctx.shared_q_norm:
            d_q_norm = d_q_norm.view(8, 64).sum(0)
        if ctx.shared_k_norm:
            d_k_norm = d_k_norm.view(8, 64).sum(0)
        if not ctx.first_layer and grad_state is not None:
            d_v0.add_(grad_state)
        if ctx.has_v0:
            d_v0 = d_v0.to(v0_dtype)
        return (
            d_raw, d_canon, d_q_norm, d_k_norm, None, None,
            d_v0 if ctx.has_v0 else None, d_value_mix, None, None, None, None,
        )


def packed_qkv_post(raw, canon, q_norm, k_norm, cos, sin, v0, value_mix,
                    m1, m2, eps=1e-6, first_layer=False):
    return HaidassPackedQKVPostFn.apply(
        raw, canon, q_norm, k_norm, cos, sin, v0, value_mix,
        m1, m2, eps, first_layer,
    )


__all__ = ["HaidassPackedQKVPostFn", "packed_qkv_post"]
