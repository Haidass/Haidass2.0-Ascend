import math

import torch
import torch.nn.functional as F


def _validate_inputs(hidden, weight, target, chunk_size):
    if hidden.ndim != 2 or weight.ndim != 2 or target.ndim != 1:
        raise ValueError("expected hidden [N,H], weight [V,H], and target_ids [N]")
    if hidden.size(0) != target.size(0) or hidden.size(1) != weight.size(1):
        raise ValueError("incompatible hidden, lm_head_weight, and target_ids shapes")
    if hidden.device != weight.device or hidden.device != target.device:
        raise ValueError("hidden, lm_head_weight, and target_ids must share a device")
    if hidden.dtype != weight.dtype or not hidden.is_floating_point():
        raise ValueError("hidden and lm_head_weight must have the same floating dtype")
    if target.dtype != torch.long:
        raise ValueError("target_ids must have dtype torch.long")
    if hidden.size(0) == 0 or weight.size(0) == 0:
        raise ValueError("token and vocabulary dimensions must be non-empty")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if target.numel() and (target.min() < 0 or target.max() >= weight.size(0)):
        raise ValueError("target_ids contain an out-of-range vocabulary index")


def _token_logprobs(logits, target):
    logits = logits.float()
    target_logits = logits.gather(1, target.unsqueeze(1)).squeeze(1)
    return target_logits - torch.logsumexp(logits, dim=-1)


def _policy_terms(logp, old, ref, advantages, student, teacher,
                  kl_beta, clip_eps, teacher_weight, student_count, teacher_count):
    old = torch.where(student, old, logp)
    ref = torch.where(student, ref, logp)
    advantages = torch.where(student, advantages, torch.zeros_like(logp))
    ratio = torch.exp(logp - old)
    surrogate = -torch.minimum(
        ratio * advantages,
        torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages,
    )
    log_ratio = ref - logp
    kl = torch.exp(log_ratio) - log_ratio - 1.0
    student_loss = torch.where(
        student, surrogate + kl_beta * kl, torch.zeros_like(logp)
    )
    teacher_loss = torch.where(
        teacher, -teacher_weight * logp, torch.zeros_like(logp)
    )
    loss = student_loss.sum() / student_count + teacher_loss.sum() / teacher_count
    return loss, ratio, kl


def _linear_backward(grad_logits, hidden, weight, grad_hidden, grad_weight, begin, end):
    grad_logits = grad_logits.to(hidden.dtype)
    if grad_hidden is not None:
        grad_hidden[begin:end].copy_(grad_logits.mm(weight))
    if grad_weight is not None:
        grad_weight.add_(grad_logits.t().mm(hidden[begin:end]))


class ChunkedTokenLogprobsFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, target, chunk_size):
        _validate_inputs(hidden, weight, target, chunk_size)
        hidden = hidden.contiguous()
        weight = weight.contiguous()
        target = target.contiguous()
        output = torch.empty(hidden.size(0), device=hidden.device, dtype=torch.float32)
        for begin in range(0, hidden.size(0), chunk_size):
            end = min(begin + chunk_size, hidden.size(0))
            logits = F.linear(hidden[begin:end], weight)
            output[begin:end] = _token_logprobs(logits, target[begin:end])
        ctx.chunk_size = chunk_size
        ctx.save_for_backward(hidden, weight, target)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        hidden, weight, target = ctx.saved_tensors
        grad_hidden = torch.empty_like(hidden) if ctx.needs_input_grad[0] else None
        grad_weight = torch.zeros_like(weight) if ctx.needs_input_grad[1] else None
        grad_output = grad_output.contiguous()
        for begin in range(0, hidden.size(0), ctx.chunk_size):
            end = min(begin + ctx.chunk_size, hidden.size(0))
            with torch.enable_grad():
                logits = F.linear(hidden[begin:end], weight).float().detach()
                logits.requires_grad_(True)
                logp = _token_logprobs(logits, target[begin:end])
                grad_logits = torch.autograd.grad(
                    logp, logits, grad_output[begin:end].float()
                )[0]
            _linear_backward(
                grad_logits, hidden, weight, grad_hidden, grad_weight, begin, end
            )
        return grad_hidden, grad_weight, None, None


class ChunkedGrpoPolicyLossFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, target, old, ref, advantages, teacher_mask,
                kl_beta, clip_eps, chunk_size, teacher_weight):
        _validate_inputs(hidden, weight, target, chunk_size)
        count = hidden.size(0)
        for name, value in (("old_logprobs", old), ("ref_logprobs", ref),
                            ("advantages", advantages)):
            if value.shape != (count,) or value.device != hidden.device:
                raise ValueError(f"{name} must be [N] on the hidden device")
            if not value.is_floating_point():
                raise ValueError(f"{name} must have a floating dtype")
        if teacher_mask is None:
            teacher_mask = torch.zeros(count, device=hidden.device, dtype=torch.bool)
        if teacher_mask.shape != (count,) or teacher_mask.device != hidden.device:
            raise ValueError("teacher_mask must be [N] on the hidden device")
        if teacher_mask.dtype != torch.bool:
            raise ValueError("teacher_mask must have dtype torch.bool")
        if not 0.0 <= clip_eps < 1.0:
            raise ValueError("clip_eps must be in [0, 1)")
        if not math.isfinite(kl_beta) or not math.isfinite(teacher_weight):
            raise ValueError("kl_beta and teacher_weight must be finite")
        if kl_beta < 0.0 or teacher_weight < 0.0:
            raise ValueError("kl_beta and teacher_weight must be non-negative")
        hidden = hidden.contiguous()
        weight = weight.contiguous()
        target = target.contiguous()
        old = old.contiguous()
        ref = ref.contiguous()
        advantages = advantages.contiguous()
        teacher_mask = teacher_mask.contiguous()
        student_mask = ~teacher_mask
        student_count = student_mask.sum().clamp(min=1)
        teacher_count = teacher_mask.sum().clamp(min=1)
        loss = hidden.new_zeros((), dtype=torch.float32)
        kl_sum = hidden.new_zeros((), dtype=torch.float32)
        clipped_sum = hidden.new_zeros((), dtype=torch.float32)
        student_logp_sum = hidden.new_zeros((), dtype=torch.float32)
        teacher_nll_sum = hidden.new_zeros((), dtype=torch.float32)
        for begin in range(0, count, chunk_size):
            end = min(begin + chunk_size, count)
            logits = F.linear(hidden[begin:end], weight)
            logp = _token_logprobs(logits, target[begin:end])
            student = student_mask[begin:end]
            teacher = teacher_mask[begin:end]
            chunk_loss, ratio, kl = _policy_terms(
                logp, old[begin:end].float(), ref[begin:end].float(),
                advantages[begin:end].float(), student, teacher,
                float(kl_beta), float(clip_eps), float(teacher_weight),
                student_count, teacher_count,
            )
            loss = loss + chunk_loss
            kl_sum = kl_sum + torch.where(student, kl, torch.zeros_like(kl)).sum()
            clipped = (ratio < 1.0 - clip_eps) | (ratio > 1.0 + clip_eps)
            clipped_sum = clipped_sum + (clipped & student).sum()
            student_logp_sum = student_logp_sum + torch.where(
                student, logp, torch.zeros_like(logp)
            ).sum()
            teacher_nll_sum = teacher_nll_sum - torch.where(
                teacher, logp, torch.zeros_like(logp)
            ).sum()
        mean_kl = kl_sum / student_count
        clip_frac = clipped_sum / student_count
        mean_student_logp = student_logp_sum / student_count
        mean_teacher_nll = teacher_nll_sum / teacher_count
        ctx.chunk_size = chunk_size
        ctx.kl_beta = float(kl_beta)
        ctx.clip_eps = float(clip_eps)
        ctx.teacher_weight = float(teacher_weight)
        ctx.save_for_backward(
            hidden, weight, target, old, ref, advantages, teacher_mask,
            student_count, teacher_count,
        )
        ctx.mark_non_differentiable(mean_kl, clip_frac, mean_student_logp, mean_teacher_nll)
        return loss, mean_kl, clip_frac, mean_student_logp, mean_teacher_nll

    @staticmethod
    def backward(ctx, grad_loss, grad_mean_kl, grad_clip_frac,
                 grad_mean_student_logp, grad_mean_teacher_nll):
        (hidden, weight, target, old, ref, advantages, teacher_mask,
         student_count, teacher_count) = ctx.saved_tensors
        grad_hidden = torch.empty_like(hidden) if ctx.needs_input_grad[0] else None
        grad_weight = torch.zeros_like(weight) if ctx.needs_input_grad[1] else None
        student_mask = ~teacher_mask
        for begin in range(0, hidden.size(0), ctx.chunk_size):
            end = min(begin + ctx.chunk_size, hidden.size(0))
            with torch.enable_grad():
                logits = F.linear(hidden[begin:end], weight).float().detach()
                logits.requires_grad_(True)
                logp = _token_logprobs(logits, target[begin:end])
                chunk_loss, _, _ = _policy_terms(
                    logp, old[begin:end].float(), ref[begin:end].float(),
                    advantages[begin:end].float(), student_mask[begin:end],
                    teacher_mask[begin:end], ctx.kl_beta, ctx.clip_eps,
                    ctx.teacher_weight, student_count, teacher_count,
                )
                grad_logits = torch.autograd.grad(chunk_loss, logits, grad_loss.float())[0]
            _linear_backward(
                grad_logits, hidden, weight, grad_hidden, grad_weight, begin, end
            )
        return (grad_hidden, grad_weight, None, None, None, None, None,
                None, None, None, None)


def chunked_token_logprobs(hidden, lm_head_weight, target_ids, chunk_size=256):
    return ChunkedTokenLogprobsFn.apply(
        hidden, lm_head_weight, target_ids, int(chunk_size)
    )


def chunked_grpo_policy_loss(
    student_hidden,
    lm_head_weight,
    target_ids,
    old_logprobs,
    ref_logprobs,
    advantages,
    kl_beta=0.05,
    clip_eps=0.2,
    chunk_size=1024,
    teacher_mask=None,
    teacher_weight=0.15,
):
    outputs = ChunkedGrpoPolicyLossFn.apply(
        student_hidden, lm_head_weight, target_ids, old_logprobs, ref_logprobs,
        advantages, teacher_mask, float(kl_beta), float(clip_eps), int(chunk_size),
        float(teacher_weight),
    )
    return outputs[0], {
        "mean_kl": outputs[1],
        "clip_frac": outputs[2],
        "mean_student_logp": outputs[3],
        "mean_teacher_nll": outputs[4],
    }


__all__ = [
    "ChunkedGrpoPolicyLossFn",
    "ChunkedTokenLogprobsFn",
    "chunked_grpo_policy_loss",
    "chunked_token_logprobs",
]
