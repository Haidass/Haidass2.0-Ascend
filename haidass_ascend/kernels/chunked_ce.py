import torch
import torch.nn.functional as F


class ChunkedLinearCrossEntropyFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, target, chunk):
        if hidden.ndim != 2 or weight.ndim != 2 or target.ndim != 1:
            raise ValueError("expected hidden [N,H], weight [V,H], and target [N]")
        if hidden.size(0) != target.size(0) or hidden.size(1) != weight.size(1):
            raise ValueError("incompatible linear cross-entropy shapes")
        if chunk <= 0:
            raise ValueError("chunk must be positive")
        hidden = hidden.contiguous()
        weight = weight.contiguous()
        target = target.contiguous()
        logits_chunks = []
        losses = []
        for begin in range(0, hidden.size(0), chunk):
            end = min(begin + chunk, hidden.size(0))
            with torch.autocast("npu", dtype=torch.bfloat16):
                logits = F.linear(hidden[begin:end], weight)
            losses.append(F.cross_entropy(
                logits.float(), target[begin:end], ignore_index=-100, reduction="sum"
            ))
            logits_chunks.append(logits)
        ctx.chunk = chunk
        ctx.logit_chunks = len(logits_chunks)
        ctx.save_for_backward(hidden, weight, target, *logits_chunks)
        return torch.stack(losses).sum()

    @staticmethod
    def backward(ctx, grad_output):
        hidden, weight, target = ctx.saved_tensors[:3]
        logits_chunks = ctx.saved_tensors[3:]
        grad_hidden = torch.empty_like(hidden) if ctx.needs_input_grad[0] else None
        grad_weight = torch.zeros_like(weight) if ctx.needs_input_grad[1] else None
        for index, logits in enumerate(logits_chunks):
            begin = index * ctx.chunk
            end = min(begin + ctx.chunk, hidden.size(0))
            with torch.enable_grad():
                logits_leaf = logits.detach().requires_grad_(True)
                loss = F.cross_entropy(
                    logits_leaf.float(), target[begin:end],
                    ignore_index=-100, reduction="sum",
                )
                grad_logits = torch.autograd.grad(loss, logits_leaf, grad_output)[0]
            with torch.autocast("npu", dtype=torch.bfloat16):
                if grad_hidden is not None:
                    grad_hidden[begin:end].copy_(F.linear(grad_logits, weight.t()))
                if grad_weight is not None:
                    grad_weight.add_(grad_logits.t().mm(hidden[begin:end]))
        return grad_hidden, grad_weight, None, None


def chunked_linear_cross_entropy(hidden, weight, target, chunk=4096):
    return ChunkedLinearCrossEntropyFn.apply(hidden, weight, target, int(chunk))


__all__ = ["ChunkedLinearCrossEntropyFn", "chunked_linear_cross_entropy"]
