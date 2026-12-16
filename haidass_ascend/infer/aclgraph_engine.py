import copy
import gc
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from ..kernels.ngram import ngram_last
from ..kernels.ascendc import (
    haidass_decode_qkv_post_ascendc,
    haidass_decode_qkv_post_kvcache_bf16_ascendc,
    haidass_head_gate_bf16_ascendc,
    haidass_ngram_lookup_ascendc,
    haidass_packed_qkv_post_fwd_ascendc,
    haidass_residual_rms_norm_bf16_ascendc,
)

torch_npu = None

PAD = 36802
EOS = (0, 36801)
FP32_PREFILL_LINEAR_TILE = 16384


def chat_ids(history):
    from core import TOKENIZER as tok, ids_for

    suffix = tok.encode("<|im_start|>assistant\n", add_special_tokens=False).ids
    return ids_for(history)[0] + suffix


def pad(seqs):
    width = max(map(len, seqs))
    return torch.tensor(
        [[PAD] * (width - len(seq)) + seq for seq in seqs], dtype=torch.long
    )


def decode_sequences(sequences, tokenizer, stops=EOS):
    result = []
    for sequence in sequences:
        end = next((i for i, token in enumerate(sequence) if token in stops), len(sequence))
        result.append(
            dict(
                text=tokenizer.decode(sequence[:end], skip_special_tokens=True).strip(),
                tokens=end,
                eos=end < len(sequence),
            )
        )
    return result


def sample_nucleus(logits, uniform=None, temperature=0.8, top_p=0.95):
    if temperature <= 0 or not 0 < top_p <= 1:
        raise ValueError("temperature must be positive and top_p must be in (0, 1]")
    device = logits.device
    if uniform is None:
        uniform = torch.rand(len(logits), device=device)
    elif uniform.device != device:
        uniform = uniform.to(device, non_blocking=True)
    values = logits.float().div(temperature)
    values[:, 36800] = -torch.inf
    values[:, 36802:] = -torch.inf
    probabilities = torch.softmax(values, dim=-1)
    sorted_prob, indices = torch.sort(probabilities, dim=-1, descending=True)
    mass = sorted_prob.cumsum(dim=-1)
    stop = (mass < top_p).sum(dim=1, keepdim=True).clamp_max(mass.size(1) - 1)
    norm = mass.gather(1, stop)
    selected = (mass < uniform[:, None] * norm).sum(dim=1, keepdim=True)
    selected = torch.minimum(stop, selected)
    token = indices.gather(1, selected)[:, 0]
    chosen = sorted_prob.gather(1, selected)[:, 0]
    return token, (chosen / norm[:, 0]).log()


class _DecodeState:
    def __init__(self, batch, layers, max_seq_len, device, cache_dtype, state_dtype):
        self.batch = batch
        self.device = device
        self.token = torch.zeros((batch, 1), dtype=torch.long, device=device)
        self.tail = torch.zeros((batch, 2), dtype=torch.long, device=device)
        self.bounds = torch.zeros((batch, 2), dtype=torch.bool, device=device)
        self.last_pos = torch.zeros((batch, 1), dtype=torch.long, device=device)
        self.current_seg = torch.zeros((batch, 1), dtype=torch.long, device=device)
        self.write_index = torch.zeros(1, dtype=torch.long, device=device)
        self.greedy_tokens = None
        self.greedy_logprobs = None
        self.v0 = torch.zeros((batch, 1, 8, 64), dtype=state_dtype, device=device)
        self.raw = [
            torch.zeros((batch, 2, 1536), dtype=state_dtype, device=device)
            for _ in range(layers)
        ]
        self.layers = layers
        self.max_seq_len = max_seq_len
        self.cache_dtype = cache_dtype
        self.caches = {}
        self.graphs = {}
        self.captures = 0
        self.replays = 0

    def ensure_cache(self, bucket):
        if bucket not in self.caches:
            keys = [
                torch.zeros(
                    (self.batch, 8, bucket, 64),
                    dtype=self.cache_dtype,
                    device=self.device,
                )
                for _ in range(self.layers)
            ]
            values = [
                torch.zeros(
                    (self.batch, 8, bucket, 64),
                    dtype=self.cache_dtype,
                    device=self.device,
                )
                for _ in range(self.layers)
            ]
            segments = torch.zeros(
                (self.batch, bucket), dtype=torch.long, device=self.device
            )
            self.caches[bucket] = (keys, values, segments)
        return self.caches[bucket]

    def snapshot(self, cache):
        keys, values, segments = cache
        tensors = [
            self.token,
            self.tail,
            self.bounds,
            self.last_pos,
            self.current_seg,
            self.write_index,
            self.v0,
            *self.raw,
            *keys,
            *values,
            segments,
        ]
        return tensors, [tensor.clone() for tensor in tensors]

    @staticmethod
    def restore(snapshot):
        tensors, saved = snapshot
        for tensor, value in zip(tensors, saved):
            tensor.copy_(value)


class Engine:
    def __init__(
        self,
        path,
        device="npu:0",
        max_seq_len=2048,
        use_graph=True,
        attention="fused",
        ngram_backend="searchsorted",
        qkv_backend="eager",
        graph_warmups=2,
        bf16_linear=False,
        native_bf16=False,
        fp32_prefill=False,
        fp32_lm_head=False,
        fp32_norm_head=False,
    ):
        global torch_npu
        if torch_npu is None:
            import torch_npu as runtime

            torch_npu = runtime
        from core import TOKENIZER as tok, build

        checkpoint = Path(path)
        if checkpoint.is_dir():
            checkpoint = checkpoint / "model.safetensors"
        self.device = device
        self.native_bf16 = native_bf16
        self.fp32_prefill = fp32_prefill
        self._fp32_prefill_active = False
        self.fp32_lm_head = fp32_lm_head or fp32_norm_head
        self.fp32_norm_head = fp32_norm_head
        if native_bf16 and bf16_linear:
            raise ValueError("native_bf16 and bf16_linear are separate modes")
        self.activation_dtype = torch.bfloat16 if native_bf16 else torch.float32
        torch.npu.set_device(device)
        torch.npu.matmul.allow_hf32 = False
        model = build(ckpt=str(checkpoint)).eval()
        ngram = model.model.ngram
        self.lookup = type(ngram)(model.config)
        for key, value in ngram.named_buffers():
            setattr(self.lookup, key, value.detach().cpu().clone())
        frequency = torch.arange(max_seq_len)[:, None] * model.model.rope_inv_freq("cpu")
        self.cs_cpu = torch.stack([frequency.cos(), frequency.sin()])
        self.cs = self.cs_cpu.to(device)
        self.cos_table = self.cs[0].contiguous()
        self.sin_table = self.cs[1].contiguous()
        self.cs_cpu_native = self.cs_cpu.to(self.activation_dtype)
        self.layer0_value_mix = torch.tensor(
            [1.0, 0.0], dtype=self.activation_dtype, device=device
        )
        self.m = model.model.to(device)
        self.fp32_lm_head_weight = (
            self.m.embed_tokens.weight.float().clone().contiguous()
            if self.fp32_lm_head else None
        )
        self.fp32_norm_weight = (
            self.m.norm.weight.float().clone().contiguous()
            if self.fp32_norm_head else None
        )
        self.prefill_m = (
            copy.deepcopy(self.m)
            if self.native_bf16 and self.fp32_prefill else None
        )
        if self.native_bf16:
            self.m = self.m.to(dtype=torch.bfloat16)
        self.net = model
        self.qkv_canon = [
            block.self_attn.canon.t().contiguous() for block in self.m.layers
        ] if self.native_bf16 else None
        self.qkv_norm_weights = [
            (
                block.self_attn.q_norm.weight.repeat(8).contiguous(),
                block.self_attn.k_norm.weight.repeat(8).contiguous(),
            )
            for block in self.m.layers
        ]
        self.prefill_qkv_norm_weights = [
            (
                block.self_attn.q_norm.weight.repeat(8).contiguous(),
                block.self_attn.k_norm.weight.repeat(8).contiguous(),
            )
            for block in self.prefill_m.layers
        ] if self.prefill_m is not None else None
        self.tok = tok
        self.max_seq_len = max_seq_len
        self.use_graph = use_graph
        self.attention = attention
        self.ngram_backend = ngram_backend
        self.qkv_backend = qkv_backend
        self.graph_warmups = graph_warmups
        self.bf16_linear = bf16_linear
        self.cache_dtype = (
            torch.bfloat16 if native_bf16
            else torch.float16 if attention == "fused" else torch.float32
        )
        self.states = {}
        self.state = None
        self.absolute_positions = {}
        self.length = 0
        self.active_max_cache_len = None
        self.speed = {}
        self.profile_decode = False
        self._profile_events = []
        self.decode_profile = {}

    def _profile_mark(self, category, layer=-1, zero=False):
        if self.profile_decode:
            event = torch.npu.Event(enable_timing=True)
            event.record()
            self._profile_events.append((category, layer, event, zero))

    def _collect_decode_profile(self):
        torch.npu.synchronize()
        categories = {}
        layers = {}
        previous = None
        for category, layer, event, zero in self._profile_events:
            if previous is not None:
                elapsed = 0.0 if zero else previous[2].elapsed_time(event)
                categories[category] = categories.get(category, 0.0) + elapsed
                if layer >= 0:
                    key = (category, layer)
                    layers[key] = layers.get(key, 0.0) + elapsed
            previous = (category, layer, event, zero)
        total = sum(categories.values())
        self.decode_profile = {
            "total_ms": total,
            "categories": {
                key: {"ms": value, "percent": 100 * value / total if total else 0.0}
                for key, value in categories.items()
            },
            "layers": [
                {"category": category, "layer": layer, "ms": value}
                for (category, layer), value in sorted(layers.items())
            ],
        }
        self._profile_events = []
        return self.decode_profile

    def _bucket(self, length):
        for bucket in (128, 256, 512, 1024, 2048):
            if length <= bucket <= self.max_seq_len:
                return bucket
        if length <= self.max_seq_len:
            return self.max_seq_len
        raise ValueError(f"sequence length {length} exceeds {self.max_seq_len}")

    def _activation(self, value):
        return value if self.native_bf16 and not self._fp32_prefill_active else value.float()

    def _rms(self, value, module):
        return torch_npu.npu_rms_norm(
            self._activation(value), module.weight, module.eps
        )[0]

    @staticmethod
    def _rope(value, cs):
        cos, sin = cs.unbind()
        left, right = value[..., :32].chunk(2, -1)
        return torch.cat(
            (left * cos - right * sin, left * sin + right * cos, value[..., 32:]), -1
        )

    def _linear(self, value, weight):
        if self._fp32_prefill_active:
            flat = value.reshape(-1, value.size(-1))
            outputs = []
            for begin in range(0, len(flat), FP32_PREFILL_LINEAR_TILE):
                chunk = flat[begin:begin + FP32_PREFILL_LINEAR_TILE]
                rows = len(chunk)
                if rows < FP32_PREFILL_LINEAR_TILE:
                    chunk = F.pad(chunk, (0, 0, 0, FP32_PREFILL_LINEAR_TILE - rows))
                outputs.append(F.linear(chunk, weight)[:rows])
            return torch.cat(outputs).view(*value.shape[:-1], weight.size(0))
        if (self.native_bf16 and not self._fp32_prefill_active) or not self.bf16_linear:
            return F.linear(value, weight)
        with torch.autocast("npu", dtype=torch.bfloat16):
            return F.linear(value, weight)

    def _final_logits(self, h, pending=None):
        m = self.prefill_m if self._fp32_prefill_active else self.m
        native = self.native_bf16 and not self._fp32_prefill_active
        if native and not self.fp32_norm_head:
            if pending is None:
                z = self._rms(h, m.norm)
            else:
                _, z = haidass_residual_rms_norm_bf16_ascendc(
                    h, pending, m.norm.weight, m.norm.eps
                )
        else:
            if pending is not None:
                h = h.float() + pending.float() if native else h + pending
            if self.fp32_norm_head:
                z = torch_npu.npu_rms_norm(
                    h.float(), self.fp32_norm_weight, m.norm.eps
                )[0]
            else:
                z = self._rms(h, m.norm)
        if z.ndim == 3:
            z = z[:, -1]
        if self.fp32_lm_head:
            return F.linear(z.float(), self.fp32_lm_head_weight)
        if self._fp32_prefill_active:
            return F.linear(z.float(), m.embed_tokens.weight)
        return self._linear(z, m.embed_tokens.weight)

    def _broadcast_prefill(self, source, group_size):
        batch = source.batch * group_size
        if batch not in self.states:
            self.states[batch] = _DecodeState(
                batch,
                len(self.m.layers),
                self.max_seq_len,
                self.device,
                self.cache_dtype,
                self.activation_dtype,
            )
        target = self.states[batch]

        def copy_rows(destination, source_tensor):
            destination.view(
                source.batch, group_size, *source_tensor.shape[1:]
            ).copy_(source_tensor.unsqueeze(1))

        for name in ("token", "tail", "bounds", "last_pos", "current_seg", "v0"):
            copy_rows(getattr(target, name), getattr(source, name))
        target.write_index.copy_(source.write_index)
        for target_raw, source_raw in zip(target.raw, source.raw):
            copy_rows(target_raw, source_raw)
        source_cache = source.caches[self.active_bucket]
        target_cache = target.ensure_cache(self.active_bucket)
        for target_tensors, source_tensors in zip(target_cache[:2], source_cache[:2]):
            for target_tensor, source_tensor in zip(target_tensors, source_tensors):
                copy_rows(target_tensor, source_tensor)
        copy_rows(target_cache[2], source_cache[2])
        self.state = target

    @torch.inference_mode()
    def start(self, x, group_size=1, max_cache_len=None):
        if x.ndim != 2:
            raise ValueError("start expects [batch, sequence] token IDs")
        if group_size <= 0:
            raise ValueError("group_size must be positive")
        self._fp32_prefill_active = self.native_bf16 and self.fp32_prefill
        try:
            if group_size == 1:
                return self._start(x, max_cache_len)
            if x.size(0) % group_size:
                raise ValueError("batch size must be divisible by group_size")
            cpu = x.detach().cpu()
            unique = cpu[::group_size].contiguous()
            expected = unique.repeat_interleave(group_size, dim=0)
            if not torch.equal(cpu, expected):
                raise ValueError("every prompt group must contain identical token IDs")
            logits = self._start(unique, max_cache_len)
            self._broadcast_prefill(self.state, group_size)
            return logits.repeat_interleave(group_size, dim=0)
        finally:
            self._fp32_prefill_active = False

    def _start(self, x, max_cache_len=None):
        if x.ndim != 2:
            raise ValueError("start expects [batch, sequence] token IDs")
        batch, width = x.shape
        if width > self.max_seq_len:
            raise ValueError("prompt exceeds max_seq_len")
        if max_cache_len is not None and not width <= max_cache_len <= self.max_seq_len:
            raise ValueError("max_cache_len must contain the prompt within max_seq_len")
        if batch not in self.states:
            self.states[batch] = _DecodeState(
                batch,
                len(self.m.layers),
                self.max_seq_len,
                self.device,
                self.cache_dtype,
                self.activation_dtype,
            )
        state = self.states[batch]
        self.state = state
        self.length = 0
        self.active_max_cache_len = max_cache_len
        bucket = self._bucket(width) if max_cache_len is None else max_cache_len
        self.active_bucket = bucket
        cache = state.ensure_cache(bucket)
        keys, values, segment_cache = cache
        cpu = x.detach().cpu()
        ids = cpu
        boundary = cpu == PAD
        boundary[:, 0] = True
        boundary[:, 1:] |= (cpu[:, :-1] == PAD) | (cpu[:, :-1] == 0)
        bigram, trigram = self.lookup.rows(ids, boundary)
        gram = torch.where(trigram != 0, trigram, bigram).contiguous().to(self.device)
        segment = boundary.long().cumsum(1)
        positions = torch.arange(width).expand_as(cpu)
        positions = positions - torch.where(boundary, positions, 0).cummax(1).values
        bad = segment[:, :, None] != segment[:, None, :]
        bad |= torch.ones(width, width, dtype=torch.bool).triu(1)
        mask = bad[:, None].to(self.device)
        cs_source = (
            self.cs_cpu_native
            if self.native_bf16 and not self._fp32_prefill_active else self.cs_cpu
        )
        cs = cs_source[:, positions].unsqueeze(-2).to(self.device)
        prefill_dtype = (
            torch.float32 if self._fp32_prefill_active else self.activation_dtype
        )
        m1 = (positions >= 1).unsqueeze(-1).to(self.device, prefill_dtype)
        m2 = (positions >= 2).unsqueeze(-1).to(self.device, prefill_dtype)
        x_device = cpu.to(self.device)
        m = self.prefill_m if self._fp32_prefill_active else self.m
        qkv_norm_weights = (
            self.prefill_qkv_norm_weights
            if self._fp32_prefill_active else self.qkv_norm_weights
        )
        h = self._activation(m.embed_tokens(x_device))
        v0 = None
        for i, block in enumerate(m.layers):
            if i == 2:
                gram_value = self._linear(
                    F.embedding(gram, m.ngram.table), m.ngram.proj
                )
                h = h + self._activation(gram_value)
            attention = block.self_attn
            z = self._rms(h, block.input_layernorm)
            raw = self._activation(self._linear(z, attention.qkv_proj.weight))
            history = F.pad(raw, (0, 0, 2, 0))
            if self.qkv_backend == "ascendc" and (
                not self.native_bf16 or self._fp32_prefill_active
            ):
                if v0 is None:
                    v0 = torch.empty(
                        (batch, width, 8, 64), dtype=torch.float32, device=self.device
                    )
                q, k, v = haidass_packed_qkv_post_fwd_ascendc(
                    raw, attention.canon, qkv_norm_weights[i][0],
                    qkv_norm_weights[i][1], cs[0].squeeze(-2), cs[1].squeeze(-2),
                    v0, attention.value_mix if i else (
                        self.layer0_value_mix.float()
                        if self._fp32_prefill_active else self.layer0_value_mix
                    ),
                    m1, m2, attention.q_norm.eps, i == 0,
                )
                q = q.view(batch, width, 8, 64).transpose(1, 2)
                k = k.view(batch, width, 8, 64).transpose(1, 2)
                v = v.view(batch, width, 8, 64)
            else:
                combined = (
                    raw
                    + raw * attention.canon[:, 0]
                    + history[:, 1:-1] * m1 * attention.canon[:, 1]
                    + history[:, :-2] * m2 * attention.canon[:, 2]
                )
                q, k, v = combined.view(batch, width, 3, 8, 64).unbind(2)
                q = self._rope(self._rms(q.contiguous(), attention.q_norm), cs).transpose(1, 2)
                k = self._rope(self._rms(k.contiguous(), attention.k_norm), cs).transpose(1, 2)
                if i == 0:
                    v0 = v
                else:
                    v = attention.value_mix[0] * v + attention.value_mix[1] * v0
            v = v.transpose(1, 2)
            keys[i][:, :, :width].copy_(k)
            values[i][:, :, :width].copy_(v)
            state.raw[i].copy_(history[:, -2:].to(self.device))
            scores = (q @ k.transpose(2, 3)) * 0.125
            probability = self._activation(scores).masked_fill(
                mask, -float("inf")
            ).softmax(-1)
            output = (probability @ v).transpose(1, 2)
            gate = self._activation(
                self._linear(z, attention.w_gate.weight)
            ).sigmoid().unsqueeze(-1)
            projected = self._linear(
                (self._activation(output) * gate).reshape(batch, width, 512),
                attention.o_proj.weight,
            )
            h = h + self._activation(projected)
            gated = self._linear(
                self._rms(h, block.post_attention_layernorm), block.mlp.gate_up_proj.weight
            )
            down = self._linear(
                torch_npu.npu_swiglu(gated, dim=-1), block.mlp.down_proj.weight
            )
            h = h + self._activation(down)
        state.tail.copy_(ids[:, -2:].to(self.device))
        state.bounds.copy_(boundary[:, -2:].to(self.device))
        state.last_pos.copy_(positions[:, -1:].to(self.device))
        state.current_seg.copy_(segment[:, -1:].to(self.device))
        segment_cache[:, :width].copy_(segment.to(self.device))
        state.write_index.fill_(width)
        state.v0.copy_(v0[:, -1:])
        state.token.copy_(x_device[:, -1:])
        self.length = width
        return self._final_logits(h[:, -1].contiguous()).float()

    def _decode(self, bucket, greedy=False, record_token=False):
        self._profile_mark("start")
        state = self.state
        x = state.token
        batch = state.batch
        keys, values, segment_cache = state.caches[bucket]
        boundary = (x == PAD) | (state.tail[:, -1:] == PAD) | (state.tail[:, -1:] == 0)
        use_native_ngram = self.ngram_backend == "ascendc" and not self.native_bf16
        if use_native_ngram:
            gram = haidass_ngram_lookup_ascendc(
                self.m.ngram, state.tail, state.bounds, x, boundary
            )
        else:
            gram = ngram_last(
                self.m.ngram,
                state.tail,
                state.bounds,
                x,
                boundary,
                "searchsorted" if self.native_bf16 else self.ngram_backend,
            )
        next_tail = torch.cat((state.tail[:, 1:2], x), 1)
        next_bounds = torch.cat((state.bounds[:, 1:2], boundary), 1)
        state.tail.copy_(next_tail)
        state.bounds.copy_(next_bounds)
        state.current_seg.add_(boundary)
        positions = torch.where(boundary, 0, state.last_pos + 1)
        state.last_pos.copy_(positions)
        segment_cache.index_copy_(1, state.write_index, state.current_seg)
        cs = None if self.native_bf16 else self.cs[:, positions].unsqueeze(-2)
        m1 = (positions >= 1).float().unsqueeze(-1)
        m2 = (positions >= 2).float().unsqueeze(-1)
        if bucket not in self.absolute_positions:
            self.absolute_positions[bucket] = torch.arange(
                bucket, device=self.device
            )[None, :]
        absolute = self.absolute_positions[bucket]
        mask = (segment_cache == state.current_seg) & (absolute <= state.write_index)
        mask = mask[:, None, None, :]
        bad_mask = None if self.attention == "sdpa" else mask.logical_not()
        m = self.m
        h = self._activation(m.embed_tokens(x))
        self._profile_mark("prelude")
        pending = None
        for i, block in enumerate(m.layers):
            attention = block.self_attn
            if self.native_bf16 and i == 2 and pending is not None:
                h, z = haidass_residual_rms_norm_bf16_ascendc(
                    h, pending, block.input_layernorm.weight,
                    block.input_layernorm.eps,
                )
                pending = None
            if i == 2:
                if use_native_ngram:
                    gram_value = self._linear(gram, m.ngram.proj).unsqueeze(1)
                else:
                    gram_value = self._linear(
                        F.embedding(gram, m.ngram.table), m.ngram.proj
                    )
                h = h + self._activation(gram_value)
            if self.native_bf16 and pending is not None:
                h, z = haidass_residual_rms_norm_bf16_ascendc(
                    h, pending, block.input_layernorm.weight,
                    block.input_layernorm.eps,
                )
                pending = None
            else:
                z = self._rms(h, block.input_layernorm)
            raw = self._activation(self._linear(z, attention.qkv_proj.weight))
            self._profile_mark("qkv_proj", i)
            if self.native_bf16:
                q = haidass_decode_qkv_post_kvcache_bf16_ascendc(
                    raw, state.raw[i], self.qkv_canon[i], self.qkv_norm_weights[i][0],
                    self.qkv_norm_weights[i][1], self.cos_table, self.sin_table, state.v0,
                    attention.value_mix if i else self.layer0_value_mix, m1, m2, positions,
                    keys[i], values[i], state.write_index, attention.q_norm.eps, i == 0,
                )
            elif self.qkv_backend == "ascendc":
                combined = haidass_decode_qkv_post_ascendc(
                    raw, state.raw[i], attention.canon, self.qkv_norm_weights[i][0],
                    self.qkv_norm_weights[i][1], cs[0], cs[1], state.v0,
                    attention.value_mix if i else self.layer0_value_mix,
                    m1, m2, attention.q_norm.eps, i == 0,
                )
                q, k, v = combined.view(batch, 1, 3, 8, 64).unbind(2)
            else:
                history = torch.cat((state.raw[i], raw), dim=1)
                combined = (
                    raw
                    + raw * attention.canon[:, 0]
                    + history[:, 1:2] * m1 * attention.canon[:, 1]
                    + history[:, 0:1] * m2 * attention.canon[:, 2]
                )
                state.raw[i].copy_(history[:, 1:])
                q, k, v = combined.view(batch, 1, 3, 8, 64).unbind(2)
                q = self._rope(self._rms(q.contiguous(), attention.q_norm), cs)
                k = self._rope(self._rms(k.contiguous(), attention.k_norm), cs)
                if i == 0:
                    state.v0.copy_(v)
                else:
                    v = attention.value_mix[0] * v + attention.value_mix[1] * state.v0
            self._profile_mark("decode_qkv_post", i)
            if self.native_bf16:
                attention_query = q
            else:
                q = q.transpose(1, 2).contiguous()
                k = k.transpose(1, 2).contiguous()
                v = v.transpose(1, 2).contiguous()
                keys[i].index_copy_(2, state.write_index, k.to(self.cache_dtype))
                values[i].index_copy_(2, state.write_index, v.to(self.cache_dtype))
                attention_query = q.to(self.cache_dtype)
            self._profile_mark("kv_cache_write", i, zero=self.native_bf16)
            if self.attention == "fused":
                output = torch_npu.npu_fused_infer_attention_score(
                    attention_query,
                    keys[i],
                    values[i],
                    atten_mask=bad_mask,
                    num_heads=8,
                    scale=0.125,
                    input_layout="BNSD",
                    inner_precise=0,
                )[0].transpose(1, 2)
            elif self.attention == "incre_flash":
                output = torch_npu.npu_incre_flash_attention(
                    attention_query,
                    keys[i],
                    values[i],
                    atten_mask=bad_mask,
                    num_heads=8,
                    scale_value=0.125,
                    input_layout="BNSD",
                    inner_precise=0,
                ).transpose(1, 2)
            elif self.attention == "sdpa":
                output = F.scaled_dot_product_attention(
                    attention_query, keys[i], values[i],
                    attn_mask=mask, scale=0.125,
                ).transpose(1, 2)
            else:
                scores = (q @ keys[i].transpose(2, 3)) * 0.125
                probability = self._activation(scores).masked_fill(
                    bad_mask, -float("inf")
                ).softmax(-1)
                output = (probability @ values[i]).transpose(1, 2)
            self._profile_mark("decode_attention", i)
            gate_logits = self._activation(self._linear(z, attention.w_gate.weight))
            if self.native_bf16:
                gated_attention = haidass_head_gate_bf16_ascendc(output, gate_logits)
                projected = self._linear(
                    gated_attention.reshape(batch, 1, 512), attention.o_proj.weight
                )
                h, z = haidass_residual_rms_norm_bf16_ascendc(
                    h, projected, block.post_attention_layernorm.weight,
                    block.post_attention_layernorm.eps,
                )
            else:
                gate = gate_logits.sigmoid().unsqueeze(-1)
                projected = self._linear(
                    (self._activation(output) * gate).reshape(batch, 1, 512),
                    attention.o_proj.weight,
                )
                h = h + self._activation(projected)
                z = self._rms(h, block.post_attention_layernorm)
            self._profile_mark("o_proj_head_gate", i)
            gated = self._linear(z, block.mlp.gate_up_proj.weight)
            down = self._linear(
                torch_npu.npu_swiglu(gated, dim=-1), block.mlp.down_proj.weight
            )
            if self.native_bf16:
                pending = down
            else:
                h = h + self._activation(down)
            self._profile_mark("mlp", i)
        state.write_index.add_(1)
        logits = self._final_logits(
            h if self.native_bf16 else h[:, -1].contiguous(), pending
        )
        self._profile_mark("lm_head")
        if greedy:
            next_token = logits.argmax(-1)
            state.token.copy_(next_token[:, None])
            if record_token:
                state.greedy_tokens.index_copy_(
                    0, state.write_index, next_token[None, :]
                )
            return next_token
        return logits.float()

    def _capture(self, bucket, greedy=False, record_token=False):
        state = self.state
        cache = state.caches[bucket]
        snapshot = state.snapshot(cache)
        graph = torch.npu.NPUGraph()
        try:
            stream = torch.npu.Stream()
            stream.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(stream):
                for _ in range(self.graph_warmups):
                    self._decode(bucket, greedy, record_token)
            torch.npu.current_stream().wait_stream(stream)
            state.restore(snapshot)
            torch.npu.synchronize()
            with torch.npu.graph(graph):
                output = self._decode(bucket, greedy, record_token)
            state.graphs[bucket, greedy, record_token] = (graph, output)
            state.captures += 1
        finally:
            state.restore(snapshot)

    @torch.inference_mode()
    def step(self, x, greedy=False, token_ready=False, record_token=False):
        state = self.state
        if state is None or (not token_ready and (x.ndim != 2 or x.shape != (state.batch, 1))):
            raise ValueError("step expects one token per active batch row")
        if self.length >= self.max_seq_len:
            raise ValueError("decode exceeds max_seq_len")
        if not token_ready:
            state.token.copy_(x.to(self.device))
        elif not greedy or not self.use_graph:
            raise ValueError("token_ready requires greedy graph decode")
        end = self.length + 1
        bucket = (
            self.active_bucket
            if self.active_max_cache_len is not None else self._bucket(end)
        )
        if end > bucket:
            raise ValueError("decode exceeds max_cache_len")
        if bucket != self.active_bucket:
            old_keys, old_values, old_segments = state.caches[self.active_bucket]
            old_width = self.active_bucket
            new_keys, new_values, new_segments = state.ensure_cache(bucket)
            for old_k, old_v, new_k, new_v in zip(old_keys, old_values, new_keys, new_values):
                new_k[:, :, :old_width].copy_(old_k)
                new_v[:, :, :old_width].copy_(old_v)
            new_segments[:, :old_width].copy_(old_segments)
            self.active_bucket = bucket
        if self.use_graph:
            key = (bucket, greedy, record_token)
            if key not in state.graphs:
                self._capture(bucket, greedy, record_token)
            graph, output = state.graphs[key]
            graph.replay()
            state.replays += 1
        else:
            output = self._decode(bucket, greedy, record_token)
            if self.profile_decode:
                self._collect_decode_profile()
        self.length = end
        return output

    @torch.inference_mode()
    def generate(
        self,
        histories,
        cap=96,
        temperature=0,
        top_p=0.95,
        group_size=1,
        uniforms=None,
        seed=None,
        stop_at_eos=True,
        time_generation=False,
    ):
        expanded = [history for history in histories for _ in range(group_size)]
        prompts = pad([chat_ids(history) for history in expanded])
        batch = len(prompts)
        if prompts.size(1) + cap > self.max_seq_len:
            raise ValueError("prompt plus cap exceeds max_seq_len")
        if temperature and uniforms is None:
            generator = None
            if seed is not None:
                generator = torch.Generator(device=self.device)
                generator.manual_seed(seed)
            uniforms = torch.rand(
                (batch, cap), device=self.device, generator=generator
            )
        elif uniforms is not None:
            if uniforms.shape != (batch, cap):
                raise ValueError("uniforms must have shape [batch, cap]")
            uniforms = uniforms.to(self.device, non_blocking=True)
        synchronize = torch.npu.synchronize if time_generation else lambda: None
        synchronize()
        begin = time.perf_counter()
        logits = self.start(prompts, group_size=group_size)
        synchronize()
        decode_begin = time.perf_counter()
        state = self.state
        record_greedy_tokens = self.use_graph and not temperature and not stop_at_eos
        if record_greedy_tokens:
            if state.greedy_tokens is None:
                state.greedy_tokens = torch.empty(
                    (self.max_seq_len, batch), dtype=torch.long, device=self.device
                )
            tokens = state.greedy_tokens[self.length:self.length + cap]
            if state.greedy_logprobs is None or state.greedy_logprobs.shape != (cap, batch):
                state.greedy_logprobs = torch.zeros(
                    (cap, batch), dtype=torch.float32, device=self.device
                )
            logprobs = state.greedy_logprobs
        else:
            tokens = torch.empty((cap, batch), dtype=torch.long, device=self.device)
            logprobs = torch.zeros((cap, batch), dtype=torch.float32, device=self.device)
        finished = (
            torch.zeros(batch, dtype=torch.bool, device=self.device)
            if stop_at_eos else None
        )
        captures_begin = sum(state.captures for state in self.states.values())
        replays_begin = sum(state.replays for state in self.states.values())
        next_token = None
        for step in range(cap):
            if temperature:
                next_token, logprob = sample_nucleus(
                    logits, uniforms[:, step], temperature, top_p
                )
                logprobs[step].copy_(logprob)
            elif next_token is None:
                next_token = logits.argmax(-1)
            if not record_greedy_tokens or step == 0:
                tokens[step].copy_(next_token)
            if stop_at_eos:
                finished |= (next_token == 36801) | (next_token == 0)
                next_token = torch.where(finished, PAD, next_token)
            if step + 1 < cap:
                if not temperature and self.use_graph:
                    next_token = self.step(
                        next_token[:, None], greedy=True,
                        token_ready=not stop_at_eos and step > 0,
                        record_token=record_greedy_tokens,
                    )
                else:
                    logits = self.step(next_token[:, None])
                    next_token = None
        synchronize()
        elapsed = time.perf_counter() - decode_begin
        total_elapsed = time.perf_counter() - begin
        token_list = tokens.transpose(0, 1).cpu().tolist()
        logprob_list = logprobs.transpose(0, 1).cpu().tolist()
        results = decode_sequences(token_list, self.tok)
        generated = batch * cap if not stop_at_eos else sum(
            row["tokens"] + int(row["eos"]) for row in results
        )
        self.speed = dict(
            prompts=batch,
            group_size=group_size,
            seconds=elapsed,
            total_seconds=total_elapsed,
            prefill_seconds=total_elapsed - elapsed,
            generated=generated,
            tokens_per_second=generated / elapsed,
            decode_steps=cap,
            ms_per_step=1000 * elapsed / cap,
            graph_captures=sum(state.captures for state in self.states.values()) - captures_begin,
            graph_replays=sum(state.replays for state in self.states.values()) - replays_begin,
            in_graph_token_scatter=record_greedy_tokens,
        )
        return dict(
            results=results,
            sequences=token_list,
            behavior_logprobs=logprob_list,
            speed=self.speed,
        )

    @torch.inference_mode()
    def generate_batch(
        self,
        prompts,
        max_new_tokens,
        temperature=0.8,
        top_p=0.95,
        eos_token_id=EOS,
        seed=None,
        group_size=1,
        max_cache_len=None,
        eos_check_interval=8,
    ):
        if isinstance(prompts, torch.Tensor):
            if prompts.ndim != 2:
                raise ValueError("prompts tensor must have shape [batch, sequence]")
            prompt_ids = prompts.detach().cpu()
        else:
            if not prompts:
                raise ValueError("prompts must not be empty")
            prompt_ids = pad(prompts)
        batch = prompt_ids.size(0)
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        if group_size <= 0:
            raise ValueError("group_size must be positive")
        if eos_check_interval <= 0:
            raise ValueError("eos_check_interval must be positive")
        if batch % group_size:
            raise ValueError("batch size must be divisible by group_size")
        required_cache_len = prompt_ids.size(1) + max_new_tokens
        if required_cache_len > self.max_seq_len:
            raise ValueError("prompt plus max_new_tokens exceeds max_seq_len")
        if max_cache_len is not None and max_cache_len < required_cache_len:
            raise ValueError("max_cache_len must contain the prompt and generated tokens")
        eos_ids = (eos_token_id,) if isinstance(eos_token_id, int) else tuple(eos_token_id)
        if not eos_ids:
            raise ValueError("eos_token_id must not be empty")
        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device)
            generator.manual_seed(seed)
        uniforms = torch.rand(
            (batch, max_new_tokens), device=self.device, generator=generator
        )
        torch.npu.synchronize()
        begin = time.perf_counter()
        logits = self.start(
            prompt_ids, group_size=group_size, max_cache_len=max_cache_len
        )
        torch.npu.synchronize()
        decode_begin = time.perf_counter()
        tokens = torch.empty(
            (max_new_tokens, batch), dtype=torch.long, device=self.device
        )
        logprobs = torch.zeros(
            (max_new_tokens, batch), dtype=torch.float32, device=self.device
        )
        finished = torch.zeros(batch, dtype=torch.bool, device=self.device)
        captures_begin = sum(state.captures for state in self.states.values())
        replays_begin = sum(state.replays for state in self.states.values())
        decode_steps = max_new_tokens
        all_finished = False
        eos_host_syncs = 0
        for step in range(max_new_tokens):
            next_token, logprob = sample_nucleus(
                logits, uniforms[:, step], temperature, top_p
            )
            tokens[step].copy_(torch.where(finished, PAD, next_token))
            logprobs[step].copy_(logprob)
            for eos in eos_ids:
                finished |= next_token == eos
            next_token = torch.where(finished, PAD, next_token)
            if (
                step == 0 or (step + 1) % eos_check_interval == 0
                or step + 1 == max_new_tokens
            ):
                all_finished = bool(finished.all().item())
                eos_host_syncs += 1
            if all_finished or step + 1 == max_new_tokens:
                decode_steps = step + 1
                break
            logits = self.step(next_token[:, None])
        torch.npu.synchronize()
        elapsed = time.perf_counter() - decode_begin
        total_elapsed = time.perf_counter() - begin
        token_list = tokens[:decode_steps].transpose(0, 1).cpu().tolist()
        logprob_list = logprobs[:decode_steps].transpose(0, 1).cpu().tolist()
        results = decode_sequences(token_list, self.tok, stops=eos_ids)
        generated = sum(row["tokens"] + int(row["eos"]) for row in results)
        self.speed = dict(
            prompts=batch,
            unique_prompts=batch // group_size,
            prefill_prompts=batch // group_size,
            group_size=group_size,
            prefill_broadcast=group_size > 1,
            seconds=elapsed,
            total_seconds=total_elapsed,
            prefill_seconds=total_elapsed - elapsed,
            generated=generated,
            tokens_per_second=generated / elapsed,
            end_to_end_tokens_per_second=generated / total_elapsed,
            executed_tokens=batch * decode_steps,
            executed_tokens_per_second=batch * decode_steps / elapsed,
            decode_steps=decode_steps,
            ms_per_step=1000 * elapsed / decode_steps,
            cache_capacity=self.active_bucket,
            eos_check_interval=eos_check_interval,
            eos_host_syncs=eos_host_syncs,
            graph_captures=sum(state.captures for state in self.states.values()) - captures_begin,
            graph_replays=sum(state.replays for state in self.states.values()) - replays_begin,
            early_stopped=all_finished and decode_steps < max_new_tokens,
            all_finished=all_finished,
            temperature=temperature,
            top_p=top_p,
            eos_token_id=list(eos_ids),
        )
        return dict(
            results=results,
            sequences=token_list,
            behavior_logprobs=logprob_list,
            speed=self.speed,
        )

    @torch.inference_mode()
    def chat(self, histories, cap):
        output = self.generate(histories, cap=cap)
        print("GEN", self.speed, flush=True)
        return output["results"]

    def parity(self):
        from ..bench.bench_decode import verify_parity

        return verify_parity(self)

    def release(self):
        self.states.clear()
        self.state = None
        gc.collect()
        torch.npu.empty_cache()
