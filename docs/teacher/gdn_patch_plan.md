# GDN decode patch plan (Phase 1c CPU design)

## Scope and current cost

Target the ordinary non-speculative decode branch first: `spec_sequence_masks is None`, `num_prefills == 0`, and `num_decodes > 0`. This executes in every one of the 48 GDN layers. Prefill and speculative decode retain the existing implementations until the ordinary decode op passes numerical and graph gates.

For each layer, the saved `ascend_gdn.py` decode path currently has:

1. `b.contiguous()` and `a.contiguous()` (`:311-312` or `:327-328`): two materialized copies because `ba.chunk()` produces strided views.
2. Causal-conv output allocation and one custom conv launch. `conv_weights.view()` and `transpose()` are views, not copies.
3. In eager decode, `to_int64_tuple(non_spec_query_start_loc...)` and `to_int64_tuple(non_spec_state_indices_tensor...)` (`:618-619`): each ends in device `.tolist()`, causing a device-to-host synchronization. The required CPU tuples were already computed at `:559` from `non_spec_decode_fallback_meta`.
4. `rearrange_mixed_qkv()` (`:630-631`, base implementation `vllm_qwen_gdn_linear_attn.py:808-842`): `torch.split` is views; the single `torch.cat` is a full Q/K/V materialization and copy. The following slices/views do not copy.
5. `DeviceOperator.fused_gdn_gating()` (`:634`): one custom-op launch plus its input `dt_bias.to(A_log.dtype)` conversion in `device_op.py:752-753`.
6. `actual_seq_lengths` decode construction (`:698-699`): a device subtraction followed by `torch.cat`, two small launches.
7. Two separate Triton `l2norm_fwd` launches (`:700-701`), each allocating normalized output.
8. One AIV-only `npu_recurrent_gated_delta_rule` launch (`:704-714`). This already updates FP32 SSM state in place with the required cache layout; ordinary decode does not execute the prefill state transposes at `:679` or `:695`.
9. The recurrent op allocates and returns output; `.unsqueeze(0)` is a view, then `core_attn_out[:num_actual_tokens] = ...` (`:731`) copies it into the zero-initialized layer output. The `torch.zeros` at `:348` adds a fill launch. Its source comment explicitly warns against changing it to `torch.empty` without resolving the referenced vLLM issue, so that change is outside the minimal patch.
10. Output `reshape` and final `einops.rearrange` (`:379-383`) flatten contiguous dimensions and are view/layout glue; the gated RMS norm and output projection are separate required operations.

## Minimal source patch

### 1. Remove eager host synchronization independently of the kernel

At `ascend_gdn.py:618-619`, use CPU-resident values with the original runtime slicing:

```python
query_start_loc_opt=non_spec_qsl_host[:num_actual_tokens + 1],
cache_indices_opt=non_spec_ci_host[:num_actual_tokens],
```

The metadata builder populates these CPU tensors with `non_blocking=True` copies. Before reading them, the eager overlay synchronizes the current stream once per metadata object and caches the converted tuples on that object. Directly reading the tensors without this synchronization can consume stale values. Apply the synchronized, sliced host-tuple change before benchmarking the fused op so its effect can be measured separately.

Phase-2 measurement rejected this direct host-argument substitution: the non-destructive overlay produced 117/160 exact BF16 requests and 92.0158 tok/s versus 160/160 and 111.2179 tok/s for the unpatched eager run. A later cached variant that synchronized once and reused CPU metadata achieved 160/160 parity but measured 107.2078 tok/s versus 109.7500 tok/s for its eager comparison (-2.3164%). Neither variant provides a parity-preserving speed rollout; the direct substitution is excluded from the prepare-only overlay.

### 2. Bypass only the eligible decode glue

After the metadata is unpacked, compute a `fast_decode` predicate requiring the ordinary decode conditions above plus the runtime-supported head layout, K/V head dimension 128, BF16 mixed QKV/a/b/dt_bias, FP32 A_log and SSM state, contiguous packed QKV rows, and `a.stride(0) == b.stride(0)`. The kernel buffers support up to 16 K heads and 48 V heads, and the host adapter derives the runtime counts from the input tensors. The observed Qwen3.8-27B TP2 model uses 8 K heads and 24 V/A/B heads (`mixed_qkv=5120`); the model overlay guards that exact TP2 layout and other shapes and modes take the current path.

Move the existing `b/a.contiguous()` calls out of `forward()` and make them only in the fallback branch immediately before the current gating call. On `fast_decode`:

- Skip `rearrange_mixed_qkv()` for the non-spec input.
- Skip the global `DeviceOperator.fused_gdn_gating()` call.
- Skip `actual_seq_lengths` subtraction/cat and both `l2norm_fwd` calls.
- Call a new `torch.ops._C_ascend.npu_gdn_decode_prepare()` with `mixed_qkv_non_spec`, the original strided `a` and `b` views, `self.A_log`, `self.dt_bias`, `num_tokens=mixed_qkv_non_spec.size(0)`, and `ab_row_stride=a.stride(0)`. Both sizes/strides are host-side tensor metadata; neither synchronizes device data.
- The host adapter allocates and returns `(query, key, value, g, beta, actual_seq_lengths)` with shapes `[T,K,128]`, `[T,K,128]`, `[T,V,128]`, `[T,V]` FP32, `[T,V]` BF16, and `[T+1]` int32, where the tested layouts are `(K,V)=(16,48)` and TP2 `(8,24)`. Feed these directly to the existing recurrent op; no squeeze is needed for the prepare outputs.
- Keep `actual_seq_lengths=[0,1,...,1]` and the existing `non_spec_state_indices_tensor`, scale, state, and recurrent output merge unchanged for the first integration.

### 3. Fused Ascend C operation

`ascendc_gdn/gdn_decode_prepare.cpp` implements one AIV launch, one token per block iteration:

- Reads packed QKV directly and writes separate contiguous Q/K/V outputs, replacing the cat and all three contiguous extractions.
- Converts each Q/K head to FP32, computes `x * rsqrt(sum(x*x) + 1e-6)`, and rounds once to BF16, matching `l2norm_fwd` semantics.
- Reads strided A/B rows and BF16 dt_bias directly, computes all intermediate gating in FP32: `g = -exp(A_log) * softplus(a + dt_bias)` and `beta = sigmoid(b)`. Stable softplus is `max(x,0) + log(1 + exp(-abs(x)))`; it is mathematically equivalent to the reference thresholded formula and avoids overflow.
- Writes `[0,1,...,1]` int32 sequence lengths in the same launch.
- Does not read or write recurrent state. The existing custom RGDR kernel remains responsible for the FP32 state update and output.

Package it through the same OpDef/aclnn/custom-transformer route as `npu_recurrent_gated_delta_rule`; add host shape/dtype/stride checks and a fake/meta implementation for torch.compile. Register the op as capture-safe with no Python-side output allocation inside replay. For ACLGraph, use capture-size padding consistent with conv metadata and `PAD_SLOT_ID`; validate dummy sequences cannot write real state. The scalar token count and stride are fixed for each captured shape, while all data-dependent state indices remain device tensors.

A later, separately measured out-variant of RGDR can write directly into `core_attn_out[:num_actual_tokens]` and remove the final recurrent-output copy. It is not required for the first fusion gate.

## Phase-2 verification on Dies 0–1

Run after the dedicated dies are available; none of these steps was run in Phase 1c.

1. **Prepare-op reference test.** Compare against `rearrange_mixed_qkv`, FP32-reference l2 norm, and `DeviceOperator.fused_gdn_gating`. Cover `(K,V)=(16,48)` and the observed TP2 `(8,24)` layout, batch sizes `1,2,4,8,16,32,64,96`; zero/tiny/large Q/K vectors; softplus inputs around `-100,-20,0,20,100`; non-contiguous A/B views; and randomized cache-slot order. Require V and sequence lengths bitwise equal, every BF16 floating output within `max_abs_diff < 1e-3`, and every FP32 floating output within `max_abs_diff < 1e-5`. Also report bitwise rates and BF16 ULP distances so reduction-order and reciprocal-square-root differences are visible.
2. **Single-layer recurrent test.** Use identical FP32 initial state and compare the original composite against prepare + existing RGDR. Require BF16 attention output within one ULP and FP32 final state within `rtol=1e-4, atol=1e-5` for one decode, then `rtol=3e-4, atol=3e-5` after 64 sequential decodes. Include zero initial state, nonzero state, non-monotonic cache indices, and padded graph slots. Investigate any state-slot mismatch as a correctness failure regardless of tolerance.
3. **Synchronization/launch test.** Profile eager baseline, host-tuple fix, and fusion separately. Confirm no device `.tolist()` in the decode layer and count 48 prepare + 48 RGDR launches per decode step instead of the former rearrange/cat + two norms + gating/dtype conversion + metadata sub/cat + RGDR sequence.
4. **Full-model parity.** For BF16 eager and each ACLGraph mode, require exact greedy token IDs/text on the saved deterministic teacher suite for at least 128 generated tokens. Test capture sizes through 96 and inspect `cudagraph_metrics` for actual replay. Run `FULL_DECODE_ONLY` first, `PIECEWISE` second; a fallback is a separate result, not a FULL_DECODE_ONLY success.
5. **Production gate.** Measure three repetitions at 32/64/96 in-flight requests with `teacher_fast.py`; compare median wall output tok/s and p95 latency with the unchanged worker. Repeat greedy parity with aligned prefix caching and language-only loading, then exercise W8A8 TP1 and TP2. Promote only if parity/state checks pass and the measured win repeats.

CPU build commands used in Phase 1c:

```bash
ascendc_gdn/build_cpu.sh
CONTAINER=tile-acc-910-dev TAG=cann9.2-c310 ascendc_gdn/build_cpu.sh
```

Both produce an object and compiler log below `ascendc_gdn/build/`; no kernel was executed.
