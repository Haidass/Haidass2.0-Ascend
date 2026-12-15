# Haidass 2.0 Ascend C PR #1–#3 audit

## Roofline and launch wall

Haidass 2.0 has 31 layers, hidden width 512, eight 64-wide heads, and a 1536-wide fused QKV projection. The measured single-die baseline is **2,074.318 tok/s at B=100**, with 3.206 s for 96 steps (`docs/baseline_kv_speed.json`). Existing B=1, B=16, and B=100 decode runs are each approximately **30 ms/step**. That weak batch dependence identifies host dispatch and small-kernel launch overhead as the first bottleneck.

Each layer's eager QKV post-processing executes Canon padding/history handling, three depthwise taps, Q/K RMSNorm, 32-of-64 partial RoPE, and value residual as separate FP32 operators. Across 31 layers this is roughly **558 small launches per forward step** before attention, gates, MLP, cache operations, and sampling. Replacing only QKV projection would miss the dominant avoidable dispatch chain.

The packed-training arithmetic target is **0.765 GFLOP/nonpad token**, including projection forward/backward work. Measured packed SFT is 267,315 tok/s on 8 dies and 517,795 tok/s on 16 dies (`docs/baseline_train_bench.json`), equivalent to 396.3 TFLOP/s aggregate or 24.8 TFLOP/s/die at that effective FLOP count. TND attention is already fused and mean AICore utilization is 82.1%/81.0%; the remaining opportunity is removing FP32 elementwise materialization around BF16 matrix operations. This is an effective-work roofline, not a claim that the hardware compute ceiling has been reached.

## Native A3 UB-fusion design

`csrc/ascendc/haidass_kernels.cpp` contains `__global__ __aicore__` kernels compiled for **Ascend910_9382 / dav-2201** by CANN 9.2.0-beta.2 Bisheng. Up to 48 vector blocks process independent token rows. Each row stages current QKV (6 KiB), two Canon history rows (12 KiB), Canon weights (18 KiB), Q/K norm weights (4 KiB), RoPE values, value state, and output in UB tensors. Constants are loaded once per block. Packed forward uses vector Canon combination, RMS reductions, normalization, and value mixing. Packed backward uses vector RMS/RoPE derivatives, parameter partials, recurrent raw gradients, and parameter reduction. Row-at-a-time DMA and scalar RoPE remain in the packed forward; multi-row UB tiling and double-buffered `TQue` staging are not implemented.

- **Decode:** one launch per layer consumes `[B,1,1536]`, applies both boundary masks, performs Q/K RMSNorm and partial RoPE, mixes values with the layer-zero state, writes `[B,1,3,8,64]`, shifts the `[B,2,1536]` raw-history state in place, and updates layer-zero V in place. Static KV-cache append remains in the graph engine so K/V use the cache's BNSD strides.
- **Packed forward/backward:** one forward launch per layer consumes `[B,T,1536]`, reads the preceding two raw rows with document masks, performs the same fused post-processing, and emits `[B,T,3,8,64]`. Layer zero materializes the required `[B,T,8,64]` value-residual source. The backward path computes combined-QKV gradients in parallel, applies the two recurrent taps without crossing masked document boundaries, reduces parameter gradients from per-block partials, and returns `d_raw`, `d_canon_w`, `d_q_norm_w`, `d_k_norm_w`, `d_value_mix`, and `d_v0`. `haidass_ascend/kernels/packed_qkv_autograd.py` also propagates gradients through the layer-zero value state.
- **N-gram:** one launch performs exact signed-int64 lower-bound search over 210,938 bigram and 23,437 trigram keys, applies boundary reset, selects trigram over bigram, and gathers the selected 64-wide FP32 table row through UB. It has no CPU lookup or synchronization and uses the current `torch_npu` stream for NPUGraph capture.

`haidass_ascend/infer/ascendc_engine.py` selects both native kernels together with static BNSD KV caches, `npu_fused_infer_attention_score`, bucketed `torch.npu.NPUGraph` capture/replay, greedy decoding, and device-side temperature/top-p sampling. `scripts/build_ascendc.sh` reproduces the device, launcher, PyTorch extension, and final shared object.

## Runtime compatibility

The shared object requires **CANN 9.2.0-beta.2** and Python 3.12 on AArch64. A device-free import succeeds in `tile-acc-910:cann9.2.0-beta.2` after sourcing `/usr/local/Ascend/ascend-toolkit/set_env.sh`. Image `7aba23deaf61` (`qwen/vllm-ascend:v0.21.0rc1-a3`, Torch/Torch-NPU 2.10.0) fails to load it with `undefined symbol: rtRegisterVariable`; use the CANN 9.2 container for both build and rollout.

## Verification gates

`haidass_ascend/bench/bench_ascendc.py` checks fused Q/K/V output plus decode history and V0 state against PyTorch (`max_abs_diff < 1e-4` for FP32), exact N-gram gathers, native/eager microseconds per call, **32/32 exact greedy tokens**, and decode-only tok/s and ms/step at B=1, 16, 100, and 256. Measurements are written to `docs/ascendc_pr1_bench.json`; compilation or host import alone does not mark that report verified. `haidass_ascend/bench/bench_train_kernel.py` checks forward, V0-state, and all six backward gradients on packed multi-document inputs, requires aggregate gradient cosine greater than 0.9999, and compares a 31-layer forward/backward stack with eager PyTorch in `docs/ascendc_pr2_train_bench.json`.

## PR #1–#3 measured results

All final measurements below ran live on physical Die 0 (`npu:0`) of an Ascend910_9382 with the CANN 9.2.0-beta.2 AArch64 runtime. The final shared object is 954,192 bytes with SHA-256 prefix `0a02c8a13c7b`; both JSON reports have `status: passed` and `verified: true`.

Kernel microbenchmarks:

| Kernel and shape | Ascend C | PyTorch eager | Speedup | Parity |
|---|---:|---:|---:|---|
| Decode QKV post, B=4, T=1 | 122.751 µs | 610.319 µs | 4.97× | max diff 7.153e-7 |
| Packed QKV forward, B=2, T=32 | 78.520 µs | 613.090 µs | 7.81× | max diff 4.768e-7 |
| N-gram lookup, B=256 | 25.932 µs | 414.311 µs | 15.98× | exact, diff 0.0 |

ACLGraph decode, 96 generated tokens per prompt and 95 graph replays:

| Batch | Decode ms/step | Tokens/s | Speedup vs 2,074.318 tok/s baseline |
|---:|---:|---:|---:|
| 1 | 8.986 | 111.285 | 0.054× |
| 16 | 11.504 | 1,390.803 | 0.670× |
| 100 | 25.560 | 3,912.363 | 1.886× |
| 256 | 52.224 | 4,902.005 | 2.363× |

End-to-end FP32 parity passed 32/32 greedy tokens with `max_logit_diff = 8.106e-5`. A separate decode-only BF16-linear trial also matched 32/32 tokens, but its `max_logit_diff = 0.315476` exceeded the 0.001 gate, so that trial was reverted and is not part of the verified artifact.

Packed training forward plus backward, B=4, T=2048, 31 layers:

| Implementation | Stack time | Time/layer | Speedup |
|---|---:|---:|---:|
| Ascend C | 110.474 ms | 3.564 ms | 1.251× |
| PyTorch eager | 138.165 ms | 4.457 ms | 1.000× |

Both layer modes passed forward, V0-state, and all six gradient checks. Maximum output difference was 9.537e-7, maximum gradient difference was 2.289e-5, and aggregate gradient cosine was 1.0 in both modes. This beats eager on the complete packed forward/backward stack; it does not reach the 3.0 ms/layer stretch target, and the 6,000 tok/s B=100 decode stretch target was not reached.
