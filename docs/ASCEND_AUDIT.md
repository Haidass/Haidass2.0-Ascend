# Haidass 2.0 Ascend C PR #1 audit

## Roofline and launch wall

Haidass 2.0 has 31 layers, hidden width 512, eight 64-wide heads, and a 1536-wide fused QKV projection. The measured single-die baseline is **2,074.318 tok/s at B=100**, with 3.206 s for 96 steps (`docs/baseline_kv_speed.json`). Existing B=1, B=16, and B=100 decode runs are each approximately **30 ms/step**. That weak batch dependence identifies host dispatch and small-kernel launch overhead as the first bottleneck.

Each layer's eager QKV post-processing executes Canon padding/history handling, three depthwise taps, Q/K RMSNorm, 32-of-64 partial RoPE, and value residual as separate FP32 operators. Across 31 layers this is roughly **558 small launches per forward step** before attention, gates, MLP, cache operations, and sampling. Replacing only QKV projection would miss the dominant avoidable dispatch chain.

The packed-training arithmetic target is **0.765 GFLOP/nonpad token**, including projection forward/backward work. Measured packed SFT is 267,315 tok/s on 8 dies and 517,795 tok/s on 16 dies (`docs/baseline_train_bench.json`), equivalent to 396.3 TFLOP/s aggregate or 24.8 TFLOP/s/die at that effective FLOP count. TND attention is already fused and mean AICore utilization is 82.1%/81.0%; the remaining opportunity is removing FP32 elementwise materialization around BF16 matrix operations. This is an effective-work roofline, not a claim that the hardware compute ceiling has been reached.

## Native A3 UB-fusion design

`csrc/ascendc/haidass_kernels.cpp` contains `__global__ __aicore__` kernels compiled for **Ascend910_9382 / dav-2201** by CANN 9.2.0-beta.2 Bisheng. Up to 32 AICore blocks process independent token rows. Each row stages current QKV (6 KiB), two Canon history rows (12 KiB), Canon weights (18 KiB), Q/K norm weights (4 KiB), RoPE values, value state, and output in UB tensors. Constants are loaded once per block; the working set is approximately 48 KiB per active block.

- **Decode:** one launch per layer consumes `[B,1,1536]`, applies both boundary masks, performs Q/K RMSNorm and partial RoPE, mixes values with the layer-zero state, writes `[B,1,3,8,64]`, shifts the `[B,2,1536]` raw-history state in place, and updates layer-zero V in place. Static KV-cache append remains in the graph engine so K/V use the cache's BNSD strides.
- **Packed forward:** one launch per layer consumes `[B,T,1536]`, reads the preceding two raw rows with document masks, performs the same fused post-processing, and emits `[B,T,3,8,64]`. Layer zero materializes the required `[B,T,8,64]` value-residual source. This PR exposes the forward kernel; training backward remains the eager reference.
- **N-gram:** one launch performs exact signed-int64 lower-bound search over 210,938 bigram and 23,437 trigram keys, applies boundary reset, selects trigram over bigram, and gathers the selected 64-wide FP32 table row through UB. It has no CPU lookup or synchronization and uses the current `torch_npu` stream for NPUGraph capture.

`haidass_ascend/infer/ascendc_engine.py` selects both native kernels together with static BNSD KV caches, `npu_fused_infer_attention_score`, bucketed `torch.npu.NPUGraph` capture/replay, greedy decoding, and device-side temperature/top-p sampling. `scripts/build_ascendc.sh` reproduces the device, launcher, PyTorch extension, and final shared object.

## Verification gates

`haidass_ascend/bench/bench_ascendc.py` checks fused Q/K/V output plus decode history and V0 state against PyTorch (`max_abs_diff < 1e-4` for FP32), exact N-gram gathers, native/eager microseconds per call, **32/32 exact greedy tokens**, and decode-only tok/s and ms/step at B=1, 16, 100, and 256. Measurements are written to `docs/ascendc_pr1_bench.json`; compilation or host import alone does not mark that report verified.
