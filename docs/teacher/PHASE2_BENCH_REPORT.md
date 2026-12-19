# Teacher Optimization Phase 2 — Verified NPU Benchmark Report

## Executive result

**Capacity recommendation: deploy W8A8 TP1 with a representative warm-up batch before accepting traffic, then scale to 16 replicas on 16 dies.** The warm TP1 median is **115.2086 output tok/s per die** and the TP1 production smoke measured **116.2059 wall output tok/s**. The median warm projection is **1,843.3384 output tok/s on 16 dies**, 25.84% above the 8×TP2 W8A8 projection of 1,464.8105 tok/s.

For lower request latency, 8×TP2 W8A8 is the alternative: its offline p50/p95 is 17.8668/20.2312 s, versus 22.1240–22.2434/30.7535–31.2643 s for warm TP1. TP2 measured 183.1013 tok/s offline and 179.3760 tok/s in the production file queue.

BF16 `FULL_DECODE_ONLY` reached 146.4203 tok/s, but both BF16 graph modes failed the required exact greedy gate at 137/160 records. The host-sync and Ascend C GDN work is not promoted: the synchronized host overlay is exact but slower, and the fused prepare kernel fails the requested numerical thresholds and has no end-to-end win.

## 1. Environment and methodology

- Production image `5540ea7bdcc4`, CANN 9.0.0, driver 26.0.rc1, torch 2.10.0, torch-npu 2.10.0, vLLM 0.22.1, vllm-ascend 0.22.1rc1.
- A dedicated container exposed only `/dev/davinci0` and `/dev/davinci1` plus the required shared Ascend driver devices. Offline TP2 runs used `ASCEND_RT_VISIBLE_DEVICES=0,1`; TP1 used `0`. No `zc-zh69-teacher-*` container was modified or stopped.
- Each offline measured batch has 160 deterministic Chinese teacher requests, greedy sampling, and at most 24 output tokens per request: 3,840 output tokens. Startup, model loading, graph capture, and the separate eight-request profile are outside the timed interval. Throughput includes prefill and decode; it is not decode-only throughput.
- Offline p50/p95 uses engine request timestamps (`last_token_ts - queued_ts`). HTTP p50/p95 uses client wall time. Projections are arithmetic: TP2 per-die = replica throughput/2 and 16-die total = per-die × 16; TP1 per-die = replica throughput and 16-die total = replica throughput × 16.
- Validated capture list: `1,2,4,8,16,32,64,96`. Intermediate batch sizes are padded through 96. An attempted exhaustive 96-graph list was terminated during startup and is not claimed as a completed measurement.
- Prefix caching used `mamba_cache_mode="align"` where requested, but measured prefix-cache hit rate was 0%. No speedup is attributed to prefix reuse.
- The primary eager baseline is the median of three samples: 106.0104, 111.2179, and **109.7500 tok/s**. The median sample also supplies baseline request percentiles.

## 2. Exact measured comparison

| Configuration | Output tok/s per replica | Output tok/s per die | Projected 16-die tok/s | p50 / p95 latency (s) | Greedy parity / quality | ACLGraph evidence |
|---|---:|---:|---:|---:|---|---|
| `baseline_static` BF16 TP2 eager | 109.7500 | 54.8750 | 878.0000 | 24.2044 / 33.9302 | 160/160 reference | Eager |
| `opt_aclgraph_static` BF16 TP2 `FULL_DECODE_ONLY` | 146.4203 | 73.2102 | 1,171.3625 | 22.1766 / 25.6980 | **137/160**, 96.6927% token positions | Capture + `Replaying aclgraph` + FULL stats |
| `opt_aclgraph_static` BF16 TP2 `PIECEWISE` | 128.1265 | 64.0632 | 1,025.0119 | 22.8246 / 28.6884 | **137/160**, 96.6927% token positions | Capture + `Replaying aclgraph` + PIECEWISE stats |
| `opt_async_http` BF16 TP2, concurrency 64 | 92.6205 | 46.3102 | 740.9636 | 16.5608 / 22.3460 | 124/160 exact text | `Replaying aclgraph` |
| `opt_async_http` BF16 TP2, concurrency 96 | 68.4583 | 34.2291 | 547.6661 | 35.6325 / 53.2715 | 113/160 exact text | `Replaying aclgraph` |
| `opt_w8a8_tp1`, cold sample | 59.6785 | 59.6785 | 954.8567 | 50.1905 / 59.2667 | 18/160 exact; 16/16 Chinese quality | `Replaying aclgraph` |
| `opt_w8a8_tp1`, warm median | **115.2086** | **115.2086** | **1,843.3384** | 22.1240–22.2434 / 30.7535–31.2643 | 18/160 exact; 16/16 Chinese quality | `Replaying aclgraph` |
| `opt_w8a8_tp2` | **183.1013** | **91.5507** | **1,464.8105** | **17.8668 / 20.2312** | 18/160 exact; 16/16 Chinese quality | `Replaying aclgraph` |
| + synchronized host overlay, BF16 eager | 107.2078 | 53.6039 | 857.6624 | 24.8676 / 34.6433 | **160/160 exact** | Eager |
| + Ascend C prepare overlay, BF16 eager | 109.6833 | 54.8417 | 877.4664 | 35.0099 s batch; request percentiles not recorded | 126/160 exact | Eager |

Warm TP1 samples are 115.2086 and 116.8960 tok/s; the cold sample is 59.6785 tok/s. All three TP1 runs produce identical token IDs on all 160 records. The warm median used for projection is the median of all three samples.

### Parity diagnostics

- `FULL_DECODE_ONLY` without prefix caching measured 159.7561 tok/s; multimodal loading instead of language-only loading measured 160.6224 tok/s. Both have the same 137/160 exact records as the required aligned-prefix/language-only run, and their outputs are identical on all 160 records. Prefix caching and language-only loading are therefore excluded as the source of the 23-record graph difference.
- Corrected HTTP runs explicitly set `enable_thinking=False` and use 64/96 actual concurrent connections. Earlier 32-thread/thinking diagnostics are preserved separately and are not used in the table.
- W8A8 parity is diagnostic, as expected for quantization. The 16-prompt Chinese quality gate is reported separately below.

## 3. Production `teacher_fast.py` drop-in checks

| Configuration | Requests / output tokens | Wall output tok/s | Batch wall tok/s | Compatibility and replay |
|---|---:|---:|---|---|
| BF16 TP2 `FULL_DECODE_ONLY` | 320 / 7,680 | 155.0924 | 150.3815, 160.1080 | `.req` consumed; exact `.out`/`stats.jsonl`/`ready.json` schemas; replay confirmed |
| W8A8 TP2 `FULL_DECODE_ONLY` | 320 / 7,680 | **179.3760** | 177.9226, 180.8534 | Same checks; 18/160 exact requests and 43.90625% token-position agreement in each batch |
| W8A8 TP1 `FULL_DECODE_ONLY` | 320 / 7,680 | **116.2059** | 115.6807, 116.7360 | Same checks; replay confirmed on die 0 |

Validated fields are `ready.json = {model,start,ready,warmup}`, `.out = {model,worker,elapsed,output}`, output items `{text,stop,nt}`, and `stats.jsonl` rows `{end,model,worker,kind,seconds,count,tokens}`. Token counts match across outputs and stats, and no `.req` files remain after completion. W8A8 TP2 startup-to-ready was 172.0080 s; TP1 was 144.7677 s.

Artifacts: `results/phase2/teacher_fast_smoke_20261219_102409/summary.json`, `results/phase2/teacher_fast_w8a8_tp2_final.result.json`, and `results/phase2/teacher_fast_w8a8_tp1_final/summary.json`.

## 4. Real NPU per-op profile diagnosis

Profiles are separate eight-request runs and are not included in unprofiled wall throughput. Device milliseconds and percentages below come directly from `op_statistic.csv`; launch and wait metrics come from `api_statistic.csv` and `kernel_details.csv`.

### BF16 eager rank 0 — Top 10 by NPU device time

| Rank | Operator | Device ms | Device % |
|---:|---|---:|---:|
| 1 | MatMulV2 | 619.178 | 32.049 |
| 2 | allreduceAicpuKernel | 559.387 | 28.954 |
| 3 | MatMulV3 | 295.421 | 15.291 |
| 4 | Transpose | 53.576 | 2.773 |
| 5 | RecurrentGatedDeltaRule | 43.156 | 2.234 |
| 6 | AddRmsNormBias | 31.936 | 1.653 |
| 7 | CausalConv1d | 29.081 | 1.505 |
| 8 | recompute_w_u_fwd_kernel | 28.546 | 1.478 |
| 9 | Slice | 24.785 | 1.283 |
| 10 | ChunkGatedDeltaRuleFwdH | 24.705 | 1.279 |

### BF16 `FULL_DECODE_ONLY` rank 0 — Top 10 by NPU device time

| Rank | Operator | Device ms | Device % |
|---:|---|---:|---:|
| 1 | allreduceAicpuKernel | 2,835.684 | 67.111 |
| 2 | MatMulV2 | 634.700 | 15.021 |
| 3 | MatMulV3 | 294.703 | 6.975 |
| 4 | Transpose | 56.840 | 1.345 |
| 5 | RecurrentGatedDeltaRule | 41.662 | 0.986 |
| 6 | AddRmsNormBias | 31.796 | 0.753 |
| 7 | CausalConv1d | 30.462 | 0.721 |
| 8 | recompute_w_u_fwd_kernel | 28.277 | 0.669 |
| 9 | Slice | 25.217 | 0.597 |
| 10 | ChunkGatedDeltaRuleFwdH | 24.447 | 0.579 |

The full-graph allreduce entry includes a 100.734 ms maximum outlier and a similar outlier appears on rank 1. Raw values are retained as collected; rollout uses wall throughput and launch evidence rather than this percentage alone.

### W8A8 TP1 rank 0 — Top 10 by NPU device time

| Rank | Operator | Device ms | Device % |
|---:|---|---:|---:|
| 1 | QuantBatchMatmulV3 | 751.052 | 45.059 |
| 2 | MatMulV2 | 168.558 | 10.113 |
| 3 | Transpose | 70.333 | 4.220 |
| 4 | RecurrentGatedDeltaRule | 58.732 | 3.524 |
| 5 | recompute_w_u_fwd_kernel | 55.236 | 3.314 |
| 6 | ChunkGatedDeltaRuleFwdH | 47.060 | 2.823 |
| 7 | DynamicQuant | 44.906 | 2.694 |
| 8 | SwiGlu | 38.515 | 2.311 |
| 9 | merge_16x16_to_64x64_inverse_kernel | 37.440 | 2.246 |
| 10 | MatMulV3 | 35.652 | 2.139 |

### Host launch and wait overhead

| Profile | `launch` count | `launch` host ms | `aclrtSynchronizeStream` ms | `aclrtMemcpy` ms | Total kernel wait ms |
|---|---:|---:|---:|---:|---:|
| BF16 eager | 56,656 | 1,773.129 | 941.235 | 228.945 | 15,724.386 |
| BF16 `FULL_DECODE_ONLY` | 12,372 | 659.906 | 1.294 | 22.076 | 3,684.454 |
| BF16 `PIECEWISE` | 27,711 | 932.483 | 953.527 | 234.998 | 7,150.283 |
| W8A8 TP1 `FULL_DECODE_ONLY` | 12,222 | 330.031 | 0.856 | 24.708 | 4,827.990 |

Full graphs reduce launch count by 78.16% and launch host time by 62.78% versus eager. Eager GDN-related device costs include `FusedGdnGating` 7.695 ms (0.398%), `l2norm_fwd_kernel2` 3.826 ms (0.198%), `ConcatD` 21.036 ms (1.089%), and `Slice` 24.785 ms (1.283%). These motivated the prepare-fusion test, but numerical and end-to-end gates must pass before promotion.

Artifacts: `results/phase2/profile_analysis.json` and `results/phase2/host_profile_comparison.json`.

## 5. Ascend C GDN prepare and host-overlay results

### Numerical gates

The CANN 9.0-built raw Ascend C extension was exercised directly on die 0 for batches `1,2,4,8,16,32,64,96`, with random and edge-case inputs and non-contiguous A/B views.

| Dtype | Required max_abs_diff | Measured maximum | Other outputs | Verdict |
|---|---:|---:|---|---|
| BF16 | `< 1e-3` | **0.001953125** (Q/K normalization) | V and sequence lengths exact; beta exact; g ≤ 1.90735e-6 | **FAIL** |
| FP32 | `< 1e-5` | **0.001129359** (Q/K normalization) | V and sequence lengths exact; beta exact; g ≤ 9.53674e-7 | **FAIL** |

A one-BF16-ULP helper metric is available in the raw driver, but it is not substituted for the required absolute thresholds. Pairwise-reduction and reciprocal-square-root experiments were not accepted without a passing strict result. The stable source was retained for diagnosis, not deployment.

### Standalone wall-time microbenchmark

Each value is the median of five synchronized repetitions, 50 iterations for BF16 and 100 for FP32. BF16 uses the production `DeviceOperator.fused_gdn_gating` sequence; FP32 uses vLLM's Triton `fused_gdn_gating` reference. Timing covers allocation and host launch overhead, not only kernel device time.

| Dtype | Batch | Eager/composite µs | Ascend C µs | Speedup |
|---|---:|---:|---:|---:|
| BF16 | 1 | 424.762 | 30.104 | 14.11× |
| BF16 | 2 | 490.349 | 31.087 | 15.77× |
| BF16 | 4 | 487.652 | 30.143 | 16.18× |
| BF16 | 8 | 490.650 | 30.605 | 16.03× |
| BF16 | 16 | 489.759 | 30.501 | 16.06× |
| BF16 | 32 | 487.806 | 31.182 | 15.64× |
| BF16 | 64 | 489.860 | 30.452 | 16.09× |
| BF16 | 96 | 491.518 | 30.818 | 15.95× |
| FP32 | 1 | 447.410 | 27.452 | 16.30× |
| FP32 | 2 | 507.999 | 26.208 | 19.38× |
| FP32 | 4 | 507.268 | 26.577 | 19.09× |
| FP32 | 8 | 507.081 | 26.982 | 18.79× |
| FP32 | 16 | 506.828 | 26.630 | 19.03× |
| FP32 | 32 | 508.031 | 26.367 | 19.27× |
| FP32 | 64 | 509.291 | 26.271 | 19.39× |
| FP32 | 96 | 514.305 | 26.473 | 19.43× |

These micro speedups do not establish a usable optimization because the strict numerical gates fail.

### End-to-end impact

| Change | Throughput comparison | Exact parity | Decision |
|---|---|---|---|
| Synchronized/sliced/cached host tuples | **107.2078 vs 109.7500 tok/s (−2.32%)** | **160/160** | Correct, but no measured speedup; do not promote |
| Ascend C prepare overlay | **109.6833 vs 111.2179 tok/s (−1.38%)** | 126/160 | Slower and changes outputs; reject |

The host implementation is in `overlays/host_sync/gdn.py:95-105,616-619`. It synchronizes asynchronous CPU metadata before reading it and caches the resulting tuples. The prepare overlay is in `overlays/prepare_only/gdn.py:644-695`. Kernel evidence is consolidated in `results/phase2/gdn_verified_summary.json`.

## 6. W8A8 Chinese quality and token agreement

| Check | W8A8 TP1 | W8A8 TP2 |
|---|---:|---:|
| Exact prompts in the 16-prompt qualitative set | 3/16 | 3/16 |
| Matching positions in the qualitative set | 198/384 (51.5625%) | 220/384 (57.2917%) |
| Exact requests across all 160 | 18/160 (11.25%) | 18/160 (11.25%) |
| Matching positions across all 160 | 1,718/3,840 (44.7396%) | 1,686/3,840 (43.90625%) |
| Natural Chinese after side-by-side review | 16/16 | 16/16 |
| Garbling | 0/16 | 0/16 |
| English bleed | 0/16 | 0/16 |

Outputs are coherent Chinese but truncated at the requested 24-token cap. Quantized outputs differ substantially from BF16 at the token level, so the rollout gate must include real production-task quality review in addition to replay and throughput checks. Side-by-side texts and token IDs are in `results/phase2/quality_w8a8_tp1.json`, `quality_w8a8_tp2.json`, and `qualitative_chinese_16.json`.

## 7. Ready-to-deploy recommendation

### Capacity: 16×TP1 W8A8

1. Start one TP1 canary with the configuration below and submit one representative 160-request warm-up batch. Do not route production traffic until its `.out` completes; `ready.json` alone warms only one prompt. The measured cold TP1 sample was 59.6785 tok/s, while two warm samples were 115.2086 and 116.8960 tok/s.
2. Verify `Replaying aclgraph`, the queue schemas, output token counts, and Chinese quality on real teacher requests. Require no graph fallback and no garbling/English bleed. The TP1 smoke measured 115.6807 and 116.7360 tok/s on its two batches.
3. Roll out the remaining 15 TP1 replicas, one per die, after the canary passes. Arithmetic projected capacity is **1,843.3384 tok/s on 16 dies**, versus 878.0000 tok/s for the median BF16 TP2 eager baseline.
4. If tail latency is more important than maximum capacity, use 8×TP2 W8A8 instead. TP2 has lower measured p50/p95 and a projected 1,464.8105 tok/s on 16 dies.

Exact worker configuration for the canary and subsequent replicas:

```bash
MODEL=/home/models/Qwen3.8-27B-w8a8 \
TP=1 \
DEVICES=0 \
QUANTIZATION=ascend \
GRAPH_MODE=FULL_DECODE_ONLY \
CAPTURE_SIZES=1,2,4,8,16,32,64,96 \
LANGUAGE_MODEL_ONLY=1 \
HCCL_OP_EXPANSION_MODE=AIV \
QUEUE_ROOT=/work/teacher_opt/results/canary_queue \
  bash /work/teacher_opt/serve_fast.sh
```

For each production replica, replace `DEVICES=0` with its single assigned physical die and use a distinct queue. Mount only that die in the container, mount the W8A8 checkpoint read-only, source the production CANN environment, and keep `HCCL_BUFFSIZE=1024` as set by `serve_fast.sh`. Prefix caching remains aligned and language-only loading remains enabled.

For the latency-oriented TP2 alternative, set `TP=2`, `DEVICES=<die_a>,<die_b>`, and retain the other graph/quantization settings. These are deployment instructions for a later controlled rollout; no production teacher container was changed in this benchmark.

### Rejected rollout options

- BF16 `FULL_DECODE_ONLY` and `PIECEWISE`: real replay and speedups, but only 137/160 exact records. If BF16 weights are mandatory, retain the eager configuration until compiled-path parity is resolved.
- Async HTTP at 64/96: lower throughput than offline static and TP1/TP2 W8A8.
- Synchronized host tuples: exact, but 2.32% slower than the matched eager baseline.
- Ascend C prepare fusion: strict numerical failure, slower end-to-end, and output divergence.
- Exhaustive all-integer graph capture is not part of the validated deployment configuration; use the measured capture list above.

## 8. Evidence index

- Main results: `results/phase2/phase2_metrics.json` and `results/phase2/production_smoke_summary.json`.
- BF16 graph results: `results/phase2/opt_aclgraph_static_n160/result.full_decode_only.json` and `result.piecewise.isolated.json`.
- W8A8 offline results: `results/phase2/opt_w8a8_tp1_n160/result.json`, `opt_w8a8_tp2_n160/result.json`, `w8a8_tp1_profile/opt_w8a8_tp1_n160/result.json`, and `w8a8_tp1_repeat3/opt_w8a8_tp1_n160/result.json`.
- Profiles: `results/phase2/profile_analysis.json` and `host_profile_comparison.json`; raw rank-specific CSVs remain under each mode's `traces/` directory.
- GDN evidence: `results/phase2/gdn_verified_summary.json`, `gdn_standalone.final.json`, and `gdn_strict_fp32_reduce_sum.json`.
- Production smokes: `results/phase2/teacher_fast_w8a8_tp1_final/summary.json` and `teacher_fast_w8a8_tp2_final.result.json`.
- The 16-die figures are projections from measured per-die rates, not a simultaneous 16-die benchmark.
