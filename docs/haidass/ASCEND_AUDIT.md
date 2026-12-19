# Haidass 2.0 Ascend C PR #1–#8 audit

## Roofline and launch wall

Haidass 2.0 has 31 layers, hidden width 512, eight 64-wide heads, and a 1536-wide fused QKV projection. The measured single-die baseline is **2,074.318 tok/s at B=100**, with 3.206 s for 96 steps (`docs/baseline_kv_speed.json`). Existing B=1, B=16, and B=100 decode runs are each approximately **30 ms/step**. That weak batch dependence identifies host dispatch and small-kernel launch overhead as the first bottleneck.

Each layer's eager QKV post-processing executes Canon padding/history handling, three depthwise taps, Q/K RMSNorm, 32-of-64 partial RoPE, and value residual as separate FP32 operators. Across 31 layers this is roughly **558 small launches per forward step** before attention, gates, MLP, cache operations, and sampling. Replacing only QKV projection would miss the dominant avoidable dispatch chain.

The packed-training arithmetic target is **0.765 GFLOP/nonpad token**, including projection forward/backward work. Measured packed SFT is 267,315 tok/s on 8 dies and 517,795 tok/s on 16 dies (`docs/baseline_train_bench.json`), equivalent to 396.3 TFLOP/s aggregate or 24.8 TFLOP/s/die at that effective FLOP count. TND attention is already fused and mean AICore utilization is 82.1%/81.0%; the remaining opportunity is removing FP32 elementwise materialization around BF16 matrix operations. This is an effective-work roofline, not a claim that the hardware compute ceiling has been reached.

## Native A3 UB-fusion design

`csrc/ascendc/haidass_kernels.cpp` contains `__global__ __aicore__` kernels compiled for **Ascend910_9382 / dav-2201** by CANN 9.2.0-beta.2 Bisheng. Up to 48 vector blocks process independent token rows. Constants are loaded once per block. Packed forward stages eight rows per tile with double-buffered `TQue` inputs and four-row output tiles. Packed backward stages four rows per tile with two-row output tiles, vector RMS/RoPE derivatives, parameter partials, recurrent raw gradients, and parameter reduction. Backward input tiles are staged serially, and explicit barriers order cross-tile Canon-history DMA against vector work. Scalar RoPE remains in both packed paths.

- **Decode:** one launch per layer consumes `[B,1,1536]`, applies both boundary masks, performs Q/K RMSNorm and partial RoPE, mixes values with the layer-zero state, shifts the `[B,2,1536]` raw-history state in place, and updates layer-zero V in place. FP32 writes `[B,1,3,8,64]`. Native BF16 writes Q directly as `[B,8,1,64]` and scatters K/V into `[B,8,max_len,64]` static caches at a device-resident int64 position in the same launch.
- **Packed forward/backward:** one forward launch per layer consumes `[B,T,1536]`, reads the preceding two raw rows with document masks, performs the same fused post-processing, and emits `[B,T,3,8,64]`. Layer zero materializes the required `[B,T,8,64]` value-residual source. The backward path computes combined-QKV gradients in parallel, applies the two recurrent taps without crossing masked document boundaries, reduces parameter gradients from per-block partials, and returns `d_raw`, `d_canon_w`, `d_q_norm_w`, `d_k_norm_w`, `d_value_mix`, and `d_v0`. `haidass_ascend/kernels/packed_qkv_autograd.py` also propagates gradients through the layer-zero value state.
- **N-gram:** one launch performs exact signed-int64 lower-bound search over 210,938 bigram and 23,437 trigram keys, applies boundary reset, selects trigram over bigram, and gathers the selected 64-wide FP32 table row through UB. It has no CPU lookup or synchronization and uses the current `torch_npu` stream for NPUGraph capture.

`haidass_ascend/infer/ascendc_engine.py` selects the native kernels together with static BNSD KV caches, bucketed `torch.npu.NPUGraph` capture/replay, greedy decoding, and device-side temperature/top-p sampling. Attention defaults to eager for FP32 and SDPA for native BF16. `scripts/build_ascendc.sh` reproduces the device, launcher, PyTorch extension, and final shared object.

## Runtime compatibility

The shared object requires **CANN 9.2.0-beta.2** and Python 3.12 on AArch64. A device-free import succeeds in `tile-acc-910:cann9.2.0-beta.2` after sourcing `/usr/local/Ascend/ascend-toolkit/set_env.sh`. Image `7aba23deaf61` (`qwen/vllm-ascend:v0.21.0rc1-a3`, Torch/Torch-NPU 2.10.0) fails to load it with `undefined symbol: rtRegisterVariable`; use the CANN 9.2 container for both build and rollout.

## Verification gates

`haidass_ascend/bench/bench_ascendc.py` checks fused Q/K/V output plus decode history and V0 state against PyTorch (`max_abs_diff < 1e-4` for FP32), exact N-gram gathers, native/eager microseconds per call, **32/32 exact greedy tokens**, and decode-only tok/s and ms/step at B=1, 16, 100, and 256. Measurements are written to `docs/ascendc_pr1_bench.json`; compilation or host import alone does not mark that report verified. `haidass_ascend/bench/bench_train_kernel.py` checks forward, V0-state, and all six backward gradients on packed multi-document inputs. Every gradient must have cosine at least 0.99999 and maximum absolute difference below 1e-4. The 31-layer forward/backward comparison with eager PyTorch in `docs/ascendc_pr2_train_bench.json` must beat PR #3; the 2.8 ms/layer and 1.6× eager stretch targets are recorded separately.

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

End-to-end FP32 parity passed 32/32 greedy tokens with `max_logit_diff = 8.106e-5`. A separate PR #1 decode-only BF16-linear trial also matched 32/32 tokens, but its `max_logit_diff = 0.315476` exceeded the 0.001 gate, so that trial was reverted. PR #4 reintroduces BF16 linear as an opt-in mode; its verified results appear below.

Packed training forward plus backward, B=4, T=2048, 31 layers:

| Implementation | Stack time | Time/layer | Speedup |
|---|---:|---:|---:|
| Ascend C | 110.474 ms | 3.564 ms | 1.251× |
| PyTorch eager | 138.165 ms | 4.457 ms | 1.000× |

Both layer modes passed forward, V0-state, and all six gradient checks. Maximum output difference was 9.537e-7, maximum gradient difference was 2.289e-5, and aggregate gradient cosine was 1.0 in both modes. This beats eager on the complete packed forward/backward stack; it does not reach the 3.0 ms/layer stretch target, and the 6,000 tok/s B=100 decode stretch target was not reached.

## PR #4 Track A: end-to-end training

The final CANN build uses `exp(-0.5 * ln(mean + eps))` for packed Q/K normalization. Its shared object is 962,208 bytes with SHA-256 `ce5c14331c02e0a630939a18d9a9f13704101aff06466accfab698122502ed5e`. All PR #4 checks ran in `tile-acc-910:cann9.2.0-beta.2` on physical Die 0 with `ASCEND_RT_VISIBLE_DEVICES` unset.

Real `base` + `en_sft0` parity used B=4, T=2048, 6,668 target tokens, BF16 linear projections, and the FP32 Ascend C bridge. Eager loss was **1.4242439270019531**, Ascend C loss was **1.4244636297225952**, and absolute loss difference was **0.00021970272064208984** (`< 1e-3`). Global gradient cosine was **0.9998741745948792** (`>= 0.9998`) and global maximum absolute gradient difference was **0.001564687117934227**, with all **343 gradient tensors finite across all 31 layers**. The independent FP32 kernel forward/backward test passed both layer modes with gradient cosine **1.0000001192092896** and maximum gradient difference **0.000001430511474609375**.

The steady-state benchmark used 2 warmup steps followed by 10 measured optimizer steps on one die:

| Implementation | Steps | Tokens | Assistant tokens | Seconds | tok/s | Assistant tok/s | ms/step | Peak allocated GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager | 10 | 81,846 | 67,409 | 2.567611047 | 31,876.323362 | 26,253.586999 | 256.761105 | 18.488290 |
| Ascend C | 10 | 81,846 | 67,409 | 2.460416218 | 33,265.103441 | 27,397.397036 | 246.041622 | 13.166196 |

Ascend C throughput was **1.043567762×** eager and peak allocated memory decreased by **5.322093487 GiB (28.7862941%)**. Eager finished with loss **1.5249474048614502** and gradient norm **1.9681862592697144**; Ascend C finished with loss **1.5255659818649292** and gradient norm **1.9699424505233765**. Full parity diagnostics, artifact hashes, and raw timings are in `docs/ascendc_pr4_train_e2e.json` (`status: passed`, `verified: true`).

Inside the CANN 9.2 container, with `/job/src`, `/job`, and `/workspace` on `PYTHONPATH`, reproduce the raw Track A measurements with:

```bash
mkdir -p /tmp/haidass-pr4-train
python -m haidass_ascend.train.train_ddp parity --use-ascendc \
  --checkpoint /job/base --data-root /track_a/data/en_sft0 \
  --report /tmp/haidass-pr4-train/parity.json

export MASTER_ADDR=127.0.0.1 MASTER_PORT=29847
export RANK=0 WORLD_SIZE=1 LOCAL_RANK=0
JOB=pr4-eager python -m haidass_ascend.train.train_ddp bench \
  --micro 4 --benchmark-steps 12 --warmup-steps 2 \
  --checkpoint /job/base --data-root /track_a/data/en_sft0 \
  --run-root /tmp/haidass-pr4-runs --bench-report /tmp/haidass-pr4-train/eager.json
JOB=pr4-native python -m haidass_ascend.train.train_ddp bench --use-ascendc \
  --micro 4 --benchmark-steps 12 --warmup-steps 2 \
  --checkpoint /job/base --data-root /track_a/data/en_sft0 \
  --run-root /tmp/haidass-pr4-runs --bench-report /tmp/haidass-pr4-train/ascendc.json
```

`--benchmark-steps` counts total steps including warmup; `12` therefore produces 2 warmups and 10 measured steps. Training `train` mode continues to require a passing parity report and uses `--use-ascendc` to select the native bridge.

## PR #5a: multi-row UB training and larger micro-batches

The packed forward uses eight-row double-buffered tiles. The packed backward uses four-row input tiles and two-row output tiles. The backward parity failure was isolated to cross-tile Canon history and multi-tile input-queue reuse. Explicit vector/DMA barriers around history loads and serialized backward tile-input staging resolved both failures. The final shared object is 974,984 bytes with SHA-256 `8456f565727b52305eba5b3a06a431237a457c36edaf65bbb86fbac19ad94b25`.

All final PR #5a measurements ran in `tile-acc-910:cann9.2.0-beta.2` on physical Die 0 with `ASCEND_RT_VISIBLE_DEVICES` unset. At B=4, T=2048, both layer modes passed every one of the six gradient checks with cosine at least 0.99999 and maximum absolute difference below 1e-4. The largest gradient difference was **1.71661376953125e-5**, and aggregate gradient cosine was **1.0**.

| 31-layer packed forward/backward | Stack time | Time/layer | Speedup vs eager |
|---|---:|---:|---:|
| Ascend C | 102.306406 ms | 3.300207 ms | 1.364795× |
| PyTorch eager | 139.627286 ms | 4.504106 ms | 1.000000× |

This beats PR #3's **110.474175 ms / 3.563683 ms per layer**. The 2.8 ms/layer and 1.6× eager stretch targets were not reached; `stretch_target_met: false` records that result in `docs/ascendc_pr2_train_bench.json` (`status: passed`, `verified: true`) under the PR #5a fallback gate.

Real `base` + `en_sft0` parity passed with eager loss **1.4242438077926636**, Ascend C loss **1.424464225769043**, absolute loss difference **0.00022041797637939453** (`< 1e-3`), global gradient cosine **0.9998731017112732** (`>= 0.9998`), and **343/343 finite gradient tensors**. Each benchmark below used 2 warmups followed by 10 measured optimizer steps:

| Micro | Implementation | Real tokens | tok/s | ms/step | Peak allocated GiB | Speedup vs same-micro eager |
|---:|---|---:|---:|---:|---:|---:|
| 4 | PyTorch eager | 81,846 | 31,954.837924 | 256.130230 | 18.488290 | 1.000000× |
| 4 | Ascend C | 81,846 | 34,039.821752 | 240.441917 | 13.166743 | 1.065248× |
| 6 | PyTorch eager | 122,805 | 36,238.990013 | 338.875338 | 25.999930 | 1.000000× |
| 6 | Ascend C | 122,805 | 38,920.450287 | 315.528210 | 17.978690 | 1.073994× |
| 8 | PyTorch eager | 163,715 | 36,731.890924 | 445.702619 | 33.757426 | 1.000000× |
| 8 | Ascend C | 163,715 | 40,199.677642 | 407.254509 | 22.938643 | 1.094408× |

All six configurations completed with matching real and assistant token counts and finite losses and gradients. Ascend C reduced peak allocated memory by **28.7833%**, **30.8510%**, and **32.0486%** at micro=4, 6, and 8. Its best result, micro=8, is **1.261114×** the PR #4 eager micro=4 reference of 31,876.323362 tok/s. Full per-module parity, raw timings, artifact identity, and gates are in `docs/ascendc_pr5_train_e2e.json` (`status: passed`, `verified: true`).

## PR #4 Track B: GRPO rollout usage

Run the complete FP32 + opt-in BF16-linear verification and benchmark on Die 0 with:

```bash
python -m haidass_ascend.infer.ascendc_engine --bf16-linear \
  --device npu:0 --checkpoint /job/base --batches 100 256 \
  --cap 96 --warmups 1 --report docs/ascendc_pr4_bench.json
```

Without `--bf16-linear`, the command runs only the default FP32 path and enforces both 32/32 exact greedy tokens and `max_logit_diff < 1e-3`. With the flag, it additionally runs BF16 linear projections through the FP32 Ascend C bridge and requires 32/32 exact greedy tokens. Both modes benchmark greedy decoding and seeded stochastic rollout at B=100 and B=256, and explicitly verify that EOS stops all further decode steps.

FP32 matched **32/32** greedy tokens with `max_logit_diff = 0.0000743865966796875` in **1.080586465075612 s**. BF16 linear also matched **32/32** in **0.7242034010123461 s**; its `max_logit_diff = 0.5223309993743896` exceeds the FP32 tolerance and is recorded under the BF16 greedy-token gate (`strict_fp32_passed: false`). The explicit EOS check stopped after **1 decode step** with all **4** probe tokens generated in both modes. Every stochastic run produced a distinct sequence for every prompt (100/100 and 256/256).

| Linear mode | Batch | Greedy tok/s | Greedy ms/step | Stochastic tok/s | Stochastic ms/step | Stochastic end-to-end tok/s |
|---|---:|---:|---:|---:|---:|---:|
| FP32 | 100 | 3,887.456958 | 25.723757 | 3,730.782592 | 26.804028 | 3,620.365790 |
| FP32 | 256 | 4,899.956456 | 52.245362 | 4,737.619882 | 54.035572 | 4,599.683068 |
| BF16 | 100 | 3,656.736423 | 27.346789 | 3,521.023116 | 28.400836 | 3,417.129535 |
| BF16 | 256 | 4,772.865168 | 53.636546 | 4,616.643114 | 55.451546 | 4,499.525038 |

These runs used `temperature=0.8`, `top_p=0.95`, seed `20261216`, and up to 96 new tokens. Each measured run completed 96 decode steps with 95 graph replays and no new graph captures after warmup; B=100 generated 9,600 tokens and B=256 generated 24,576. Full logits errors, prefill and total timings, replay counts, early-stop checks, and raw measurements are in `docs/ascendc_pr4_bench.json` (`status: passed`, `verified: true`).

For direct GRPO integration, pass a list of token-ID sequences (or an already left-padded `[B,T]` tensor) to the batched API:

```python
from haidass_ascend.infer.ascendc_engine import Engine

engine = Engine("/job/base", device="npu:0", bf16_linear=True)
rollout = engine.generate_batch(
    prompt_ids,
    max_new_tokens=96,
    temperature=0.8,
    top_p=0.95,
    eos_token_id=(0, 36801),
    seed=20261216,
)
sequences = rollout["sequences"]
logprobs = rollout["behavior_logprobs"]
speed = rollout["speed"]
```

The API masks finished rows with PAD, breaks the decode loop as soon as every row reaches EOS, and returns generated sequences, behavior log-probabilities, decoded results, and timing. `tokens_per_second` counts tokens through EOS over decode time; `end_to_end_tokens_per_second` also includes prefill. EOS synchronization happens on every decode step.

## PR #5b: native BF16 decode and SDPA attention

`haidass_ascend/infer/ascendc_engine.py` now selects `sdpa` by default only for `--native-bf16`; the FP32 default remains `eager`. Native BF16 uses `haidass_decode_qkv_post_bf16_kernel` with BF16 floating-point parameters, activations, raw history, V0 state, and KV caches. The final shared object is **991,464 bytes** with SHA-256 `68557bb207b6fba1f1d2d6a021d4f70156c436e7d6136786cc4040ce90474bad`.

All PR #5b measurements ran synchronously in `tile-acc-910:cann9.2.0-beta.2` on physical Die 0 through `/dev/davinci0`, with `ASCEND_RT_VISIBLE_DEVICES` unset. The final report is `docs/ascendc_pr5b_decode_bench.json` (`status: passed`, `verified: true`). The existing sampler/N-gram CPU self-test also passed.

Native BF16 SDPA matched **32/32** greedy tokens with `max_logit_diff = 0.9034457206726074`; its gate is exact greedy tokens and `strict_fp32_passed` is recorded as `false`. FP32 matched **32/32** with `max_logit_diff = 0.0000743865966796875`, passing the unchanged `< 1e-3` gate. Both EOS probes stopped after **1 decode step** with **4 generated tokens** and zero graph replays. All native BF16 parameter, raw-history, V0, and KV-cache dtype checks passed.

Greedy and stochastic GRPO rollout used one warmup, `cap=96`, seed `20261216`, `temperature=0.8`, and `top_p=0.95`. Every measured run completed 96 decode steps with 95 graph replays and zero new graph captures. Throughput is decode-only except in the end-to-end column, which includes prefill.

| Mode | Batch | Greedy tok/s | Greedy ms/step | Stochastic tok/s | Stochastic ms/step | Stochastic end-to-end tok/s | Unique sequences |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native BF16 | 16 | 2,150.323954 | 7.440739 | 2,001.075974 | 7.995698 | 1,888.715203 | 16/16 |
| Native BF16 | 100 | 8,142.960026 | 12.280547 | 7,481.864265 | 13.365653 | 7,081.796899 | 100/100 |
| Native BF16 | 256 | 12,125.841624 | 21.111937 | 11,145.828479 | 22.968234 | 10,693.345864 | 255/256 |
| Native BF16 | 512 | 14,589.426698 | 35.093908 | 13,363.654601 | 38.312873 | 12,877.738352 | 507/512 |
| FP32 | 100 | 3,901.559651 | 25.630776 | 3,733.163754 | 26.786931 | 3,608.091277 | 100/100 |
| FP32 | 256 | 4,900.545170 | 52.239086 | 4,729.935150 | 54.123364 | 4,595.761983 | 256/256 |

Native BF16 speedups over FP32 are **2.087104× greedy / 2.004162× stochastic at B=100** and **2.474386× greedy / 2.356444× stochastic at B=256**. Native BF16 exceeded the 6,000–8,000 tok/s target at B=100, B=256, and B=512, peaking at **14,589.426698 tok/s**.

Native BF16 greedy attention-backend comparison:

| Backend | B=100 tok/s | B=100 ms/step | B=256 tok/s | B=256 ms/step |
|---|---:|---:|---:|---:|
| `fused` | 7,081.684472 | 14.120934 | 9,632.707758 | 26.576120 |
| `incre` (`npu_incre_flash_attention`) | 7,423.376040 | 13.470960 | 10,529.534872 | 24.312565 |
| `sdpa` (default) | 8,142.960026 | 12.280547 | 12,125.841624 | 21.111937 |
| `eager` | 7,920.127553 | 12.626059 | 12,031.767974 | 21.277006 |

The profile below used one non-graph decode step after one non-graph warmup step. Category values are NPU-event milliseconds; wall time includes host dispatch and unattributed work. These measurements are separate from the NPUGraph throughput table. Full per-layer event intervals are in the JSON report.

| Profile category | FP32 B=100 ms | Native BF16 B=100 ms | FP32 B=256 ms | Native BF16 B=256 ms |
|---|---:|---:|---:|---:|
| Prelude | 0.548940 | 1.017660 | 0.550960 | 1.031700 |
| QKV projection | 0.859160 | 3.042420 | 0.838180 | 0.794140 |
| Decode QKV post | 11.445880 | 3.737600 | 22.468620 | 2.604220 |
| KV-cache write | 6.697580 | 7.098760 | 18.107700 | 13.210660 |
| Attention | 3.480360 | 2.091560 | 5.889240 | 3.312080 |
| Output projection/head/gate | 1.096080 | 1.865960 | 1.271300 | 1.351240 |
| MLP | 2.170220 | 5.298840 | 2.838100 | 1.947840 |
| LM head | 0.157240 | 0.165060 | 0.213700 | 0.150020 |
| **NPU-event total** | **26.455460** | **24.317860** | **52.177800** | **24.401900** |
| Wall time | 27.582842 | 25.606128 | 53.375969 | 25.533664 |
| Host/unattributed | 1.127382 | 1.288268 | 1.198169 | 1.131764 |

At B=256, native BF16 reduced decode QKV post-processing from **22.468620 ms to 2.604220 ms**. Its largest remaining event category was KV-cache writes at **13.210660 ms (54.137833%)**; FP32's largest was decode QKV post-processing at **22.468620 ms (43.061647%)**.


## PR #6: device-resident RoPE position and fused KV-cache scatter

All PR #6 measurements ran synchronously in `tile-acc-910:cann9.2.0-beta.2` on physical Die 0 through `/dev/davinci0`, with `ASCEND_RT_VISIBLE_DEVICES` unset. The verified shared object was 1,029,512 bytes with SHA-256 `5ef3ba8559362043a704548208ea9739e6aac747abe8b1c322ae955f9a4d5ce3`. All six KV-cache fusion cases passed exact Q, raw-history, V0, K-cache, and V-cache checks at step positions 0, 7, and 15 in both layer modes. Native BF16 matched 32/32 greedy tokens; FP32 also matched 32/32 with `max_logit_diff = 0.0000743865966796875`.

Native BF16 decode used one warmup, `cap=96`, 96 generated tokens per prompt, and 95 graph replays. Stochastic rollout used seed `20261216`, `temperature=0.8`, and `top_p=0.95`.

| Batch | Greedy tok/s | Greedy ms/step | Stochastic tok/s | Stochastic end-to-end tok/s | Stochastic ms/step |
|---:|---:|---:|---:|---:|---:|
| 16 | 4,184.786997 | 3.823373 | 3,665.857893 | 3,300.192979 | 4.364599 |
| 100 | 14,994.309145 | 6.669197 | 12,912.164357 | 11,909.750928 | 7.744635 |
| 256 | 28,081.593335 | 9.116292 | 23,321.871890 | 21,567.757199 | 10.976820 |
| 512 | 39,542.320932 | 12.948152 | 31,785.290445 | 29,309.383310 | 16.108080 |

Full fusion, parity, rollout, and timing diagnostics are in `docs/ascendc_pr6_kvfusion_bench.json` (`status: passed`, `verified: true`).

## PR #7: fused head-gate and residual RMSNorm

PR #7 added native BF16 `head_gate` and `residual_rms_norm` kernels to the PR #6 graph path. Head-gate parity was exact (`max_abs_diff = 0.0`); residual RMSNorm had exact residual sums and `norm_max_abs_diff = 0.001953125`. Native BF16 matched 32/32 greedy tokens with `max_logit_diff = 0.9491188526153564`; its acceptance gate is exact greedy tokens.

All PR #7 measurements ran synchronously on physical Die 0 with `ASCEND_RT_VISIBLE_DEVICES` unset. The verified shared object was 1,047,832 bytes with SHA-256 `1e1b651becbce9a8c503246dea6e5f6db734e2d2cfbb1618718d1394461e79ee`.

| Batch | Greedy tok/s | Greedy ms/step | Stochastic tok/s | Stochastic end-to-end tok/s | Stochastic ms/step |
|---:|---:|---:|---:|---:|---:|
| 16 | 5,238.158468 | 3.054509 | 4,459.953921 | 3,965.070291 | 3.587481 |
| 100 | 17,404.894479 | 5.745510 | 14,607.117430 | 13,226.953813 | 6.845978 |
| 256 | 31,347.917196 | 8.166412 | 25,537.088688 | 23,376.798366 | 10.024635 |
| 512 | 41,547.862263 | 12.323137 | 32,989.526738 | 30,189.356973 | 15.520077 |
| 1,024 | 49,607.243241 | 20.642147 | 38,196.598370 | 33,422.521210 | 26.808670 |

The best greedy result was **23.914961×** the 2,074.318390 tok/s baseline. Full diagnostics are in `docs/ascendc_pr7_decode_bench.json` (`status: passed`, `verified: true`).

## PR #8: native BF16 decode freeze and packed training

### Decode freeze

The PR #8 decode freeze used the PR #7 artifact and passed native-fusion, KV-cache, 32/32 greedy-token, graph-parity, and EOS early-stop gates. At B=1,024, greedy decode reached **50,051.232022 tok/s**, **24.129002×** baseline, exceeding the 50,000 tok/s target (`throughput_target_met: true`).

| Batch | Greedy tok/s | Greedy ms/step | Stochastic tok/s | Stochastic end-to-end tok/s | Stochastic ms/step |
|---:|---:|---:|---:|---:|---:|
| 1,024 | 50,051.232022 | 20.459037 | 38,406.251068 | 28,564.730724 | 26.662326 |

The frozen decode artifact is 1,047,832 bytes with SHA-256 `1e1b651becbce9a8c503246dea6e5f6db734e2d2cfbb1618718d1394461e79ee`; see `docs/ascendc_pr8_decode_bench.json` (`status: passed`, `verified: true`).

### PR #8c: native BF16 packed forward/backward

The packed BF16 forward now keeps its two cross-tile history rows in a dedicated two-row FP32 `prefixBuffer`, separate from output tiles and scratch storage. The rebuilt training shared object is 1,120,488 bytes with SHA-256 `c1595669c6e567457344fd7bb465d798b8c5ad4b2d16afe2d6392788432ea43a`. All PR #8c checks ran synchronously on physical Die 0 through `/dev/davinci0`, with `ASCEND_RT_VISIBLE_DEVICES` unset.

The isolated B=2, T=16 test compared native BF16 I/O against explicit FP32 computation followed by BF16 rounding. Row 3 was exact in both layer modes, as was the V0 state. All six gradients passed in both modes: 12/12 were finite, the worst individual cosine was **0.999995768070221**, and the largest individual absolute difference was **0.015625** for BF16 `d_raw`.

| Layer mode | Output max abs diff | V0 max abs diff | Row-3 max abs diff | Global gradient cosine | Six gradients finite |
|---|---:|---:|---:|---:|---:|
| Layer 0 | 0.000030517578125 | 0.0 | 0.0 | 0.9999958872795105 | 6/6 |
| Residual layer | 0.000030517578125 | 0.0 | 0.0 | 0.9999958872795105 | 6/6 |

| Gradient | Worst max abs diff across modes | Worst cosine across modes |
|---|---:|---:|
| `d_raw` | 0.015625 | 0.999995768070221 |
| `d_canon_w` | 0.0005432963371276855 | 1.0 |
| `d_q_norm_w` | 0.00000095367431640625 | 0.9999998807907104 |
| `d_k_norm_w` | 0.00000095367431640625 | 0.9999999403953552 |
| `d_value_mix` | 0.00000008940696716308594 | 1.0 |
| `d_v0` | 0.0009765625 | 0.9999995231628418 |

Real `base` + `en_sft0` parity used B=4, T=2048, 6,668 target tokens, and all 31 layers. Eager loss was **1.4242438077926636**, native loss was **1.4248621463775635**, absolute loss difference was **0.0006183385848999023** (`< 1e-3`), global gradient cosine was **0.9998396039009094** (`>= 0.9998`), global maximum absolute gradient difference was **0.0028420835733413696**, and **343/343 gradient tensors were finite**.

Each sweep used 2 warmups followed by 10 measured optimizer steps. Throughput counts real non-padding tokens; memory is peak allocated HBM reported by Torch-NPU.

| Micro | Real tokens | Assistant tokens | tok/s | Assistant tok/s | ms/step | Peak HBM GiB | Speedup vs eager micro=4 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 81,846 | 67,409 | 34,201.191300 | 28,168.366253 | 239.307454 | 12.430863 | 1.072934× |
| 6 | 122,805 | 101,579 | 39,320.546754 | 32,524.260566 | 312.317631 | 17.023256 | 1.233535× |
| 8 | 163,715 | 136,763 | 40,182.902431 | 33,567.689492 | 407.424527 | 21.468571 | 1.260588× |
| 10 | 204,683 | 170,064 | 37,832.871377 | 31,434.019620 | 541.018941 | 26.291242 | 1.186864× |
| 12 | 245,643 | 204,628 | 38,573.178124 | 32,132.616411 | 636.823337 | 31.324954 | 1.210089× |

The eager micro=4 reference is **31,876.323362 tok/s / 18.488290 GiB**. At micro=8, PR #5a recorded **40,199.677642 tok/s / 22.938643 GiB**; PR #8c preserved throughput within **0.041730%** and reduced peak HBM by **1.470071 GiB**. Micro=10 and micro=12 also completed with finite losses and gradients; micro=8 remained the throughput optimum. Full raw summaries, all 343 per-module parity entries, row-level isolated diagnostics, artifact hashes, references, and gates are in `docs/ascendc_pr8_train_bf16.json` (`status: passed`, `verified: true`).


## PR #9a: Chunked CE and fused training verification

PR #9a adds Chunked Linear Cross-Entropy and native BF16 `head_gate` training forward/backward to the PR #8c packed QKV path. The backward kernel converts each of the eight gate gradients from FP32 to BF16 through aligned scalar UB casts, then writes two rows with one 16-element (32-byte) aligned copy. Padded output storage handles the final odd row without scalar GM write races or stale UB values.

All builds and measurements ran synchronously in `tile-acc-910:cann9.2.0-beta.2` with `--entrypoint /bin/bash` on physical Die 0 through `/dev/davinci0`, with `ASCEND_RT_VISIBLE_DEVICES` unset. The verified shared object is **1,135,952 bytes** with SHA-256 `d9ecee1b514e6e1001a6c4785ba95d2ba91b03ecf77917c84a871265bf611a84`.

The isolated 257-row `head_gate` test passed every row: output, `d_attention`, and `d_gate` maximum absolute differences were all **0.0**, both gradient cosines were **1.0**, and **257/257 rows passed with 0 stale-UB rows**. Chunked CE used 1,027 rows, vocabulary 36,864, chunk 256, and 966 valid targets. Native loss was **10.514538764953613** versus **10.514537811279297**, an absolute difference of **0.00000095367431640625**; `d_hidden` cosine was **0.9999999403953552** and `d_weight` cosine was **0.9999989867210388**. Both packed QKV layer modes passed with output maximum absolute difference **0.000030517578125**, state difference **0.0**, worst gradient cosine **0.999995768070221**, and all **12/12** gradient checks finite.

Real `base` + `en_sft0` parity used B=4, T=2048, chunk 256, 6,668 target tokens, and all 31 layers. Eager loss was **1.4242435693740845**, Ascend C loss was **1.4246827363967896**, and absolute loss difference was **0.0004391670227050781** (`< 1e-3`). Global gradient cosine was **0.9998317956924438** (`>= 0.9998`), global maximum absolute gradient difference was **0.002842456102371216**, and **343/343 gradient tensors were finite**.

Each sweep configuration used 2 warmups followed by 10 measured optimizer steps. Throughput counts real non-padding tokens; memory is peak allocated HBM reported by Torch-NPU. The eager reference is **31,876.323362 tok/s / 18.488290 GiB at micro=4**.

| Micro | Real tokens | Assistant tokens | tok/s | Assistant tok/s | ms/step | Peak HBM GiB | Speedup vs eager micro=4 | Speedup vs PR #8 same micro |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 81,846 | 67,409 | 37,249.482382 | 30,678.962416 | 219.723859 | 9.214124 | 1.168563× | 1.089128× |
| 6 | 122,805 | 101,579 | 40,529.889662 | 33,524.576866 | 302.998604 | 13.026315 | 1.271473× | 1.030756× |
| 8 | 163,715 | 136,763 | 41,514.427332 | 34,680.008706 | 394.356879 | 16.329537 | 1.302359× | 1.033137× |
| 12 | 245,643 | 204,628 | 43,417.173139 | 36,167.809809 | 565.773822 | 22.921662 | 1.362051× | 1.125579× |
| 16 | 327,509 | 270,370 | 43,595.593629 | 35,989.669443 | 751.243355 | 29.683698 | 1.367648× | — |

At micro=8, PR #9a improved throughput by **3.313660%** over PR #8's **40,182.902431 tok/s** and reduced peak HBM by **5.139034 GiB (23.937475%)** from **21.468571 GiB**. It used **2.158752 GiB less HBM** than the eager micro=4 reference while delivering **1.302359×** its throughput. Micro=16 completed successfully and was the throughput optimum: **43,595.593629 tok/s**, **1.367648×** eager micro=4 and **1.084929×** PR #8 micro=8. All five sweep configurations had finite losses and gradient norms, and real/assistant token counts matched PR #8 at micro=4, 6, 8, and 12.

The micro=8 profile below covers one optimizer step after two warmups. Category values and intervals are NPU-event milliseconds; wall time was **0.39369642292149365 s**, with loss **1.520229458808899**, gradient norm **1.480730652809143**, and **16.271942 GiB** peak HBM.

| Profile category | Forward ms | Backward ms | Total ms |
|---|---:|---:|---:|
| QKV projection | 3.643900 | 8.917480 | 12.561380 |
| Packed QKV post | 42.495780 | 90.924259 | 133.420040 |
| TND attention | 15.637360 | 28.061160 | 43.698520 |
| Head gate + output projection | 11.374920 | 32.820640 | 44.195560 |
| MLP | 13.875140 | 45.823320 | 59.698460 |
| LM head + Chunked CE | 9.554520 | 40.376701 | 49.931221 |

| Interval | NPU-event ms |
|---|---:|
| Step | 392.710693 |
| Forward | 109.231644 |
| Backward | 261.143066 |
| Gradient clipping | 4.393060 |
| AdamW | 14.435580 |

Full row-level isolated diagnostics, all 343 per-module parity entries, raw sweep summaries, comparisons, artifact/source hashes, and acceptance gates are in `docs/ascendc_pr9_train_fused.json` (`status: passed`, `verified: true`).


## PR #9b: GRPO rollout and multi-shard verification

PR #9b assembled the completed Die 0 rollout artifacts synchronously in `tile-acc-910:cann9.2.0-beta.2` with `--entrypoint /bin/bash`, `/dev/davinci0`, and `ASCEND_RT_VISIBLE_DEVICES` unset. The report is `docs/ascendc_pr9b_rollout_r5a.json` (`status: passed`, `verified: true`). FP32 acceptance passed for both checkpoints: `base` matched **32/32** greedy tokens with `max_logit_diff = 5.054473876953125e-05`, and R5a matched **32/32** with `max_logit_diff = 6.008148193359375e-05`. BF16 token matching and logit differences are recorded explicitly as informational observations in the report.

All rollouts used native BF16 with FP32 prefill, seed `20261216`, `temperature=0.8`, `top_p=0.95`, and EOS IDs `0` and `36801`. Throughput columns use decode time, generation time including prefill, and total wall time respectively.

| Run | Prompts | Completions | Generated tokens | Wall seconds | Decode tok/s | End-to-end tok/s | Wall tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v2_bench_64` | 64 | 512 | 11,849 | 7.650765430065803 | 4,821.088080600889 | 3,578.0209477348685 | 1,548.7339284297059 |
| `ext_strict_64` | 64 | 512 | 37,277 | 13.077898795017973 | 4,401.910539243434 | 3,879.9474687054694 | 2,850.381440036887 |
| `multi_shard_64` | 128 across 2 shards | 1,024 | 42,388 | 12.366396256024018 | 7,183.1458235685795 | 5,343.074867239827 | 3,427.6760280386147 |
| `multi_shard` | 200 across 2 shards | 1,600 | 69,200 | 13.869910505018197 | 8,451.244238023226 | 6,646.136871482828 | 4,989.217484493726 |

`v2_bench_64` had **512/512** finite behavior log-probabilities, **512/512** nonempty outputs, **512** EOS finishes, and **2** early-stop batches. `ext_strict_64` had **512/512** finite, **512/512** nonempty, **502** EOS finishes, and **0** early-stop batches. `multi_shard_64` had **1,024/1,024** finite, **1,024/1,024** nonempty, **906** EOS finishes, and **2** early-stop batches; its wall speedups were **2.213211685440383×** over the single v2 shard and **1.2025323979075084×** over the single extended-strict shard. The full multi-shard text audit had **1,600/1,600** finite, **1,600/1,600** nonempty, **1,599** English outputs without replacement characters, **1** output with replacement characters, **1,433** EOS finishes, and **2** early-stop batches. The multi-shard runs used one model weight load.

## PR #10: trainable N-gram backward

PR #10 replaces the trainable N-gram `grad_table.index_add_` path with Ascend C binary search followed by `F.embedding(selected, ngram.table)`. The training kernel writes each selected `int64` row with an 8-byte `DataCopyPad` operation, and the embedding gather supplies table-gradient autograd. This eliminated the CANN `507035` (`InplaceScatterAdd`) failure in the completed trainable benchmark. The shared object is **1,135,952 bytes** with SHA-256 `67f59f678fd86cf4c9fbf4f2af9607eacd5860c7251659871e0f0ea6982942aa`.

The isolated odd-tail check ran synchronously on physical Die 0 through `/dev/davinci0` with `ASCEND_RT_VISIBLE_DEVICES` unset. Every case had zero out-of-bounds selected rows, zero selected-row mismatches, finite outputs, and exact **0.0** maximum absolute difference for the inference lookup, native training output, and trainable embedding gather.

| Rows | Out-of-bounds selected rows | Selected mismatches | Inference max abs diff | Native output max abs diff | Train gather max abs diff |
|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 0 | 0.0 | 0.0 | 0.0 |
| 3 | 0 | 0 | 0.0 | 0.0 | 0.0 |
| 17 | 0 | 0 | 0.0 | 0.0 | 0.0 |
| 257 | 0 | 0 | 0.0 | 0.0 | 0.0 |

Trainable real-data parity used B=8, T=2048, 11,173 target tokens, all 31 layers, and `ngram_lr_scale=0.1`. Eager loss was **2.2718117237091064**, Ascend C loss was **2.272002935409546**, and absolute loss difference was **0.00019121170043945312** (`< 0.001`). Global gradient cosine was **0.9999672770500183** (`>= 0.9998`), global maximum absolute gradient difference was **0.0035416483879089355**, and **344/344** gradient tensors were finite in both implementations. All **344/344** per-module checks passed. The N-gram table gradient cosine was **0.9999874234199524** (`>= 0.9999`) with maximum absolute difference **0.0011511743068695068**.

The completed benchmark used 12 consecutive optimizer steps: 2 warmups followed by 10 measured steps. It used learning rate **0.00002**, N-gram table learning rate **0.000002**, and `ngram_lr_scale=0.1`. All **10/10** measured step records were finite and all **10/10** had nonzero N-gram table updates; the measured maximum table change ranged from **0.0000018589198589324951** to **0.0000020042061805725098**. The benchmark log contains **0** CANN `507035` errors and **0** `InplaceScatterAdd` errors.

| Micro | Real tokens | Assistant tokens | tok/s | Assistant tok/s | ms/step | Peak HBM GiB | Last loss | Last gradient norm |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 160,089 | 111,058 | 43,094.760644849644 | 29,895.982407883814 | 371.4813531958498 | 16.399160385131836 | 2.140456199645996 | 1.974854826927185 |

The measured interval was **3.714813531958498 seconds**. Full parity accounting, benchmark step records, odd-tail diagnostics, source hashes, and acceptance gates are in `docs/ascendc_pr10_ngram_bwd.json` (`status: passed`, `verified: true`). The report reuses the completed parity and benchmark artifacts; the 12-step benchmark was not rerun during final assembly.

## Track A: live 6-die HCCL DDP train verification

Track A's live six-die HCCL DDP comparison is recorded in `/mnt/data1/mzy/haidass2_en_chat_v2/docs/m10_ascendc_6die_train_bench.json`. It used physical dies **2, 3, 4, 5, 6, 7**, world size **6**, and **5 warmup steps plus 30 timed steps** for each backend. Both runs passed. HBM is rank-zero peak allocated memory.

| Backend | Micro | Real tokens | Assistant tokens | Seconds | tok/s | tok/s/die | Assistant tok/s | ms/step | Peak HBM GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager | 4 | 1,437,301 | 988,137 | 7.993972808937542 | 179,798.08467612587 | 29,966.34744602098 | 123,610.25282638292 | 266.46576029791805 | 17.800854206085205 |
| Ascend C native BF16 | 8 | 2,877,345 | 1,979,441 | 11.394777448032983 | 252,514.36573662088 | 42,085.727622770144 | 173,714.75739894333 | 379.8259149344328 | 16.1176495552063 |

Ascend C delivered **1.4044330126846478×** throughput, a **40.44330126846478%** increase over eager, while reducing peak HBM by **1.6832046508789062 GiB (9.455752130723615%)**. The native result is **252,514.36573662088 tok/s = 42,085.727622770144 tok/s/die** at **16.1176495552063 GiB**, versus eager **179,798.08467612587 tok/s** at **17.800854206085205 GiB**.

## PR #11: zero-copy TND `packed_qkv_post` + 2× BF16 backward tile + `NpuFusedAdamW`

PR #11 upgrades `PackedQkvForwardKernel` and `PackedQkvBackwardTiledKernel` to write/read three separate contiguous `[B*T, 8, 64]` TND tensors `(Q, K, V)` directly (eliminating 186 `.unbind(2).contiguous()` copies per step), doubles the BF16 backward tile (`TILE_ROWS = 4`), and enables `torch_npu.optim.NpuFusedAdamW` (`--fused-adamw`). The final shared object is **1,141,704 bytes** with SHA-256 `cab8aa6baf433fba329a4a6e430b6f8c759ec740efb03840d042ee05fdeade93`. All 11/11 acceptance gates passed on physical Die 0 (`docs/ascendc_pr11_packed_qkv_opt.json`, `status: passed`, `verified: true`, `0` CANN `507035` errors, `0` `extra-info/` directories):

- **FP32 kernel & 5× stress parity**: `0/5` failures, `max_abs_diff = 1.430511e-6`, `v0_diff = 0.0`, `grad_cosine = 1.0`, `max_grad_diff = 5.722046e-5`.
- **Real-data trainable N-gram parity (`micro=8`, `ngram_lr_scale=0.1`)**: eager loss `1.492292` vs Ascend C `1.492487` (`abs_diff = 1.944e-4`), **`global_grad_cosine = 0.999885`**, **`ngram_table_grad_cosine = 0.999905`**, **344/344** finite gradients.
- **NPU hardware event profile (`micro=8` vs PR #9a)**: `packed_qkv_post` backward **`90.92 ms → 83.44 ms` (`-7.48 ms / -8.23%`)**, `adamw` **`14.44 ms → 11.22 ms` (`-3.21 ms / -22.24%`)**, total step **`392.71 ms → 385.15 ms`**.
- **1-die trainable-N-gram end-to-end throughput (`ngram_lr_scale=0.1`, `--use-ascendc --fused-adamw`, 2 warmup + 10 measured steps)**:

| Micro | Tokens/sec (PR #11) | Assistant tok/s | ms/step | Peak HBM GiB | vs Eager `micro=4` (`31,876 tok/s`) |
|---:|---:|---:|---:|---:|---:|
| 4 | **37,959.27** | 31,263.55 | 215.62 | **9.94** | **+19.1%** (`-46.2%` HBM) |
| 8 | **42,505.53** | 35,507.95 | 385.16 | **17.02** | **+33.3%** (`-7.9%` HBM) |
| 16 | **44,748.80** | 36,941.68 | 731.88 | **30.40** | **+40.4% (`1.404×` single-die!)** |

- **Live Track A 6-die full production training (Mission #11, 134.8M tokens)**: Stage 11A (`93.50M` tokens, trainable N-gram `0.1× LR`, 970 steps) sustained **`249,147.5 tok/s`** (`95.0%` AICore, `0` crashes) and Stage 11B (`41.30M` tokens, 432 steps) sustained **`247,491.3 tok/s`** on Dies 2–7.

## PR #12: chunked fused GRPO LogProb/KL/LUFFY policy loss & multi-die GRPO rollout launcher

PR #12 adds two GRPO acceleration components verified on physical Die 0 (`docs/ascendc_pr12_grpo_engine.json`, `status: passed`, `verified: true`, `0` `extra-info/` directories):

1. **Chunked Fused GRPO Policy Loss (`haidass_ascend/kernels/grpo_loss.py`)** — computes student `logp`, PPO/GRPO clipped surrogate, Schulman K3 KL (`kl_beta=0.05`), and optional LUFFY teacher NLL (`teacher_weight=0.15`, zero KL on teacher tokens) without materializing `[N, 36864]` FP32 logits:
   - **Parity**: `N = 8,192` (`loss_abs_diff = 2.38e-7`, `kl_abs_diff = 2.33e-10`, `grad_hidden_cos = 1.0`, `grad_weight_cos = 1.0`) and `N = 16,384` (`loss_abs_diff = 3.58e-7`, `kl_abs_diff = 6.98e-10`, `grad_hidden_cos = 0.99999994`, `grad_weight_cos = 1.0`), `0` non-finite.
   - **Peak HBM savings (`chunk_size=256`)**: `N = 4,096` (`1.77 → 0.33 GiB`, **`-81.2%`**), `N = 8,192` (`3.46 → 0.35 GiB`, **`-89.95%`**), `N = 16,384` (`6.85 → 0.38 GiB`, **`-94.46%` / `-6.47 GiB` saved!**).
2. **Multi-Die GRPO Rollout Launcher (`haidass_ascend/infer/multi_die_rollout.py`)** — deterministic sharded wrapper around `rollout_cli.py`, live-verified on `v2-grpo-r7-iter3` (`128 × 8 = 1,024` stochastic completions, `79,829` generated tokens, `cap=128`, `--fp32-prefill`, `temp=0.8, top_p=0.95`):
   - **Validation**: `1,024/1,024` finite behavior logprobs, `1,024/1,024` non-empty, `1,024/1,024` zero replacement chars, `884/1,024` EOS-finished, exact deterministic ordering.
   - **Throughput (Die 0)**: **`6,405.2 tok/s` decode** (`12.46s`), **`2,841.9 tok/s` end-to-end generation** (`28.09s`), `1,500.6 tok/s` cold wall (projected 6-die: **`38,431 tok/s` decode / `17,052 tok/s` e2e** = **`3.79×`** faster than Track A's `4,500 tok/s` eager rollout).

## PR #13: shared-prefix GRPO prefill broadcast + GRPO loss chunk tuning

PR #13 reuses one FP32 prefill for each group of eight identical prompts and broadcasts its logits, K/V caches, raw N-gram history, `v0`, and positions. Die 0 verification passed with **32/32 exact greedy sequences (1,024/1,024 tokens)**, exact seeded stochastic sequences (`temp=0.8`, `top_p=0.95`), and **0.0 maximum logit/logprob difference with 0 mismatched state elements**. The `128 × 8 = 1,024` rollout on `v2-grpo-r7-iter3` passed all output checks: **1,024/1,024** finite behavior logprobs, non-empty outputs, zero replacement characters, and exact deterministic ordering. Full measurements and source SHA-256s are in `docs/ascendc_pr13_shared_prefill.json` (`status: passed`, `verified: true`).

- **Prefill**: `15.626517882221378s → 2.0149036269867793s` (**7.7554666500800895×**, below the `4.0s` gate), with only `128` prefills instead of `1,024`; fixed-tile padding required no change.
- **Generation**: `28.089731436106376s → 15.594494529999793s`; end-to-end throughput `2,841.9282036063996 → 5,112.252907372757 tok/s` (**1.7988677197704437×**). Decode was `12.463213553884998s → 13.579590903013013s` (`6,405.169874916885 → 5,870.795414191101 tok/s`).
- **Projected 6-die throughput**: `35,224.772485146605 tok/s` decode and `30,673.517444236546 tok/s` end-to-end, respectively **7.827727218921468×** and **6.816337209830343×** Track A's `4,500 tok/s` eager rollout.

The `chunked_grpo_policy_loss` forward+backward sweep used FP32 hidden size 512 and vocabulary 36,864, one warmup plus three measured iterations, with naive full-logit FP32 parity at every point. Maximum loss difference was `3.5762786865234375e-07`; minimum hidden/weight gradient cosines were `0.9999999403953552` / `0.9999998807907104`.

| Chunk | N=8,192: tok/s / peak GiB / HBM saved | N=16,384: tok/s / peak GiB / HBM saved |
|---:|---:|---:|
| 256 | 100,838.007906 / 0.433783 / 87.770606% | 103,416.856572 / 0.480826 / 93.085095% |
| 512 | 137,146.115087 / 0.609569 / 82.814773% | 139,364.300775 / 0.656612 / 90.557062% |
| **1,024** | **138,128.477794 / 0.961141 / 72.903107%** | **141,269.712012 / 1.008184 / 85.500997%** |
| 2,048 | 140,600.111080 / 1.664285 / 53.079775% | 141,453.195742 / 1.711328 / 75.388865% |
| 4,096 | 142,756.645873 / 3.070573 / 13.433111% | 143,984.236417 / 3.117616 / 55.164603% |

The production default is now **`chunk_size=1024`**, the fastest `N=16,384` candidate retaining **>80%** HBM savings in the final clean sweep. An omitted-argument check at `N=8,192` passed with loss difference `0.0` and hidden/weight gradient cosines `1.0` / `1.0`. Cleanup verified **0** `extra-info/`, **0** `docs/.multi-die-*`, and **0** JSONL files under `docs/`.


## PR #14: shared static ACLGraph rollout decode + throttled EOS synchronization

PR #14 keeps the exact `sort_sum` sampler and FP32 shared-prefix prefill broadcast, rounds the rollout-wide cache capacity to 128 (`638 → 640` for this workload), supports `--max-cache-len`, reuses one static graph for subsequent equal-shaped batches, and checks EOS on the host every eight decode steps while retaining exact on-device EOS/PAD masking. All verification ran synchronously on physical Die 0 with `ASCEND_RT_VISIBLE_DEVICES` unset. The report is `docs/ascendc_pr14_rollout_decode_opt.json` (`status: passed`, `verified: true`).

- **Parity**: 32/32 greedy sequences and 1,024/1,024 tokens matched, initial-logits maximum absolute difference was **0.0**, and shared-prefix stochastic logprobs matched exactly. The `cache_capacity=1024` compatibility run reproduced all PR #13 sequences with **0.0** maximum behavior-logprob difference. The faster 640 layout changes stochastic sequences, so it is reported separately rather than as PR #13-token-identical.
- **Cold four-batch `128 × 8 = 1,024` progression** (decode seconds / generation seconds / valid decode tok/s / end-to-end tok/s):

| Version | Decode s | Generation s | Decode tok/s | End-to-end tok/s |
|---|---:|---:|---:|---:|
| PR #12 | 12.463214 | 28.089731 | 6,405.169875 | 2,841.928204 |
| PR #13 | 13.579591 | 15.594495 | 5,870.795414 | 5,112.252907 |
| PR #14, 640 | **9.910840** | **12.205770** | **8,054.917263** | **6,540.431535** |
| PR #14, PR #13-exact 1024 | 12.585515 | 15.103876 | 6,334.504397 | 5,278.313909 |

- **Steady state, batches 1–3** (valid decode / end-to-end / executed tok/s):

| Version | ms/step | Decode tok/s | End-to-end tok/s | Executed tok/s | Captures | EOS host syncs |
|---|---:|---:|---:|---:|---:|---:|
| PR #12 | 21.630156 | 7,159.179451 | 2,901.228966 | 11,835.328548 | 0 | 384 |
| PR #13 | 21.649952 | 7,152.633216 | 6,478.432497 | 11,824.506519 | 0 | 384 |
| PR #14, 640 | **17.831900** | **8,706.891406** | **7,643.342729** | **14,356.294076** | **0** | **51** |
| PR #14, PR #13-exact 1024 | 22.311494 | 6,940.555845 | 6,287.357954 | 11,473.906932 | 0 | 51 |

The 640 run used 17 host synchronizations per 128-step batch instead of 128, captured once only on batch 0, and sustained **17.845179 / 17.836908 / 17.813614 ms/step** on batches 1/2/3. Both full runs passed **1,024/1,024** finite-logprob, non-empty-output, zero-replacement-character, token/logprob-length, and deterministic-ordering checks. Projected six-die 640 throughput is **48,329.503577 tok/s decode / 39,242.589209 tok/s end-to-end** for the cold four-batch aggregate, or **52,241.348438 / 45,860.056376 tok/s** in steady state (86,137.764456 executed tok/s). Cleanup verified **0** `extra-info/`, **0** `docs/.multi-die-*`, and **0** JSONL files under `docs/`.

## PR #15: fused residual + RMSNorm training forward/backward

PR #15 fuses residual addition, RMSNorm, inverse-RMS caching, residual/update gradients, and N-gram-safe weight-gradient reduction. Verification ran synchronously on physical Die 0 with `ASCEND_RT_VISIBLE_DEVICES` unset. The shared object is **1,194,696 bytes**, SHA-256 `3ee83222cf8cb00c797e1502d3adadc56e9b03f46006ee6510caf60accda5363`; the complete report is `docs/ascendc_pr15_residual_rms_train.json` (`status: passed`, `verified: true`).

- **Isolated parity and 5× stress**: every `N=16,384` / odd-tail `N=257`, BF16/FP32 case had **0/5 failures** (**0/20 total**); minimum `d_sum_cosine = 0.9999999403953552`, minimum `d_weight_cosine = 0.9999998807907104`, and repeat maximum absolute difference `0.0`. Across **62 calls**, eager NPU-event time was **20.739940643310547 ms** versus fused **13.943120002746582 ms**: **6.796820640563965 ms / 32.77164943457159% reduction, 1.4874677001435184×**.
- **Real-data trainable-N-gram parity (`micro=8`, `ngram_lr_scale=0.1`)**: eager loss `1.4922919273376465` vs Ascend C `1.4921988248825073` (`abs_diff = 9.310245513916016e-05`), `global_grad_cosine = 0.9998812675476074`, `ngram_table_grad_cosine = 0.9998946785926819`, **344/344 finite gradients**, and **0 CANN `507035` errors**.
- **NPU hardware-event profile (`micro=8`)**: total step **385.1507873535156 ms → 376.2618408203125 ms** (**8.888946533203125 ms / 2.307913374468657% reduction**). Fused `residual_rms_norm` measured **6.633279986679554 ms forward + 10.741839960217476 ms backward = 17.37511994689703 ms**.
- **1-die end-to-end training vs PR #11** (`ngram_lr_scale=0.1`, `--use-ascendc --fused-adamw`, 2 warmup + 10 measured steps):

| Micro | PR #11 tok/s | PR #15 tok/s | Throughput change | PR #15 ms/step | Peak HBM GiB |
|---:|---:|---:|---:|---:|---:|
| 4 | 37959.2669367734 | **39189.55406446243** | **3.241071883022%** | 208.84646930499002 | 9.718475818634033 |
| 8 | 42505.52579401727 | **43495.35726100199** | **2.328712440310631%** | 376.3964944984764 | 16.569178104400635 |
| 16 | 44748.80327610713 | **45546.989635808735** | **1.7837043703195155%** | 719.0574011998251 | 29.475749969482422 |

Cleanup verified **0** `extra-info/` directories, **0** `docs/.multi-die-*` paths, and **0** JSONL files under `docs/`.

## PR #16: memory-safe chunked cross-entropy and fused gradient clipping

PR #16 selects the common memory-safe default `ce_chunk=2048` (`micro=8` **17.93768072128296 GiB <= 18 GiB**, `micro=16` **30.329891681671143 GiB <= 32 GiB**) and `grad_clip=fused`. Chunk 4096 was excluded at micro 8 (**18.378029823303223 GiB**). Isolated fused clipping measured **4.722736024856568 ms** versus foreach **5.947122049331665 ms**, a **1.2243860244750975 ms / 20.58787451003622%** reduction, with exact gradient and scaled-gradient parity. Verification ran synchronously on physical Die 0 with `ASCEND_RT_VISIBLE_DEVICES` unset; the complete report is `docs/ascendc_pr16_train_polish.json` (`status: passed`, `verified: true`).

- **Real-data trainable-N-gram parity (`micro=8`, `ngram_lr_scale=0.1`)**: eager loss `1.492292046546936` vs Ascend C `1.4921990633010864` (`abs_diff = 9.298324584960938e-05`), `global_grad_cosine = 0.9998810291290283`, `ngram_table_grad_cosine = 0.9999027848243713`, **344/344 finite gradients**, and **0 CANN `507035` errors**.
- **NPU hardware-event profile vs PR #15 (`micro=8`)**: `lm_head_CrossEntropy` **49.57568168640137 ms → 33.106261253356934 ms** (**16.469420433044434 ms / 33.220764440969866% reduction**); `grad_clip` **4.363180160522461 ms → 4.744880199432373 ms**; total step **376.2618408203125 ms → 360.3466491699219 ms** (**4.22981815421221% reduction**).
- **1-die end-to-end training vs PR #15** (`ngram_lr_scale=0.1`, `--use-ascendc --fused-adamw`, 2 warmup + 10 measured steps):

| Micro | PR #15 tok/s | PR #16 tok/s | Throughput change | PR #16 ms/step | Peak HBM GiB |
|---:|---:|---:|---:|---:|---:|
| 4 | 39189.55406446243 | **40362.26421749154** | **2.9924049431645336%** | 202.7785149984993 | 11.086227893829346 |
| 8 | 43495.35726100199 | **45511.661880464126** | **4.635677797432318%** | 359.72098850179464 | 17.93768072128296 |
| 16 | 45546.989635808735 | **47742.897650149214** | **4.821192425446425%** | 685.9847560990602 | 30.329891681671143 |

Cleanup verified **0** `extra-info/` directories, **0** `docs/.multi-die-*` paths, **0** JSONL files under `docs/`, and **0** CANN `507035` errors across all PR #16 logs.

## PR #17 — UB-Safe Multi-Row Sliding-Window `packed_qkv_post` Forward & Backward Optimization

- **Target**: Reduce `packed_qkv_post` (`125.96 ms/step`, `35.0%` of PR #16 step) with compile-time checked UB budgets (`<= 160 KiB`) and zero `row % 8 == 0` / determinism regressions.
- **Verification (Die 0, synchronous)**:
  - Unit + edge-case lengths `[1, 7, 16, 31, 64, 257, 2048]` + doc boundaries + layer 0/1: `0` edge failures; 20-iteration determinism stress test: `0/20` failures, `max_abs_diff = 0.0`.
  - Real-data trainable N-gram parity (`micro=8, T=2048`): `loss_abs_diff = 9.322166e-05`, `global_grad_cosine = 0.999882`, `0` CANN `507035` errors.
- **End-to-End Benchmarks vs PR #16 (`T=2048`, `ce_chunk=2048`, `grad_clip=fused`)**:
  - `micro=4`: `40,362.3 → 41459.2 tok/s` (`+2.72%`, `11.10 GiB`)
  - `micro=8`: `45,511.7 → 46982.9 tok/s` (`+3.23%`, `17.99 GiB`)
  - `micro=16`: `47,742.9 → 49361.3 tok/s` (`+3.39%`, `30.90 GiB`, `+54.9%` vs eager `micro=4`)
- **Micro-8 Hardware Event Profile (`packed_qkv_post`)**:
  - Backward: `83.36 → 72.98 ms` (`-12.46%`)
  - Total `packed_qkv_post`: `125.96 → 115.27 ms` (`-8.48%`), step `360.35 → 349.30 ms`.
- **Report**: `docs/ascendc_pr17_packed_qkv_v2.json`.

## PR #18 — Two-Row Vectorized `head_gate` Backward and 51K Single-Die Training

- **Optimization**: `haidass_head_gate_bwd_bf16_kernel` processes two rows per tile with vector gate loads, shared FP32 math, one aligned 16-element BF16 gate-gradient cast per pair, and zero-padded odd-tail output. Per-head reduction order is preserved. Compile-time UB usage is **19,520 bytes <= 160 KiB**.
- **Artifact**: `haidass_ascend_c.cpython-312-aarch64-linux-gnu.so`, **1,186,920 bytes**, SHA-256 `a92e7b26052372aa484e69dc0d1e72572614d33cffe13a8f5e1c0049277e5908`.
- **Verification (Die 0, synchronous)**:
  - `head_gate` lengths `[1, 2, 7, 16, 31, 64, 257, 2048]`: output, `d_attention`, and `d_gate` maximum absolute differences all **0.0**. Packed-QKV FP32/BF16 layer 0/1 edge cases: **0 failures**. Combined 20-iteration determinism: **0/20 failures**, `max_abs_diff = 0.0`.
  - Real-data trainable N-gram parity (`micro=8, T=2048`): `loss_abs_diff = 9.334087e-05 < 2e-4`, `global_grad_cosine = 0.9998816 >= 0.9998`, **344/344 finite gradients**, trainable-table cosine `0.9999026`, and **0 CANN `507035` errors**.
- **End-to-End Benchmarks vs PR #17** (`T=2048`, `ce_chunk=2048`, `grad_clip=fused`, 2 warmup + 10 measured steps):
  - `micro=4`: `41,459.2 → 42,720.2 tok/s` (**+3.04%**, `191.59 ms/step`, `11.10 GiB`)
  - `micro=8`: `46,982.9 → 48,542.7 tok/s` (**+3.32%**, `337.26 ms/step`, `17.99 GiB`)
  - `micro=16`: `49,361.3 → 51,192.2 tok/s` (**+3.71%**, `639.76 ms/step`, `30.90 GiB`), passing both **50,000** and **51,000 tok/s** targets.
- **Micro-8 Hardware Event Profile**: `head_gate_o_proj` backward `32.97 → 21.01 ms` (**-36.27%**), total `43.30 → 31.34 ms` (**-27.62%**), and full step `349.30 → 337.56 ms` (**-3.36%**).
- **Report**: `docs/ascendc_pr18_head_gate_50k.json` (`status: passed`, `verified: true`). Cleanup verified **0** `export_only_prof_dir`, **0** `__pycache__`, **0** `extra-info/`, **0** `docs/.multi-die-*`, and **0** JSONL files under `docs/`.

## PR #19 — Wider-Tile Vectorized `head_gate` Fwd+Bwd and `packed_qkv_post` Forward

- **Optimization**: `head_gate` forward uses 32-row tiles with vector gate loads/casts and in-place FP32 gating (**133,632 bytes UB**); backward uses 22-row tiles, two FP32 tile buffers, vector gate loads, and paired BF16 gradient casts (**161,472 bytes UB**). `packed_qkv_post` forward uses one 9-row output group, single-buffer queues, 512-wide RMS square multiplies, and post-compute raw-input staging reuse (**159,424 bytes BF16 UB**). All budgets have compile-time `<= 160 KiB` assertions and per-head reduction order is preserved.
- **Artifact**: `haidass_ascend_c.cpython-312-aarch64-linux-gnu.so`, **1,182,800 bytes**, SHA-256 `f9181692d113ecbf6aedb30eceab43d0a4bbc89f74c3e903cdbf76519b9473a9`.
- **Verification (physical Die 0 only, synchronous, port 29519)**:
  - `head_gate` lengths `[1, 2, 7, 16, 31, 64, 257, 2048]`: output, `d_attention`, and `d_gate` maximum absolute differences all **0.0**. Packed-QKV FP32/BF16 layer 0/1 edge cases: **0 failures**. Combined 20-iteration determinism: **20/20 exact**, `max_abs_diff = 0.0`.
  - Real-data trainable N-gram parity (`micro=8, T=2048`): `loss_abs_diff = 9.3102455e-05 < 2e-4`, `global_grad_cosine = 0.9998823 >= 0.9998`, **344/344 finite gradients**, and **0 CANN `507035` errors** across final build, kernel, parity, and benchmark logs.
- **End-to-End Benchmarks vs PR #18** (`T=2048`, `ce_chunk=2048`, `grad_clip=fused`, 2 warmup + 10 measured steps):
  - `micro=4`: `42,720.2 → 44,125.2 tok/s` (**+3.29%**, `185.49 ms/step`)
  - `micro=8`: `48,542.7 → 50,342.2 tok/s` (**+3.71%**, `325.20 ms/step`)
  - `micro=16`: `51,192.2 → 53,228.0 tok/s` (**+3.98%**, `615.29 ms/step`), passing the **53,000 tok/s** target.
- **Micro-8 Hardware Event Profile**: `head_gate_o_proj` forward `10.32 → 5.17 ms` (**-49.91%**), backward `21.01 → 18.13 ms` (**-13.72%**), and `packed_qkv_post` forward `42.30 → 38.99 ms` (**-7.83%**). Full step: `337.56 → 326.05 ms` (**-3.41%**).
- **Report**: `docs/ascendc_pr19_vector_fwd_bwd.json` (`status: passed`, `verified: true`). Cleanup verified **0** `export_only_prof_dir`, **0** `__pycache__`, **0** `extra-info/`, **0** `docs/.multi-die-*`, and **0** JSONL files under `docs/`.


## PR #20 — Six-Row BF16 `packed_qkv_post` Backward with Cached History Rows

- **Optimization**: `haidass_packed_qkv_post_bwd_bf16_kernel` uses six-row BF16 tiles while FP32 retains four-row tiles. A single-buffered output queue frees UB for two FP32 history-row buffers, eliminating the second previous-row cast or GM load for each lag. BF16 uses **163,488 bytes UB** with **352 bytes headroom**; FP32 uses **159,008 bytes**. Both have compile-time `<= 160 KiB` assertions and preserve per-head reduction order.
- **Artifact**: `haidass_ascend_c.cpython-312-aarch64-linux-gnu.so`, **1,182,800 bytes**, SHA-256 `76265f9026c8e7d4d5dc8b0efc0f3db672b6fd4bdf7f73659912d72c4b04b9ba`.
- **Verification (physical Die 0 only, synchronous, port 29520)**:
  - Head-gate and packed-QKV FP32/BF16 edge cases at lengths `[1, 2, 7, 16, 31, 64, 257, 2048]`: **0 failures** across document boundaries and layer 0/1. Combined determinism: **20/20 exact**, `max_abs_diff = 0.0`.
  - Real-data trainable N-gram parity (`micro=8, T=2048`): `loss_abs_diff = 9.334087e-05 < 2e-4`, `global_grad_cosine = 0.9998819 >= 0.9998`, trainable-table cosine `0.9999098`, **344/344 finite gradients**, and **0 CANN `507035` errors**.
- **End-to-End Benchmarks vs PR #19** (`T=2048`, `ce_chunk=2048`, `grad_clip=fused`, 2 warmup + 10 measured steps):
  - `micro=4`: `44,125.2 → 44,160.8 tok/s` (**+0.08%**, `185.34 ms/step`, `11.10 GiB`)
  - `micro=8`: `50,342.2 → 50,806.4 tok/s` (**+0.92%**, `322.23 ms/step`, `17.99 GiB`)
  - `micro=16`: `53,228.0 → 53,596.5 tok/s` (**+0.69%**, `611.06 ms/step`, `30.90 GiB`); the **55,000 tok/s** stretch target was not reached.
- **Micro-8 Hardware Event Profile**: `packed_qkv_post` backward `72.89 → 69.85 ms` (**-4.17%**) and total `111.88 → 108.77 ms` (**-2.78%**); full step `326.05 → 323.87 ms` (**-0.67%**). Isolated packed backward improved `2.2693 → 2.1660 ms/layer` (**-4.56%**).
- **MLP Diagnosis**: Native-operator probing found contiguous intermediates. Across 31 layers, backward sub-costs were approximately **13.41 ms gate/up projection**, **12.45 ms down projection**, and **9.00 ms SwiGLU derivative**. The 3.3× forward/backward ratio is dominated by the two backward projection GEMMs and SwiGLU derivative; no cast, chunk-copy, or layout-copy hotspot was observed.
- **Report**: `docs/ascendc_pr20_bwd_accel.json` (`status: passed`, `verified: true`). Cleanup verified **0** `export_only_prof_dir`, **0** `__pycache__`, **0** `extra-info/`, **0** `docs/.multi-die-*`, **0** JSONL files under `docs/`, and **0** `/tmp/haidass-pr20-*` directories.


## PR #21 — Mid-Training `micro=24/32` Scaling and Native N-gram Transplantation

- **Training modes**: `train_ddp.py` now accepts `ngram_lr_scale=1.0` and `--lm-loss-all-tokens`. Full-token mode supervises every causally predictable non-pad token while masking document starts. All runs used physical Die 0 only, `ASCEND_RT_VISIBLE_DEVICES=0`, `127.0.0.1:29521`, synchronous foreground execution, `--use-ascendc --fused-adamw`, `T=2048`, and 2 warmup + 10 measured steps.
- **Assistant-span throughput / peak allocated HBM**:

| Micro | `ngram_lr_scale=1.0`, CE 2048 | `ngram_lr_scale=0.1`, CE 2048 |
|---:|---:|---:|
| 16 | **53,664.3647 tok/s / 30.9047 GiB** | 53,610.3771 tok/s / 30.9047 GiB |
| 24 | **54,977.2644 tok/s / 43.7526 GiB** | 54,927.0115 tok/s / 43.7526 GiB |
| 32 | **55,826.3119 tok/s / 56.1846 GiB** | 55,880.9302 tok/s / 56.1846 GiB |

  `micro=32`, LR 1.0 with `ce_chunk=1024` measured **55,764.2792 tok/s / 55.6924 GiB**, saving **0.4922 GiB** versus CE 2048. Full-token `micro=32`, CE 1024 measured **54,482.2646 tok/s / 56.3979 GiB**.
- **Full-token eager/native parity (`micro=8`)**: eager loss **1.7140893936**, Ascend C loss **1.7138392925**, absolute difference **2.5010108948e-4**, global gradient cosine **0.9999121428**, trainable-table gradient cosine **0.9999112487**, all **344/344** gradients finite.
- **Transplant engine**: `haidass_ascend/tools/transplant_ngram.py` supports uint16/int32 `.npy`/`.npz` shards and JSONL + `tokenizer.json`, exact config-sized frequency tables, 70/30 Chinese/English quotas, `zero` / `embed_mean` / `gaussian` initialization, retained-key row copying, OOV preservation/zeroing, atomic safetensors output, and importable structural/NPU verification. The 402,700-token synthetic gate produced exactly **210,938 bigrams + 23,437 trigrams**, rows **1..234,375**, **343/343** bit-exact backbone tensors, **35/35** bit-exact retained rows, and Chinese bigram hit rate **0.0% → 100.0%**. Ascend C lookup versus PyTorch `HaidassNGram.forward` had **`max_abs_diff = 0.0`**.
- **Five-step transplanted-checkpoint smoke**: trainable table at LR scale 1.0, full-token loss, **0 NaN/Inf**, finite saved table, maximum table update **5.3225085e-5**, and **0 CANN `507035` errors** across PR #21 logs. The reusable synthetic + hardware gate is `haidass_ascend/bench/bench_pr21_transplant.py`; complete measurements are in `docs/ascendc_pr21_midtrain_transplant.json`.
