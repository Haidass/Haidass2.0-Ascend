# Haidass2.0-Ascend

Single-node multi-NPU training, rollout, and teacher-serving optimization library for **Haidass 2.0** on **Huawei Ascend** (tested on **Atlas 800T A3**, 8× dual-die Ascend 910 / 16 logical dies, 1 TiB HBM, HCCS_SW + SIO interconnect).

This repository maintains **two complementary optimization tracks** that power our end-to-end post-training and mid-training pipelines on Ascend:

1. **Track 1 — Haidass 2.0 (146M) Training, Mid-Training & Rollout Optimization (`haidass_ascend/`, `csrc/haidass/`)**: Native Ascend C (`dav-2201`) forward/backward kernels, `ACLGraph` static decode, 16-die HCCL DDP mid-training (`~869K–894K tok/s` across 16 dies), N-gram table transplantation (`0.0` diff), and fused chunked GRPO loss.
2. **Track 2 — Teacher LLM (`Qwen3.8-27B` / `Qwen3.5` GDN) `vllm-ascend` Serving & Ascend C Optimization (`teacher_ascend/`, `csrc/teacher_gdn/`)**: Drop-in `AsyncLLM` file-queue / HTTP teacher server with `FULL_DECODE_ONLY` ACLGraph + `W8A8 TP1` + precision-fixed Ascend C `gdn_decode_prepare` + lossless transposed conv-weight cache — **live-verified `2,422.59 tok/s`** across all 16 dies (**`3.136×`** over the `772.55 tok/s` `8×TP2 BF16 eager` baseline and **`+10.23%`** over stock `16×TP1 W8A8` `2,197.74 tok/s`), plus a compiled custom Ascend C `swiglu_dynamic_quant` kernel bypassing CANN 9.0's `8,192` width limit.

---

## Repository Structure

```text
Haidass2.0-Ascend/
├── csrc/
│   ├── haidass/        # Track 1: Haidass 2.0 Ascend C kernels (N-gram, packed/decode QKV, head_gate, residual RMSNorm)
│   └── teacher_gdn/    # Track 2: Experimental Ascend C GDN decode-prepare kernel (BF16 + FP32)
├── haidass_ascend/     # Track 1 Python package (kept at repo root for zero-breakage imports)
│   ├── train/          # 16-die HCCL DDP, TND packing, full-token causal LM & SFT/GRPO training
│   ├── infer/          # Batched KV-cache, ACLGraph static decode, multi-die shared-prefix GRPO rollout
│   ├── kernels/        # Native Ascend C adapters, chunked CE, fused GRPO/KL loss, N-gram ops
│   ├── tools/          # Cross-lingual N-gram table transplantation (transplant_ngram.py)
│   └── bench/          # Numerical parity gates and throughput/HBM harnesses
├── teacher_ascend/     # Track 2 Python package (Qwen3.8-27B / GDN serving & profiling)
│   ├── serve/          # teacher_fast.py (drop-in AsyncLLM file-queue + HTTP server with ACLGraph & W8A8)
│   ├── kernels/        # Python loader for experimental gdn_decode_prepare_ext*.so
│   └── bench/          # Teacher replay benchmark, W8A8 quality audit, NPU trace analyzers, GDN microbench
├── scripts/            # Unified build & launch entrypoints for both tracks
│   ├── build_ascendc.sh          # Build haidass_ascend_c*.so from csrc/haidass/
│   ├── build_teacher_gdn.sh      # Build gdn_decode_prepare_ext*.so from csrc/teacher_gdn/
│   ├── build_teacher_gdn_cpu.sh  # CPU-only ccec compile check (dav-c310-vec)
│   ├── serve_teacher_fast.sh     # Launch wrapper for teacher_ascend/serve/teacher_fast.py
│   ├── launch_ddp.sh             # Multi-die torchrun HCCL DDP launcher
│   └── run_when_idle.sh          # Die-aware benchmark runner
└── docs/
    ├── haidass/        # Track 1 audit (ASCEND_AUDIT.md) + PR #1–#21 verified benchmark JSONs
    └── teacher/        # Track 2 audit, CANN ABI check, Phase 2 report, live 16×TP1 report, JSON evidence
```

---

## Track 1: Haidass 2.0 (146M) Training, Mid-Training & Rollout Optimization

### Architecture Optimization Targets
- **Parameters**: `145,952,188` trainable parameters + `468,750` int64 N-gram lookup buffers (`146.4M` total)
- **Backbone**: 31 layers, `hidden_size=512`, `intermediate_size=1664`, 8 attention heads (`head_dim=64`), `max_position_embeddings=2048`
- **Custom Primitives**: Layer-2 `HaidassNGram` (`210,938` bigrams + `23,437` trigrams -> `234,376 × 64` table), causal 3-tap depthwise QKV conv (`canon`), QK-Norm + partial RoPE (`0.5`), `head_gate`, first-layer `value_residual`, and `eos_resets_context=True`.

### 1.1 Native Ascend C Kernel & Training Benchmarks (`Ascend910_9382` / `dav-2201` · CANN `9.2.0-beta.2`)

All Track 1 kernels live in `csrc/haidass/` and compile via `bash scripts/build_ascendc.sh` into `haidass_ascend_c*.so`.
Evidence: [Audit](docs/haidass/ASCEND_AUDIT.md) · [PR #1 JSON](docs/haidass/ascendc_pr1_bench.json) · [PR #10 Trainable N-gram](docs/haidass/ascendc_pr10_ngram_bwd.json) · [PR #19 Wide-Tile](docs/haidass/ascendc_pr19_vector_fwd_bwd.json) · [PR #20 6-Row Bwd](docs/haidass/ascendc_pr20_bwd_accel.json) · [PR #21 Mid-Train & Transplant](docs/haidass/ascendc_pr21_midtrain_transplant.json)

| Kernel / Workload | Shape | PyTorch Eager | Native Ascend C (PR #11–#21) | Speedup / Savings | Parity Gate |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`haidass_ngram_lookup_ascendc`** (binary search + gather) | `B=256`, `210.9K` bigrams + `23.4K` trigrams | `414.31 µs` | **`25.93 µs`** | **`15.98×`** | `max_abs_diff = 0.0` (bit-exact) |
| **`haidass_packed_qkv_post_ascendc`** (packed fwd micro) | `B=2, T=32` | `613.09 µs` | **`78.52 µs`** | **`7.81×`** | `max_abs_diff = 4.77e-7`, `v0_diff = 0.0` |
| **`haidass_decode_qkv_post_ascendc`** (decode QKV micro) | `B=4, T=1` | `610.32 µs` | **`122.75 µs`** | **`4.97×`** | `max_abs_diff = 7.15e-7`, `v0_diff = 0.0` |
| **`haidass_residual_rms_norm_train`** (62-call fwd+bwd) | `N=16,384, D=512` (PR #15) | `20.74 ms` | **`13.94 ms`** | **`1.487×` (`-32.8%`)** | `d_sum_cos = 1.0`, `d_w_cos = 1.0` |
| **PR #20 1-Die Trainable N-gram (`micro=4 / 8 / 16`, `T=2048`)** | `ce_chunk=2048` + fused `grad_clip` (`--use-ascendc --fused-adamw`) | `31,876` / `36,732` tok/s | **`44,161` / `50,806` / `53,597 tok/s`** | **`+38.5%` to `+68.1%` vs eager `m=4`** | `loss_diff = 9.33e-5`, `ngram_grad_cos = 0.999910` |
| **PR #21 1-Die Mid-Training Scale (`micro=24 / 32`, `T=2048`)** | Trainable N-gram (`43.75` / `56.18 GiB` on 64 GiB die) | — (OOM) | **`54,977` / `55,881 tok/s`** | **`+75.3%` (`1.753×`) vs eager `m=4`** | Live 16-die 40B WSD run sustained **`~869K tok/s`** |
| **PR #21 Full-Token Causal LM + `transplant_ngram.py`** | All-token loss (`micro=32`, `ce_chunk=1024`) + 234K transplant | — | **`54,482 tok/s`** · lookup diff **`0.0`** | **40B mid-train in ~12.8h on 16 dies** | `global_grad_cos = 0.999912`, `344/344` finite |
| **Live 6-Die HCCL DDP SFT Production (`T=2048`)** | `eager m=4` vs `ascendc m=8` | `179,798 tok/s` (`17.80 GiB`) | **`252,514 tok/s`** (**`16.12 GiB`**) | **`1.404×` (`+40.4%`) · `-9.5%` HBM** | 203M+ tokens trained live at `95%` AICore |

### 1.2 Single-Die `ACLGraph` + Native Ascend C Decode & GRPO Engine

Evidence: [PR #8 Decode](docs/haidass/ascendc_pr8_decode_bench.json) · [PR #12 GRPO](docs/haidass/ascendc_pr12_grpo_engine.json) · [PR #13 Shared Prefill](docs/haidass/ascendc_pr13_shared_prefill.json) · [PR #14 Single-Graph Decode](docs/haidass/ascendc_pr14_rollout_decode_opt.json)

- **Exact parity**: All modes match **32/32 exact greedy tokens** against official `modeling_haidass.py` (`max_logit_diff = 5.05e-5` FP32).
- **Fused GRPO Loss (`haidass_ascend/kernels/grpo_loss.py`)**: Chunked LogProb + Schulman K3 KL + teacher-gated loss (`chunk_size=1024`: **`141.3K tok/s`**, **`-85.5%` peak HBM** `6.95 → 1.01 GiB`, `0.0` loss diff, `grad_cos = 1.0`).
- **Multi-Die Shared-Prefix Rollout (`haidass_ascend/infer/multi_die_rollout.py`)**: Runs FP32 prefill once per unique prompt (`7.76×` prefill speedup `15.63 s → 2.01 s`, `0.0` diff) and reuses one 128-aligned ACLGraph (`0` recaptures; `8,707 tok/s` decode / `7,643 tok/s` e2e on 1 die).

| Mode & Batch Size (`cap=96`) | Greedy (`tok/s` · `ms/step`) | Stochastic GRPO (`tok/s` · `e2e`) | Speedup vs Eager Baseline (`2,074 tok/s`) |
| :--- | :---: | :---: | :---: |
| FP32 `B = 100` (strict `<1e-3`) | `3,858.3` · `25.92 ms` | `3,733.2` · `3,608 e2e` | `1.86×` |
| Native BF16 PR #7 `B = 100` | **`17,404.9`** · **`5.75 ms`** | **`14,607.1`** · `13,227 e2e` | **`8.39×`** |
| Native BF16 PR #7 `B = 256` | **`31,347.9`** · **`8.17 ms`** | **`25,537.1`** · `23,377 e2e` | **`15.11×`** |
| Native BF16 PR #7 `B = 512` | **`41,547.9`** · **`12.32 ms`** | **`32,989.5`** · `30,189 e2e` | **`20.03×`** |
| **Native BF16 PR #8 `B = 1024`** | **`50,051.2`** · **`20.46 ms`** | **`38,406.3`** · `28,565 e2e` | **`24.13×`** |

---

## Track 2: Teacher LLM (`Qwen3.8-27B` / GDN) `vllm-ascend` Serving & Ascend C Optimization

Built to remove the synthetic-data throughput bottleneck of our `Qwen3.8-27B` (hybrid Gated DeltaNet + full attention) teacher fleet on `vLLM 0.22.1` / `vllm-ascend 0.22.1rc1` / CANN `9.0.0`.

Evidence: [Phase 1b Audit](docs/teacher/TEACHER_OPT_AUDIT.md) · [CANN ABI Check](docs/teacher/CANN_ABI_CHECK.md) · [Phase 2 Verified Report](docs/teacher/PHASE2_BENCH_REPORT.md) · [Phase 3 Report](docs/teacher/PHASE3_OPT_REPORT.md) · [Phase 4 Live Rollout & SwiGLU Audit](docs/teacher/PHASE4_OPT_REPORT.md) · [Phases 5 & 6: Ascend C SwiGLU Amdahl Boundary & Built-In MTP `k=1` (+53.5% Long-Output)](docs/teacher/PHASE5_6_OPT_REPORT.md) · [Live 16×TP1 Production Report](docs/teacher/LIVE_16XTP1_PRODUCTION.md) · [GDN Patch Plan](docs/teacher/gdn_patch_plan.md)

### 2.1 Serving Optimization Results (`Qwen3.8-27B`, Atlas 800T A3)

| Configuration | Workload Scope | Per-Replica `tok/s` | Per-Die `tok/s` | 16-Die Total `tok/s` | Speedup vs Baseline | Parity / Quality Gate |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Previous Prod (`8×TP2 BF16 Eager`)** | Live 15-min prod (`772.55` wall) | `99.93` active / `96.57` wall | `48.28` wall | **`772.55` (measured)** | `1.00×` | Reference (`43.84%` AICore) |
| **`baseline_static` BF16 TP2 Eager** | Isolated 160-req bench (median of 3) | `109.75` | `54.88` | `878.00` (proj.) | `1.00×` | `160/160` exact reference |
| **`FULL_DECODE_ONLY` ACLGraph (BF16 TP2)** | Isolated bench / `teacher_fast.py` smoke | `146.42` / `155.09` | `73.21` / `77.55` | `1,171.4` / `1,240.7` (proj.) | `1.33×` / `1.61×` | `137/160` exact (`96.69%` pos.); launch `-78.2%` |
| **`W8A8 TP2` + `FULL_DECODE_ONLY` ACLGraph** | Isolated bench / `teacher_fast.py` smoke | `183.10` / `179.38` | `91.55` / `89.69` | `1,464.8` / `1,435.0` (proj.) | `1.67×` / `1.86×` | `16/16` natural ZH, `0/16` garble; best p50/p95 (`17.9/20.2 s`) |
| **`W8A8 TP1` + `FULL_DECODE_ONLY` ACLGraph** | Isolated warm median / `teacher_fast.py` smoke | `115.21` / `116.21` | `115.21` / `116.21` | `1,843.3` / `1,859.3` (proj.) | `2.10×` / `2.41×` | `16/16` natural ZH, `0/16` garble; `0%` HCCL AllReduce |
| **`W8A8 TP1` + ACLGraph + Ascend C `gdn_decode_prepare`** | Isolated 160-req bench / `teacher_fast.py` smoke (Die 0) | `133.22` / `133.27` | `133.22` / `133.27` | `2,131.5` (proj.) | `2.43×` (`+15.63%` vs W8A8 TP1) | Captures & replays in ACLGraph; `96/96` kernel gate PASS; `p50/p95 -9.6%` |
| **`W8A8 TP1` + ACLGraph + `gdn_decode_prepare` + Conv Weight Cache (Phase 3)** | **Isolated 160-req bench (Die 0, 2 warm passes)** | **`134.99`** | **`134.99`** | **`2,159.8` (proj.)** | **`2.46×` (`+17.17%` vs W8A8 TP1)** | **`160/160` (`3,840/3,840`) exact parity vs prepare; `p50/p95 19.77/27.50 s`** |
| **LIVE PROD (`16×TP1 W8A8` stock `teacher_fast.py`)** | Live 15-min prod (`54,216` reqs, `1.98M` tok) | `137.36` wall | `137.36` wall | `2,197.74` (measured) | `2.845×` live wall | `97.8%` mean AICore across all 16 dies |
| **LIVE PROD (`16×TP1 W8A8` + `gdn_decode_prepare` + Conv Weight Cache, Phase 4)** | **Live 15-min prod (`63,150` reqs, `2.18M` tok)** | **`151.41` wall** | **`151.41` wall** | **`2,422.59` (measured)** | **`3.136×` live wall (`+10.23%` vs `16×W8A8`)** | **`16/16` active, `0` fallback; Die-0 steady-state canary `+12.07%` (`128.57 → 144.08 tok/s`), `93.14%` valid turns** |
| **Long-Output (`96×96` tok): `W8A8 TP1` + `USE_GDN_OPT=1` + Built-In MTP `k=1` (Phase 6)** | **Isolated Die 0 (`96` reqs × `96` tok vs `193.73 tok/s` no-MTP)** | **`297.33` med (`312.22` warm)** | **`297.33` med** | `4,757.3` (proj.) | **`+53.48%` med (`+85.3%` cold / `+32.8%` warm)** | **`77.09%` draft accept (`1.77 tok/step`), `16/16` fluent ZH, `0` fallback, `0` OOM** (short-turn `~35 tok` live canary `-7.69%`: `133.00 vs 144.08` -> keep `k=0` for short turns) |

Key architectural finding from real NPU profiling (`docs/teacher/profile_analysis.json` & `docs/teacher/host_profile_comparison.json`):
- `FULL_DECODE_ONLY` ACLGraph cuts host `launch` calls by **`78.16%`** (`56,656 → 12,372`) and `aclrtSynchronizeStream` time from **`941.2 ms → 1.29 ms`**.
- Under TP2, cross-die `allreduceAicpuKernel` consumed **`28.95%`** of BF16 eager device time and dominated graph execution; moving `Qwen3.8-27B-w8a8` to **`TP=1`** eliminates `allreduceAicpuKernel` completely and lets `AsyncLLM` overlap concurrent `.req` batches across 16 independent replicas.

### 2.2 Precision-Fixed Ascend C GDN Kernel (`+15.63%` in `W8A8 TP1` ACLGraph) & Rejected Eager Overlays

The native Ascend C `gdn_decode_prepare` kernel (`csrc/teacher_gdn/`, fusing QKV split/rearrange + L2 norm + GDN gating) had an initial `Rsqrt` precision + missing `HardEvent::V_S` sync bug (`1.13e-3` FP32 / `1.95e-3` BF16). After replacing `Rsqrt` with explicit `HardEvent::V_S` sync + `1.0f / sqrt(rstd.GetValue(0))` ([Precision Fix Report](docs/teacher/GDN_PRECISION_FIX_REPORT.md) · [Standalone Gate JSON](docs/teacher/gdn_precision_standalone_gate.json) · [W8A8 ACLGraph Gate JSON](docs/teacher/gdn_precision_w8a8_graph_gate.json)):

- **Strict `96/96` numerical gates PASS** (`dav-2201`, Die 0, batches `1..96`, random + edge + non-contiguous layouts):
  - **FP32 (`< 1e-5` gate)**: `query/key` **`5.96e-8`** (`18,950×` error reduction), `value/beta/seq = 0.0`, `g <= 9.54e-7`.
  - **BF16 (`< 1e-3` gate)**: **`0.0` bit-exact** on `query/key/value/beta` against the production `DeviceOperator` + `l2norm_fwd` reference (`docs/teacher/gdn_precision_micro.json`); `<= 9.77e-4` across all 48 non-contiguous stress cases.
- **Standalone microbenchmark**: **`14.16×–20.67×`** wall speedup (`432.3–636.5 µs → 30.5–31.1 µs` across `B=1..96`).
- **End-to-end `W8A8 TP1 FULL_DECODE_ONLY` ACLGraph**: Captures and replays cleanly inside ACLGraph (`Replaying aclgraph`), lifting 160-request single-die throughput **`115.21 → 133.22 tok/s` (`+15.63%`)** and cutting `p50/p95` latency by **`-9.6%`** (`22.12/30.75 s → 20.00/27.81 s`). Against unpatched `W8A8 TP1`, greedy decode matches `160/160` on tokens `0..2`, `76/160` exact full sequences (`80.44%` token positions), with fluent equivalent Chinese.
- **Phase 3 Lossless Conv-Weight Transpose Cache (`134.99 tok/s`, `160/160` exact)** ([Phase 3 Report](docs/teacher/PHASE3_OPT_REPORT.md) · [Wave 3A Profile JSON](docs/teacher/phase3_wave3a_profile_summary.json) · [Wave 3B E2E JSON](docs/teacher/phase3_wave3b_e2e_summary.json)): Post-fusion NPU profiling revealed `[10240, 4] -> [4, 10240]` static convolution weight re-transposes accounted for `23.87 ms` (`1,152` calls). Caching one contiguous `[4, 10240]` tensor per GDN layer adds **`+1.33%`** (`133.22 → 134.99 tok/s`, **`+17.17%`** over `W8A8 TP1`) with **`160/160` (`100%`) bit-exact token parity** and zero graph fallback. Diagnostic 320-request high-batch runs (`gpu_memory_utilization=0.92`) reached **`156.91 tok/s`** at `max_num_seqs=160` (`+55.67%` vs `100.80 tok/s` at `B=96`), while the custom pre-GDN mega-kernel (`134.57 tok/s`) was honestly rejected because the simpler weight cache beat it in both speed and exactness.
- **Rejected eager-only overlays & Phase 5/6 regime boundaries** ([Phases 5 & 6 Report](docs/teacher/PHASE5_6_OPT_REPORT.md)):
  - The synchronized host-tuple overlay (`107.21 vs 109.75 tok/s`, `-2.32%`) remains rejected.
  - **Phase 5 (`swiglu_dynamic_quant`)**: Custom Ascend C bypassed CANN 9.0's `8,192`-width wall and achieved **`3.01×`** (`B=1`), **`2.76×`** (`B=8`), **`2.60×`** (`B=32`), **`1.35×`** (`B=96`) standalone with clean ACLGraph capture (`custom_op_called: true`, `16/16` fluent ZH, `0` fallback), but measured E2E was flat (`134.66 vs 134.99 tok/s`, `-0.24%`) because `SwiGLU+Quant` is only `~0.13%` of 27B wall time (Amdahl bound -> not rolled out to production).
  - **Phase 6 (Built-in W8A8 MTP `k=1`)**: Delivers **`+53.48%` median (`193.73 → 297.33 tok/s`, warm `312.22 tok/s`)** on long-output (`96` tok/req) workloads (`77.09%` acceptance), while regressing `-7.69%` (`133.00 vs 144.08 wall tok/s`) on short-turn (`~35 tok/turn`) live dialogue synthesis (`k=2/3` OOM at `gpu_memory_utilization=0.82`). Short-turn production remains on `USE_GDN_OPT=1` (`k=0`); enable `MTP k=1` for long-output (`>= 96 tok/turn`) tasks.

---

## Quickstart

### Track 1: Build & Verify Haidass 2.0 Ascend C Kernels (CANN 9.2 container)

```bash
bash scripts/build_ascendc.sh
python3 -m haidass_ascend.bench.bench_ascendc --device npu:0 --checkpoint /path/to/haidass-base
python3 -m haidass_ascend.bench.bench_train_kernel --device npu:0
```

### Track 2: Launch `16×TP1 W8A8` Teacher Replica (`vllm-ascend` container)

```bash
MODEL=/path/to/Qwen3.8-27B-w8a8 \
TP=1 \
DEVICES=0 \
QUANTIZATION=ascend \
GRAPH_MODE=FULL_DECODE_ONLY \
CAPTURE_SIZES=1,2,4,8,16,32,64,96 \
LANGUAGE_MODEL_ONLY=1 \
HCCL_OP_EXPANSION_MODE=AIV \
QUEUE_ROOT=/tmp/teacher_queue_0 \
  bash scripts/serve_teacher_fast.sh
```

### Track 2 (Experimental): Build & Micro-Benchmark Ascend C GDN Kernel

```bash
bash scripts/build_teacher_gdn.sh
python3 teacher_ascend/bench/test_gdn_decode_prepare.py --output /tmp/gdn_standalone.json
```
