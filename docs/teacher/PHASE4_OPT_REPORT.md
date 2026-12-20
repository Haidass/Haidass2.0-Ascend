# Teacher Acceleration Phase 4 Report

Date: 2026-12-20  
Hardware: Atlas 800T A3 (`16` logical Ascend 910 dies, `64 GiB` HBM/die, CANN `9.0.0`, `vLLM 0.22.1`, `vllm-ascend 0.22.1rc1`)  
Model: `Qwen3.8-27B-w8a8` (`W8A8 TP1 FULL_DECODE_ONLY` ACLGraph)

## Executive Summary

1. **Wave 4A — Live Multi-Turn Synthesis Canary (`+12.07%` PASS, `B=160` REJECTED)**:
   - On isolated physical Die 0 running real `factory6.py` multi-turn synthesis (`60s` pipeline warmup + `120s` steady-state window, identical `3×30=90` offered concurrency), enabling precision-fixed Ascend C `gdn_decode_prepare` + lossless transposed conv-weight cache (`USE_GDN_OPT=1`, Config B) lifted real end-to-end throughput from **`128.57 → 144.08 wall output tok/s` (`+12.07%`)**, with `valid_turn_rate` `92.00% → 93.14%`, identical `54.4 GiB` peak HBM (`85%`), zero graph fallback, and zero OOM.
   - Pushing `max_num_seqs=160` (`5×30=150`, `gpu_memory_utilization=0.90`, Config C) regressed live multi-turn throughput to **`111.75 tok/s` (`-13.08%`)** at `59.52 GiB` (`93%` HBM) due to multi-turn latency inflation and cache pressure, and is **rejected** for production synthesis.
2. **Live 16-Die Production Rollout (`2,422.59 wall output tok/s`, `3.136×` vs original `8×BF16`)**:
   - Config B (`USE_GDN_OPT=1`) was rolled out cleanly to all **`16/16`** dies (`16/16` confirmed `PHASE3_GDN_WEIGHT_CACHE_ACTIVE`, zero fallbacks, `83–100%` AICore across all 16 dies).
   - Over a continuous 15-minute live production window (`11:05–11:20 CST`, `63,150` requests, `2,180,328` output tokens), the 16-die cluster sustained **`2,422.59 wall output tok/s`** (**`151.41 tok/s` per die**):
     - **`+10.23%`** over our previous live `16×TP1 W8A8` production record (`2,197.74 tok/s`, `137.36 tok/s` per die),
     - **`3.136×`** over the original `8×TP2 BF16 eager` production baseline (`772.55 tok/s`).
3. **Wave 4B — Built-In CANN 9.0 Norm/SwiGLU Quant Fusion Audit**:
   - Post-weight-cache NPU profile (`docs/teacher/phase4_wave4b_profile_breakdown.json`) showed the next two largest unfused decode pairs are `AddRmsNormBias + DynamicQuant` (`22.33 ms` decode / `51.58 ms` total) and `SwiGlu + DynamicQuant` (`25.30 ms` decode / `59.93 ms` total).
   - Standalone Die-0 testing (`docs/teacher/phase4_standalone_check.json`) found:
     - **`torch_npu.npu_swiglu_quant`**: Hard-blocked by CANN 9.0's built-in shape constraint (`RuntimeError: x last dim size should not be larger than 8192, but got 34816`).
     - **`torch_npu.npu_add_rms_norm_dynamic_quant`**: Captures cleanly in ACLGraph and keeps residual `x_out` bitwise exact, but fuses RMSNorm in FP32 before INT8 quantization whereas the unfused path rounds through BF16 first (`fp32_scale_max_abs_diff = 6.6e-6..2.86e-4`, ~`5–8%` INT8 1-LSB diffs). Held back from lossless-only rollout pending accuracy-gated E2E benchmarking.
4. **Wave 4C — Custom Ascend C `swiglu_dynamic_quant` (Bypassing CANN's `8,192` Width Wall)**:
   - Implemented in `csrc/teacher_gdn/swiglu_dynamic_quant/` (`[B, 34816] BF16 -> ([B, 17408] INT8, [B] FP32)`) using FP32 → FP16 → INT8 `CAST_RINT` two-step conversion on `dav-2201`, supporting both BF16-intermediate parity mode and higher-accuracy FP32-intermediate mode across `B=1..4096`.
   - Compiled cleanly with zero errors via `bisheng` (`CANN 9.0.0`, CPU-only build) and passed **`14/14` CPU numeric tests** (`docs/teacher/phase4_swiglu_cpu_test_report.json`, `0.0` scale diff, `0` INT8 mismatches). Ready for isolated Die-0 NPU validation and ACLGraph integration in Phase 5.

## Wave 4A — Isolated Die-0 Live `factory6.py` Canary (`120s` Steady State After `60s` Warmup)

Evidence: `docs/teacher/phase4_wave4a_live_canary.json`

| Config | Offered Concurrency | `USE_GDN_OPT` | Wall Output `tok/s` | Delta vs A | `valid_turn_rate` | Peak HBM | Graph Fallback / OOM | Decision |
|---|---|---|---:|---:|---:|---:|---|---|
| **A (Baseline)** | `3×30 = 90` (`max_num_seqs=96`) | `0` | `128.57` | — | `92.00%` | `54.4 GiB` (`85%`) | `0 / 0` | Baseline |
| **B (Lossless GDN Opt)** | `3×30 = 90` (`max_num_seqs=96`) | `1` | **`144.08`** | **`+12.07%`** | **`93.14%`** | **`54.4 GiB` (`85%`)** | **`0 / 0`** | **ACCEPTED (Deployed 16/16)** |
| **C (High-Batch 160)** | `5×30 = 150` (`max_num_seqs=160`) | `1` | `111.75` | `-13.08%` | `93.08%` | `59.5 GiB` (`93%`) | `0 / 0` | **REJECTED** |

## Live 16-Die Production Fleet Comparison (`Qwen3.8-27B`, Atlas 800T A3)

| Production Configuration | Live Measurement Window | Active Dies | Per-Die Wall `tok/s` | 16-Die Wall `tok/s` | Speedup vs `8×BF16` |
|---|---|---:|---:|---:|---:|
| `8×TP2 BF16 Eager` (original) | 15 min live | `16` (`8` replicas) | `48.28` | `772.55` | `1.00×` |
| `16×TP1 W8A8` + `FULL_DECODE_ONLY` ACLGraph | 15 min live (`54,216` reqs) | `16` (`16` replicas) | `137.36` | `2,197.74` | `2.845×` |
| **`16×TP1 W8A8` + ACLGraph + `gdn_decode_prepare` + Conv Weight Cache (`USE_GDN_OPT=1`)** | **15 min live (`63,150` reqs, `2.18M` tok)** | **`16` (`16` replicas)** | **`151.41`** | **`2,422.59`** | **`3.136×` (`+10.23%` vs `16×W8A8`)** |

## Wave 4B & 4C Compact Evidence

- `docs/teacher/phase4_wave4a_live_canary.json`
- `docs/teacher/phase4_wave4b_profile_breakdown.json`
- `docs/teacher/phase4_standalone_check.json`
- `docs/teacher/phase4_swiglu_cpu_test_report.json`
- `teacher_ascend/serve/rollout/{serve_fast_opt.sh, serve_fast.diff, canary_metrics.py}`
- `teacher_ascend/kernels/overlays/w8a8_norm_swiglu_fuse/{norm_quant_fusion_pass.py, sitecustomize.py, standalone_check.py}`
- `csrc/teacher_gdn/swiglu_dynamic_quant/{swiglu_dynamic_quant.cpp, swiglu_launch.cpp, swiglu_launch.h, swiglu_extension.cpp, build_npu.sh, test_swiglu_quant_cpu.py}`
