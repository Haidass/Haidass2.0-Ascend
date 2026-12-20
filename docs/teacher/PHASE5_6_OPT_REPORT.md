# Track B — Phases 5 & 6 Optimization Report (`Qwen3.8-27B-w8a8` on Atlas 800T A3)

> **Scope**: Two consecutive single-die (`TP=1`, Ascend 910 / 64 GiB HBM) optimization investigations built on top of the Phase 4 live production baseline (`USE_GDN_OPT=1`: precision-fixed `gdn_decode_prepare` + lossless `gdn_weight_cache`, `134.99 tok/s` offline `n=160, max_tokens=24` and `144.08 wall tok/s` live canary / `2,442.12 wall tok/s` 16-die cluster). Every measurement below is backed by raw JSON receipts in `docs/teacher/phase5_*.json` and `docs/teacher/phase6_*.json`.

---

## Executive Summary

| Track | Optimization | Standalone / Regime Result | Production Live `Factory v6` (`~35 tok/turn`) | Decision |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 5** | Custom Ascend C `swiglu_dynamic_quant` (`[B, 34816] BF16 -> INT8 + FP32 scale`) | **`3.01×`** (`B=1`), **`2.76×`** (`B=8`), **`2.60×`** (`B=32`), **`1.35×`** (`B=96`), ACLGraph PASS | E2E `134.66` vs `134.99 tok/s` (**`-0.24%`**); Amdahl bound (`~0.13%` of 27B wall time) | **NO-GO for E2E rollout** (published as standalone kernel & Amdahl case study) |
| **Phase 6** | Built-in W8A8 **MTP (`k=1`)** Speculative Decoding + `gdn_weight_cache` + `FULL_DECODE_ONLY` ACLGraph | **Long-output (`96 × 96` tok)**: **`+53.48%` median** (`193.73 -> 297.33 tok/s`; cold **`+85.3%`**, warm **`+32.8%`** up to **`312.22 tok/s`**), `77.09%` draft acceptance (`1.77 tok/step`), `16/16` fluent Chinese, `0` fallback, `0` OOM | **Short-turn (`~35 tok/turn`, 120s steady-state)**: `133.00` vs `144.08 wall tok/s` (**`-7.69%`**), `92.92%` valid turn rate, `55.68 GiB` HBM | **Regime-dependent**: **GO (`+33%`–`+85%`)** for long-form generation (`>= 96 tok/turn`); **NO-GO** for short-turn `Factory v6` (keep `USE_GDN_OPT=1`, `k=0`) |

---

## Phase 5: Custom Ascend C `swiglu_dynamic_quant` & Amdahl's Law on 27B

### 1. Problem & Kernel Design
CANN 9.0's built-in `torch_npu.npu_swiglu_quant` hard-rejects `Qwen3.8-27B-w8a8`'s `34,816`-wide `gate_up` projection (`RuntimeError: x last dim size should not be larger than 8192, but got 34816`). We authored a custom Ascend C kernel (`csrc/teacher_gdn/swiglu_dynamic_quant/swiglu_dynamic_quant.cpp`) using two-step `FP32 -> FP16 -> INT8 (CAST_RINT)` quantization that handles arbitrary `34,816` width in a single fused kernel.

### 2. Wave 5A Standalone NPU Results (`phase5_swiglu_npu_standalone.json`)

| Batch `B` | Native CANN (`npu_swiglu + npu_dynamic_quant`) | Custom Ascend C `swiglu_dynamic_quant` | Speedup | INT8 Exact Match | Max FP32 Scale Diff | ACLGraph |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | `45.4 µs` | **`15.1 µs`** | **`3.01×`** | `100.00%` (`0` diff) | `0.0` | PASS |
| `8` | `44.8 µs` | **`16.2 µs`** | **`2.76×`** | `100.00%` (`0` diff) | `5.68e-14` | PASS |
| `32` | `44.5 µs` | **`17.1 µs`** | **`2.60×`** | `99.87%` (`max_diff=1`) | `3.73e-9` | PASS |
| `96` | `43.8 µs` | **`32.5 µs`** | **`1.35×`** | `99.84%` (`max_diff=1`) | `7.45e-9` | PASS |

At prefill (`B=509`), native CANN (`64.4 µs`) outperforms our decode-tuned kernel (`150 µs`), so dispatch is restricted to `B <= 96`.

### 3. `torch.compile` Trace-Time Dispatch Pitfall & Fix
Under `vllm-ascend`'s `VLLM_COMPILE` (`compile_range (1, 4096)`), checking `if gate_up.shape[0] <= 96:` in Python evaluates to `False` once at trace time (`B=4096`) and permanently strips the custom op from the compiled graph. Moving the `x.shape[0] <= 96` branch inside an opaque `@torch.library.impl` custom op (`teacher_ascend/kernels/swiglu_dynamic_quant/swiglu_custom_op.py`) fixed tracing cleanly (`custom_op_called: true`, zero graph fallbacks, `4/4` CPU unit tests passing).

### 4. Wave 5B End-to-End Result & Amdahl Breakdown (`phase5_swiglu_e2e_called.json`)
- **Verified execution**: `custom_op_called: true`, `aclgraph_capture_finished: true`, `aclgraph_replayed: true`, `zero_graph_fallback: true`, `160/160` (`100%`) cross-run determinism, `16/16` fluent Chinese (zero garbling).
- **Throughput**: Run 1 `134.27 tok/s`, Run 2 `135.05 tok/s`, median **`134.66 tok/s`** vs baseline `134.99 tok/s` (**`-0.24%`**, within run-to-run noise).
- **Why**: Saving `~11–28 µs` per layer across `64` layers and `~40` decode steps saves `~38 ms` out of `28,430 ms` (`0.13%` of wall time). Over `98%` of wall time is dominated by reading `29 GB` of INT8 weights per decode step and prefill GEMMs. We halted further elementwise fusion work and pivoted to memory-bandwidth amortization via speculative decoding.

---

## Phase 6: Built-In W8A8 MTP Speculative Decoding (`Qwen3.8-27B-w8a8`)

### 1. Discovery & CPU Compatibility Audit (`phase6_mtp_cpu_audit.json`)
Inspecting `/home/models/Qwen3.8-27B-w8a8` revealed `mtp_num_hidden_layers: 1` with all `29` W8A8/float `mtp.layers.0.*` weights already bundled in the checkpoint, and native `Qwen3_5MTP` support already present in `vllm-ascend`.
- `speculative_config = {"method": "mtp", "num_speculative_tokens": k}` works with `mamba_cache_mode="align"` and `enable_prefix_caching=True`.
- Our Phase 3 lossless `gdn_weight_cache` remains active during speculative verification (`gdn.py:463`), while `gdn_decode_prepare` cleanly steps aside whenever `spec_sequence_masks is not None` (zero extra guards required).
- `FULL_DECODE_ONLY` ACLGraph capture works natively using `capture_sizes = [(k + 1) * b for b in B]`.

### 2. Phase 6B Isolated Die-0 Offline Benchmarks (`phase6_*_e2e.json`)

| Arm (`Qwen3.8-27B-w8a8`, `TP=1`, `USE_GDN_OPT=1`) | Workload | Run 1 (Cold) | Run 2 (Warm) | Median E2E | Delta vs Matched Baseline | Draft Accept / Mean Len | ACLGraph & Chinese Quality |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `long-baseline` (`k=0`) | `96` reqs × `96` tok | `152.39 tok/s` (`52.81s`) | `235.07 tok/s` (`33.96s`) | `193.73 tok/s` | `0.00%` | — | `0` fallback, `16/16` PASS |
| **`long-k1` (`MTP k=1`)** | `96` reqs × `96` tok | **`282.44 tok/s`** (`28.35s`) | **`312.22 tok/s`** (`25.86s`) | **`297.33 tok/s`** | **`+53.48%`** (`+85.3%` cold / `+32.8%` warm) | **`77.09%` / `1.77 tok/step`** | **`0` fallback, `16/16` PASS** |
| `short-k1` (`MTP k=1`) | `160` reqs × `24` tok | `49.79 tok/s` (cold JIT) | `134.51 tok/s` (`28.55s`) | `92.15 tok/s` | `-31.74%` (`-0.36%` warm) | `77.09%` / `1.77 tok/step` | `0` fallback, `16/16` PASS |
| `long-k2` / `long-k3` | `96` reqs × `96` tok | OOM (`59.37 / 61.27 GiB`) | — | — | — | — | Blocked at `gpu_memory_utilization=0.82` |

In `long-k1`, Run 2 median request latency fell from `26.13s` to **`15.31s`** (`-41.4%`), and median post-TTFT decode time fell from `19.99s` to **`5.00s`**.

### 3. Wave 6C Live `Factory v6` Short-Turn Canary (`phase6_wave6c_live_canary.json`)
To verify real production impact on our multi-turn Chinese dialogue factory (`~35` output tokens/turn, `cap=30`, `60s` warmup + `120s` steady-state), we ran Config D (`USE_GDN_OPT=1 + USE_MTP_K1=1`) on isolated Die 0 against Wave 4A's Config B (`USE_GDN_OPT=1`, `k=0`):
- **Config B (`k=0`, current 16-die production)**: `144.08 wall tok/s`, `93.14%` valid turn rate, `54.4 GiB` peak HBM.
- **Config D (`k=1` MTP)**: `133.00 wall tok/s` (**`-7.69%`**), `92.92%` valid turn rate, `55.68 GiB` peak HBM, `0` OOM, `0` graph fallback.
- **Takeaway**: Because live `Factory v6` dialogue turns average only `~33–35` tokens, MTP's added prefill work and disabled single-token `gdn_decode_prepare` outweigh 1-step draft savings. Production short-turn synthesis stays on **Config B (`USE_GDN_OPT=1`, `2,442.12 wall tok/s` across 16 dies, `3.16×` vs `8×BF16`)**, while **Config D (`USE_GDN_OPT=1 + MTP k=1`)** is enabled exclusively for long-output (`>= 96 tok/turn`) workloads where it achieves **`+33%`–`+85%` (`+53.5%` median)** real E2E speedup.
