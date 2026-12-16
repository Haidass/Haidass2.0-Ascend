# Haidass2.0-Ascend

Single-node multi-NPU training and inference optimization library for **Haidass 2.0 (146M)** on **Huawei Ascend** (tested on **Atlas 800T A3**, 8× dual-die Ascend 910 / 16 logical dies, 1 TiB HBM, HCCS_SW + SIO interconnect).

> Built in parallel with the **Haidass-Chat-2.0-146M** post-training program: every verified kernel, graph-capture, and distributed-training speedup in this repository is immediately deployed back into live SFT, Rollout, and Online GRPO workloads.

## Haidass 2.0 Architecture Highlights (Optimization Targets)

- **Parameters**: `145,952,188` trainable parameters + `468,750` int64 N-gram lookup buffers (`146.4M` total)
- **Backbone**: 31 layers, `hidden_size=512`, `intermediate_size=1664`, 8 attention heads (`head_dim=64`), native `max_position_embeddings=2048`
- **Custom Architectural Primitives**:
  1. **Layer-2 N-gram Memory Table (`HaidassNGram`)**: `210,938` bigrams + `23,437` trigrams (`torch.searchsorted` exact lookup -> `234,376 × 64` table)
  2. **Causal 3-Tap Depthwise Conv (`canon`)**: per-layer 2-token causal QKV history with strict document-boundary masking
  3. **QK-Norm + Partial RoPE (`0.5` frac) + Head Sigmoid Gate (`head_gate`) + First-Layer Value Residual (`value_residual`)**
  4. **Document-Boundary Reset (`eos_resets_context=True`)**: clean multi-document packing without cross-document leakage

## Verified Native Ascend C Benchmarks (`Ascend910_9382` / `dav-2201` · CANN `9.2.0-beta.2`)

All kernels below are compiled natively with `ccec`/`bisheng` (`csrc/ascendc/haidass_kernels.cpp`) into `haidass_ascend_c.so` and live-verified on physical Atlas 800T A3 (`npu:0`, FP32 strict parity gates).

### 1. Native Ascend C Kernel & Training Benchmarks ([PR #1 JSON](docs/ascendc_pr1_bench.json) · [PR #8 JSON](docs/ascendc_pr8_train_bf16.json) · [PR #9a Chunked CE + Fused Train JSON](docs/ascendc_pr9_train_fused.json))

| Kernel / Workload | Shape | PyTorch Eager | Native Ascend C (PR #9a Fused) | Speedup / Savings | Parity Gate |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`haidass_ngram_lookup_ascendc`** (binary search + gather) | `B=256`, `210.9K` bigrams + `23.4K` trigrams | `414.31 µs` | **`25.93 µs`** | **`15.98×`** | `max_abs_diff = 0.0` (bit-exact) |
| **`haidass_packed_qkv_post_ascendc`** (packed fwd micro) | `B=2, T=32` | `613.09 µs` | **`78.52 µs`** | **`7.81×`** | `max_abs_diff = 4.77e-7`, `v0_diff = 0.0` |
| **`haidass_decode_qkv_post_ascendc`** (decode QKV micro) | `B=4, T=1` | `610.32 µs` | **`122.75 µs`** | **`4.97×`** | `max_abs_diff = 7.15e-7`, `v0_diff = 0.0` |
| **Packed QKV-Post Fwd+Bwd (multi-row UB tiled, 31 layers)** | `B=4, T=2048` (8-row fwd / 4-row bwd) | `139.63 ms` (`4.504 ms/L`) | **`102.31 ms`** (**`3.300 ms/L`**) | **`1.365×`** | **`grad_cosine = 1.0`**, `max_grad_diff = 1.72e-5` |
| **End-to-End 1-Die Training (`micro=4`, `T=2048`)** | Real `base` + `en_sft0` (31L, Chunked CE + Fused Gate) | `31,955 tok/s` (`18.49 GiB`) | **`37,250 tok/s`** (**`9.21 GiB`**) | **`+16.9%` tok/s · `-50.2%` HBM (`-9.27 GiB`)** | **`global_grad_cos = 0.999832`** (343/343 finite) |
| **End-to-End 1-Die Training (`micro=6`, `T=2048`)** | Real `base` + `en_sft0` (31L) | `36,239 tok/s` (`26.00 GiB`) | **`40,530 tok/s`** (**`13.03 GiB`**) | **`+11.8%` same-B · `-49.9%` HBM (`-12.97 GiB`)** | **`+27.1%` vs baseline `micro=4`** (`5.46 GiB` LESS HBM!) |
| **End-to-End 1-Die Training (`micro=8`, `T=2048`)** | Real `base` + `en_sft0` (31L) | `36,732 tok/s` (`33.76 GiB`) | **`41,514 tok/s`** (**`16.33 GiB`**) | **`+13.0%` same-B · `-51.6%` HBM (`-17.43 GiB`)** | **`+30.2%` vs baseline `micro=4`** (`2.16 GiB` LESS HBM!) |
| **End-to-End 1-Die Training (`micro=16`, `T=2048`)** | Real `base` + `en_sft0` (31L, 4× batch!) | — (OOM/excessive) | **`43,596 tok/s`** (**`29.68 GiB`**) | **`+36.8%` (`1.368×`) vs baseline `micro=4`!** | Still `4.08 GiB` LESS HBM than eager `micro=8` (`676K+` proj 16-die) |

### 2. End-to-End Single-Die `ACLGraph` + Native Ascend C Decode & Production GRPO Rollout ([PR #8 Decode JSON](docs/ascendc_pr8_decode_bench.json) · [PR #7 Rollout CLI JSON](docs/ascendc_pr7_rollout_cli.json))

All modes match **32/32 exact greedy tokens** against official `modeling_haidass.py` (FP32 default `max_logit_diff = 7.44e-5 < 1e-3`; Native BF16 with **fused KV-cache scatter + device-resident `step_pos` RoPE + fused `head_gate` (`0.0` diff) + fused `residual_rms_norm` + in-graph token scatter**). Drop-in production CLI `haidass_ascend/infer/rollout_cli.py` live-verified on `v2-grpo-r3-iter2` (`64×8 = 512` real completions in `2.67s` decode).

| Mode & Batch Size (`cap=96`) | Greedy (`tok/s` · `ms/step`) | Stochastic GRPO (`tok/s` · `e2e`) | Speedup vs Eager Baseline (`2,074 tok/s`) |
| :--- | :---: | :---: | :---: |
| FP32 `B = 100` (strict `<1e-3`) | `3,858.3` · `25.92 ms` | `3,733.2` · `3,608 e2e` | `1.86×` |
| FP32 `B = 256` (strict `<1e-3`) | `4,873.1` · `52.53 ms` | `4,729.9` · `4,596 e2e` | `2.35×` |
| **Native BF16 PR #7 `B = 16`** | **`5,238.2`** · **`3.05 ms`** | **`4,460.0`** · `3,965 e2e` | **`2.53×`** (at 6.25× smaller batch!) |
| **Native BF16 PR #7 `B = 100`** | **`17,404.9`** · **`5.75 ms`** | **`14,607.1`** · `13,227 e2e` | **`8.39×`** |
| **Native BF16 PR #7 `B = 256`** | **`31,347.9`** · **`8.17 ms`** | **`25,537.1`** · `23,377 e2e` | **`15.11×`** |
| **Native BF16 PR #7 `B = 512`** | **`41,547.9`** · **`12.32 ms`** | **`32,989.5`** · `30,189 e2e` | **`20.03×`** |
| **Native BF16 PR #8 `B = 1024`** | **`50,051.2`** · **`20.46 ms`** | **`38,406.3`** · `28,565 e2e` | **`24.13×`** |

> **PR #8 Milestone**: Single-die Ascend 910 decode officially crossed **`50,051 tok/s` (`24.13×` over baseline, `throughput_target_met = true`)** with exact 32/32 greedy parity (`>800,000 tok/s` projected across a 16-die Atlas 800T A3!), while native BF16 packed training cut single-die peak HBM by **`-36.4%` (`-12.29 GiB` saved at `micro=8`)** at `+26.1%` higher training throughput.

## Reference Baselines (Atlas 800T A3 · Ascend 910)

| Workload | Implementation | Dies | Throughput | AICore / Parity |
| :--- | :--- | :---: | :---: | :--- |
| **Packed SFT Training (BF16, seq=2048)** | TND `npu_fusion_attention` + `npu_rms_norm` + `npu_swiglu` + HCCL DDP | 8 | **267,315 tok/s** | 82.1% AICore, `grad_cos = 0.999938` |
| **Packed SFT Training (BF16, seq=2048)** | Same (16-die HCCL DDP, 96.9% scaling efficiency) | 16 | **517,795 tok/s** | 81.0% AICore, 18.1 GiB peak HBM/die |
| **Batched KV-Cache Decode (batch=100, cap=96)** | Eager `torch_npu` KV-cache + 2-tap `canon` state + incremental N-gram | 1 | **2,074 tok/s** | 32/32 exact greedy parity (`max_diff = 3.8e-5`) |
| **Multi-Die GRPO Stochastic Rollout (G=8)** | 8-die parallel batched decode (`fast_gen_npu`) | 8 | **8,790 tok/s** | 16,384 completions / ~2 min |

## Quick Build & Verify (inside CANN 9.2 container)

```bash
bash scripts/build_ascendc.sh
python3 haidass_ascend/infer/ascendc_engine.py --mode bench --output docs/ascendc_pr1_bench.json
python3 haidass_ascend/bench/bench_train_kernel.py --output docs/ascendc_pr2_train_bench.json
```

## Optimization Roadmap

1. **Inference / Rollout Acceleration (`haidass_ascend/infer/`)**
   - Static KV-cache + `torch.npu.NPUGraph` / ACLGraph decode capture
   - Ascend fused decode attention (`npu_fused_infer_attention_score` / `npu_incre_flash_attention`)
   - Native Ascend C kernels for `canon(2-tap) + QK-Norm + Partial-RoPE + value residual` and `head_gate + o_proj`
   - Device-resident incremental N-gram lookup without host sync
   - **Target**: **5,000–10,000+ tok/s per die** (directly accelerating GRPO rollouts & evaluation by 3×–5×)
2. **Single-Node Multi-NPU Training Acceleration (`haidass_ascend/train/`)**
   - Native Ascend C packed `canon` conv + boundary mask + `QK-Norm + Partial-RoPE + value residual` forward and backward
   - Fused chunked/vector cross-entropy & GRPO logprob/KL kernel (reducing peak memory and launch overhead)
   - `npu_fusion_attention_v3` / ACLGraph / micro-batch & HCCL communication overlap tuning
   - **Target**: **650K–800K+ tok/s on 16 dies** and 2×–3× faster GRPO policy updates
3. **Strict Parity & Benchmarking (`haidass_ascend/bench/`)**
   - Automated numerical parity gates against official `modeling_haidass.py` reference (`max_logit_diff`, `grad_cosine`, exact greedy token match)
   - Reproducible 1-die / 8-die / 16-die throughput + `npu-smi` AICore + HBM profiler

## Directory Layout

```text
Haidass2.0-Ascend/
├── csrc/ascendc/ # dav-2201 Ascend C kernels, stream launchers, PyBind extension
├── haidass_ascend/
│   ├── train/      # Multi-NPU HCCL DDP, TND packing, GRPO training kernels
│   ├── infer/      # Batched KV-cache, ACLGraph decode, multi-die rollout
│   ├── kernels/    # Native Ascend C tensor adapters and torch_npu fused ops
│   └── bench/      # Parity verification and throughput/AICore harnesses
├── docs/           # Architecture notes, kernel profiling, benchmark tables
└── scripts/        # Container & torchrun launch scripts for Atlas 800T A3
```
