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

### 1. Native Ascend C Kernel & Training Benchmarks ([PR #1 JSON](docs/ascendc_pr1_bench.json) · [PR #10 Trainable N-gram JSON](docs/ascendc_pr10_ngram_bwd.json) · [PR #11 Zero-Copy TND JSON](docs/ascendc_pr11_packed_qkv_opt.json) · [PR #15 Fused Residual-RMSNorm JSON](docs/ascendc_pr15_residual_rms_train.json) · [PR #16 CE Chunk & Clip JSON](docs/ascendc_pr16_train_polish.json))

| Kernel / Workload | Shape | PyTorch Eager | Native Ascend C (PR #11–#16) | Speedup / Savings | Parity Gate |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`haidass_ngram_lookup_ascendc`** (binary search + gather) | `B=256`, `210.9K` bigrams + `23.4K` trigrams | `414.31 µs` | **`25.93 µs`** | **`15.98×`** | `max_abs_diff = 0.0` (bit-exact; odd-tail 1/3/17/257 `0.0`) |
| **`haidass_packed_qkv_post_ascendc`** (packed fwd micro) | `B=2, T=32` | `613.09 µs` | **`78.52 µs`** | **`7.81×`** | `max_abs_diff = 4.77e-7`, `v0_diff = 0.0` |
| **`haidass_decode_qkv_post_ascendc`** (decode QKV micro) | `B=4, T=1` | `610.32 µs` | **`122.75 µs`** | **`4.97×`** | `max_abs_diff = 7.15e-7`, `v0_diff = 0.0` |
| **`haidass_residual_rms_norm_train`** (62-call fwd+bwd) | `N=16,384, D=512` (PR #15) | `20.74 ms` | **`13.94 ms`** | **`1.487×` (`-32.8%`)** | `d_sum_cos = 1.0`, `d_w_cos = 1.0` (`0/20` stress fails) |
| **Packed QKV-Post Fwd+Bwd (multi-row UB tiled, 31 layers)** | `B=4, T=2048` (zero-copy TND + 2× bwd tile) | `139.63 ms` (`4.504 ms/L`) | **`102.31 ms`** (PR #11 bwd `-8.2%`) | **`1.365×+`** | **`grad_cosine = 1.0`**, `max_grad_diff = 5.72e-5` |
| **PR #16 1-Die Trainable N-gram (`micro=4`, `T=2048`)** | `ce_chunk=2048` + fused `grad_clip` (`--use-ascendc --fused-adamw`) | `31,876 tok/s` (`18.49 GiB`) | **`40,362 tok/s`** (**`11.09 GiB`**) | **`+26.6%` tok/s · `-40.0%` HBM (`-7.40 GiB`)** | **`global_grad_cos = 0.999881`** (`0` `507035` errors) |
| **PR #16 1-Die Trainable N-gram (`micro=8`, `T=2048`)** | `ce_chunk=2048` (`lm_head_CE` `-33.2%`: `49.58 → 33.11 ms`) | `36,732 tok/s` (`33.76 GiB`) | **`45,512 tok/s`** (**`17.94 GiB`**) | **`+42.8%` vs eager `micro=4` · `-46.9%` HBM** | **`ngram_grad_cos = 0.999903`** (344/344 finite) |
| **PR #16 1-Die Trainable N-gram (`micro=16`, `T=2048`)** | `ce_chunk=2048` + fused `grad_clip` (4× batch, 1 die) | — (OOM/excessive) | **`47,743 tok/s`** (**`30.33 GiB`**) | **`+49.8%` (`1.498×`) single-die vs eager `micro=4`** | `loss_diff = 9.30e-5`, `3.43 GiB` less HBM than eager `m=8` |
| **Live 6-Die HCCL DDP Production Benchmark (`T=2048`)** | Track A real SFT6/SFT7/SFT8 (`eager m=4` vs `ascendc m=8`) | `179,798 tok/s` (`17.80 GiB`) | **`252,514 tok/s`** (**`16.12 GiB`**) | **`1.404×` (`+40.4%`) · `-9.5%` HBM** | **203M+ tokens trained live @ `247–249K tok/s`, `95%` AICore!** |

### 2. End-to-End Single-Die `ACLGraph` + Native Ascend C Decode & Production GRPO Engine ([PR #8 Decode JSON](docs/ascendc_pr8_decode_bench.json) · [PR #12 GRPO JSON](docs/ascendc_pr12_grpo_engine.json) · [PR #13 Shared-Prefix Prefill JSON](docs/ascendc_pr13_shared_prefill.json) · [PR #14 Single-Graph Decode JSON](docs/ascendc_pr14_rollout_decode_opt.json))

All modes match **32/32 exact greedy tokens** against official `modeling_haidass.py` (FP32 default `max_logit_diff = 5.05e-5` on `base` and `6.01e-5` on `v2-grpo-r5a-iter2`; Native BF16 with **fused KV-cache scatter + device-resident `step_pos` RoPE + fused `head_gate` (`0.0` diff) + fused `residual_rms_norm` + in-graph token scatter**). Production GRPO stack includes:
- **`haidass_ascend/kernels/grpo_loss.py` (PR #12 / #13)**: Chunked fused GRPO LogProb + Schulman K3 KL + LUFFY teacher-gated loss (`chunk_size=1024` default: **`141.3K tok/s`**, **`-85.5%` peak HBM** `6.95 → 1.01 GiB` at `N=16,384`, **`0.0` loss diff** at `N=8,192`, `grad_cos = 1.0`; `chunk_size=256` saves **`-94.5%`** HBM).
- **`haidass_ascend/infer/multi_die_rollout.py` + shared-prefix `G×` prefill + single-graph reuse (PR #12–#14)**: Runs FP32 prefill **once per unique prompt** (bit-exact `0.0` diff, `7.76×` prefill speedup `15.63 s → 2.01 s`), reuses ONE 128-aligned static ACLGraph across all batches (`0` recaptures), and checks EOS every 8 steps (`128 → 17` host syncs/batch). Live-verified on `v2-grpo-r7-iter3` (`128×8 = 1,024` completions): cold generation cut **`2.30×`** (`28.09 s → 12.21 s`, **`6,540 tok/s` e2e**); steady-state batches hit **`17.83 ms/step`**, **`8,707 tok/s` decode / `7,643 tok/s` e2e / `14,356 tok/s` executed on 1 die** (projected 6-die steady-state: **`45,860 tok/s` e2e**).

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
