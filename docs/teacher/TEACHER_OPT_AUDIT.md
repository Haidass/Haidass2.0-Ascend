# Track B — Teacher Optimization Phase 1b Audit

Scope: saved CPU-side evidence only. No benchmark or profiler was run in this phase. “Measured” below means measured in `baseline_snapshot.json`; “source-verified” means present in the saved source/config; all expected gains and causes remain Phase-2 engineering estimates until profiled.

## 1. Measured production baseline

The exact teacher configuration is in `/mnt/data1/mzy/haidass2_zh_chat/scripts/zh69/teacher.py:9-22`: BF16 `/mnt/data1/mzy/models/Qwen3.8-27B`, TP2, `max_model_len=4096`, `max_num_seqs=96`, `max_num_batched_tokens=4096`, `enforce_eager=True`, `gpu_memory_utilization=0.82`, `distributed_executor_backend="mp"`, eager safetensors loading, image/video disabled, synchronous `LLM.generate()`. Prefix caching is disabled in the benchmark baseline. The model is mounted as `/weights` in production.

Measured window: **2026-12-19 15:14:27–15:29:27 +08:00**, 900 s, complete calls only. Eight TP2 replicas processed 232 calls, 37,120 requests and 695,296 output tokens.

| Replica | Active output tok/s | Wall output tok/s | Mean batch latency (s) | Calls |
|---|---:|---:|---:|---:|
| 0 | 99.9151 | 96.6400 | 30.0172 | 29 |
| 1 | 101.1140 | 99.7922 | 29.6078 | 30 |
| 2 | 103.4053 | 100.1711 | 29.0617 | 30 |
| 3 | 98.0187 | 95.9800 | 30.3890 | 29 |
| 4 | 100.4406 | 96.7600 | 29.8972 | 29 |
| 5 | 99.2331 | 96.2711 | 30.1081 | 29 |
| 6 | 95.9804 | 89.8578 | 31.2070 | 27 |
| 7 | 101.2030 | 97.0789 | 29.7698 | 29 |

Aggregate measurements:

- **99.9285 output tok/s per active TP2 replica** (695,296 / 6,957.934 replica-active seconds); **799.3102 tok/s** when summing the eight active rates.
- **772.5511 output tok/s wall throughput for 8×TP2**, with 96.6380% mean replica busy time. Active throughput excludes idle wall time; wall throughput is the capacity number to compare end to end.
- Every call submitted **160 requests** (mean/p50/p95 all 160). This is the `generate()` submission size, while the engine admits at most 96 sequences.
- Mean batch latency **29.9911 s**, p50 **29.9053 s**, p95 **33.3043 s**; request-weighted synchronous inference latency **29.9911 s**. Mean completion length **18.7310 tokens**.
- Throughput includes prefill/time to first token and is **generation throughput, not decode-only tok/s**. Latency excludes request-file queueing and producer post-processing.
- Twelve 10-second utilization samples over 15:27:25–15:29:25 give mean AICore **43.8438% across 16 dies**; per-die sample means range **29.6667–55.6667%**. Raw instantaneous extrema are absent from the JSON, so a separate “25–61%” range cannot be audited from this snapshot.

**Engineering diagnosis to test, not a measured root cause:** high engine busy time coexisting with ~44% mean AICore points away from producer starvation in this window and toward device idle bubbles, host launches/metadata synchronization, memory/state traffic, small recurrent/vector kernels, TP communication, and static-batch scheduling. Eager mode has per-op launch overhead; GDN has 48 stateful layers; 160 submitted requests exceed the 96 running-sequence limit. `ascend_gdn.py` also contains eager tensor rearrangements and host conversions such as `to_int64_tuple(...)`. The per-op NPU trace must rank these contributors before assigning the 25–61% utilization observation to any one cause.

## 2. Architecture and saved-build support

### Exact BF16 and W8A8 architecture

The text sections of `/mnt/data1/mzy/models/Qwen3.8-27B/config.json` and `/home/models/Qwen3.8-27B-w8a8/config.json` match:

- `Qwen3_5ForConditionalGeneration`, `model_type=qwen3_5`, dense `qwen3_5_text`; BF16 compute configuration. W8A8 uses the same architecture with Ascend/ModelSlim quantization enabled at load time.
- **64 decoder layers: 48 GatedDeltaNet linear-attention + 16 full-GQA layers**, repeating three linear layers then one full layer (`full_attention_interval=4`). This is a hybrid recurrent/attention model, not a full-attention-only transformer.
- Hidden size 5,120; dense MLP intermediate size 17,408 with SiLU/SwiGLU; vocabulary 248,320; untied embeddings; RMS norm epsilon 1e-6.
- Full attention: **24 query heads, 4 KV heads, head dimension 256**, output gating enabled, partial rotary factor 0.25, interleaved MRoPE sections `[11,11,10]`, rope theta 10,000,000.
- GDN: 16 key heads × 128 dimensions, 48 value heads × 128 dimensions, causal convolution kernel 4, **FP32 SSM state** (`mamba_ssm_dtype=float32`).
- A 27-layer vision tower is present in the checkpoint architecture. Production already sets image/video limits to zero; `--language-model-only` is available for the optimized text-only runs. Engine context remains 4,096 despite the checkpoint's larger position limit.

### Support matrix for this saved vllm-ascend build

| Feature | Source-verified status | Phase-2 action |
|---|---|---|
| ACLGraph with Qwen3.5/GDN | `test_qwen3_5.py:25-38` runs `Qwen/Qwen3.5-27B` TP4 with capture sizes `[1,2,4,8]`. Ascend patches `Qwen3_5DecoderLayer`, full attention, and GDN in `ascend_patch_qwen3_5.py`. | Use `enforce_eager=False`; verify actual capture/replay metrics. Local Qwen3.8 TP2 is not yet measured. |
| `FULL_DECODE_ONLY` | Explicitly tested for Qwen3.5-35B-A3B + MTP3 in `test_qwen3_5.py:59-83`, not for this dense 27B. GDN declares `AttentionCGSupport.UNIFORM_BATCH` (`ascend_gdn_attn_builder.py:741-743`) and implements conv1d capture/task updates (`ascend_gdn.py:442-510,561-609`). | **First candidate**, with uniform decode capture sizes through 96. Do not infer mixed/prefill full-graph coverage from `UNIFORM_BATCH`. |
| `PIECEWISE` / `FULL_AND_PIECEWISE` | Generic Ascend PIECEWISE is the more widely supported path; Mamba config notes FULL_AND_PIECEWISE default enablement. Platform requires `VLLM_COMPILE` for piecewise and disables Inductor (`ascend_platform.py:590-624`). | Exposed by `--graph-mode`; use PIECEWISE as the compatibility comparison. Capture resource use scales with depth/sizes (`ACL_Graph.md:55-63,104-114`). |
| Prefix caching with GDN/Mamba | Supported in **block-aligned `mamba_cache_mode="align"`**. `mamba_cache_mode="all"` raises `NotImplementedError` (`vllm_qwen3_5.py:458-463`). | Harness sets `enable_prefix_caching=True` and `align`. Measure shared-prefix benefit and parity separately from ACLGraph. |
| GDN cache layout caveat | `ascend_patch_mamba_config.py:78-124` aligns attention pages to SSM state size and pads Mamba pages; with prefix caching + align it sets `mamba_block_size=block_size` (`:143-146`). External KV-store hybrid mode requires align (`:136-142`). | Reuse is block/state-alignment dependent. Test long shared prefixes and distinct suffixes; do not use `all`. Check allocated block size and cache-hit logs. |
| W8A8 | Exact saved test flag is `quantization="ascend"` / CLI `--quantization ascend`, with `HCCL_BUFFSIZE=1024`, TP2, mp executor, capture sizes `[1,2,4,8]` (`test_qwen3_5_w8a8.py:29-42`). The saved test targets 35B-A3B, so local 27B W8A8 remains a Phase-2 validation. | `opt_w8a8_tp1` and `opt_w8a8_tp2` use `/home/models/Qwen3.8-27B-w8a8`, `--quantization ascend`, and HCCL_BUFFSIZE=1024. TP1 support/performance must be measured. |
| Async / continuous batching | Saved `vllm_async_llm.py` has `AsyncLLM.from_engine_args`, async `generate`, and async profile hooks. `vllm serve` exposes the continuously scheduled OpenAI server. | `opt_async_http` starts `vllm serve` and keeps 32/64/96 requests in flight using an async concurrent client. |

`ASCEND_LAUNCH_BLOCKING=1` is incompatible with ACLGraph. Capture can silently fall back to eager above the largest captured size, so a successful generation call alone does not prove graph execution; retain `cudagraph_metrics=True` and log stats.

## 3. Ranked Ascend C / fusion targets

No custom-op speedup is claimed yet. Rank by NPU time, launch count, synchronization, and state bytes in the Phase-2 traces.

1. **GDN decode composite: Q/K L2 norm + gating + recurrent update + state writeback.** The recurrent update is already a custom **AscendC** op, `torch.ops._C_ascend.npu_recurrent_gated_delta_rule`, loaded through `ASCEND_CUSTOM_OPP_PATH`; it is explicitly not built-in CANN (`ascend_gdn.py:658-673,702-714`). BF16 Q/K/V/beta and FP32 state are supported by the saved op definition. The current kernel is AIV-only (`recurrent_gated_delta_rule/op_kernel/recurrent_gated_delta_rule.cpp:27-40`). Decode Q/K normalization is two separate Triton `l2norm_fwd` calls and gating is `DeviceOperator.fused_gdn_gating`. Fusing these around the existing state update and reducing FP32 state/layout traffic is the highest-value candidate across 48 layers. **Optimize the existing kernel first; do not replace it with a new scalar PyTorch recurrence.**
2. **GDN layout/scatter and metadata glue.** `rearrange_mixed_qkv`, `torch.split/cat`, `index_select/index_copy`, `.contiguous()`, `einops.rearrange`, zero-initialization, and state transpose/copies remain eager tensor operations (`ascend_gdn.py:419-434,630-631,679-696,718-731`). Eager `to_int64_tuple` can materialize device values on the host. A fused AscendC prepare/writeback op, plus CPU-resident metadata throughout eager execution, can target launch and sync bubbles. These are source-observed operations; their cost is still unmeasured.
3. **Causal conv1d fusion and eager-path overhead.** Normal prefill/decode/spec paths already call custom `_C_ascend.npu_causal_conv1d_custom`; PCP>1 uses Triton `causal_conv1d_fn`. ACLGraph capture/update support is present. Profile before changing it, then consider fusing QKV rearrangement/convolution/state update and eliminating repeated host argument conversion. A conv1d rewrite alone is lower priority because the main path is already custom.
4. **GDN gated RMSNorm and W8A8 norm+quant coverage.** GDN output norm uses Triton `layer_norm_fwd_npu` through `AscendRMSNormGated` (`ascend_layernorm.py:114-159,162-201`). Extend fusion only if traces show separate gated-norm/quant/layout kernels. Generic AddRMSNorm + W8A8 static/dynamic quant already has compiler patterns mapping to CANN `npu_add_rms_norm_[dynamic_]quant` (`ascend_norm_quant_fusion_pass.py:477-507`), so verify matched-pattern counts before writing another op.
5. **Full-GQA epilogue.** QKV split + Q/K RMSNorm + MRoPE is already fused by Triton `triton_split_qkv_rmsnorm_mrope` (`ascend_patch_qwen3_5.py:51-64`). Sigmoid output gating and multiplication are separate eager operations (`:81-87`); fusing that epilogue is a smaller target because only 16 layers use full GQA.
6. **Generic RMSNorm / SwiGLU: low priority.** These already dispatch to CANN/device operators: `npu_rms_norm`, `npu_add_rms_norm`, `DeviceOperator.npu_gemma_rms_norm`, and `torch_npu.npu_swiglu` (`ascend_layernorm.py`, `ascend_activation.py:31-37`). Do not start new kernels unless the profiler identifies a missed fusion or a layout conversion around them.

### CANN 9.2 versus 9.0 ABI gate

The saved source contains no CANN version assertion, and this snapshot does not establish the active toolkit version or a compatible prebuilt GDN package. Treat the custom OpDef/aclnn/AscendC binaries as toolkit-ABI-specific: **clean-rebuild with the active CANN 9.2 toolkit and validate there; do not reuse a CANN 9.0-built custom-op package under 9.2.** Source compatibility with 9.0 is also unverified because there are no version guards. Record toolkit, driver, torch_npu, compiler and op-package hashes with results. Confirm traces call `npu_recurrent_gated_delta_rule`; a missing custom op can otherwise be mistaken for a model-performance problem.

## 4. Exact Phase-2 checklist (dedicated Dies 0–1)

Run from the actual vllm-ascend runtime/container used by production. Steps are sequential; stop on configuration, capture, or parity failure.

1. **Pin devices and record the ABI stack.**

```bash
cd /mnt/data1/mzy/Haidass2.0-Ascend/teacher_opt
for f in /usr/local/Ascend/{cann/ascend-toolkit,ascend-toolkit,cann}/set_env.sh /usr/local/Ascend/nnal/atb/set_env.sh; do
  if test -f "$f"; then source "$f"; fi
done
export ASCEND_RT_VISIBLE_DEVICES=0,1
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_MODELSCOPE=false
unset ASCEND_LAUNCH_BLOCKING
: "${ASCEND_CUSTOM_OPP_PATH:?Set to the GDN custom-op package rebuilt for this toolkit}"
: "${ASCEND_HOME_PATH:?Source the CANN set_env.sh first}"
readlink -f "$ASCEND_HOME_PATH"
cat "$ASCEND_HOME_PATH/version.cfg"
ccec --version
python3 -c 'import torch_npu; print("torch_npu", torch_npu.__version__)'
npu-smi info
printf 'ASCEND_CUSTOM_OPP_PATH=%s\n' "$ASCEND_CUSTOM_OPP_PATH"
test -d /mnt/data1/mzy/models/Qwen3.8-27B
test -d /home/models/Qwen3.8-27B-w8a8
python3 -m py_compile bench_teacher.py
```

If `version.cfg` reports 9.0 while the target is 9.2, stop and enter the intended 9.2 runtime; rebuild/reinstall the custom GDN package before continuing.

2. **Reproduce baseline and save deterministic greedy parity.** The 160 requests are realistic multi-turn Chinese teacher prompts with a long shared system prefix. Profiling occurs after the measured offline batch, so trace overhead does not enter its throughput.

```bash
python3 bench_teacher.py baseline_static \
  --requests 160 --max-tokens 24 --devices 0,1 \
  --output-root results/phase2 \
  --parity-reference results/phase2/parity_bf16.json \
  --profile --profile-requests 8
```

Expected result: `results/phase2/baseline_static_n160/result.json`, `traces/`, and `parity_bf16.json`. Compare active output tok/s and batch latency with §1, accounting for the benchmark's deterministic workload differing from production traffic.

3. **Gate BF16 ACLGraph + aligned prefix caching + language-only execution.** Require exact output-token parity with baseline and inspect graph metrics/logs.

```bash
python3 bench_teacher.py opt_aclgraph_static \
  --requests 160 --max-tokens 24 --devices 0,1 \
  --graph-mode FULL_DECODE_ONLY --capture-sizes 1,2,4,8,16,32,64,96 \
  --language-model-only --output-root results/phase2 \
  --parity-reference results/phase2/parity_bf16.json --require-parity \
  --profile --profile-requests 8
```

If capture resources fail, rerun with `--graph-mode PIECEWISE`; if individual sizes fail, reduce the list while retaining the intended runtime batch size. Inspect the emitted capture/replay metrics and per-op trace for GDN custom-op dispatch. Do not accept a run that merely fell back to eager as an ACLGraph result.

4. **Measure continuous batching at each concurrency.** Each run starts a fresh server, uses a separate short warmup, sends 160 deterministic requests, keeps N requests in flight, records output tok/s and request p50/p95, and checks greedy text parity against baseline.

```bash
for n in 32 64 96; do
  python3 bench_teacher.py opt_async_http \
    --concurrency "$n" --requests 160 --max-tokens 24 --devices 0,1 \
    --graph-mode FULL_DECODE_ONLY --capture-sizes 1,2,4,8,16,32,64,96 \
    --language-model-only --port 18080 --server-timeout 1800 \
    --output-root results/phase2 \
    --parity-reference results/phase2/parity_bf16.json || exit
 done
```

Profile N=96 separately with `--profile --profile-requests 8`; HTTP trace collection occurs after its measured batch. Check `server.log` for graph replay and scheduling behavior. For a strict serving-correctness gate, add `--require-parity` to the N=32 run before the sweep.

5. **Validate W8A8 TP1 and TP2 independently.** Both modes include ACLGraph, aligned prefix caching, `quantization="ascend"`, and `HCCL_BUFFSIZE=1024`.

```bash
python3 bench_teacher.py opt_w8a8_tp1 \
  --requests 160 --max-tokens 24 --devices 0 --language-model-only \
  --output-root results/phase2 --parity-reference results/phase2/parity_bf16.json \
  --profile --profile-requests 8
python3 bench_teacher.py opt_w8a8_tp2 \
  --requests 160 --max-tokens 24 --devices 0,1 --language-model-only \
  --output-root results/phase2 --parity-reference results/phase2/parity_bf16.json \
  --profile --profile-requests 8
```

W8A8 token mismatches are reported diagnostically because quantized execution need not reproduce BF16 tokens. Review output quality separately before promotion. Compare TP1 wall throughput per die with TP2 wall throughput per replica; quantization does not remove FP32 GDN state traffic.

6. **Promote only measured wins.** For each candidate, run three repetitions, retain all JSON/logs/traces, compare median wall output tok/s and p95 latency at identical prompts/caps, and require BF16 greedy parity. Rank custom-op work by traced NPU time and host gaps using §3. After each kernel change, rerun steps 2–4 and the W8A8 checks that exercise the changed path; confirm CANN 9.2 ABI, FP32-state correctness, prefix-cache block behavior, and actual ACLGraph replay before deploying to all eight replicas.
