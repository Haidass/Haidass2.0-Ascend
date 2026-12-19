# Live 16-Die Production Rollout Verification (`16×TP1 W8A8` `teacher_fast.py`)

Following the isolated 1–2 die benchmark in [`PHASE2_BENCH_REPORT.md`](PHASE2_BENCH_REPORT.md) (which projected `1,843.3 tok/s` across 16 dies from single-replica warm throughput `115.21 tok/s`), `teacher_ascend/serve/teacher_fast.py` was rolled out across all 16 dies of the Atlas 800T A3 node (`2026-12-19`) for live multi-turn Chinese dialogue synthesis (`Qwen3.8-27B-w8a8`).

## Production Before vs. After (15-Minute Live Windows, All 16 Dies)

| Metric | Previous Production (`8×TP2 BF16 Eager`) | Deployed Production (`16×TP1 W8A8 + ACLGraph`) | Delta / Ratio |
| :--- | :---: | :---: | :---: |
| Serving engine | Synchronous `LLM.generate()`, `enforce_eager=True` | `teacher_ascend/serve/teacher_fast.py` (`AsyncLLM`, `FULL_DECODE_ONLY`, `mamba_cache_mode="align"`, `--language-model-only`) | Overlapping async file-queue (`max_file_batches=4`) |
| Replicas × TP | `8` replicas × `TP=2` (cross-die HCCL AllReduce) | `16` replicas × `TP=1` (zero HCCL AllReduce) | `2×` replica concurrency, `0%` AllReduce overhead |
| Measured 15-min wall output | `695,296` tokens (`37,120` reqs, `232` calls) | **`1,977,964` tokens** (`54,216` reqs, `753` batches) | **`2.845×` real wall throughput** |
| **Aggregate 16-die wall tok/s** | **`772.55 tok/s`** | **`2,197.74 tok/s`** (`2,172.7–2,197.7 tok/s`) | **`+184.5%` (`2.845×`)** |
| **Per-die wall tok/s** | `48.28 tok/s/die` | **`137.36 tok/s/die`** | **`2.845×`** |
| Mean AICore utilization (16 dies) | `43.84%` | **`97.8%`** (`90%–100%` across all 16 dies) | **`+54.0 pp`** |

## Why Live Wall Throughput Exceeded the Offline Projection

1. **Elimination of `allreduceAicpuKernel`**: In the TP2 NPU profile (`docs/teacher/profile_analysis.json`), cross-die `allreduceAicpuKernel` accounted for `28.95%` of BF16 eager device time and became the top bottleneck under `FULL_DECODE_ONLY` ACLGraph. Moving `Qwen3.8-27B-w8a8` to `TP=1` fits cleanly on a single 64 GiB die with zero collective communication.
2. **Continuous async batch pipelining**: `teacher_fast.py` uses `vLLM v1 AsyncLLM` and accepts up to `max_file_batches=4` overlapping `.req` batches per replica, keeping each die's decode scheduler saturated between batch boundaries (`97.8%` AICore vs `43.84%` under synchronous `LLM.generate()`).
3. **Longer live generation lengths**: Live multi-turn dialogue batches average `~36.5` output tokens/request versus the `24`-token cap used in the isolated 160-request Phase 2 benchmark, amortizing prefill across more ACLGraph decode steps.

## Launch Command Used Per Replica

```bash
MODEL=/mnt/data1/mzy/models/Qwen3.8-27B-w8a8 \
TP=1 \
DEVICES=<die_id> \
QUANTIZATION=ascend \
GRAPH_MODE=FULL_DECODE_ONLY \
CAPTURE_SIZES=1,2,4,8,16,32,64,96 \
LANGUAGE_MODEL_ONLY=1 \
HCCL_OP_EXPANSION_MODE=AIV \
QUEUE_ROOT=/path/to/queue_<die_id> \
  bash scripts/serve_teacher_fast.sh
```
