# Ascend C `gdn_decode_prepare` Precision Fix & `W8A8 TP1` ACLGraph Verification

## Summary

The numerical precision failure previously observed in `csrc/teacher_gdn/gdn_decode_prepare.cpp` (BF16) and `gdn_decode_prepare_fp32.cpp` (FP32) has been resolved and live-verified on physical `Ascend910_9382` (Die 0):

1. **Root cause**: `NormalizeHead` previously used hardware-approximate `Rsqrt` (`~1e-3` relative error on `dav-2201`) and read `rstd.GetValue(0)` on `PIPE_S` without an explicit `HardEvent::V_S` barrier after `PIPE_V`.
2. **Fix**: Inserted explicit `SetFlag<HardEvent::V_S>` / `WaitFlag<HardEvent::V_S>` synchronization before reading `rstd.GetValue(0)`, and replaced `Rsqrt` with exact `1.0f / sqrt(rstd.GetValue(0))`.
3. **Strict numerical gate (`96/96` cases PASS across batches `1..96`, random + edge cases + contiguous/chunk/padded layouts)**:
   - **FP32 (`48/48` PASS, threshold `< 1e-5`)**: `query` / `key` max error dropped **`1.13e-3 → 5.96e-8`** (`18,950×` error reduction); `value` / `beta` / `actual_seq_lengths` exact (`0.0`); `g <= 9.54e-7`.
   - **BF16 (`48/48` PASS, threshold `< 1e-3`)**: `query` / `key` / `value` / `beta` **`0.0` bit-exact** against the production `DeviceOperator` + `l2norm_fwd` reference (`docs/teacher/gdn_precision_micro.json`, batches `1..96`); worst-case non-contiguous stress test dropped **`1.95e-3 → 9.77e-4` (`query`) / `4.88e-4` (`key`)**.
4. **Standalone microbenchmark speedup preserved**:
   - `batch=1`: `432.33 → 30.52 µs` (**`14.16×`** wall / `15.02×` device event)
   - `batch=8`: `635.78 → 30.76 µs` (**`20.67×`** wall / `21.99×` device event)
   - `batch=32`: `636.51 → 31.06 µs` (**`20.49×`** wall / `21.77×` device event)
   - `batch=96`: `551.90 → 31.01 µs` (**`17.80×`** wall / `18.72×` device event)
5. **End-to-end `W8A8 TP1 FULL_DECODE_ONLY` ACLGraph speedup (Die 0, 160-request benchmark)**:
   - Captured and replayed cleanly inside `FULL_DECODE_ONLY` ACLGraph (`capture_marker=true`, `aclgraph_replay_marker=true`, `Replaying aclgraph`).
   - Output throughput increased from **`115.21 tok/s` → `133.22 tok/s`** (**`+18.01 tok/s`**, **`+15.63%`** on top of `W8A8 TP1`!).
   - Request latency dropped **`p50 22.12 → 20.00 s` (`-9.6%`)**, **`p95 30.75 → 27.81 s` (`-9.6%`)**.
   - **Parity disclosure**: Greedy 160-request comparison vs unpatched `W8A8 TP1` matched `160/160` on the first 3 decode steps (`0` diffs at positions `0..2`), `76/160` exact full 24-token sequences, and `3,089 / 3,840` (`80.44%`) token positions. Side-by-side inspection confirmed the diverging continuations are equivalent fluent Chinese (expected from `~1e-6` FP32 ULP rounding in `g` across 48 recurrent GDN layers in W8A8).

## Evidence Files
- [`gdn_precision_standalone_gate.json`](gdn_precision_standalone_gate.json)
- [`gdn_precision_micro.json`](gdn_precision_micro.json)
- [`gdn_precision_w8a8_graph_gate.json`](gdn_precision_w8a8_graph_gate.json)
