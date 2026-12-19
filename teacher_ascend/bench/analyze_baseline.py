#!/usr/bin/env python3
import argparse
import json
import math
import statistics
from datetime import datetime
from pathlib import Path


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def percentile(values, fraction):
    if not values:
        return None
    values = sorted(values)
    position = fraction * (len(values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return values[lower]
    return values[lower] * (upper - position) + values[upper] * (position - lower)


def rounded(value):
    return round(value, 4) if value is not None else None


def summarize(records, wall_seconds=None):
    tokens = sum(item["tokens"] for item in records)
    requests = sum(item["count"] for item in records)
    active_seconds = sum(item["seconds"] for item in records)
    durations = [item["seconds"] for item in records]
    batches = [item["count"] for item in records]
    result = {
        "calls": len(records),
        "requests": requests,
        "output_tokens": tokens,
        "active_seconds": rounded(active_seconds),
        "active_output_tok_s": rounded(tokens / active_seconds) if active_seconds else None,
        "mean_batch_requests": rounded(requests / len(records)) if records else None,
        "batch_requests_p50": rounded(percentile(batches, 0.5)),
        "batch_requests_p95": rounded(percentile(batches, 0.95)),
        "mean_batch_latency_s": rounded(statistics.fmean(durations)) if durations else None,
        "batch_latency_p50_s": rounded(percentile(durations, 0.5)),
        "batch_latency_p95_s": rounded(percentile(durations, 0.95)),
        "request_weighted_inference_latency_s": rounded(
            sum(item["count"] * item["seconds"] for item in records) / requests
        ) if requests else None,
        "mean_output_tokens_per_request": rounded(tokens / requests) if requests else None,
    }
    if wall_seconds:
        result["wall_seconds"] = rounded(wall_seconds)
        result["wall_output_tok_s"] = rounded(tokens / wall_seconds)
        result["engine_busy_pct"] = rounded(100 * active_seconds / wall_seconds)
    return result


def recent_summary(all_records, window_seconds, kinds=None):
    eligible = [item for records in all_records.values() for item in records]
    if not eligible:
        return {}
    window_end = max(item["end"] for item in eligible)
    window_start = window_end - window_seconds
    selected = {}
    for worker, records in all_records.items():
        selected[worker] = [
            item for item in records
            if item["end"] - item["seconds"] >= window_start
            and item["end"] <= window_end
            and (kinds is None or item["kind"] in kinds)
        ]
    per_worker = {
        str(worker): summarize(records, window_seconds)
        for worker, records in selected.items()
    }
    combined = [item for records in selected.values() for item in records]
    aggregate = summarize(combined, window_seconds)
    aggregate["mean_replica_busy_pct"] = rounded(aggregate.pop("engine_busy_pct") / len(selected))
    aggregate["active_output_tok_s_8x"] = rounded(sum(
        item["active_output_tok_s"] or 0 for item in per_worker.values()
    ))
    aggregate["wall_output_tok_s_8x"] = rounded(sum(
        item["output_tokens"] for item in per_worker.values()
    ) / window_seconds)
    return {
        "window_start": datetime.fromtimestamp(window_start).astimezone().isoformat(),
        "window_end": datetime.fromtimestamp(window_end).astimezone().isoformat(),
        "selection": "complete calls fully contained in the fixed window",
        "per_worker": per_worker,
        "aggregate": aggregate,
    }


def full_run_summary(all_records):
    result = {}
    for worker, records in all_records.items():
        if not records:
            continue
        wall_seconds = max(item["end"] for item in records) - min(
            item["end"] - item["seconds"] for item in records
        )
        result[str(worker)] = summarize(records, wall_seconds)
    return result


def utilization_summary(path, window_seconds=120):
    if not path.exists():
        return None
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) != 33:
            continue
        values = [int(value) for value in fields]
        if values[1::2] != list(range(16)):
            continue
        rows.append((values[0], values[2::2]))
    if not rows:
        return None
    end = max(timestamp for timestamp, _ in rows)
    start = end - window_seconds
    selected = [values for timestamp, values in rows if start <= timestamp <= end]
    return {
        "window_start": datetime.fromtimestamp(start).astimezone().isoformat(),
        "window_end": datetime.fromtimestamp(end).astimezone().isoformat(),
        "samples": len(selected),
        "mean_aicore_pct_by_die": [rounded(statistics.fmean(values[die] for values in selected)) for die in range(16)],
        "mean_aicore_pct_all_dies": rounded(statistics.fmean(value for values in selected for value in values)),
    }


def main():
    parser = argparse.ArgumentParser(description="Read-only aggregation of zh69 teacher JSONL logs")
    parser.add_argument("--root", type=Path, default=Path("/mnt/data1/mzy/haidass2_zh_chat"))
    parser.add_argument("--window-seconds", type=int, default=900)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    all_records = {}
    for worker in range(8):
        path = args.root / "runs" / f"zh69_queue{worker}" / "stats.jsonl"
        records = read_jsonl(path)
        for item in records:
            item["start"] = item["end"] - item["seconds"]
        all_records[worker] = records

    result = {
        "source_root": str(args.root),
        "notes": [
            "Output tokens include prefill-to-first-token time; this is generation throughput, not decode-only throughput.",
            "Batch size is requests submitted per file-backed LLM.generate call, not the running decode batch at each scheduler step.",
            "Request-weighted latency covers the synchronous generate call only; file queueing and producer post-processing are absent from stats.jsonl.",
        ],
        "recent_all_kinds": recent_summary(all_records, args.window_seconds),
        "recent_factory_only": recent_summary(all_records, args.window_seconds, {"factory"}),
        "full_run_per_worker": full_run_summary(all_records),
        "utilization_log": utilization_summary(args.root / "logs" / "zh80_util.log"),
        "queued_req_files_at_read": {
            str(worker): len(list((args.root / "runs" / f"zh69_queue{worker}").glob("*.req")))
            for worker in range(8)
        },
    }
    rendered = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
