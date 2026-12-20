#!/usr/bin/env python3
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sqlite3
import time


def read_jsonl(path):
    rows = []
    if not Path(path).exists():
        return rows
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, ValueError):
                continue
            if isinstance(row, dict):
                rows.append(row)
    return rows


def window(rows, key, start, end, predicate):
    return [r for r in rows if start < float(r.get(key, 0)) <= end and predicate(r)]


def summarize_window(stats, factory, start, end):
    duration = end - start
    requests = sum(r.get("count", 0) for r in stats)
    tokens = sum(r.get("tokens", 0) for r in stats)
    service = sum(r.get("seconds", 0.0) for r in stats)
    accepted = sum(r.get("accepted", 0) for r in factory)
    outputs = sum(r.get("outputs", 0) for r in factory)
    discarded = sum(r.get("discarded", 0) for r in factory)
    rejected = Counter()
    for row in factory:
        rejected.update(row.get("rejected", {}))
    rejected_total = sum(rejected.values())
    return {
        "window_start": start,
        "window_end": end,
        "window_seconds": duration,
        "teacher_batches": len(stats),
        "factory_records": len(factory),
        "requests": requests,
        "output_tokens": tokens,
        "wall_output_tokens_per_s": tokens / duration if duration > 0 else None,
        "batch_tokens_per_service_s": tokens / service if service > 0 else None,
        "accepted_dialogues": accepted,
        "accepted_dialogues_per_min": accepted * 60 / duration if duration > 0 else None,
        "outputs": outputs,
        "valid_turn_rate": (outputs - rejected_total) / outputs if outputs else None,
        "accepted_dialogue_yield_per_output": accepted / outputs if outputs else None,
        "discarded_dialogues": discarded,
        "rejected_turns": rejected_total,
        "rejection_counts": dict(sorted(rejected.items())),
    }


def server_evidence(path):
    text = Path(path).read_text(encoding="utf-8", errors="replace") if Path(path).exists() else ""
    fallback = re.findall(r"(?i)(?:acl.?graph|cuda.?graph).{0,100}(?:fallback|falling back)|falling back to eager|graph capture failed", text)
    oom = re.findall(r"(?i)out of memory|\bOOM\b", text)
    return {
        "graph_capture_completed": "Graph capturing finished" in text,
        "graph_fallback_markers": fallback[:10],
        "oom_markers": oom[:10],
        "overlay_loaded": "PHASE2_GDN_OVERLAY=" in text,
        "weight_cache_active": "PHASE3_GDN_WEIGHT_CACHE_ACTIVE" in text,
        "prepare_active": "PHASE2_GDN_FUSED_ACTIVE" in text,
        "prepare_capture_active": "PHASE2_GDN_FUSED_CAPTURE_ACTIVE" in text,
    }


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init")
    init.add_argument("--root", required=True)
    live = sub.add_parser("live-baseline")
    live.add_argument("--stats", required=True)
    live.add_argument("--factory-log", required=True)
    live.add_argument("--seconds", type=float, default=300)
    live.add_argument("--output", required=True)
    canary = sub.add_parser("canary")
    canary.add_argument("--root", required=True)
    canary.add_argument("--server-log", required=True)
    canary.add_argument("--start", type=float, required=True)
    canary.add_argument("--end", type=float, required=True)
    canary.add_argument("--config", required=True)
    canary.add_argument("--output", required=True)
    args = parser.parse_args()

    if args.command == "init":
        root = Path(args.root)
        database = root / "data/synth_zh_v6/dialogues.sqlite"
        database.parent.mkdir(parents=True, exist_ok=True)
        for path in (root / "runs/zh90", root / "runs/zh110", root / "runs/zh90_queue0"):
            path.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(database) as connection:
            connection.execute("pragma journal_mode=WAL")
            connection.execute("create table if not exists chat(uid text primary key,cat text,rowdata text,ts real,first text unique,worker int)")
        return

    if args.command == "live-baseline":
        end = time.time()
        start = end - args.seconds
        stats = window(read_jsonl(args.stats), "end", start, end, lambda r: r.get("kind") == "factory" and r.get("worker") == 0)
        factory = window(read_jsonl(args.factory_log), "ts", start, end, lambda r: "accepted" in r and r.get("worker") == 0)
        result = {"config": "live_pre_stop", "model": "Qwen3.8-27B-w8a8", **summarize_window(stats, factory, start, end)}
    else:
        root = Path(args.root)
        stats = window(read_jsonl(root / "runs/zh90_queue0/stats.jsonl"), "end", args.start, args.end, lambda r: r.get("kind") == "factory" and r.get("worker") == 0)
        factory = window(read_jsonl(root / "factory6.log"), "ts", args.start, args.end, lambda r: "accepted" in r and r.get("worker") == 0)
        with sqlite3.connect(root / "data/synth_zh_v6/dialogues.sqlite") as connection:
            rows = connection.execute("select count(*) from chat").fetchone()[0]
        result = {
            "config": args.config,
            "model": "Qwen3.8-27B-w8a8",
            "offered_request_concurrency": {"initial_seconds": 100, "initial": 60, "steady": 90},
            "isolated_sqlite": str(root / "data/synth_zh_v6/dialogues.sqlite"),
            "isolated_sqlite_rows": rows,
            **summarize_window(stats, factory, args.start, args.end),
            "server": server_evidence(args.server_log),
        }
        opt_ok = args.config == "A" or all(result["server"][key] for key in ("overlay_loaded", "weight_cache_active", "prepare_active", "prepare_capture_active"))
        result["pass"] = bool(stats and factory and result["server"]["graph_capture_completed"] and opt_ok and not result["server"]["graph_fallback_markers"] and not result["server"]["oom_markers"])
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
