#!/usr/bin/env python3
import argparse
import csv
import json
import re
from pathlib import Path


def latest_rank_traces(trace_root, mode):
    selected = {}
    for path in trace_root.glob(f"{mode}_rank*_ascend_pt"):
        match = re.search(r"_rank(\d+)_\d+_(\d{17})_ascend_pt$", path.name)
        statistic = path / "ASCEND_PROFILER_OUTPUT" / "op_statistic.csv"
        if match and statistic.is_file() and (match.group(1) not in selected or int(match.group(2)) > int(selected[match.group(1)][0])):
            selected[match.group(1)] = (match.group(2), path)
    selected = {rank: value[1] for rank, value in selected.items()}
    return dict(sorted(selected.items()))


def read_ops(trace_path):
    path = trace_path / "ASCEND_PROFILER_OUTPUT" / "op_statistic.csv"
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    operations = [{
        "op": row["OP Type"],
        "core": row["Core Type"],
        "count": int(row["Count"]),
        "total_us": float(row["Total Time(us)"]),
        "avg_us": float(row["Avg Time(us)"]),
        "max_us": float(row["Max Time(us)"]),
        "ratio_pct": float(row["Ratio(%)"]),
    } for row in rows]
    operations.sort(key=lambda item: item["total_us"], reverse=True)
    return operations


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode")
    parser.add_argument("trace_root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    traces = latest_rank_traces(args.trace_root, args.mode)
    if not traces:
        raise SystemExit(f"No parsed {args.mode} op_statistic.csv files below {args.trace_root}")
    ranks = {}
    for rank, path in traces.items():
        operations = read_ops(path)
        ranks[rank] = {
            "trace": str(path),
            "total_device_us": sum(item["total_us"] for item in operations),
            "top15": operations[:15],
            "allreduce": [item for item in operations if "allreduce" in item["op"].lower()],
        }
    result = {"mode": args.mode, "source": "ASCEND_PROFILER_OUTPUT/op_statistic.csv", "ranks": ranks}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
