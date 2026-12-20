#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
import re
import statistics


ARMS = (
    "short-k1",
    "short-k2",
    "short-k3",
    "long-baseline",
    "long-k1",
    "long-k2",
    "long-k3",
)


def token_agreement(expected, actual):
    exact_records = 0
    matching_positions = 0
    total_positions = 0
    for reference, candidate in zip(expected, actual):
        reference_ids = reference.get("token_ids")
        candidate_ids = candidate.get("token_ids")
        if reference_ids is None or candidate_ids is None:
            equal = reference.get("text") == candidate.get("text")
            exact_records += equal
            continue
        exact_records += reference_ids == candidate_ids
        total_positions += max(len(reference_ids), len(candidate_ids))
        matching_positions += sum(a == b for a, b in zip(reference_ids, candidate_ids))
    return {
        "exact_records": exact_records,
        "compared_records": min(len(expected), len(actual)),
        "record_count_match": len(expected) == len(actual),
        "matching_token_positions": matching_positions,
        "total_token_positions": total_positions,
        "token_agreement_pct": 100 * matching_positions / total_positions if total_positions else None,
    }


def acceptance_metrics(log, k):
    runs = {}
    current_run = 0
    interval_means = {}
    pattern = re.compile(
        r"Mean acceptance length:\s*([0-9.]+).*?"
        r"Accepted:\s*(\d+) tokens,\s*Drafted:\s*(\d+) tokens.*?"
        r"Avg Draft acceptance rate:\s*([0-9.]+)%"
    )
    for line in log.splitlines():
        start = re.search(r"BENCH_MEASURED_RUN_START=(\d+)", line)
        if start:
            current_run = int(start.group(1))
        match = pattern.search(line)
        if not match:
            continue
        bucket = runs.setdefault(current_run, {"accepted_tokens": 0, "drafted_tokens": 0, "intervals": 0})
        bucket["accepted_tokens"] += int(match.group(2))
        bucket["drafted_tokens"] += int(match.group(3))
        bucket["intervals"] += 1
        interval_means.setdefault(current_run, []).append(float(match.group(1)))
    result = {}
    for run, counts in runs.items():
        accepted = counts["accepted_tokens"]
        drafted = counts["drafted_tokens"]
        result[str(run)] = {
            **counts,
            "draft_acceptance_rate_pct": 100 * accepted / drafted if drafted else None,
            "mean_acceptance_length_from_totals": 1 + k * accepted / drafted if k and drafted else None,
            "mean_acceptance_length_interval_mean": (
                statistics.fmean(interval_means[run]) if interval_means.get(run) else None
            ),
            "mean_acceptance_length_note": "Aggregate uses 1 + k * accepted/drafted; interval means are unweighted vLLM log values.",
        }
    measured = {key: value for key, value in result.items() if key != "0"}
    all_measured = list(measured.values())
    accepted = sum(value["accepted_tokens"] for value in all_measured)
    drafted = sum(value["drafted_tokens"] for value in all_measured)
    return {
        "per_run": result,
        "measured_accepted_tokens": accepted,
        "measured_drafted_tokens": drafted,
        "draft_acceptance_rate_pct": 100 * accepted / drafted if drafted else None,
        "mean_acceptance_length": 1 + k * accepted / drafted if k and drafted else None,
        "log_intervals": sum(value["intervals"] for value in all_measured),
        "warmup_included_in_aggregate": False,
    }


def chinese_quality(records):
    entries = []
    for index, record in enumerate(records[:16]):
        text = record["text"]
        controls = [ord(char) for char in text if ord(char) < 32 and char not in "\n\t\r"]
        garbled = "�" in text or bool(controls)
        cjk = len(re.findall(r"[㐀-鿿]", text))
        entries.append({
            "index": index,
            "text": text,
            "cjk_characters": cjk,
            "control_codepoints": controls,
            "zero_garbling": not garbled,
            "contains_chinese": cjk > 0,
        })
    return {
        "prompt_count": len(entries),
        "zero_garbling_count": sum(item["zero_garbling"] for item in entries),
        "contains_chinese_count": sum(item["contains_chinese"] for item in entries),
        "automatic_pass_count": sum(item["zero_garbling"] and item["contains_chinese"] for item in entries),
        "entries": entries,
    }


def hbm_metrics(path):
    if not path or not path.exists():
        return {"sample_count": 0, "peak_hbm_gib": None, "samples": str(path) if path else None}
    samples = []
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split("\t")
        if len(fields) != 5:
            continue
        try:
            samples.append({
                "epoch": int(fields[0]),
                "aicore_pct": int(fields[1]) if fields[1].isdigit() else None,
                "hbm_pct": float(fields[2]),
                "hbm_capacity_mb": float(fields[3]),
                "hbm_mb": float(fields[4]),
            })
        except ValueError:
            continue
    peak = max(samples, key=lambda item: item["hbm_mb"], default=None)
    return {
        "sample_count": len(samples),
        "peak_hbm_gib": peak["hbm_mb"] / 1024 if peak else None,
        "peak_hbm_pct": peak["hbm_pct"] if peak else None,
        "hbm_capacity_gib": peak["hbm_capacity_mb"] / 1024 if peak else None,
        "peak_aicore_pct": max((item["aicore_pct"] or 0 for item in samples), default=0),
        "samples": str(path),
    }


def summarize_arm(args):
    raw = json.loads(args.result.read_text(encoding="utf-8"))
    log = args.log.read_text(encoding="utf-8", errors="replace")
    spec = raw["engine"].get("speculative_config")
    k = spec["num_speculative_tokens"] if spec else 0
    runs = []
    reference = None
    if raw.get("parity", {}).get("reference"):
        reference_path = Path(raw["parity"]["reference"])
        reference = json.loads(reference_path.read_text(encoding="utf-8"))["records"]
    for measured in raw["measured_runs"]:
        metrics = measured["metrics"]
        runs.append({
            "run": measured["run"],
            "requests": metrics["requests"],
            "output_tokens": metrics["output_tokens"],
            "elapsed_s": metrics["elapsed_s"],
            "output_tok_s": metrics["output_tok_s"],
            "request_latency_p50_s": metrics["request_latency_p50_s"],
            "request_latency_p95_s": metrics["request_latency_p95_s"],
            "ttft_p50_s": metrics.get("ttft_p50_s"),
            "no_mtp_parity": token_agreement(reference, measured["records"]) if reference else None,
        })
    median = statistics.median(run["output_tok_s"] for run in runs)
    baseline = args.baseline if args.baseline is not None else median
    quality = chinese_quality(raw["records"])
    quality_path = args.run / "chinese_quality_16.json"
    quality_path.write_text(json.dumps(quality, ensure_ascii=False, indent=2), encoding="utf-8")
    fallback = re.findall(r"graph fallback:|ACLGraph fallback|falling back to eager", log, re.IGNORECASE)
    capture = {
        "requested_mode": raw["engine"]["compilation_config"]["cudagraph_mode"],
        "requested_capture_sizes": raw["engine"]["compilation_config"]["cudagraph_capture_sizes"],
        "aclgraph_capture_finished": "Graph capturing finished" in log,
        "aclgraph_replayed": "Replaying aclgraph" in log,
        "graph_fallback_markers": fallback[:20],
        "zero_graph_fallback": not fallback,
        "gdn_weight_cache_active": "PHASE3_GDN_WEIGHT_CACHE_ACTIVE" in log,
        "gdn_prepare_active": "PHASE2_GDN_FUSED_ACTIVE" in log,
        "gdn_prepare_capture": "PHASE2_GDN_FUSED_CAPTURE_ACTIVE" in log,
        "spec_decoding_metrics_seen": "SpecDecoding metrics:" in log,
    }
    mutual = token_agreement(
        raw["measured_runs"][0]["records"], raw["measured_runs"][1]["records"]
    ) if len(raw["measured_runs"]) == 2 else None
    result = {
        "wave": "6",
        "arm": args.arm,
        "run": str(args.run),
        "raw_result": str(args.result),
        "model": raw["engine"]["model"],
        "tensor_parallel_size": raw["engine"]["tensor_parallel_size"],
        "use_gdn_opt": True,
        "max_num_seqs": raw["engine"]["max_num_seqs"],
        "gpu_memory_utilization": raw["engine"]["gpu_memory_utilization"],
        "language_model_only": raw["engine"].get("language_model_only", False),
        "mamba_cache_mode": raw["engine"].get("mamba_cache_mode"),
        "enable_prefix_caching": raw["engine"].get("enable_prefix_caching"),
        "speculative_config": spec,
        "k": k,
        "max_tokens": raw["sampling"]["max_tokens"],
        "requests": raw["metrics"]["requests"],
        "median_output_tok_s": median,
        "baseline_output_tok_s": baseline,
        "delta_output_tok_s": median - baseline,
        "delta_vs_baseline_pct": 100 * (median / baseline - 1) if baseline else None,
        "measured_runs": runs,
        "mutual_pass_determinism": mutual,
        "deterministic": bool(
            mutual and mutual["exact_records"] == raw["metrics"]["requests"] and mutual["record_count_match"]
        ),
        "acceptance": acceptance_metrics(log, k) if k else None,
        "capture": capture,
        "hbm": hbm_metrics(args.hbm),
        "chinese_quality_16": str(quality_path),
        "quality_zero_garbling_count": quality["zero_garbling_count"],
        "quality_automatic_pass_count": quality["automatic_pass_count"],
        "log": str(args.log),
    }
    result["passed"] = (
        len(runs) == 2
        and all(run["requests"] == raw["metrics"]["requests"] for run in runs)
        and result["deterministic"]
        and capture["aclgraph_capture_finished"]
        and capture["aclgraph_replayed"]
        and capture["zero_graph_fallback"]
        and capture["gdn_weight_cache_active"]
        and quality["zero_garbling_count"] == 16
        and quality["automatic_pass_count"] == 16
        and (not k or (result["acceptance"]["log_intervals"] > 0 and capture["spec_decoding_metrics_seen"]))
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.run / "e2e.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "arm": args.arm,
        "median_output_tok_s": median,
        "delta_vs_baseline_pct": result["delta_vs_baseline_pct"],
        "acceptance": result["acceptance"],
        "peak_hbm_gib": result["hbm"]["peak_hbm_gib"],
        "quality_automatic_pass_count": quality["automatic_pass_count"],
        "deterministic": result["deterministic"],
        "passed": result["passed"],
        "output": str(args.output),
    }, ensure_ascii=False, indent=2), flush=True)
    if not result["passed"]:
        raise SystemExit(2)


def aggregate(args):
    root = args.results_root
    arms = {}
    for arm in ARMS:
        path = root / f"{arm}_e2e.json"
        if path.exists():
            arms[arm] = json.loads(path.read_text(encoding="utf-8"))
    long_baseline = arms.get("long-baseline", {}).get("median_output_tok_s")
    for name, arm in arms.items():
        restoration_path = Path(arm["run"]) / "restoration.json"
        restoration = json.loads(restoration_path.read_text(encoding="utf-8")) if restoration_path.exists() else None
        arm["restoration"] = restoration
        arm["restored"] = bool(restoration and restoration["restored"])
        if name.startswith("long-") and name != "long-baseline" and long_baseline:
            arm["baseline_output_tok_s"] = long_baseline
            arm["delta_output_tok_s"] = arm["median_output_tok_s"] - long_baseline
            arm["delta_vs_baseline_pct"] = 100 * (arm["median_output_tok_s"] / long_baseline - 1)
    long_candidates = {
        name: arm for name, arm in arms.items()
        if name.startswith("long-k") and arm.get("passed") and arm.get("restored")
    }
    best_name = max(long_candidates, key=lambda name: long_candidates[name]["median_output_tok_s"], default=None)
    best = long_candidates.get(best_name) if best_name else None
    restorations = [arm["restoration"] for arm in arms.values() if arm.get("restoration")]
    result = {
        "wave": "6",
        "model": "/home/models/Qwen3.8-27B-w8a8",
        "configuration": {
            "tensor_parallel_size": 1,
            "use_gdn_opt": True,
            "max_num_seqs": 96,
            "gpu_memory_utilization": 0.82,
            "language_model_only": True,
            "mamba_cache_mode": "align",
            "enable_prefix_caching": True,
            "graph_mode": "FULL_DECODE_ONLY",
            "measured_runs_per_arm": 2,
        },
        "short_baseline_output_tok_s": 134.98811286572086,
        "long_baseline_output_tok_s": long_baseline,
        "arms": arms,
        "required_short_arms_present": all(name in arms for name in ("short-k1", "short-k2", "short-k3")),
        "required_long_arms_present": (
            "long-baseline" in arms
            and "long-k1" in arms
            and ("long-k2" in arms or "long-k3" in arms)
        ),
        "all_present_arms_passed": all(arm.get("passed") for arm in arms.values()),
        "all_present_arms_restored": all(arm.get("restored") for arm in arms.values()),
        "dies_1_15_container_ids_unchanged": bool(restorations) and all(
            restoration["dies_1_15_container_ids_unchanged"] for restoration in restorations
        ),
        "die0_borrows_within_deadline": bool(restorations) and all(
            restoration["die0_borrow_within_deadline"] for restoration in restorations
        ),
        "best_long_arm": best_name,
        "best_long_output_tok_s": best["median_output_tok_s"] if best else None,
        "best_long_delta_vs_baseline_pct": best["delta_vs_baseline_pct"] if best else None,
        "best_long_mean_acceptance_length": best["acceptance"]["mean_acceptance_length"] if best else None,
        "best_long_draft_acceptance_rate_pct": best["acceptance"]["draft_acceptance_rate_pct"] if best else None,
        "best_long_peak_hbm_gib": best["hbm"]["peak_hbm_gib"] if best else None,
        "best_long_quality_zero_garbling_count": best["quality_zero_garbling_count"] if best else None,
        "canary_gate": {
            "positive_long_decode_gain": bool(best and best["delta_vs_baseline_pct"] > 0),
            "best_long_deterministic": bool(best and best["deterministic"]),
            "best_long_zero_garbling_16": bool(best and best["quality_zero_garbling_count"] == 16),
            "best_long_aclgraph_verified": bool(
                best and best["capture"]["aclgraph_capture_finished"] and best["capture"]["aclgraph_replayed"]
            ),
            "die0_restore_verified": bool(best and best["restored"]),
        },
    }
    result["ready_for_wave6b_die0_canary"] = (
        result["required_short_arms_present"]
        and result["required_long_arms_present"]
        and result["all_present_arms_passed"]
        and result["all_present_arms_restored"]
        and result["dies_1_15_container_ids_unchanged"]
        and result["die0_borrows_within_deadline"]
        and all(result["canary_gate"].values())
    )
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "arms"}, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    arm = sub.add_parser("arm")
    arm.add_argument("--arm", required=True)
    arm.add_argument("--run", type=Path, required=True)
    arm.add_argument("--result", type=Path, required=True)
    arm.add_argument("--log", type=Path, required=True)
    arm.add_argument("--hbm", type=Path)
    arm.add_argument("--baseline", type=float)
    arm.add_argument("--output", type=Path, required=True)
    arm.set_defaults(func=summarize_arm)
    combine = sub.add_parser("aggregate")
    combine.add_argument("--results-root", type=Path, required=True)
    combine.add_argument("--output", type=Path, required=True)
    combine.set_defaults(func=aggregate)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
