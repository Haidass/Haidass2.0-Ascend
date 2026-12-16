import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

from .aclgraph_engine import EOS, chat_ids
from .ascendc_engine import Engine


def _messages(value, line_number):
    if not isinstance(value, list) or not value:
        raise ValueError(f"line {line_number}: messages must be a non-empty list")
    turns = []
    for message in value:
        if isinstance(message, str):
            turns.append(message)
            continue
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise ValueError(f"line {line_number}: each message needs string content")
        if message.get("role") not in ("user", "assistant"):
            raise ValueError(f"line {line_number}: message roles must be user or assistant")
        turns.append(message["content"])
    return turns


def load_prompts(paths, limit=None, per_shard_limit=None):
    if isinstance(paths, (str, Path)):
        paths = [paths]
    rows = []
    for path in paths:
        shard_rows = 0
        with Path(path).open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                value = json.loads(line)
                if not isinstance(value, dict) or "id" not in value:
                    raise ValueError(f"line {line_number}: expected an object with id")
                if "prompt_ids" in value:
                    prompt_ids = value["prompt_ids"]
                    if (
                        not isinstance(prompt_ids, list)
                        or not prompt_ids
                        or any(not isinstance(token, int) or token < 0 for token in prompt_ids)
                    ):
                        raise ValueError(f"line {line_number}: prompt_ids must be positive-length ints")
                else:
                    messages = value.get("messages", value.get("prompts"))
                    turns = _messages(messages, line_number)
                    prompt_ids = chat_ids(turns)
                rows.append({"id": value["id"], "prompt_ids": prompt_ids})
                shard_rows += 1
                if per_shard_limit is not None and shard_rows == per_shard_limit:
                    break
                if limit is not None and len(rows) == limit:
                    break
        if limit is not None and len(rows) == limit:
            break
    if not rows:
        raise ValueError("prompt file contains no prompts")
    return rows


def _write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def run(args):
    if args.device != "npu:0" or os.environ.get("ASCEND_RT_VISIBLE_DEVICES") is not None:
        raise ValueError("rollout CLI requires npu:0 with ASCEND_RT_VISIBLE_DEVICES unset")
    if args.group_size <= 0 or args.batch_size <= 0 or args.max_new_tokens <= 0:
        raise ValueError("group size, batch size, and max new tokens must be positive")
    if args.eos_check_interval <= 0:
        raise ValueError("EOS check interval must be positive")
    if args.group_size > args.batch_size:
        raise ValueError("group size must not exceed batch size")
    if args.temperature <= 0 or not 0 < args.top_p <= 1:
        raise ValueError("temperature must be positive and top_p must be in (0, 1]")
    prompt_paths = (
        [str(args.prompts)] if isinstance(args.prompts, (str, Path))
        else [str(path) for path in args.prompts]
    )
    prompts = load_prompts(prompt_paths, args.limit, args.per_shard_limit)
    prompts_per_batch = args.batch_size // args.group_size
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    summary_path = Path(args.summary) if args.summary else None
    if summary_path:
        summary_path.parent.mkdir(parents=True, exist_ok=True)

    wall_begin = time.perf_counter()
    engine_options = {}
    if args.attention is not None:
        engine_options["attention"] = args.attention
    engine = Engine(
        args.model,
        device=args.device,
        max_seq_len=args.max_seq_len,
        use_graph=True,
        native_bf16=args.native_bf16,
        fp32_prefill=args.fp32_prefill,
        fp32_lm_head=args.fp32_lm_head,
        fp32_norm_head=args.fp32_norm_head,
        **engine_options,
    )
    required_cache_len = max(len(row["prompt_ids"]) for row in prompts) + args.max_new_tokens
    if required_cache_len > args.max_seq_len:
        raise ValueError("prompt plus max new tokens exceeds max sequence length")
    max_cache_len = args.max_cache_len or min(
        (required_cache_len + 127) // 128 * 128, args.max_seq_len
    )
    if not required_cache_len <= max_cache_len <= args.max_seq_len:
        raise ValueError("max cache length must contain the global prompt and generation length")
    generated_tokens = 0
    decode_seconds = 0.0
    generation_seconds = 0.0
    prefill_seconds = 0.0
    prefill_prompts = 0
    batch_summaries = []
    completions = 0
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            for batch_index, prompt_begin in enumerate(
                range(0, len(prompts), prompts_per_batch)
            ):
                batch = [
                    (row, sample_idx)
                    for row in prompts[prompt_begin:prompt_begin + prompts_per_batch]
                    for sample_idx in range(args.group_size)
                ]
                rollout = engine.generate_batch(
                    [row["prompt_ids"] for row, _ in batch],
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    eos_token_id=tuple(args.eos_token_id),
                    seed=args.seed + prompt_begin * args.group_size,
                    group_size=args.group_size,
                    max_cache_len=max_cache_len,
                    eos_check_interval=args.eos_check_interval,
                )
                for index, (row, sample_idx) in enumerate(batch):
                    result = rollout["results"][index]
                    length = result["tokens"] + int(result["eos"])
                    token_ids = rollout["sequences"][index][:length]
                    logprobs = rollout["behavior_logprobs"][index][:length]
                    if len(token_ids) != len(logprobs) or not all(map(math.isfinite, logprobs)):
                        raise RuntimeError("engine returned invalid behavior logprobs")
                    record = {
                        "id": row["id"],
                        "sample_idx": sample_idx,
                        "text": result["text"],
                        "token_ids": token_ids,
                        "behavior_logprobs": logprobs,
                        "finished_eos": result["eos"],
                    }
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    generated_tokens += length
                    completions += 1
                handle.flush()
                speed = rollout["speed"]
                decode_seconds += speed["seconds"]
                generation_seconds += speed["total_seconds"]
                prefill_seconds += speed["prefill_seconds"]
                prefill_prompts += speed["prefill_prompts"]
                batch_summary = {
                    "batch_index": batch_index,
                    "batch_size": len(batch),
                    "unique_prompts": speed["unique_prompts"],
                    "prefill_prompts": speed["prefill_prompts"],
                    "group_size": speed["group_size"],
                    "prefill_broadcast": speed["prefill_broadcast"],
                    "decode_steps": speed["decode_steps"],
                    "ms_per_step": speed["ms_per_step"],
                    "generated": speed["generated"],
                    "decode_seconds": speed["seconds"],
                    "generation_seconds": speed["total_seconds"],
                    "prefill_seconds": speed["prefill_seconds"],
                    "graph_captures": speed["graph_captures"],
                    "graph_replays": speed["graph_replays"],
                    "cache_capacity": speed["cache_capacity"],
                    "eos_check_interval": speed["eos_check_interval"],
                    "eos_host_syncs": speed["eos_host_syncs"],
                    "executed_tokens": speed["executed_tokens"],
                    "executed_tokens_per_second": speed["executed_tokens_per_second"],
                    "decode_tokens_per_second": speed["tokens_per_second"],
                    "end_to_end_tokens_per_second": speed["end_to_end_tokens_per_second"],
                    "early_stopped": speed["early_stopped"],
                }
                batch_summaries.append(batch_summary)
                print("ROLLOUT_BATCH " + json.dumps(batch_summary), file=sys.stderr, flush=True)
        temporary.replace(output_path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    finally:
        engine.release()
    wall_seconds = time.perf_counter() - wall_begin
    summary = {
        "status": "passed",
        "verified": True,
        "model": args.model,
        "prompts_path": prompt_paths[0] if len(prompt_paths) == 1 else prompt_paths,
        "prompts_paths": prompt_paths,
        "prompt_shard_count": len(prompt_paths),
        "output": str(output_path),
        "prompt_count": len(prompts),
        "per_shard_limit": args.per_shard_limit,
        "group_size": args.group_size,
        "completions": completions,
        "generated_tokens": generated_tokens,
        "wall_seconds": wall_seconds,
        "decode_seconds": decode_seconds,
        "generation_seconds": generation_seconds,
        "prefill_seconds": prefill_seconds,
        "prefill_prompts": prefill_prompts,
        "duplicated_prefill_prompts_avoided": completions - prefill_prompts,
        "decode_tokens_per_second": generated_tokens / decode_seconds,
        "end_to_end_tokens_per_second": generated_tokens / generation_seconds,
        "wall_tokens_per_second": generated_tokens / wall_seconds,
        "executed_tokens": sum(row["executed_tokens"] for row in batch_summaries),
        "executed_tokens_per_second": (
            sum(row["executed_tokens"] for row in batch_summaries) / decode_seconds
        ),
        "batch_size": args.batch_size,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "native_bf16": args.native_bf16,
        "attention": engine.attention,
        "max_cache_len": max_cache_len,
        "eos_check_interval": args.eos_check_interval,
        "fp32_prefill": engine.fp32_prefill,
        "prefill_dtype": (
            "float32" if not args.native_bf16 or engine.fp32_prefill else "bfloat16"
        ),
        "fp32_lm_head": engine.fp32_lm_head,
        "fp32_norm_head": engine.fp32_norm_head,
        "seed": args.seed,
        "eos_token_id": list(args.eos_token_id),
        "batches": batch_summaries,
    }
    if summary_path:
        _write_json(summary_path, summary)
    print(json.dumps(summary), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Batched native Ascend GRPO rollout")
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompts", required=True, nargs="+")
    parser.add_argument("--output", required=True)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--native-bf16", action="store_true")
    parser.add_argument(
        "--attention", choices=["eager", "fused", "incre_flash", "sdpa"]
    )
    parser.add_argument("--eos-check-interval", type=int, default=8)
    parser.add_argument(
        "--fp32-prefill",
        action="store_true",
        help="run prefill in FP32 before native BF16 graph decode",
    )
    parser.add_argument("--fp32-lm-head", action="store_true")
    parser.add_argument("--fp32-norm-head", action="store_true")
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--max-cache-len", type=int)
    parser.add_argument("--eos-token-id", type=int, nargs="+", default=list(EOS))
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--per-shard-limit", type=int)
    parser.add_argument("--summary")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
