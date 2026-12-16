import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

EOS = (0, 36801)
DEFAULT_IMAGE = "tile-acc-910:cann9.2.0-beta.2"
DEFAULT_PYTHON = "/opt/venvs/training/bin/python"
DEFAULT_CANN = "/usr/local/Ascend/cann-9.2.0-beta.2"


def _load_rows(paths, limit, per_shard_limit):
    rows = []
    for path in paths:
        shard_rows = 0
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                value = json.loads(line)
                if not isinstance(value, dict) or "id" not in value:
                    raise ValueError(f"{path}:{line_number}: expected an object with id")
                rows.append(value)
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


def _parse_dies(value):
    dies = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not dies or any(die < 0 for die in dies) or len(set(dies)) != len(dies):
        raise ValueError("--dies must be a comma-separated list of unique non-negative integers")
    return dies


def _core_root(value):
    if value:
        root = Path(value).expanduser().resolve()
    elif os.environ.get("HAIDASS_CORE_ROOT"):
        root = Path(os.environ["HAIDASS_CORE_ROOT"]).expanduser().resolve()
    else:
        spec = importlib.util.find_spec("core")
        if spec and spec.origin:
            root = Path(spec.origin).resolve().parent.parent
        elif Path("/job/src/core.py").is_file():
            root = Path("/job")
        else:
            raise ValueError("pass --core-root or set HAIDASS_CORE_ROOT to the model runtime root")
    if not (root / "src" / "core.py").is_file():
        raise ValueError(f"core runtime not found at {root / 'src' / 'core.py'}")
    return root


def _covered(path, root):
    try:
        return os.path.commonpath((str(path), str(root))) == str(root)
    except ValueError:
        return False


def _docker_command(args, die, core_root, prompt, output, summary, seed):
    root = Path(__file__).resolve().parents[2]
    mounts = [(root, root, "rw"), (core_root, core_root, "ro")]
    model = Path(args.model).expanduser().resolve()
    output_parent = Path(args.output).expanduser().resolve().parent
    for source, mode in ((model, "ro"), (output_parent, "rw")):
        if not any(_covered(source, mounted) for mounted, _, _ in mounts):
            mounts.append((source, source, mode))
    command = ["docker", "run", "--rm", "--name", f"haidass-pr12-die{die}-{os.getpid()}"]
    for device in (f"/dev/davinci{die}", "/dev/davinci_manager", "/dev/devmm_svm", "/dev/hisi_hdc"):
        command.extend(("--device", device))
    for source, target, mode in mounts:
        command.extend(("--volume", f"{source}:{target}:{mode}"))
    for source in (
        "/usr/local/Ascend/driver", "/usr/local/Ascend/firmware",
        "/usr/local/bin/npu-smi", "/usr/local/dcmi", "/etc/ascend_install.info",
    ):
        command.extend(("--volume", f"{source}:{source}:ro"))
    command.extend((
        "--env", f"HAIDASS_PHYSICAL_DIE={die}",
        "--env", f"HAIDASS_ROLLOUT_ROOT={root}",
        "--env", f"HAIDASS_CORE_ROOT={core_root}",
        "--env", "PYTHONDONTWRITEBYTECODE=1",
        "--env", "PYTHONWARNINGS=ignore",
        "--workdir", str(root),
        "--entrypoint", "/bin/bash",
        args.docker_image,
        "-c",
        f'unset ASCEND_RT_VISIBLE_DEVICES; source {args.cann_root}/bin/setenv.bash >/dev/null 2>&1; '
        'export PYTHONPATH="$HAIDASS_CORE_ROOT/src:$HAIDASS_CORE_ROOT:$HAIDASS_ROLLOUT_ROOT:${PYTHONPATH:-}"; '
        'exec "$@"',
        "bash", args.container_python, "-m", "haidass_ascend.infer.rollout_cli",
        "--model", str(model), "--prompts", str(prompt), "--output", str(output),
        "--summary", str(summary), "--group-size", str(args.group_size),
        "--batch-size", str(args.batch_size), "--max-new-tokens", str(args.max_new_tokens),
        "--temperature", str(args.temperature), "--top-p", str(args.top_p),
        "--device", "npu:0", "--max-seq-len", str(args.max_seq_len),
        "--seed", str(seed), "--eos-token-id", *(str(value) for value in args.eos_token_id),
    ))
    for flag in ("native_bf16", "fp32_prefill", "fp32_lm_head", "fp32_norm_head"):
        if getattr(args, flag):
            command.append("--" + flag.replace("_", "-"))
    return command


def _read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def run(args):
    wall_begin = time.perf_counter()
    if args.group_size <= 0 or args.batch_size <= 0 or args.max_new_tokens <= 0:
        raise ValueError("group size, batch size, and max new tokens must be positive")
    if args.temperature <= 0 or not 0 < args.top_p <= 1:
        raise ValueError("temperature must be positive and top_p must be in (0, 1]")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("limit must be positive")
    if args.per_shard_limit is not None and args.per_shard_limit <= 0:
        raise ValueError("per-shard-limit must be positive")
    dies = _parse_dies(args.dies)
    prompt_paths = [Path(path).expanduser().resolve() for path in args.prompts]
    rows = _load_rows(prompt_paths, args.limit, args.per_shard_limit)
    if len(rows) < len(dies):
        raise ValueError("prompt count must be at least the number of dies")
    core_root = _core_root(args.core_root)
    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path = Path(args.summary).expanduser().resolve() if args.summary else output_path.with_suffix(".summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    shards = []
    with tempfile.TemporaryDirectory(prefix=".multi-die-", dir=output_path.parent) as temporary_directory:
        temporary = Path(temporary_directory)
        processes = []
        logs = []
        try:
            for worker_index, die in enumerate(dies):
                begin = len(rows) * worker_index // len(dies)
                end = len(rows) * (worker_index + 1) // len(dies)
                shard_prompt = temporary / f"die{die}.prompts.jsonl"
                with shard_prompt.open("w", encoding="utf-8") as handle:
                    for row in rows[begin:end]:
                        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                shard_output = temporary / f"die{die}.jsonl"
                shard_summary = temporary / f"die{die}.summary.json"
                seed = args.seed + begin * args.group_size
                command = _docker_command(
                    args, die, core_root, shard_prompt, shard_output, shard_summary, seed
                )
                log = (temporary / f"die{die}.log").open("w", encoding="utf-8")
                logs.append(log)
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
                processes.append((die, begin, end, seed, process, log, shard_output, shard_summary))
            failures = []
            for die, begin, end, seed, process, log, shard_output, shard_summary in processes:
                returncode = process.wait()
                log.close()
                if returncode:
                    log_path = Path(log.name)
                    tail = log_path.read_text(encoding="utf-8", errors="replace")[-8000:]
                    failures.append(f"die {die} exited {returncode}:\n{tail}")
                else:
                    summary = json.loads(shard_summary.read_text(encoding="utf-8"))
                    print(f"ROLLOUT_WORKER die={die} " + json.dumps({
                        "prompts": end - begin, "completions": summary["completions"],
                        "wall_seconds": summary["wall_seconds"],
                        "wall_tokens_per_second": summary["wall_tokens_per_second"],
                    }), file=sys.stderr, flush=True)
            if failures:
                raise RuntimeError("\n".join(failures))
        finally:
            for log in logs:
                if not log.closed:
                    log.close()
            for process in processes:
                if process[4].poll() is None:
                    process[4].terminate()
            for process in processes:
                if process[4].poll() is None:
                    process[4].wait()

        merged = [None] * (len(rows) * args.group_size)
        workers = []
        for die, begin, end, seed, process, log, shard_output, shard_summary in processes:
            summary = json.loads(shard_summary.read_text(encoding="utf-8"))
            records = _read_jsonl(shard_output)
            expected = (end - begin) * args.group_size
            if len(records) != expected or summary["completions"] != expected:
                raise RuntimeError(f"die {die} returned {len(records)} records; expected {expected}")
            for local_index, record in enumerate(records):
                row_index, sample_index = divmod(local_index, args.group_size)
                row = rows[begin + row_index]
                if record.get("id") != row["id"] or record.get("sample_idx") != sample_index:
                    raise RuntimeError(f"die {die} returned invalid local ordering at record {local_index}")
                merged[(begin + row_index) * args.group_size + sample_index] = record
            workers.append({
                "die": die, "prompt_begin": begin, "prompt_end": end, "seed": seed,
                "command": _docker_command(
                    args, die, core_root, temporary / f"die{die}.prompts.jsonl",
                    shard_output, shard_summary, seed
                ),
                **summary,
            })
        if any(record is None for record in merged):
            raise RuntimeError("merged rollout contains missing records")
        expected_pairs = [
            (row["id"], sample_index)
            for row in rows for sample_index in range(args.group_size)
        ]
        actual_pairs = [(record["id"], record["sample_idx"]) for record in merged]
        ordering_passed = actual_pairs == expected_pairs
        finite = sum(
            len(record["token_ids"]) == len(record["behavior_logprobs"])
            and all(math.isfinite(value) for value in record["behavior_logprobs"])
            for record in merged
        )
        nonempty = sum(bool(record["text"].strip()) for record in merged)
        replacement_free = sum("\ufffd" not in record["text"] for record in merged)
        generated_tokens = sum(len(record["token_ids"]) for record in merged)
        summary_tokens = sum(worker["generated_tokens"] for worker in workers)
        token_lengths_passed = all(
            len(record["token_ids"]) > 0 for record in merged
        ) and generated_tokens == summary_tokens
        validation = {
            "expected_completions": len(merged),
            "records": len(merged),
            "exact_deterministic_ordering": ordering_passed,
            "finite_behavior_logprobs": finite,
            "nonempty_outputs": nonempty,
            "outputs_without_replacement_characters": replacement_free,
            "eos_finished": sum(bool(record["finished_eos"]) for record in merged),
            "generated_tokens": generated_tokens,
            "worker_summary_tokens": summary_tokens,
            "token_accounting_passed": token_lengths_passed,
        }
        validation["passed"] = (
            ordering_passed and finite == len(merged) and nonempty == len(merged)
            and replacement_free == len(merged) and token_lengths_passed
        )
        if not validation["passed"]:
            raise RuntimeError("merged rollout validation failed: " + json.dumps(validation))
        temporary_output = output_path.with_suffix(output_path.suffix + ".tmp")
        with temporary_output.open("w", encoding="utf-8") as handle:
            for record in merged:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        temporary_output.replace(output_path)

    wall_seconds = time.perf_counter() - wall_begin
    decode_seconds = max(worker["decode_seconds"] for worker in workers)
    generation_seconds = max(worker["generation_seconds"] for worker in workers)
    result = {
        "status": "passed", "verified": True,
        "model": str(Path(args.model).expanduser().resolve()),
        "core_root": str(core_root),
        "prompts_paths": [str(path) for path in prompt_paths],
        "output": str(output_path),
        "dies": dies,
        "worker_count": len(workers),
        "prompt_count": len(rows),
        "per_shard_limit": args.per_shard_limit,
        "group_size": args.group_size,
        "completions": len(merged),
        "generated_tokens": generated_tokens,
        "wall_seconds": wall_seconds,
        "worker_wall_seconds": max(worker["wall_seconds"] for worker in workers),
        "worker_wall_tokens_per_second": generated_tokens / max(
            worker["wall_seconds"] for worker in workers
        ),
        "decode_seconds": decode_seconds,
        "generation_seconds": generation_seconds,
        "decode_tokens_per_second": generated_tokens / decode_seconds,
        "end_to_end_tokens_per_second": generated_tokens / generation_seconds,
        "wall_tokens_per_second": generated_tokens / wall_seconds,
        "aggregate_worker_decode_seconds": sum(worker["decode_seconds"] for worker in workers),
        "aggregate_worker_generation_seconds": sum(worker["generation_seconds"] for worker in workers),
        "batch_size": args.batch_size,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "native_bf16": args.native_bf16,
        "fp32_prefill": args.fp32_prefill,
        "fp32_lm_head": args.fp32_lm_head,
        "fp32_norm_head": args.fp32_norm_head,
        "seed": args.seed,
        "eos_token_id": list(args.eos_token_id),
        "docker_image": args.docker_image,
        "ascend_rt_visible_devices_inside_workers": None,
        "validation": validation,
        "workers": workers,
    }
    _write_json(summary_path, result)
    print(json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description="Deterministic multi-die Ascend GRPO rollout")
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompts", required=True, nargs="+")
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary")
    parser.add_argument("--dies", required=True, help="comma-separated physical dies, for example 2,3,4,5,6,7")
    parser.add_argument("--core-root", help="model runtime containing src/core.py and base/")
    parser.add_argument("--docker-image", default=DEFAULT_IMAGE)
    parser.add_argument("--container-python", default=DEFAULT_PYTHON)
    parser.add_argument("--cann-root", default=DEFAULT_CANN)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--native-bf16", action="store_true")
    parser.add_argument("--fp32-prefill", action="store_true")
    parser.add_argument("--fp32-lm-head", action="store_true")
    parser.add_argument("--fp32-norm-head", action="store_true")
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--eos-token-id", type=int, nargs="+", default=list(EOS))
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--per-shard-limit", type=int)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
