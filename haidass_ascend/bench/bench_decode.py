import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from ..infer.aclgraph_engine import (
    Engine,
    chat_ids,
    decode_sequences,
    ngram_last,
    pad,
    sample_nucleus,
)

PARITY_PROMPTS = [
    ["My dog is Pip.", "Got it.", "What is his name?"],
    ["Help me pack.", "Where to?", "Oslo in winter."],
    ["Write to Liz.", "Hi Liz, lunch today?", "Change today to Friday."],
    ["I like jazz.", "Any favorite artists?", "Give two names."],
]


def cpu_self_test():
    vocab = 17
    ngram = SimpleNamespace(
        V=vocab,
        oov=0,
        bigram_keys=torch.tensor([vocab + 2, 2 * vocab + 3, 4 * vocab + 5]),
        bigram_rows=torch.tensor([10, 20, 30]),
        trigram_keys=torch.tensor([vocab + 2, (vocab + 2) * vocab + 3]),
        trigram_rows=torch.tensor([100, 200]),
    )
    tail = torch.tensor([[0, 1], [2, 4]])
    bounds = torch.tensor([[True, False], [False, True]])
    token = torch.tensor([[2], [5]])
    boundary = torch.zeros((2, 1), dtype=torch.bool)
    outputs = []
    for backend in ("searchsorted", "binary"):
        row = ngram_last(ngram, tail, bounds, token, boundary, backend)
        assert row.tolist() == [[100], [30]], (backend, row)
        outputs.append(row)
    assert torch.equal(outputs[0], outputs[1])
    logits = torch.zeros((2, 36864))
    uniform = torch.tensor([0.2, 0.8])
    sampled, logprob = sample_nucleus(logits, uniform, temperature=0.8, top_p=0.95)
    assert sampled.shape == (2,) and logprob.shape == (2,)
    assert torch.isfinite(logprob).all()
    assert not ((sampled == 36800) | (sampled >= 36802)).any()
    sequences = [[11, 12, 36801, 13], [14, 0, 15]]
    decoded = decode_sequences(sequences, _CharacterTokenizer())
    assert decoded[0]["tokens"] == 2 and decoded[0]["eos"]
    assert decoded[1]["tokens"] == 1 and decoded[1]["eos"]
    assert pad([[1, 2], [3]]).tolist() == [[1, 2], [36802, 3]]
    return {"passed": True, "ngram_backends": ["searchsorted", "binary"], "sampler": True}


class _CharacterTokenizer:
    @staticmethod
    def decode(tokens, skip_special_tokens=True):
        return "".join(chr(token) for token in tokens)


@torch.inference_mode()
def verify_parity(engine, reference_engine=None):
    prompts = [chat_ids(history) for history in PARITY_PROMPTS]
    x = pad(prompts)
    reference_engine = reference_engine or engine
    ngram = reference_engine.m.ngram
    official_forward = ngram.forward

    def lookup(ids, boundary):
        bigram, trigram = reference_engine.lookup.rows(ids.cpu(), boundary.cpu())
        rows = torch.where(trigram != 0, trigram, bigram).to(reference_engine.device)
        return torch.nn.functional.linear(
            torch.nn.functional.embedding(rows, ngram.table), ngram.proj
        )

    ngram.forward = lookup
    errors = []
    matches = []
    trace = []
    fast_trace = []
    mismatches = []
    started = time.perf_counter()
    try:
        for step in range(8):
            fast = engine.start(x) if step == 0 else engine.step(x[:, -1:])
            reference = reference_engine.net(
                input_ids=x.to(reference_engine.device),
                attention_mask=(x != 36802).long().to(reference_engine.device),
                use_cache=False,
                logits_to_keep=1,
            ).logits[:, 0]
            errors.append((fast - reference).abs().max().item())
            fast_token = fast.argmax(-1).cpu()
            token = reference.argmax(-1).cpu()
            matches.append((fast_token == token).sum().item())
            trace.append(token.tolist())
            fast_trace.append(fast_token.tolist())
            for row in (fast_token != token).nonzero().flatten().tolist():
                fast_top = fast[row].float().topk(2)
                reference_top = reference[row].float().topk(2)
                mismatches.append({
                    "step": step,
                    "row": row,
                    "fast_token": fast_token[row].item(),
                    "reference_token": token[row].item(),
                    "fast_top2_tokens": fast_top.indices.cpu().tolist(),
                    "fast_top2_logits": fast_top.values.cpu().tolist(),
                    "reference_top2_tokens": reference_top.indices.cpu().tolist(),
                    "reference_top2_logits": reference_top.values.cpu().tolist(),
                    "reference_top2_margin": (
                        reference_top.values[0] - reference_top.values[1]
                    ).item(),
                })
            x = torch.cat((x, token[:, None]), 1)
    finally:
        ngram.forward = official_forward
    result = dict(
        passed=sum(matches) == 32 and max(errors) < 1e-3,
        prompts=4,
        greedy_steps=8,
        matched=sum(matches),
        total=32,
        max_logit_diff=max(errors),
        logit_tolerance=1e-3,
        seconds=time.perf_counter() - started,
        errors=errors,
        tokens=trace,
        fast_tokens=fast_trace,
        mismatches=mismatches,
    )
    return result


def load_histories(path, batch):
    if path and Path(path).is_file():
        rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line]
        histories = [[row["prompts"][0]] for row in rows]
    else:
        histories = PARITY_PROMPTS
    return [histories[i % len(histories)] for i in range(batch)]


@torch.inference_mode()
def measure(engine, histories, cap, warmups):
    for _ in range(warmups):
        engine.generate(histories, cap=cap, stop_at_eos=False, time_generation=True)
    output = engine.generate(
        histories, cap=cap, stop_at_eos=False, time_generation=True
    )
    speed = output["speed"]
    speed["batch"] = len(histories)
    speed["cap"] = cap
    speed["passed"] = speed["graph_replays"] == cap - 1 if engine.use_graph else True
    return speed


def write_report(path, report):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="/mnt/data1/mzy/haidass2_chat_20261213/base")
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 16, 100, 256])
    parser.add_argument("--cap", type=int, default=96)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--prompt-file", default="/mnt/data1/mzy/haidass2_en_chat_v2/eval/v2_bench.jsonl")
    parser.add_argument("--report", default="docs/pr1_decode_bench.json")
    parser.add_argument("--no-graph", action="store_true")
    parser.add_argument("--attention", choices=["fused", "eager"], default="fused")
    parser.add_argument("--ngram-backend", choices=["searchsorted", "binary"], default="searchsorted")
    parser.add_argument("--skip-parity", action="store_true")
    parser.add_argument("--skip-speed", action="store_true")
    parser.add_argument("--cpu-self-test", action="store_true")
    args = parser.parse_args()
    if args.cpu_self_test:
        print(json.dumps(cpu_self_test(), indent=2))
        return
    engine = Engine(
        args.checkpoint,
        device=args.device,
        use_graph=not args.no_graph,
        attention=args.attention,
        ngram_backend=args.ngram_backend,
    )
    report = dict(
        status="running",
        verified=False,
        checkpoint=args.checkpoint,
        device=args.device,
        graph=not args.no_graph,
        attention=args.attention,
        ngram_backend=args.ngram_backend,
        baseline={"batch": 100, "tokens_per_second": 2074.3183904834746},
        benchmarks=[],
    )
    try:
        if not args.skip_parity:
            report["parity"] = verify_parity(engine)
            print("PARITY", json.dumps(report["parity"]), flush=True)
            if not report["parity"]["passed"]:
                raise AssertionError("numerical parity gate failed")
        if not args.skip_speed:
            for batch in args.batches:
                histories = load_histories(args.prompt_file, batch)
                speed = measure(engine, histories, args.cap, args.warmups)
                speed["speedup_vs_baseline"] = speed["tokens_per_second"] / 2074.3183904834746
                report["benchmarks"].append(speed)
                print("SPEED", json.dumps(speed), flush=True)
                if not speed["passed"]:
                    raise AssertionError("graph replay count gate failed")
                engine.release()
        report["status"] = "passed"
        report["verified"] = True
    except Exception as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        write_report(args.report, report)


if __name__ == "__main__":
    main()
