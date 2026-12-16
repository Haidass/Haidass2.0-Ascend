import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer

from haidass_ascend.tools.transplant_ngram import (
    NGRAM_TENSORS, _chinese_tokens, transplant, validate_ngram_state, verify_lookup_npu,
)


def key_rows(state, order):
    name = "bigram" if order == 2 else "trigram"
    return dict(zip(state[f"model.ngram.{name}_keys"].tolist(),
                    state[f"model.ngram.{name}_rows"].tolist()))


def hit_rate(state, tokens, vocab):
    keys = set(state["model.ngram.bigram_keys"].tolist())
    hits = [int(a * vocab + b in keys) for a, b in zip(tokens[:-1], tokens[1:])]
    return sum(hits) / len(hits)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="/job/base")
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--device", default="npu:0")
    args = parser.parse_args()
    if args.device != "npu:0" or os.environ.get("ASCEND_RT_VISIBLE_DEVICES") != "0":
        raise ValueError("PR21 hardware verification requires physical Die 0 / npu:0")
    base = Path(args.base)
    work = Path(args.work_dir)
    corpus = work / "corpus"
    corpus.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer.from_file(str(base / "tokenizer.json"))
    config = json.loads((base / "config.json").read_text())
    vocab = config["vocab_size"]
    zh = _chinese_tokens(base / "tokenizer.json", vocab)
    zh_ids = np.flatnonzero(zh)
    zh_ids = zh_ids[zh_ids > 2]
    en_ids = np.asarray([i for i in range(3, vocab)
                         if not zh[i] and tokenizer.decode([i]).strip()], dtype=np.int64)
    text = "机器学习需要高质量中文语料，神经网络从大量文本中学习语言规律。"
    target = tokenizer.encode(text, add_special_tokens=False).ids
    rng = np.random.default_rng(20261216)
    ids = np.concatenate((np.tile(target, 100), rng.choice(zh_ids, 220000),
                          rng.choice(en_ids, 180000)))
    np.save(corpus / "shard-0000.npy", ids.astype(np.uint16))
    output = work / "transplanted"
    transplant_report = transplant(base, output, shards=corpus,
                                   tokenizer=base / "tokenizer.json",
                                   zh_ratio=.70, en_ratio=.30, init="zero")
    old = load_file(str(base / "model.safetensors"))
    new = load_file(str(output / "model.safetensors"))
    backbone = [name for name in old if name not in NGRAM_TENSORS]
    assert set(old) == set(new) and all(torch.equal(old[name], new[name]) for name in backbone)
    validation = validate_ngram_state(new, config)
    retained = 0
    for order in (2, 3):
        before = key_rows(old, order)
        after = key_rows(new, order)
        for key in before.keys() & after.keys():
            assert torch.equal(old["model.ngram.table"][before[key]],
                               new["model.ngram.table"][after[key]])
            retained += 1
    before_hit = hit_rate(old, target, vocab)
    after_hit = hit_rate(new, target, vocab)
    assert before_hit < .001 and after_hit > .8
    from core import build
    model = build(ckpt=str(output / "model.safetensors"))
    lookup_tokens = np.concatenate((target[:12], [0], target[:12], [0], rng.choice(en_ids, 24)))
    lookup = verify_lookup_npu(model.model.ngram, lookup_tokens, args.device)
    assert lookup["passed"]
    smoke = work / "smoke_data"
    smoke.mkdir(exist_ok=True)
    rng = np.random.default_rng(21)
    x = rng.choice(zh_ids, (5, 2048)).astype(np.uint16)
    y = np.full((5, 2048), -100, dtype=np.int32)
    boundary = np.zeros((5, 2048), dtype=bool)
    boundary[:, 0] = True
    np.savez(smoke / "shard-0000.npz", input_ids=x, labels=y, boundary=boundary)
    (smoke / "manifest.json").write_text(json.dumps({
        "language": "en", "stats": {"packs": 5, "tokens": 10240, "assistant_tokens": 0},
        "shards": [{"file": "shard-0000.npz", "rows": 5}],
    }))
    report = {
        "status": "passed", "verified": True, "synthetic_tokens": int(ids.size),
        "backbone_tensors_bit_exact": len(backbone), "retained_rows_bit_exact": retained,
        "chinese_bigram_hit_rate_before": before_hit,
        "chinese_bigram_hit_rate_after": after_hit, "lookup": lookup,
        "validation": validation, "transplant": transplant_report,
        "smoke_data": str(smoke),
    }
    (work / "transplant_verify.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "transplant"}, indent=2))


if __name__ == "__main__":
    main()
