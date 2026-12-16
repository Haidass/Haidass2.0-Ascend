"""Build an exact-size Haidass N-gram table from token shards or JSONL text."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import shutil

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

NGRAM_TENSORS = {
    "model.ngram.table", "model.ngram.bigram_keys", "model.ngram.bigram_rows",
    "model.ngram.trigram_keys", "model.ngram.trigram_rows",
}
_CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


def _update(counter, keys):
    if keys.size:
        unique, counts = np.unique(keys, return_counts=True)
        counter.update(dict(zip(unique.tolist(), counts.tolist())))


def _count_sequence(counters, ids, vocab, pad, eos, chinese_tokens=None, language=None):
    ids = np.asarray(ids, dtype=np.int64).reshape(-1)
    valid = (ids >= 0) & (ids < vocab) & (ids != pad)
    tokens_seen = int(valid.sum())
    ids = np.where(valid, ids, pad)
    if ids.size < 2:
        return tokens_seen

    def add(order, keys, token_ids):
        _update(counters["all"][order], keys)
        if language is not None:
            _update(counters[language][order], keys)
        elif chinese_tokens is not None:
            chinese = chinese_tokens[token_ids].any(axis=1)
            _update(counters["zh"][order], keys[chinese])
            _update(counters["en"][order], keys[~chinese])

    previous = ids[:-1]
    current = ids[1:]
    ok = valid[:-1] & valid[1:] & (previous != eos)
    add(2, previous[ok] * vocab + current[ok], np.stack((previous[ok], current[ok]), axis=1))
    if ids.size >= 3:
        ok = valid[:-2] & valid[1:-1] & valid[2:] & (ids[:-2] != eos) & (ids[1:-1] != eos)
        tokens = np.stack((ids[:-2][ok], ids[1:-1][ok], ids[2:][ok]), axis=1)
        add(3, (tokens[:, 0] * vocab + tokens[:, 1]) * vocab + tokens[:, 2], tokens)
    return tokens_seen


def _tokenize_files(paths, tokenizer_path, text_key):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                record = json.loads(line)
                text = record[text_key]
                ids = tokenizer.encode(text, add_special_tokens=False).ids
                zh = len(_CJK.findall(text))
                en = len(re.findall(r"[A-Za-z]", text))
                yield ids, "zh" if zh > en else "en", f"{path}:{line_number}"


def _chinese_tokens(tokenizer_path, vocab):
    if tokenizer_path is None:
        return None
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    return np.asarray([
        bool(_CJK.search(tokenizer.decode([token], skip_special_tokens=False)))
        for token in range(vocab)
    ], dtype=bool)


def _select(counter, count):
    return [key for key, _ in counter.most_common(count)]


def _select_mix(counters, order, count, zh_ratio):
    if zh_ratio is None:
        selected = _select(counters["all"][order], count)
    else:
        zh_count = round(count * zh_ratio)
        selected = _select(counters["zh"][order], zh_count)
        selected += _select(counters["en"][order], count - zh_count)
        if len(selected) < count:
            used = set(selected)
            remaining = ((key, frequency) for lang in ("zh", "en")
                         for key, frequency in counters[lang][order].items() if key not in used)
            selected += [key for key, _ in sorted(remaining, key=lambda item: (-item[1], item[0]))
                         [:count - len(selected)]]
    if len(selected) != count:
        raise ValueError(f"corpus provides only {len(selected)} unique {order}-grams; need {count}")
    return np.asarray(sorted(selected), dtype=np.int64)


def validate_ngram_state(state, config):
    vocab = int(config["vocab_size"])
    rows = int(config["ngram_rows"])
    rank = int(config["ngram_rank"])
    table = state["model.ngram.table"]
    if tuple(table.shape) != (rows, rank):
        raise ValueError(f"table shape {tuple(table.shape)} != {(rows, rank)}")
    maximum = 0
    for order, expected in ((2, config["ngram_bigram_entries"]),
                            (3, config["ngram_trigram_entries"])):
        keys = state[f"model.ngram.{'bigram' if order == 2 else 'trigram'}_keys"]
        row_ids = state[f"model.ngram.{'bigram' if order == 2 else 'trigram'}_rows"]
        if keys.dtype != torch.int64 or row_ids.dtype != torch.int64:
            raise ValueError("N-gram keys and rows must be int64")
        if keys.numel() != expected or row_ids.numel() != expected:
            raise ValueError(f"{order}-gram dimensions do not match config.json")
        if keys.numel() and (bool((keys[1:] <= keys[:-1]).any()) or bool((keys < 0).any())):
            raise ValueError(f"{order}-gram keys are not strictly sorted")
        if row_ids.numel() and (bool((row_ids[1:] <= row_ids[:-1]).any())
                                or int(row_ids[0]) < 1 or int(row_ids[-1]) >= rows):
            raise ValueError(f"{order}-gram rows are not strictly increasing valid table rows")
        if keys.numel():
            decoded = keys if order == 2 else keys % (vocab * vocab)
            if bool((decoded < 0).any()) or bool((keys >= vocab ** order).any()):
                raise ValueError(f"{order}-gram key exceeds vocabulary")
        maximum = max(maximum, int(row_ids[-1]) if row_ids.numel() else 0)
    return {"bigram_keys": int(config["ngram_bigram_entries"]),
            "trigram_keys": int(config["ngram_trigram_entries"]),
            "maximum_row": maximum, "sorted_unique_keys": True,
            "strictly_monotonic_rows": True}


def transplant(base_checkpoint, output, shards=None, jsonl=None, tokenizer=None,
               text_key="text", zh_ratio=None, en_ratio=None, init="zero",
               oov="preserve", seed=20261216, overwrite=False):
    base = Path(base_checkpoint)
    output = Path(output)
    config = json.loads((base / "config.json").read_text())
    vocab = int(config["vocab_size"])
    pad = int(config["pad_token_id"])
    eos = config.get("eos_token_id")
    eos = -1 if eos is None else int(eos)
    if zh_ratio is None and en_ratio is not None:
        zh_ratio = 1.0 - en_ratio
    if zh_ratio is not None:
        en_ratio = 1.0 - zh_ratio if en_ratio is None else en_ratio
        if not (0.0 <= zh_ratio <= 1.0) or not math.isclose(zh_ratio + en_ratio, 1.0):
            raise ValueError("language ratios must be in [0, 1] and sum to 1")
    if (shards is None) == (jsonl is None):
        raise ValueError("provide exactly one of --shards or --jsonl")
    counters = {lang: {2: Counter(), 3: Counter()} for lang in ("all", "zh", "en")}
    chinese_tokens = _chinese_tokens(Path(tokenizer), vocab) if tokenizer else None
    tokens_seen = 0
    documents = 0
    if jsonl is not None:
        if tokenizer is None:
            raise ValueError("--jsonl requires --tokenizer")
        paths = sorted(Path(jsonl).glob("*.jsonl")) if Path(jsonl).is_dir() else [Path(jsonl)]
        if not paths:
            raise ValueError("no JSONL inputs found")
        for ids, language, _ in _tokenize_files(paths, Path(tokenizer), text_key):
            tokens_seen += _count_sequence(counters, ids, vocab, pad, eos, language=language)
            documents += 1
    else:
        if zh_ratio is not None and chinese_tokens is None:
            raise ValueError("language mixing for token shards requires --tokenizer")
        root = Path(shards)
        paths = sorted((*root.glob("*.npy"), *root.glob("*.npz"))) if root.is_dir() else [root]
        if not paths:
            raise ValueError("no .npy/.npz shards found")
        for path in paths:
            loaded = np.load(path, mmap_mode="r" if path.suffix == ".npy" else None)
            if path.suffix == ".npz":
                if "input_ids" not in loaded:
                    raise ValueError(f"{path} lacks input_ids")
                arrays = loaded["input_ids"]
                boundaries = loaded["boundary"] if "boundary" in loaded else None
            else:
                arrays, boundaries = loaded, None
            if arrays.dtype not in (np.uint16, np.int32, np.int64, np.uint32):
                raise ValueError(f"{path} token dtype {arrays.dtype} is unsupported")
            rows = arrays.reshape(1, -1) if arrays.ndim == 1 else arrays.reshape(-1, arrays.shape[-1])
            for index, ids in enumerate(rows):
                if boundaries is None:
                    tokens_seen += _count_sequence(counters, ids, vocab, pad, eos, chinese_tokens)
                else:
                    ids = np.asarray(ids, dtype=np.int64)
                    starts = np.flatnonzero(np.asarray(boundaries).reshape(rows.shape)[index])
                    segments = np.split(ids, starts[1:]) if starts.size else [ids]
                    for segment in segments:
                        tokens_seen += _count_sequence(counters, segment, vocab, pad, eos, chinese_tokens)
                documents += 1
    state = load_file(str(base / "model.safetensors"))
    bigram_keys = _select_mix(counters, 2, int(config["ngram_bigram_entries"]), zh_ratio)
    trigram_keys = _select_mix(counters, 3, int(config["ngram_trigram_entries"]), zh_ratio)
    old = {}
    for order, keys in ((2, bigram_keys), (3, trigram_keys)):
        name = "bigram" if order == 2 else "trigram"
        old[order] = dict(zip(state[f"model.ngram.{name}_keys"].tolist(),
                              state[f"model.ngram.{name}_rows"].tolist()))
    table = state["model.ngram.table"].clone()
    retained_rows = []
    all_rows = []
    for order, keys in ((2, bigram_keys), (3, trigram_keys)):
        row_ids = torch.arange(1 if order == 2 else len(bigram_keys) + 1,
                               1 + (len(bigram_keys) if order == 2 else len(bigram_keys) + len(trigram_keys)),
                               dtype=torch.int64)
        all_rows.append(row_ids)
        for key, row in zip(keys.tolist(), row_ids.tolist()):
            if key in old[order]:
                retained_rows.append((int(old[order][key]), row))
    new_row_ids = torch.cat(all_rows)
    if init == "zero":
        table[new_row_ids] = 0
    elif init == "gaussian":
        generator = torch.Generator().manual_seed(seed)
        table[new_row_ids] = torch.randn((new_row_ids.numel(), table.shape[1]),
                                         generator=generator, dtype=table.dtype) * 1e-3
    elif init == "embed_mean":
        embedding = state["model.embed_tokens.weight"].float().mean(0)
        projection = state["model.ngram.proj"].float()
        value = embedding @ projection
        retained = torch.tensor([pair[0] for pair in retained_rows], dtype=torch.long)
        scale = table[retained].float().square().mean(1).sqrt().median() if retained.numel() else 1e-3
        value = value * (scale / value.square().mean().sqrt().clamp_min(1e-12))
        table[new_row_ids] = value.to(table.dtype)
    else:
        raise ValueError(f"unknown initialization: {init}")
    for old_row, new_row in retained_rows:
        table[new_row] = state["model.ngram.table"][old_row]
    if oov == "zero":
        table[int(config.get("ngram_oov_row", 0))] = 0
    elif oov != "preserve":
        raise ValueError("--oov must be preserve or zero")
    state["model.ngram.table"] = table.contiguous()
    state["model.ngram.bigram_keys"] = torch.from_numpy(bigram_keys)
    state["model.ngram.bigram_rows"] = all_rows[0]
    state["model.ngram.trigram_keys"] = torch.from_numpy(trigram_keys)
    state["model.ngram.trigram_rows"] = all_rows[1]
    validation = validate_ngram_state(state, config)
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "model.safetensors"
    if destination.exists() and not overwrite:
        raise FileExistsError(f"{destination} exists; pass --overwrite")
    for path in base.iterdir():
        if path.is_file() and path.name not in {"model.safetensors", "transplant_report.json"}:
            shutil.copy2(path, output / path.name)
    temporary = output / "model.safetensors.tmp"
    save_file(state, str(temporary), metadata={"format": "pt"})
    temporary.replace(destination)
    report = {
        "status": "passed", "base_checkpoint": str(base), "output": str(output),
        "documents": documents, "tokens": tokens_seen, "zh_ratio": zh_ratio,
        "en_ratio": en_ratio, "init": init, "oov": oov,
        "retained_bigrams": sum(int(key in old[2]) for key in bigram_keys.tolist()),
        "retained_trigrams": sum(int(key in old[3]) for key in trigram_keys.tolist()),
        "new_rows": int(new_row_ids.numel() - len(retained_rows)),
        "backbone_tensors_unchanged": sorted(set(state) - NGRAM_TENSORS),
        "validation": validation,
    }
    (output / "transplant_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def verify_lookup_npu(ngram, token_ids, device="npu:0"):
    import torch_npu  # noqa: F401
    from haidass_ascend.kernels.ascendc import haidass_ngram_lookup_ascendc

    torch.npu.set_device(device)
    ngram = ngram.to(device).eval()
    ids = torch.as_tensor(token_ids, dtype=torch.long, device=device).reshape(1, -1)
    boundary = torch.zeros_like(ids, dtype=torch.bool)
    boundary[0, 0] = True
    if ids.shape[1] > 1:
        boundary[0, 1:] = ids[0, :-1] == 0
    tail = F.pad(ids[:, :-1], (1, 0))
    previous2 = F.pad(ids[:, :-2], (2, 0))
    bounds = torch.stack((F.pad(boundary[:, :-2], (2, 0), value=False),
                          F.pad(boundary[:, :-1], (1, 0), value=False)), -1)
    with torch.no_grad():
        expected = ngram(ids, boundary)
        embedded = haidass_ngram_lookup_ascendc(ngram, torch.stack((previous2, tail), -1),
                                                bounds, ids, boundary)
        actual = F.linear(embedded.view_as(ids[..., None].expand(*ids.shape, ngram.table.shape[1])),
                          ngram.proj).float()
    difference = (actual - expected).abs().max().item()
    return {"max_abs_diff": difference, "passed": difference == 0.0,
            "tokens": ids.numel(), "device": device}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-checkpoint", required=True)
    parser.add_argument("--output", required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--shards")
    source.add_argument("--jsonl")
    parser.add_argument("--tokenizer")
    parser.add_argument("--text-key", default="text")
    parser.add_argument("--zh-ratio", type=float)
    parser.add_argument("--en-ratio", type=float)
    parser.add_argument("--init", choices=("zero", "embed_mean", "gaussian"), default="zero")
    parser.add_argument("--oov", choices=("preserve", "zero"), default="preserve")
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    report = transplant(args.base_checkpoint, args.output, args.shards, args.jsonl,
                        args.tokenizer, args.text_key, args.zh_ratio, args.en_ratio,
                        args.init, args.oov, args.seed, args.overwrite)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
