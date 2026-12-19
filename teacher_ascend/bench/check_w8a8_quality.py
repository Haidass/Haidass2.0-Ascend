#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
import re


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=16)
    args = parser.parse_args()
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))["records"]
    candidate_result = json.loads(args.candidate.read_text(encoding="utf-8"))
    candidate = candidate_result["records"]
    entries = []
    for index in range(min(args.count, len(baseline), len(candidate))):
        expected = baseline[index]
        actual = candidate[index]
        expected_ids = expected.get("token_ids") or []
        actual_ids = actual.get("token_ids") or []
        matching = sum(a == b for a, b in zip(expected_ids, actual_ids))
        prefix = 0
        for a, b in zip(expected_ids, actual_ids):
            if a != b:
                break
            prefix += 1
        text = actual["text"]
        latin = re.findall(r"[A-Za-z]+", text)
        controls = [ord(char) for char in text if ord(char) < 32 and char not in "\n\t\r"]
        cjk = len(re.findall(r"[㐀-鿿]", text))
        garbling = "�" in text or bool(controls)
        entries.append({
            "index": index,
            "exact_tokens": expected_ids == actual_ids,
            "matching_token_positions": matching,
            "compared_token_positions": max(len(expected_ids), len(actual_ids)),
            "common_prefix_tokens": prefix,
            "cjk_characters": cjk,
            "latin_words": latin,
            "control_codepoints": controls,
            "zero_garbling": not garbling,
            "zero_english_bleed": not latin,
            "automatic_chinese_quality_pass": cjk > 0 and not garbling and not latin,
            "bf16_text": expected["text"],
            "w8a8_text": text,
        })
    total_positions = sum(item["compared_token_positions"] for item in entries)
    result = {
        "candidate": str(args.candidate),
        "prompts": len(entries),
        "exact_prompts": sum(item["exact_tokens"] for item in entries),
        "matching_token_positions": sum(item["matching_token_positions"] for item in entries),
        "compared_token_positions": total_positions,
        "token_agreement_pct": 100 * sum(item["matching_token_positions"] for item in entries) / total_positions if total_positions else None,
        "zero_garbling_prompts": sum(item["zero_garbling"] for item in entries),
        "zero_english_bleed_prompts": sum(item["zero_english_bleed"] for item in entries),
        "automatic_chinese_quality_pass_prompts": sum(item["automatic_chinese_quality_pass"] for item in entries),
        "entries": entries,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "entries"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
