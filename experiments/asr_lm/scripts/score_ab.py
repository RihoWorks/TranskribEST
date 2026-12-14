#!/usr/bin/env python3
"""Score decode_ab.py variants for WER, CER, false splits, and false joins."""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable


WORD = re.compile(r"[^\W_]+", re.UNICODE)
TEXT_KEYS = ("content", "text", "transcript", "sentence")


def main() -> int:
    args = parse_args()
    runs = json.loads(args.runs.read_text(encoding="utf-8"))
    reference = read_reference(args.reference)
    rows = []
    for name, run in runs.items():
        hypothesis = run["text"]
        ref_words = words(reference)
        hyp_words = words(hypothesis)
        ref_chars = list("".join(ref_words))
        hyp_chars = list("".join(hyp_words))
        false_splits, false_joins, comparable = boundary_errors(ref_words, hyp_words)
        row = {
            "variant": name,
            "wer": edit_distance(ref_words, hyp_words) / max(len(ref_words), 1),
            "cer": edit_distance(ref_chars, hyp_chars) / max(len(ref_chars), 1),
            "false_splits": false_splits,
            "false_joins": false_joins,
            "comparable_boundaries": comparable,
            "word_count": len(hyp_words),
            "wall_seconds": run["wall_seconds"],
            "rtf": run["wall_seconds"] / max(run["audio_seconds"], 0.001),
        }
        rows.append(row)
        print(
            f"{name:12} WER {row['wer']:.3f}  CER {row['cer']:.3f}  "
            f"split {false_splits:3}  join {false_joins:3}  RTF {row['rtf']:.3f}"
        )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"output: {args.output}")
    return 0


def words(text: str) -> list[str]:
    return WORD.findall(unicodedata.normalize("NFC", text).lower())


def boundary_errors(reference_words: list[str], hypothesis_words: list[str]) -> tuple[int, int, int]:
    ref_text, ref_boundaries = flattened(reference_words)
    hyp_text, hyp_boundaries = flattened(hypothesis_words)
    matcher = SequenceMatcher(a=ref_text, b=hyp_text, autojunk=False)
    mapping: dict[int, int] = {}
    for block in matcher.get_matching_blocks():
        for offset in range(block.size):
            mapping[block.a + offset] = block.b + offset
    false_splits = false_joins = comparable = 0
    for ref_pos in range(1, len(ref_text)):
        left = mapping.get(ref_pos - 1)
        right = mapping.get(ref_pos)
        if left is None or right != left + 1:
            continue
        comparable += 1
        ref_has_boundary = ref_pos in ref_boundaries
        hyp_has_boundary = right in hyp_boundaries
        if hyp_has_boundary and not ref_has_boundary:
            false_splits += 1
        elif ref_has_boundary and not hyp_has_boundary:
            false_joins += 1
    return false_splits, false_joins, comparable


def flattened(tokens: list[str]) -> tuple[str, set[int]]:
    boundaries: set[int] = set()
    offset = 0
    for token in tokens[:-1]:
        offset += len(token)
        boundaries.add(offset)
    return "".join(tokens), boundaries


def edit_distance(left: list[str], right: list[str]) -> int:
    previous = list(range(len(right) + 1))
    for i, left_item in enumerate(left, 1):
        current = [i]
        for j, right_item in enumerate(right, 1):
            current.append(
                min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (left_item != right_item))
            )
        previous = current
    return previous[-1]


def read_reference(path: Path) -> str:
    if path.suffix.lower() == ".txt":
        return path.read_text(encoding="utf-8")
    raw = path.read_text(encoding="utf-8-sig")
    values: Iterable[Any]
    if path.suffix.lower() == ".jsonl":
        values = (json.loads(line) for line in raw.splitlines() if line.strip())
    else:
        parsed = json.loads(raw)
        values = parsed if isinstance(parsed, list) else [parsed]
    parts: list[str] = []
    for value in values:
        if isinstance(value, str):
            parts.append(value)
        elif isinstance(value, dict):
            for key in TEXT_KEYS:
                if isinstance(value.get(key), str):
                    parts.append(value[key])
                    break
    if not parts:
        raise ValueError(f"No reference text found in {path}")
    return " ".join(parts)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True, help="decode_ab.py JSON")
    parser.add_argument("--reference", type=Path, required=True, help="TXT, JSON, or JSONL reference")
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(main())
