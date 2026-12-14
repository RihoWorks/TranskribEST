#!/usr/bin/env python3
"""Evaluate TranskribEST ASR text against ERR silver/proxy transcripts."""

from __future__ import annotations

import argparse
import csv
import json
import re
import string
import sys
from pathlib import Path
from typing import Any


def main() -> int:
    args = parse_args()
    pred_text = normalize_text(read_text_input(args.pred), remove_punctuation=args.remove_punctuation)
    ref_text = normalize_text(read_text_input(args.ref), remove_punctuation=args.remove_punctuation)

    if not pred_text:
        fail(f"Predicted transcript is empty after normalization: {args.pred}")
    if not ref_text:
        fail(f"Reference transcript is empty after normalization: {args.ref}")

    cer = edit_distance(list(ref_text), list(pred_text)) / max(1, len(ref_text))
    result: dict[str, Any] = {
        "pred": str(args.pred),
        "ref": str(args.ref),
        "reference_kind": "ERR silver/proxy transcript",
        "ref_chars": len(ref_text),
        "pred_chars": len(pred_text),
        "cer": cer,
    }

    try:
        import jiwer  # type: ignore
    except ImportError:
        result["wer"] = None
        result["wer_note"] = "Install jiwer for WER: python -m pip install jiwer"
    else:
        result["wer"] = jiwer.wer(ref_text, pred_text)

    print_summary(result)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred", type=Path, required=True, help="TranskribEST TXT/JSON/JSONL/CSV transcript")
    parser.add_argument("--ref", type=Path, required=True, help="ERR silver transcript TXT/JSON/JSONL/CSV")
    parser.add_argument("--output", type=Path, help="Optional JSON metrics output")
    parser.add_argument("--keep-punctuation", action="store_true", help="Keep punctuation during normalization")
    args = parser.parse_args()
    args.remove_punctuation = not args.keep_punctuation
    return args


def read_text_input(path: Path) -> str:
    if not path.exists():
        fail(f"File not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        parts = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                parts.append(text_from_obj(json.loads(line)))
        return " ".join(parts)
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return " ".join(text_from_obj(item) for item in data)
        if isinstance(data, dict):
            if isinstance(data.get("lines"), list):
                return " ".join(text_from_obj(item) for item in data["lines"])
            return text_from_obj(data)
    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            return " ".join(text_from_obj(row) for row in reader)
    return path.read_text(encoding="utf-8")


def text_from_obj(obj: Any) -> str:
    if isinstance(obj, str):
        return obj
    if not isinstance(obj, dict):
        return ""
    for key in ("text", "transcript", "content", "utterance"):
        value = obj.get(key)
        if isinstance(value, str):
            return value
    return ""


def normalize_text(text: str, remove_punctuation: bool) -> str:
    text = text.lower()
    if remove_punctuation:
        punctuation = string.punctuation + "„“”’‘…–—"
        text = text.translate(str.maketrans({char: " " for char in punctuation}))
    text = re.sub(r"\s+", " ", text, flags=re.UNICODE)
    return text.strip()


def edit_distance(a: list[str], b: list[str]) -> int:
    # CER runs this over CHARACTERS, so one episode is ~20k x ~20k = 400M cells. The pure
    # Python loop below is about a minute of that, per episode; rapidfuzz does it in C++.
    # Kept as a fallback so the script still runs without it, just slowly.
    try:
        from rapidfuzz.distance import Levenshtein
    except ImportError:
        pass
    else:
        return Levenshtein.distance(a, b)
    previous = list(range(len(b) + 1))
    for i, left in enumerate(a, start=1):
        current = [i]
        for j, right in enumerate(b, start=1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (0 if left == right else 1),
                )
            )
        previous = current
    return previous[-1]


def print_summary(result: dict[str, Any]) -> None:
    print("ASR vs ERR silver transcript")
    print(f"  CER: {result['cer']:.4f}")
    if result.get("wer") is None:
        print(f"  WER: unavailable ({result['wer_note']})")
    else:
        print(f"  WER: {result['wer']:.4f}")
    print(f"  ref chars: {result['ref_chars']}")
    print(f"  pred chars: {result['pred_chars']}")


def fail(message: str) -> None:
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(2)


if __name__ == "__main__":
    raise SystemExit(main())

