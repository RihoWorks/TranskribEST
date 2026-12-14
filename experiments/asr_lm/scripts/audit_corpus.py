#!/usr/bin/env python3
"""Audit one JSON/JSONL text corpus and emit a held-out-safe manifest."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from piece_tokenizer import ApproximatePieceTokenizer, TokenTable


WORD = re.compile(r"[^\W_]+", re.UNICODE)
DEFAULT_TEXT_KEYS = ("text", "content", "synopsis")
DEFAULT_ID_KEYS = ("slug", "show_id", "id")


def main() -> int:
    args = parse_args()
    tokenizer = ApproximatePieceTokenizer(TokenTable.load(args.tokens))
    text_keys = tuple(args.text_key or DEFAULT_TEXT_KEYS)
    id_keys = tuple(args.id_key or DEFAULT_ID_KEYS)
    exclude_id_keys = tuple(args.exclude_id_key or DEFAULT_ID_KEYS)
    excluded_ids = set(args.exclude_id)
    for path in args.exclude_path:
        excluded_ids.update(read_ids(path, exclude_id_keys))

    seen_text: dict[str, str] = {}
    eligible: list[dict[str, Any]] = []
    counts = Counter()
    unknown_examples = Counter()
    heldout_examples: list[str] = []
    duplicate_examples: list[dict[str, str]] = []

    for index, record in enumerate(read_records(args.source, text_keys, args.group_files)):
        counts["records"] += 1
        record_id = first_string(record, id_keys) or str(index)
        text = first_string(record, text_keys)
        if not text:
            counts["empty"] += 1
            continue
        normalized_text = normalize_text(text)
        if record_id in excluded_ids:
            counts["heldout"] += 1
            if len(heldout_examples) < 20:
                heldout_examples.append(record_id)
            continue
        digest = hashlib.sha256(normalized_text.casefold().encode("utf-8")).hexdigest()
        if digest in seen_text:
            counts["duplicate"] += 1
            if len(duplicate_examples) < 20:
                duplicate_examples.append({"id": record_id, "duplicate_of": seen_text[digest]})
            continue
        seen_text[digest] = record_id

        token_ids = tokenizer.encode(normalized_text)
        unknown_count = token_ids.count(tokenizer.unk_id)
        counts["documents"] += 1
        counts["characters"] += len(normalized_text)
        counts["words"] += len(WORD.findall(normalized_text))
        counts["tokens"] += len(token_ids)
        counts["unknown_tokens"] += unknown_count
        if unknown_count:
            for character in unknown_characters(normalized_text, tokenizer):
                unknown_examples[character] += 1
        eligible.append(
            {
                "id": record_id,
                "text": normalized_text,
                "source": args.name,
                "source_kind": args.source_kind,
                "license_status": args.license_status,
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "eligible.jsonl"
    with manifest_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in eligible:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    token_total = counts["tokens"]
    report = {
        "source": str(args.source.resolve()),
        "name": args.name,
        "source_kind": args.source_kind,
        "license_status": args.license_status,
        "input_records": counts["records"],
        "eligible_documents": counts["documents"],
        "excluded_empty": counts["empty"],
        "excluded_heldout": counts["heldout"],
        "excluded_exact_duplicates": counts["duplicate"],
        "heldout_id_count": len(excluded_ids),
        "characters": counts["characters"],
        "words": counts["words"],
        "tokens": token_total,
        "unknown_tokens": counts["unknown_tokens"],
        "unknown_rate": counts["unknown_tokens"] / max(token_total, 1),
        "heldout_examples": heldout_examples,
        "duplicate_examples": duplicate_examples,
        "unknown_character_examples": unknown_examples.most_common(20),
        "manifest": str(manifest_path.resolve()),
    }
    report_path = args.output_dir / "audit.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print_summary(report)
    print(f"manifest: {manifest_path}")
    print(f"report:   {report_path}")
    return 0


def read_records(
    path: Path,
    text_keys: tuple[str, ...] = ("text", "content", "synopsis"),
    group_files: bool = False,
) -> Iterable[dict[str, Any]]:
    if path.is_dir():
        if not group_files:
            raise ValueError(f"Directory input requires --group-files: {path}")
        for child in sorted(path.iterdir()):
            if not child.is_file() or child.suffix.lower() not in {".json", ".jsonl", ".txt"}:
                continue
            if child.suffix.lower() == ".txt":
                text = child.read_text(encoding="utf-8-sig")
            else:
                parts = [
                    value
                    for record in read_records(child, text_keys)
                    if (value := first_string(record, text_keys))
                ]
                text = " ".join(parts)
            yield {"id": child.stem, "text": text}
        return
    raw = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".jsonl":
        values = (json.loads(line) for line in raw.splitlines() if line.strip())
    else:
        parsed = json.loads(raw)
        values = parsed if isinstance(parsed, list) else [parsed]
    for value in values:
        if isinstance(value, dict):
            yield value


def read_ids(path: Path, keys: tuple[str, ...]) -> set[str]:
    if path.is_dir():
        return {item.stem for item in path.iterdir() if item.is_file()}
    if path.suffix.lower() in {".json", ".jsonl"}:
        ids = set()
        for record in read_records(path):
            value = first_string(record, keys)
            if value:
                ids.add(value)
        return ids
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as handle:
            return {
                value
                for row in csv.DictReader(handle)
                if (value := first_string(row, keys))
            }
    return {line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()}


def first_string(record: dict[str, Any], keys: tuple[str, ...]) -> str | None:
    for key in keys:
        value = record.get(key)
        if isinstance(value, (str, int)) and str(value).strip():
            return str(value).strip()
    return None


def normalize_text(text: str) -> str:
    return " ".join(text.split())


def unknown_characters(text: str, tokenizer: ApproximatePieceTokenizer) -> Iterable[str]:
    for character in sorted(set(text)):
        if tokenizer.unk_id in tokenizer.encode(character):
            yield character


def print_summary(report: dict[str, Any]) -> None:
    print(f"source:    {report['name']} ({report['source_kind']})")
    print(f"records:   {report['input_records']}")
    print(f"eligible:  {report['eligible_documents']}")
    print(
        "excluded:  "
        f"{report['excluded_heldout']} held-out, "
        f"{report['excluded_exact_duplicates']} duplicate, "
        f"{report['excluded_empty']} empty"
    )
    print(f"words:     {report['words']:,}")
    print(
        f"tokens:    {report['tokens']:,}; unknown "
        f"{report['unknown_tokens']:,} ({report['unknown_rate']:.2%})"
    )
    print(f"licence:   {report['license_status']}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="JSON or JSONL corpus")
    parser.add_argument("--name", required=True)
    parser.add_argument("--text-key", action="append", help="Text field; repeatable")
    parser.add_argument("--id-key", action="append", help="Document id field; repeatable")
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--exclude-path", type=Path, action="append", default=[])
    parser.add_argument("--exclude-id", action="append", default=[])
    parser.add_argument("--exclude-id-key", action="append", help="Id field in exclusion manifests; repeatable")
    parser.add_argument("--source-kind", default="unknown", help="For example verbatim, silver, or weak_metadata")
    parser.add_argument("--license-status", default="unverified")
    parser.add_argument(
        "--group-files",
        action="store_true",
        help="Treat every JSON, JSONL, or TXT file in a source directory as one document",
    )
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(main())
