#!/usr/bin/env python3
"""Build a held-out-safe mixed corpus for the next ASR shallow-fusion LM."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable

from audit_corpus import DEFAULT_ID_KEYS, DEFAULT_TEXT_KEYS, first_string, read_ids, read_records


def main() -> int:
    args = parse_args()
    config = read_config(args.config)
    repo_root = Path(__file__).resolve().parents[3]
    output_dir = resolve_path(config.get("output_dir", "experiments/asr_lm/out/lm_v2"), repo_root)
    stage_dir = output_dir / "staged"
    corpus_dir = output_dir / "corpus"
    stage_dir.mkdir(parents=True, exist_ok=True)

    excluded_ids = load_excluded_ids(config, repo_root)
    documents, report = collect_documents(config, repo_root, excluded_ids)
    manifest = stage_dir / "documents.jsonl"
    write_jsonl(manifest, documents)
    report["manifest"] = str(manifest)
    report["output_dir"] = str(output_dir)
    (stage_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print_summary(report)
    print(f"manifest: {manifest}")
    print(f"report:   {stage_dir / 'report.json'}")

    if args.stage_only:
        return 0

    tokens = resolve_path(config["tokens"], repo_root)
    command = [
        sys.executable,
        str(Path(__file__).with_name("prepare_corpus.py")),
        "--input",
        str(manifest),
        "--tokens",
        str(tokens),
        "--output-dir",
        str(corpus_dir),
        "--record-documents",
        "--text-key",
        "text",
        "--max-tokens",
        str(config.get("max_tokens", 128)),
        "--validation-percent",
        str(config.get("validation_percent", 5)),
    ]
    if config.get("verbalize_numbers"):
        command.append("--verbalize-numbers")
    print("prepare:", shell_join(command))
    subprocess.run(command, check=True)
    return 0


def read_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(config.get("sources"), list) or not config["sources"]:
        raise SystemExit("Config must contain a non-empty 'sources' list.")
    if not config.get("tokens"):
        raise SystemExit("Config must contain 'tokens'.")
    return config


def load_excluded_ids(config: dict[str, Any], repo_root: Path) -> set[str]:
    ids = {str(value) for value in config.get("exclude_ids", [])}
    keys = tuple(config.get("exclude_id_keys", DEFAULT_ID_KEYS))
    for raw_path in config.get("exclude_paths", []):
        path = resolve_path(raw_path, repo_root)
        if path.exists():
            ids.update(read_ids(path, keys))
        else:
            print(f"warning: exclude path not found: {path}", file=sys.stderr)
    return ids


def collect_documents(
    config: dict[str, Any], repo_root: Path, excluded_ids: set[str]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    seen: dict[str, str] = {}
    documents: list[dict[str, Any]] = []
    counts: collections.Counter[str] = collections.Counter()
    source_reports: list[dict[str, Any]] = []

    for source in config["sources"]:
        source_report = collections.Counter()
        source_name = source.get("name") or str(source.get("path"))
        text_keys = tuple(source.get("text_keys") or DEFAULT_TEXT_KEYS)
        id_keys = tuple(source.get("id_keys") or DEFAULT_ID_KEYS)
        for path in expand_source_paths(resolve_path(source["path"], repo_root)):
            for record in source_records(path, text_keys, bool(source.get("group_files"))):
                counts["records"] += 1
                source_report["records"] += 1
                record_id = first_string(record, id_keys) or f"{path.stem}-{source_report['records']}"
                text = first_string(record, text_keys)
                if not text:
                    counts["empty"] += 1
                    source_report["empty"] += 1
                    continue
                if record_id in excluded_ids:
                    counts["heldout"] += 1
                    source_report["heldout"] += 1
                    continue
                normalized = normalize_text(text)
                digest = hashlib.sha256(normalized.casefold().encode("utf-8")).hexdigest()
                if digest in seen:
                    counts["duplicate"] += 1
                    source_report["duplicate"] += 1
                    continue
                seen[digest] = f"{source_name}:{record_id}"
                words = len(normalized.split())
                counts["documents"] += 1
                counts["words"] += words
                source_report["documents"] += 1
                source_report["words"] += words
                documents.append(
                    {
                        "id": f"{source_name}:{record_id}",
                        "text": normalized,
                        "source": source_name,
                        "source_kind": source.get("source_kind", "unknown"),
                        "license_status": source.get("license_status", "unverified"),
                    }
                )
        source_reports.append({"name": source_name, **dict(source_report)})

    return documents, {
        "records": counts["records"],
        "documents": counts["documents"],
        "words": counts["words"],
        "excluded_heldout": counts["heldout"],
        "excluded_duplicate": counts["duplicate"],
        "excluded_empty": counts["empty"],
        "heldout_id_count": len(excluded_ids),
        "sources": source_reports,
    }


def source_records(path: Path, text_keys: tuple[str, ...], group_files: bool) -> Iterable[dict[str, Any]]:
    if path.is_file() and path.suffix.lower() == ".txt":
        return [{"id": path.stem, "text": path.read_text(encoding="utf-8-sig")}]
    return read_records(path, text_keys, group_files)


def expand_source_paths(path: Path) -> Iterable[Path]:
    if any(character in str(path) for character in "*?[]"):
        import glob

        matches = [Path(match) for match in glob.glob(str(path), recursive=True)]
    else:
        matches = [path]
    for match in sorted(matches):
        if not match.exists():
            print(f"warning: source not found: {match}", file=sys.stderr)
            continue
        yield match


def resolve_path(raw: str | Path, repo_root: Path) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else repo_root / path


def normalize_text(text: str) -> str:
    return " ".join(text.split())


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def print_summary(report: dict[str, Any]) -> None:
    print(f"documents: {report['documents']:,}")
    print(f"words:     {report['words']:,}")
    print(
        "excluded:  "
        f"{report['excluded_heldout']} held-out, "
        f"{report['excluded_duplicate']} duplicate, "
        f"{report['excluded_empty']} empty"
    )
    for source in report["sources"]:
        print(f"- {source['name']}: {source.get('documents', 0):,} docs, {source.get('words', 0):,} words")


def shell_join(command: list[str]) -> str:
    return " ".join(quote(value) for value in command)


def quote(value: str) -> str:
    if not value or any(character.isspace() for character in value):
        return '"' + value.replace('"', '\\"') + '"'
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--stage-only",
        action="store_true",
        help="Only write the deduplicated document manifest and report; do not call prepare_corpus.py.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(main())
