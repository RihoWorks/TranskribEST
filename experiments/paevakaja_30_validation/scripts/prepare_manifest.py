#!/usr/bin/env python3
"""Prepare a small Paevakaja 30 experiment manifest.

The script joins a frozen sample/reference file with an audio manifest. It is
deliberately conservative: if required inputs are missing or key ids cannot be
found, it exits with an actionable error instead of guessing silently.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Iterable


ID_COLUMNS = ("show_id", "episode_id", "slug", "id", "audio_id")
TITLE_COLUMNS = ("title", "name")
DATE_COLUMNS = ("date", "broadcast_date", "published_at")
AUDIO_COLUMNS = ("audio_path", "path", "file", "wav_path", "source_audio")
ERR_URL_COLUMNS = ("err_url", "url", "web_url", "page_url")
ERR_ID_COLUMNS = ("err_id", "content_id", "contentId")


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    source_root = Path(args.source_root or config.get("source_root", "")).expanduser()
    if not source_root:
        fail("Missing source_root. Pass --source-root or set it in config.")
    source_root = source_root.resolve()

    audio_manifest = resolve_input(source_root, args.audio_manifest or config.get("audio_manifest"), "audio_manifest")
    sample_manifest = resolve_input(source_root, args.sample_manifest or config.get("sample_manifest"), "sample_manifest")
    reference_segments = resolve_optional(source_root, args.reference_segments or config.get("reference_segments"))
    err_manifest = resolve_optional(source_root, args.err_transcript_manifest or config.get("err_transcript_manifest"))

    audio_rows = read_table(audio_manifest)
    sample_rows = read_table(sample_manifest)
    err_rows = read_table(err_manifest) if err_manifest else []

    audio_by_id = index_by_id(audio_rows, audio_manifest)
    err_by_id = index_by_id(err_rows, err_manifest) if err_rows and err_manifest else {}
    reference_ids = collect_ids(read_table(reference_segments), reference_segments) if reference_segments else set()

    output_rows: list[dict[str, Any]] = []
    missing_audio: list[str] = []
    for row in sample_rows:
        show_id = pick(row, ID_COLUMNS)
        if not show_id:
            fail(f"Could not find an episode id in sample row: {row}")
        audio = audio_by_id.get(show_id)
        if not audio:
            missing_audio.append(show_id)
            continue
        err = err_by_id.get(show_id, {})
        audio_path = pick(audio, AUDIO_COLUMNS)
        output_rows.append(
            {
                "show_id": show_id,
                "audio_path": absolutize_maybe(source_root, audio_path),
                "date": pick(audio, DATE_COLUMNS) or pick(row, DATE_COLUMNS),
                "title": pick(audio, TITLE_COLUMNS) or pick(row, TITLE_COLUMNS),
                "err_url": pick(err, ERR_URL_COLUMNS) or pick(audio, ERR_URL_COLUMNS),
                "err_id": pick(err, ERR_ID_COLUMNS) or pick(audio, ERR_ID_COLUMNS),
                "reference_available": str(show_id in reference_ids if reference_ids else bool(reference_segments)).lower(),
            }
        )

    if missing_audio:
        preview = ", ".join(missing_audio[:8])
        fail(f"{len(missing_audio)} sample episodes were not found in audio_manifest. First missing: {preview}")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix.lower() == ".jsonl":
        with output.open("w", encoding="utf-8", newline="") as f:
            for row in output_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    else:
        with output.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["show_id", "audio_path", "date", "title", "err_url", "err_id", "reference_available"],
            )
            writer.writeheader()
            writer.writerows(output_rows)

    print(f"Wrote {len(output_rows)} rows to {output}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Path to config.json")
    parser.add_argument("--source-root", help="Path to annotation-project")
    parser.add_argument("--audio-manifest", help="CSV/JSONL audio manifest, relative to source_root or absolute")
    parser.add_argument("--sample-manifest", help="CSV/JSONL frozen 30 sample manifest")
    parser.add_argument("--reference-segments", help="Optional manual reference segment CSV/JSONL")
    parser.add_argument("--err-transcript-manifest", help="Optional ERR transcript manifest")
    parser.add_argument("--output", required=True, help="Output CSV or JSONL")
    return parser.parse_args()


def load_config(path: Path | None) -> dict[str, Any]:
    if not path:
        return {}
    if not path.exists():
        fail(f"Config file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_input(root: Path, value: str | None, name: str) -> Path:
    path = resolve_optional(root, value)
    if not path:
        fail(f"Missing {name}. Pass --{name.replace('_', '-')} or set it in config.")
    if not path.exists():
        fail(f"{name} not found: {path}")
    return path


def resolve_optional(root: Path, value: str | None) -> Path | None:
    if not value:
        return None
    path = Path(value).expanduser()
    return path if path.is_absolute() else root / path


def read_table(path: Path | None) -> list[dict[str, Any]]:
    if not path:
        return []
    if not path.exists():
        fail(f"Input file not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return data
        for key in ("episodes", "rows", "items", "data"):
            if isinstance(data.get(key), list):
                return data[key]
        fail(f"JSON file does not contain a list or known list key: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        sample = f.read(4096)
        f.seek(0)
        # The annotation-side annotation export uses ';' (Estonian-locale Excel default);
        # other CSVs here use ','. Sniff instead of hardcoding either.
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;")
        except csv.Error:
            dialect = csv.excel
        return list(csv.DictReader(f, dialect=dialect))


def index_by_id(rows: Iterable[dict[str, Any]], path: Path | None) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for row in rows:
        row_id = pick(row, ID_COLUMNS)
        if row_id:
            indexed[row_id] = row
    if rows and not indexed:
        fail(f"No id column found in {path}. Expected one of: {', '.join(ID_COLUMNS)}")
    return indexed


def collect_ids(rows: Iterable[dict[str, Any]], path: Path | None) -> set[str]:
    ids = {value for row in rows if (value := pick(row, ID_COLUMNS))}
    if rows and not ids:
        fail(f"No id column found in reference file {path}. Expected one of: {', '.join(ID_COLUMNS)}")
    return ids


def pick(row: dict[str, Any], candidates: Iterable[str]) -> str:
    lower = {str(k).lower(): v for k, v in row.items()}
    for key in candidates:
        value = row.get(key)
        if value not in (None, ""):
            return str(value)
        value = lower.get(key.lower())
        if value not in (None, ""):
            return str(value)
    return ""


def absolutize_maybe(root: Path, value: str) -> str:
    if not value:
        return ""
    path = Path(value)
    return str(path if path.is_absolute() else root / path)


def fail(message: str) -> None:
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(2)


if __name__ == "__main__":
    raise SystemExit(main())

