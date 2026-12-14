#!/usr/bin/env python3
"""Fetch ERR's machine-generated transcripts for the Paevakaja 30 sample.

ERR Arhiiv exposes the transcript panel shown on each episode page via a plain
POST endpoint, no auth required:

    POST https://arhiiv.err.ee/api/v1/transcription/audio/{show_id}
    body: {"page": N}  (1-indexed)
    -> {"list": {"data": [...], "pageSize": 24, "totalCount": N}}

IMPORTANT: the endpoint is PAGINATED at pageSize=24 regardless of episode length
- a naive single request (no body / page 1 only) silently returns just the first
~24 lines (usually only the intro headline summary) and looks like a short/
incomplete transcript. This fetches every page up to totalCount.

`show_id` in the frozen sample/manifest is already the exact slug ERR expects
(e.g. "paevakaja-paevakaja-nr-18127-kl-20" for older episodes, "paevakaja-nr-23787"
for newer ones) - no transformation needed.

Writes one JSONL per episode (segments as-is, key "content" so
evaluate_asr_against_err.py's text_from_obj() picks them up directly) plus a
manifest CSV usable as config.json's err_transcript_manifest.

Usage:
    python fetch_err_transcripts.py --config ..\\config.json --output-dir ..\\out
    python fetch_err_transcripts.py --sample-manifest C:\\path\\blind_validation_30_sample.csv --output-dir ..\\out
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterable

API_URL = "https://arhiiv.err.ee/api/v1/transcription/audio/{slug}"
ID_COLUMNS = ("show_id", "episode_id", "slug", "id", "audio_id")


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    source_root = Path(args.source_root or config.get("source_root", "")).expanduser()

    manifest_path = resolve_input(
        source_root, args.sample_manifest or config.get("sample_manifest"), "sample_manifest"
    )
    rows = read_table(manifest_path)
    show_ids = collect_show_ids(rows, manifest_path)

    output_dir = args.output_dir
    transcripts_dir = output_dir / "err_transcripts"
    transcripts_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict[str, Any]] = []
    fetched = cached = failed = empty = 0

    for i, show_id in enumerate(show_ids):
        dest = transcripts_dir / f"{show_id}.jsonl"
        if dest.exists() and not args.force:
            segments = [json.loads(line) for line in dest.read_text(encoding="utf-8").splitlines() if line.strip()]
            manifest_rows.append(manifest_row(show_id, dest, segments, "cached", ""))
            cached += 1
            continue

        try:
            segments = fetch_transcript(show_id, timeout=args.timeout)
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ValueError) as exc:
            print(f"  [{show_id}] FAILED: {exc}", file=sys.stderr)
            manifest_rows.append(manifest_row(show_id, None, [], "error", str(exc)))
            failed += 1
            continue

        if not segments:
            print(f"  [{show_id}] no transcript available")
            manifest_rows.append(manifest_row(show_id, None, [], "empty", ""))
            empty += 1
        else:
            with dest.open("w", encoding="utf-8", newline="") as f:
                for segment in segments:
                    f.write(json.dumps(segment, ensure_ascii=False) + "\n")
            manifest_rows.append(manifest_row(show_id, dest, segments, "fetched", ""))
            fetched += 1

        if i < len(show_ids) - 1:
            time.sleep(args.sleep)

    manifest_path_out = output_dir / "err_transcript_manifest.csv"
    with manifest_path_out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["show_id", "err_transcript_path", "segment_count", "char_count", "status", "error"]
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    print("\nERR transcript fetch summary")
    print(f"  episodes: {len(show_ids)}")
    print(f"  fetched:  {fetched}")
    print(f"  cached:   {cached}")
    print(f"  empty:    {empty}")
    print(f"  failed:   {failed}")
    print(f"  manifest: {manifest_path_out}")
    return 1 if failed and not (fetched or cached) else 0


def fetch_transcript(show_id: str, timeout: float) -> list[dict[str, Any]]:
    url = API_URL.format(slug=show_id)
    headers = {
        "Content-Type": "application/json",
        # ERR's WAF rejects the default Python-urllib user agent with a 403.
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    }

    def fetch_page(page: int) -> dict[str, Any]:
        request = urllib.request.Request(
            url, method="POST", data=json.dumps({"page": page}).encode("utf-8"), headers=headers
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    first = fetch_page(1)
    listing = first.get("list")
    if listing is None or listing.get("data") is None:
        raise ValueError(f"unexpected response shape: {list(first.keys())}")

    data: list[dict[str, Any]] = list(listing["data"])
    total_count = listing.get("totalCount", len(data))
    page_size = listing.get("pageSize") or max(len(data), 1)
    total_pages = -(-total_count // page_size)  # ceil div

    for page in range(2, total_pages + 1):
        more = fetch_page(page)
        page_data = more.get("list", {}).get("data") or []
        data.extend(page_data)

    return data


def manifest_row(
    show_id: str, path: Path | None, segments: list[dict[str, Any]], status: str, error: str
) -> dict[str, Any]:
    char_count = sum(len(segment.get("content", "")) for segment in segments)
    return {
        "show_id": show_id,
        "err_transcript_path": str(path) if path else "",
        "segment_count": len(segments),
        "char_count": char_count,
        "status": status,
        "error": error,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, help="Path to config.json")
    parser.add_argument("--source-root", help="Path to annotation-project")
    parser.add_argument("--sample-manifest", help="CSV/JSONL with a show_id/slug column (frozen 30 sample or prepared manifest)")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for err_transcripts/ and the manifest CSV")
    parser.add_argument("--sleep", type=float, default=0.4, help="Delay between requests in seconds (politeness)")
    parser.add_argument("--timeout", type=float, default=15.0, help="Per-request timeout in seconds")
    parser.add_argument("--force", action="store_true", help="Refetch even if a cached JSONL already exists")
    return parser.parse_args()


def load_config(path: Path | None) -> dict[str, Any]:
    if not path:
        return {}
    if not path.exists():
        fail(f"Config file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_input(root: Path, value: str | None, name: str) -> Path:
    if not value:
        fail(f"Missing {name}. Pass --{name.replace('_', '-')} or set it in config.")
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = root / path
    if not path.exists():
        fail(f"{name} not found: {path}")
    return path


def read_table(path: Path) -> list[dict[str, Any]]:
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
        return list(csv.DictReader(f))


def collect_show_ids(rows: Iterable[dict[str, Any]], path: Path) -> list[str]:
    seen: list[str] = []
    for row in rows:
        show_id = pick(row, ID_COLUMNS)
        if show_id and show_id not in seen:
            seen.append(show_id)
    if rows and not seen:
        fail(f"No id column found in {path}. Expected one of: {', '.join(ID_COLUMNS)}")
    return seen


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


def fail(message: str) -> None:
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(2)


if __name__ == "__main__":
    raise SystemExit(main())
