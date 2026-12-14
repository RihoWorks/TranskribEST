#!/usr/bin/env python3
"""Convert TranskribEST JSON exports into one combined pred segment CSV.

The browser export (overlay.ts downloadJson) has no show_id - each file is named
after the episode instead (see out/transcriber_exports/{show_id}.json). This
stitches every export in a folder into one CSV with show_id/start/end/speaker/text
(seconds, from atMs/endMs), the shape evaluate_diarization_against_reference.py
and evaluate_asr_against_err.py expect.

Usage:
    python convert_transcriber_exports.py --exports-dir ..\\out\\transcriber_exports --output ..\\out\\transcriber_segments.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


def main() -> int:
    args = parse_args()
    files = sorted(args.exports_dir.glob("*.json"))
    if not files:
        fail(f"No .json exports found in {args.exports_dir}")

    rows: list[dict[str, object]] = []
    skipped_no_time = 0
    for path in files:
        show_id = path.stem
        data = json.loads(path.read_text(encoding="utf-8"))
        lines = data.get("lines", [])
        for line in lines:
            # Old export names first, new ones as fallback: atMs -> startMs, speakerId -> speaker.
            start_ms = line.get("atMs")
            if start_ms is None:
                start_ms = line.get("startMs")
            end_ms = line.get("endMs")
            if start_ms is None or end_ms is None or end_ms <= start_ms:
                skipped_no_time += 1
                continue
            # TranskribEST speaker ids ("speaker-1", "speaker-2", ...) are generic
            # per-recording labels, not global identities - they collide across
            # episodes once combined into one file. Namespace by show_id so a
            # combined-episode evaluation run doesn't treat "speaker-1" in one
            # episode as the same cluster as "speaker-1" in another.
            raw_speaker = line.get("speakerId") or line.get("speaker") or ""
            rows.append(
                {
                    "show_id": show_id,
                    "start": round(start_ms / 1000, 3),
                    "end": round(end_ms / 1000, 3),
                    "speaker": f"{show_id}::{raw_speaker}" if raw_speaker else "",
                    "speaker_label": line.get("speaker") or "",
                    "text": line.get("text", "")
                }
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["show_id", "start", "end", "speaker", "speaker_label", "text"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Converted {len(files)} export(s) -> {len(rows)} segments ({skipped_no_time} skipped, no start/end)")
    print(f"Written: {args.output}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exports-dir", type=Path, required=True, help="Folder of {show_id}.json TranskribEST exports")
    parser.add_argument("--output", type=Path, required=True, help="Output combined CSV")
    return parser.parse_args()


def fail(message: str) -> None:
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(2)


if __name__ == "__main__":
    raise SystemExit(main())
