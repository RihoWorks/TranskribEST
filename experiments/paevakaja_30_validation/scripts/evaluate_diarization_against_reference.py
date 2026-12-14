#!/usr/bin/env python3
"""Simple time-overlap speaker evaluation for TranskribEST segments."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


ID_COLUMNS = ("show_id", "episode_id", "slug", "id", "audio_id")
START_COLUMNS = ("start", "start_sec", "start_s", "start_seconds", "begin", "begin_sec")
END_COLUMNS = ("end", "end_sec", "end_s", "end_seconds", "stop", "stop_sec")
DURATION_COLUMNS = ("duration", "duration_sec", "dur")
PRED_SPEAKER_COLUMNS = ("speaker", "speaker_id", "speaker_label", "pred_speaker", "predicted_speaker")
REF_SPEAKER_COLUMNS = ("reference_person", "person", "speaker", "speaker_name", "ref_speaker")
STATUS_COLUMNS = ("annotation_status", "status", "label_status")


def main() -> int:
    args = parse_args()
    pred = load_segments(args.pred, PRED_SPEAKER_COLUMNS, "pred")
    ref = load_segments(args.ref, REF_SPEAKER_COLUMNS, "ref")
    ref = [
        segment
        for segment in ref
        if not (args.exclude_ignore_unknown and segment["speaker"].strip().lower() in {"ignore", "unknown", ""})
        and not (args.exclude_ignore_unknown and segment.get("status", "").strip().lower() in {"ignore", "unknown"})
    ]

    if not pred:
        fail(f"No predicted segments loaded from {args.pred}")
    if not ref:
        fail(f"No reference segments loaded from {args.ref}")

    overlap = compute_overlap(pred, ref)
    mapping = best_overlap_mapping(overlap)
    total_ref = sum(seg["end"] - seg["start"] for seg in ref)
    total_overlap = sum(overlap.values())
    correct = sum(seconds for (pred_speaker, ref_speaker), seconds in overlap.items() if mapping.get(pred_speaker) == ref_speaker)
    accuracy = correct / total_overlap if total_overlap > 0 else 0.0
    coverage = total_overlap / total_ref if total_ref > 0 else 0.0

    rows = [
        {
            "pred_speaker": pred_speaker,
            "mapped_reference_speaker": ref_speaker,
            "overlap_seconds": f"{overlap_seconds(overlap, pred_speaker, ref_speaker):.3f}",
            "pred_total_overlap_seconds": f"{sum(v for (p, _), v in overlap.items() if p == pred_speaker):.3f}",
        }
        for pred_speaker, ref_speaker in sorted(mapping.items())
    ]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "pred_speaker",
                "mapped_reference_speaker",
                "overlap_seconds",
                "pred_total_overlap_seconds",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print("Diarization/reference time-overlap summary")
    print(f"  predicted segments: {len(pred)}")
    print(f"  reference segments: {len(ref)}")
    print(f"  total reference seconds: {total_ref:.1f}")
    print(f"  overlapped seconds: {total_overlap:.1f}")
    print(f"  mapped-correct seconds: {correct:.1f}")
    print(f"  overlap accuracy: {accuracy:.4f}")
    print(f"  reference coverage: {coverage:.4f}")
    print(f"  mapping rows written: {args.output}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred", type=Path, required=True, help="Predicted CSV/JSON/JSONL segments")
    parser.add_argument("--ref", type=Path, required=True, help="Reference CSV/JSON/JSONL segments")
    parser.add_argument("--output", type=Path, required=True, help="Output CSV aggregate table")
    parser.add_argument(
        "--include-ignore-unknown",
        action="store_true",
        help="Include reference rows with ignore/unknown labels instead of excluding them",
    )
    args = parser.parse_args()
    args.exclude_ignore_unknown = not args.include_ignore_unknown
    return args


def load_segments(path: Path, speaker_columns: Iterable[str], role: str) -> list[dict[str, Any]]:
    rows = read_rows(path)
    segments: list[dict[str, Any]] = []
    for row in rows:
        show_id = pick(row, ID_COLUMNS)
        start = parse_float(pick(row, START_COLUMNS))
        end_text = pick(row, END_COLUMNS)
        end = parse_float(end_text) if end_text else None
        if end is None:
            duration = parse_float(pick(row, DURATION_COLUMNS))
            end = start + duration if duration is not None else None
        speaker = pick(row, speaker_columns)
        if show_id and start is not None and end is not None and end > start and speaker:
            segments.append(
                {
                    "show_id": show_id,
                    "start": start,
                    "end": end,
                    "speaker": speaker,
                    "status": pick(row, STATUS_COLUMNS),
                }
            )
    if rows and not segments:
        fail(
            f"No usable {role} segments in {path}. Expected id, start/end or duration, and speaker columns."
        )
    return segments


def read_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        fail(f"File not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return data
        if isinstance(data, dict) and isinstance(data.get("lines"), list):
            return data["lines"]
        if isinstance(data, dict) and isinstance(data.get("segments"), list):
            return data["segments"]
        fail(f"JSON file does not contain segments/lines list: {path}")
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


def compute_overlap(pred: list[dict[str, Any]], ref: list[dict[str, Any]]) -> dict[tuple[str, str], float]:
    ref_by_show: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for segment in ref:
        ref_by_show[segment["show_id"]].append(segment)
    overlaps: dict[tuple[str, str], float] = defaultdict(float)
    for segment in pred:
        for reference in ref_by_show.get(segment["show_id"], []):
            seconds = min(segment["end"], reference["end"]) - max(segment["start"], reference["start"])
            if seconds > 0:
                overlaps[(segment["speaker"], reference["speaker"])] += seconds
    return dict(overlaps)


def best_overlap_mapping(overlap: dict[tuple[str, str], float]) -> dict[str, str]:
    candidates: dict[str, tuple[str, float]] = {}
    for (pred_speaker, ref_speaker), seconds in overlap.items():
        current = candidates.get(pred_speaker)
        if current is None or seconds > current[1]:
            candidates[pred_speaker] = (ref_speaker, seconds)
    return {pred_speaker: ref_speaker for pred_speaker, (ref_speaker, _) in candidates.items()}


def overlap_seconds(overlap: dict[tuple[str, str], float], pred_speaker: str, ref_speaker: str) -> float:
    return overlap.get((pred_speaker, ref_speaker), 0.0)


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


def parse_float(value: str) -> float | None:
    if value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def fail(message: str) -> None:
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(2)


if __name__ == "__main__":
    raise SystemExit(main())

