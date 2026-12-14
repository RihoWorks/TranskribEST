#!/usr/bin/env python3
"""Summarize one or more TranskribEST JSON export runs.

This is a lightweight regression dashboard for browser exports. It does not need
reference annotations: it only describes what the export itself looks like, so it
is useful while tuning ASR segmentation and diarization.

Examples:
    python summarize_transcriber_exports.py --inputs ..\\out\\transcriber_exports --output ..\\out\\export_summary.csv

    python summarize_transcriber_exports.py --inputs ..\\out\\transcriber_exports ..\\out --recursive
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def main() -> int:
    args = parse_args()
    exports = collect_exports(args.inputs, args.recursive)
    if not exports:
        fail("No TranskribEST .json exports found.")

    rows = [summarize_export(path) for path in exports]
    rows.sort(key=lambda row: (str(row["run"]), str(row["show_id"]), str(row["file"])))

    print_table(rows, limit=args.limit)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nWrote CSV: {args.output}")

    return 0


def collect_exports(inputs: list[Path], recursive: bool) -> list[Path]:
    out: list[Path] = []
    for path in inputs:
        if path.is_file() and path.suffix.lower() == ".json":
            out.append(path)
        elif path.is_dir():
            pattern = "**/*.json" if recursive else "*.json"
            out.extend(p for p in path.glob(pattern) if p.is_file() and looks_like_export(p))
        else:
            print(f"WARN: not found or not a JSON export: {path}", file=sys.stderr)
    return sorted(dedupe(out))


def looks_like_export(path: Path) -> bool:
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return isinstance(data, dict) and isinstance(data.get("lines"), list)
    except Exception:
        return False


def summarize_export(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    lines = [line for line in data.get("lines", []) if isinstance(line, dict)]
    run = path.parent.name
    if path.parent.name == "out":
        run = "out"

    source = str(data.get("source") or "")
    show_id = path.stem
    speaker_lines: Counter[str] = Counter()
    speaker_chars: Counter[str] = Counter()
    speaker_duration: defaultdict[str, float] = defaultdict(float)
    confidences: list[float] = []
    low_conf = 0
    zero_width = 0
    missing_time = 0
    short_lines = 0
    switches = 0
    previous_speaker: str | None = None
    first_ms: float | None = None
    last_ms: float | None = None
    total_chars = 0
    total_words = 0

    for line in lines:
        speaker = str(line.get("speakerId") or line.get("speaker") or "?")
        text = str(line.get("text") or "")
        words = text.split()
        # Old export names first, new ones as fallback: atMs -> startMs, time -> start.
        start_ms = as_float(line.get("atMs"))
        if start_ms is None:
            start_ms = as_float(line.get("startMs"))
        end_ms = as_float(line.get("endMs"))
        if start_ms is None:
            start_ms = parse_timestamp_ms(line.get("time") or line.get("start"))
        if end_ms is None:
            end_ms = parse_timestamp_ms(line.get("end"))

        speaker_lines[speaker] += 1
        speaker_chars[speaker] += len(text)
        total_chars += len(text)
        total_words += len(words)
        if len(words) <= 2:
            short_lines += 1
        if previous_speaker is not None and previous_speaker != speaker:
            switches += 1
        previous_speaker = speaker

        conf = as_float(line.get("confidence"))
        if conf is not None:
            confidences.append(conf)
            if conf < 0.5:
                low_conf += 1

        if start_ms is None or end_ms is None:
            missing_time += 1
            continue
        first_ms = start_ms if first_ms is None else min(first_ms, start_ms)
        last_ms = end_ms if last_ms is None else max(last_ms, end_ms)
        if end_ms <= start_ms:
            zero_width += 1
            continue
        speaker_duration[speaker] += (end_ms - start_ms) / 1000.0

    total_duration = sum(speaker_duration.values())
    top_speaker, top_duration = top_item(speaker_duration)
    top_line_speaker, top_lines = top_item(speaker_lines)
    top_char_speaker, top_chars = top_item(speaker_chars)
    thick_speakers = sum(1 for seconds in speaker_duration.values() if seconds >= 3.0)
    brief_speakers = sum(1 for seconds in speaker_duration.values() if 0 < seconds < 3.0)
    export_span = ((last_ms - first_ms) / 1000.0) if first_ms is not None and last_ms is not None and last_ms >= first_ms else 0.0

    return {
        "run": run,
        "file": path.name,
        "show_id": show_id,
        "source": source,
        "exported_at": data.get("exportedAt") or "",
        "lines": len(lines),
        "words": total_words,
        "chars": total_chars,
        "export_span_s": round(export_span, 3),
        "scored_duration_s": round(total_duration, 3),
        "speakers": len(speaker_lines),
        "speakers_ge_3s": thick_speakers,
        "speakers_lt_3s": brief_speakers,
        "switches": switches,
        "switches_per_min": round(switches / (export_span / 60.0), 3) if export_span > 0 else 0.0,
        "zero_width_lines": zero_width,
        "missing_time_lines": missing_time,
        "short_lines_1_2_words": short_lines,
        "low_conf_lines_lt_0_5": low_conf,
        "avg_conf": round(sum(confidences) / len(confidences), 4) if confidences else "",
        "top_speaker_by_duration": top_speaker,
        "top_speaker_duration_pct": round(100.0 * top_duration / total_duration, 2) if total_duration > 0 else 0.0,
        "top_speaker_by_lines": top_line_speaker,
        "top_speaker_lines_pct": round(100.0 * top_lines / len(lines), 2) if lines else 0.0,
        "top_speaker_by_chars": top_char_speaker,
        "top_speaker_chars_pct": round(100.0 * top_chars / total_chars, 2) if total_chars else 0.0,
        "speaker_duration_top5": format_top(speaker_duration, suffix="s"),
        "speaker_lines_top5": format_top(speaker_lines),
    }


def print_table(rows: list[dict[str, Any]], limit: int) -> None:
    shown = rows if limit <= 0 else rows[:limit]
    columns = [
        ("run", "run", 18),
        ("show_id", "show_id", 36),
        ("lines", "lines", 6),
        ("speakers", "spk", 5),
        ("speakers_ge_3s", "spk3s", 6),
        ("switches", "switch", 7),
        ("zero_width_lines", "zero", 5),
        ("avg_conf", "conf", 6),
        ("top_speaker_duration_pct", "top_d%", 7),
    ]
    header = " ".join(label[:width].ljust(width) for _name, label, width in columns)
    print(header)
    print("-" * len(header))
    for row in shown:
        print(" ".join(format_cell(row.get(name, ""), width) for name, _label, width in columns))
    if len(rows) > len(shown):
        print(f"... {len(rows) - len(shown)} more rows not shown; use --limit 0 or --output.")


def format_cell(value: Any, width: int) -> str:
    text = str(value)
    if len(text) > width:
        text = text[: max(0, width - 1)] + "…"
    return text.ljust(width)


def format_top(values: dict[str, float] | Counter[str], suffix: str = "") -> str:
    parts = []
    for key, value in sorted(values.items(), key=lambda kv: -kv[1])[:5]:
        if isinstance(value, float):
            parts.append(f"{key}:{value:.1f}{suffix}")
        else:
            parts.append(f"{key}:{value}{suffix}")
    return "; ".join(parts)


def top_item(values: dict[str, float] | Counter[str]) -> tuple[str, float]:
    if not values:
        return "", 0.0
    key, value = max(values.items(), key=lambda kv: kv[1])
    return str(key), float(value)


def as_float(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def parse_timestamp_ms(value: Any) -> float | None:
    if not isinstance(value, str) or not value:
        return None
    parts = value.split(":")
    try:
        if len(parts) == 2:
            minutes, seconds = parts
            return (int(minutes) * 60 + float(seconds)) * 1000
        if len(parts) == 3:
            hours, minutes, seconds = parts
            return (int(hours) * 3600 + int(minutes) * 60 + float(seconds)) * 1000
    except ValueError:
        return None
    return None


def dedupe(paths: list[Path]) -> list[Path]:
    seen: set[Path] = set()
    out: list[Path] = []
    for path in paths:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            out.append(path)
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True, help="JSON export files or directories of exports")
    parser.add_argument("--recursive", action="store_true", help="Search directories recursively")
    parser.add_argument("--output", type=Path, help="Optional CSV output path")
    parser.add_argument("--limit", type=int, default=40, help="Console rows to print; 0 prints all")
    return parser.parse_args()


def fail(message: str) -> None:
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(2)


if __name__ == "__main__":
    raise SystemExit(main())
