#!/usr/bin/env python3
"""Line-level cluster scoring for TranskribEST exports, against reference_*.csv.

Complements evaluate_diarization_against_reference.py, which scores time overlap.
This one scores the thing a reader actually sees: each exported LINE gets the
reference person it overlaps most, and the run is judged on four axes that fail in
different directions.

  purity    - do clusters hold one person? punishes MIXING.
  coverage  - does one person hold one cluster? punishes SPLITTING.
  glitches  - single lines that flip to another speaker and straight back while the
              real speaker never changed. What a reader notices as a defect.
  excess    - displayed label changes minus real speaker changes. Churn.

Purity and coverage disagree often enough that reporting one is misleading: a run can
gain three points of purity and lose eight of coverage and read far worse. Glitches
and excess were added after a run scored 95.7% purity and looked worse to a human
than one scoring 98.5% - they are what explained the gap.

Usage:
  score_transcript_clusters.py --show paevakaja-paevakaja-nr-15938-kl-18 \
      --ref out/reference_30.csv out/run_a.json out/run_b.json

  --detail  cluster breakdown and per-person fragmentation for each run
  --sweep   shift sweep, to check the export is not offset against the reference
            before believing any of the numbers (see docs/TUNING.md)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

IGNORED_PERSONS = {"", "ignore", "unknown"}


def load_reference(path: Path, show: str) -> list[tuple[float, float, str]]:
    segments = []
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["show_id"] != show:
                continue
            person = row["reference_person"].strip()
            if person.lower() in IGNORED_PERSONS:
                continue
            segments.append((float(row["start_seconds"]), float(row["end_seconds"]), person))
    segments.sort()
    return segments


def load_lines(path: Path) -> list[tuple[float, float, str, str]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    lines = []
    for line in payload["lines"]:
        # Old export names first, new ones as fallback: atMs -> startMs, speakerId -> speaker.
        start = line.get("atMs")
        if start is None:
            start = line.get("startMs")
        end = line.get("endMs")
        if start is None or end is None:
            continue
        speaker = line.get("speakerId") or line.get("speaker") or "?"
        lines.append((start / 1000.0, end / 1000.0, speaker, line.get("text", "")))
    return lines


def label_lines(lines, reference, shift: float = 0.0):
    """Each line gets the reference person it overlaps most, or None."""
    labelled = []
    for start, end, cluster, text in lines:
        start += shift
        end += shift
        overlap: Counter[str] = Counter()
        for ref_start, ref_end, person in reference:
            seconds = min(end, ref_end) - max(start, ref_start)
            if seconds > 0:
                overlap[person] += seconds
        labelled.append((cluster, overlap.most_common(1)[0][0] if overlap else None, text))
    return labelled


def score(labelled) -> dict:
    matched = [(cluster, person) for cluster, person, _ in labelled if person]
    by_cluster: dict[str, Counter] = defaultdict(Counter)
    by_person: dict[str, Counter] = defaultdict(Counter)
    for cluster, person in matched:
        by_cluster[cluster][person] += 1
        by_person[person][cluster] += 1

    total = len(matched)
    if total == 0:
        return {"total": 0}

    shown = [cluster for cluster, _ in matched]
    real = [person for _, person in matched]
    label_changes = sum(1 for i in range(1, total) if shown[i] != shown[i - 1])
    real_changes = sum(1 for i in range(1, total) if real[i] != real[i - 1])
    glitches = [
        i
        for i in range(1, total - 1)
        if shown[i] != shown[i - 1] and shown[i] != shown[i + 1] and real[i - 1] == real[i] == real[i + 1]
    ]

    return {
        "total": total,
        "purity": sum(c.most_common(1)[0][1] for c in by_cluster.values()) / total,
        "coverage": sum(c.most_common(1)[0][1] for c in by_person.values()) / total,
        "clusters": len(by_cluster),
        "splits": sum(len(c) - 1 for c in by_person.values()),
        "mixed": sum(1 for c in by_cluster.values() if len(c) > 1),
        "glitches": len(glitches),
        "excess": label_changes - real_changes,
        "by_cluster": by_cluster,
        "by_person": by_person,
        "glitch_rows": [(shown[i - 1], shown[i], shown[i + 1], real[i]) for i in glitches],
    }


def print_detail(result: dict) -> None:
    print("  clusters (>=2 lines):")
    for cluster, counts in sorted(result["by_cluster"].items(), key=lambda kv: -sum(kv[1].values())):
        size = sum(counts.values())
        if size < 2:
            continue
        breakdown = ", ".join(f"{person}:{n}" for person, n in counts.most_common(6))
        print(f"    {cluster:12s} n={size:4d}  {breakdown}")
    print("  per person:")
    for person, counts in sorted(result["by_person"].items(), key=lambda kv: -sum(kv[1].values())):
        size = sum(counts.values())
        print(f"    {person:20s} n={size:4d} in {len(counts):3d} cluster(s), biggest {counts.most_common(1)[0][1]}")
    if result["glitch_rows"]:
        print("  one-line glitches:")
        for before, at, after, person in result["glitch_rows"]:
            print(f"    {before} -> {at} -> {after}   (all {person})")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path, help="TranskribEST export JSON files")
    parser.add_argument("--ref", type=Path, required=True, help="reference CSV (e.g. out/reference_30.csv)")
    parser.add_argument("--show", required=True, help="show_id to score against")
    parser.add_argument("--shift", type=float, default=0.0, help="seconds to shift the export before scoring")
    parser.add_argument("--sweep", action="store_true", help="sweep the shift +/-12s and report the best")
    parser.add_argument("--detail", action="store_true", help="cluster breakdown per run")
    args = parser.parse_args()

    reference = load_reference(args.ref, args.show)
    if not reference:
        print(f"No reference segments for show_id {args.show!r} in {args.ref}", file=sys.stderr)
        return 1
    print(f"{len(reference)} reference segments for {args.show}\n")

    header = f"{'run':28s} {'purity':>7s} {'coverage':>9s} {'clust':>6s} {'splits':>7s} {'mixed':>6s} {'glitch':>7s} {'excess':>7s}"
    print(header)
    for path in args.runs:
        lines = load_lines(path)
        result = score(label_lines(lines, reference, args.shift))
        if result["total"] == 0:
            print(f"{path.stem[:28]:28s}  no lines overlap the reference")
            continue
        print(
            f"{path.stem[-28:]:28s} {result['purity']:7.1%} {result['coverage']:9.1%} "
            f"{result['clusters']:6d} {result['splits']:7d} {result['mixed']:6d} "
            f"{result['glitches']:7d} {result['excess']:+7d}"
        )
        if args.sweep:
            best = max(
                ((i * 0.5, score(label_lines(lines, reference, i * 0.5))) for i in range(-24, 25)),
                key=lambda pair: pair[1].get("purity", 0),
            )
            print(f"    best shift {best[0]:+.1f}s -> purity {best[1]['purity']:.1%}")
        if args.detail:
            print_detail(result)
            print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
