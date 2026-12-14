#!/usr/bin/env python3
"""Diagnose *why* diarization is wrong, not just how wrong it is.

The exported JSON carries no embeddings, so clustering thresholds can't be
re-swept offline. What it can answer is which DIRECTION to move them:

  1. speaker counts   - does the system open too many clusters or too few?
  2. error split      - is the wasted time from SPLITTING one person across
                        clusters (over-clustering) or MERGING several people
                        into one (under-clustering)? These want opposite
                        changes to CLUSTER_MERGE_SIM.
  3. boundary vs body - are errors concentrated on lines that straddle a
                        reference speaker change? If so the problem is time
                        alignment (line timestamps are emit-time, pyannote
                        turns are audio-time), and no threshold fixes it.
  4. confidence       - do low-confidence lines actually fail more often? If
                        not, the confidence number carries no signal.

Scoring follows the annotation convention: drop `ignore`/`unknown`, keep `mixed`
rows that name a concrete person.

Usage:
    python diagnose_diarization.py --exports-dir ..\\out\\transcriber_exports --ref ..\\out\\reference_done.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

EXCLUDED = {"ignore", "unknown", ""}
# A predicted cluster holding less than this much speech is what
# OFFLINE_MIN_SPEAKER_SECONDS is meant to absorb; count both ways.
THIN_SPEAKER_SECONDS = 3.0
CONFIDENCE_BUCKETS = [(0.0, 0.5), (0.5, 0.7), (0.7, 0.85), (0.85, 0.95), (0.95, 1.01)]


def main() -> int:
    args = parse_args()
    ref_by_show = load_reference(args.ref)
    episodes = []

    for path in sorted(args.exports_dir.glob("*.json")):
        show_id = path.stem
        reference = ref_by_show.get(show_id)
        if not reference:
            continue
        predicted = load_prediction(path)
        if predicted:
            episodes.append((show_id, analyze(predicted, reference)))

    if not episodes:
        print("No episodes with both a prediction and reference found.")
        return 1

    report(episodes)
    return 0


def analyze(predicted: list[dict], reference: list[dict]) -> dict:
    overlap: dict[tuple[str, str], float] = defaultdict(float)
    pred_time: dict[str, float] = defaultdict(float)

    for line in predicted:
        pred_time[line["speaker"]] += line["end"] - line["start"]
        for ref in reference:
            seconds = min(line["end"], ref["end"]) - max(line["start"], ref["start"])
            if seconds > 0:
                overlap[(line["speaker"], ref["person"])] += seconds

    # Best-overlap mapping, same rule the scoring script uses.
    mapping: dict[str, str] = {}
    for (pred_speaker, ref_person), seconds in overlap.items():
        current = mapping.get(pred_speaker)
        if current is None or seconds > overlap[(pred_speaker, current)]:
            mapping[pred_speaker] = ref_person

    by_pred: dict[str, dict[str, float]] = defaultdict(dict)
    by_ref: dict[str, dict[str, float]] = defaultdict(dict)
    for (pred_speaker, ref_person), seconds in overlap.items():
        by_pred[pred_speaker][ref_person] = seconds
        by_ref[ref_person][pred_speaker] = seconds

    # Time lost because ONE predicted cluster covers several reference people.
    merge_error = sum(sum(refs.values()) - max(refs.values()) for refs in by_pred.values() if refs)
    # Time lost because ONE reference person is spread over several clusters.
    split_error = sum(sum(preds.values()) - max(preds.values()) for preds in by_ref.values() if preds)
    total_overlap = sum(overlap.values())

    # Per-line correctness, separating lines that straddle a reference speaker
    # change from lines sitting inside one person's turn.
    boundary = [0, 0]  # [correct_sec, total_sec]
    interior = [0, 0]
    conf_buckets = {bucket: [0.0, 0.0] for bucket in CONFIDENCE_BUCKETS}

    for line in predicted:
        hits: dict[str, float] = defaultdict(float)
        for ref in reference:
            seconds = min(line["end"], ref["end"]) - max(line["start"], ref["start"])
            if seconds > 0:
                hits[ref["person"]] += seconds
        if not hits:
            continue
        dominant = max(hits, key=lambda person: hits[person])
        scored = sum(hits.values())
        correct = scored if mapping.get(line["speaker"]) == dominant else 0.0

        target = boundary if len(hits) > 1 else interior
        target[0] += correct
        target[1] += scored

        confidence = line.get("confidence")
        if isinstance(confidence, (int, float)):
            for bucket in CONFIDENCE_BUCKETS:
                if bucket[0] <= confidence < bucket[1]:
                    conf_buckets[bucket][0] += correct
                    conf_buckets[bucket][1] += scored
                    break

    ref_people = {ref["person"] for ref in reference}
    return {
        "pred_speakers": len(pred_time),
        "pred_speakers_thick": sum(1 for seconds in pred_time.values() if seconds >= THIN_SPEAKER_SECONDS),
        "ref_speakers": len(ref_people),
        "merge_error": merge_error,
        "split_error": split_error,
        "total_overlap": total_overlap,
        "boundary": boundary,
        "interior": interior,
        "conf_buckets": conf_buckets,
    }


def report(episodes: list[tuple[str, dict]]) -> None:
    print("=" * 78)
    print("1. SPEAKER COUNTS  (pred vs reference; 'thick' = >= %.0fs of speech)" % THIN_SPEAKER_SECONDS)
    print("=" * 78)
    print(f"{'episode':<48} {'pred':>5} {'thick':>6} {'ref':>5} {'ratio':>6}")
    for show_id, stats in episodes:
        ratio = stats["pred_speakers_thick"] / stats["ref_speakers"] if stats["ref_speakers"] else 0
        print(f"{show_id:<48} {stats['pred_speakers']:>5} {stats['pred_speakers_thick']:>6} {stats['ref_speakers']:>5} {ratio:>6.2f}")
    total_thick = sum(s["pred_speakers_thick"] for _, s in episodes)
    total_ref = sum(s["ref_speakers"] for _, s in episodes)
    print(f"{'TOTAL':<48} {sum(s['pred_speakers'] for _, s in episodes):>5} {total_thick:>6} {total_ref:>5} {total_thick / total_ref:>6.2f}")

    print()
    print("=" * 78)
    print("2. ERROR DIRECTION  (which way to move CLUSTER_MERGE_SIM)")
    print("=" * 78)
    merge = sum(s["merge_error"] for _, s in episodes)
    split = sum(s["split_error"] for _, s in episodes)
    overlap_total = sum(s["total_overlap"] for _, s in episodes)
    print(f"  scored overlap:                    {overlap_total:9.1f} s")
    print(f"  SPLIT error (one person -> many):  {split:9.1f} s  ({split / overlap_total * 100:5.1f}%)  -> over-clustering")
    print(f"  MERGE error (many people -> one):  {merge:9.1f} s  ({merge / overlap_total * 100:5.1f}%)  -> under-clustering")
    print()
    print(f"{'episode':<48} {'split%':>7} {'merge%':>7}")
    for show_id, stats in episodes:
        total = stats["total_overlap"] or 1
        print(f"{show_id:<48} {stats['split_error'] / total * 100:>7.1f} {stats['merge_error'] / total * 100:>7.1f}")

    print()
    print("=" * 78)
    print("3. BOUNDARY vs INTERIOR  (is it a time-alignment problem?)")
    print("=" * 78)
    b_correct = sum(s["boundary"][0] for _, s in episodes)
    b_total = sum(s["boundary"][1] for _, s in episodes)
    i_correct = sum(s["interior"][0] for _, s in episodes)
    i_total = sum(s["interior"][1] for _, s in episodes)
    share = b_total / (b_total + i_total) * 100 if (b_total + i_total) else 0
    print(f"  lines straddling a speaker change: {b_total:9.1f} s ({share:4.1f}% of scored time), accuracy {b_correct / b_total * 100 if b_total else 0:5.1f}%")
    print(f"  lines inside one speaker's turn:   {i_total:9.1f} s ({100 - share:4.1f}% of scored time), accuracy {i_correct / i_total * 100 if i_total else 0:5.1f}%")
    b_loss = b_total - b_correct
    i_loss = i_total - i_correct
    total_loss = b_loss + i_loss
    if total_loss:
        print(f"  share of ALL lost time on boundary lines: {b_loss / total_loss * 100:.1f}%")

    print()
    print("=" * 78)
    print("4. CONFIDENCE SIGNAL  (does a low number predict a wrong label?)")
    print("=" * 78)
    print(f"{'confidence':<14} {'scored s':>10} {'accuracy':>9}")
    for bucket in CONFIDENCE_BUCKETS:
        correct = sum(s["conf_buckets"][bucket][0] for _, s in episodes)
        total = sum(s["conf_buckets"][bucket][1] for _, s in episodes)
        if total <= 0:
            continue
        label = f"{bucket[0]:.2f}-{min(bucket[1], 1.0):.2f}"
        print(f"{label:<14} {total:>10.1f} {correct / total * 100:>8.1f}%")


def load_reference(path: Path) -> dict[str, list[dict]]:
    by_show: dict[str, list[dict]] = defaultdict(list)
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        sample = f.read(4096)
        f.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;")
        except csv.Error:
            dialect = csv.excel
        for row in csv.DictReader(f, dialect=dialect):
            person = (row.get("reference_person") or "").strip()
            status = (row.get("annotation_status") or "").strip().lower()
            if person.lower() in EXCLUDED or status in {"ignore", "unknown"}:
                continue
            start = to_float(row.get("start_seconds"))
            end = to_float(row.get("end_seconds"))
            if start is None or end is None or end <= start:
                continue
            by_show[row["show_id"]].append({"start": start, "end": end, "person": person})
    return by_show


def load_prediction(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    lines = []
    for line in data.get("lines", []):
        # Old export names first, new ones as fallback: atMs -> startMs, speakerId -> speaker.
        start_ms = line.get("atMs")
        if start_ms is None:
            start_ms = line.get("startMs")
        end_ms = line.get("endMs")
        speaker = line.get("speakerId") or line.get("speaker")
        if start_ms is None or end_ms is None or not speaker or end_ms <= start_ms:
            continue
        lines.append(
            {"start": start_ms / 1000, "end": end_ms / 1000, "speaker": speaker, "confidence": line.get("confidence")}
        )
    return lines


def to_float(value: str | None) -> float | None:
    try:
        return float(value) if value not in (None, "") else None
    except ValueError:
        return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exports-dir", type=Path, required=True, help="Folder of {show_id}.json exports")
    parser.add_argument("--ref", type=Path, required=True, help="Reference annotation CSV")
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(main())
