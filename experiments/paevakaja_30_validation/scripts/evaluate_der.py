#!/usr/bin/env python3
"""Proper Diarization Error Rate for the TranskribEST exports.

Unlike evaluate_diarization_against_reference.py - which maps every predicted
cluster to its best-matching reference person, making over-clustering free - this
uses the standard DER definition: one optimal ONE-TO-ONE mapping between predicted
and reference speakers, with every unmatched cluster counting against you.

    DER = (missed speech + false alarm + speaker confusion) / total reference speech

Per elementary time interval (NIST formulation, handles overlapped reference
speech correctly):

    MISS += d * max(0, n_ref - n_pred)
    FA   += d * max(0, n_pred - n_ref)
    CONF += d * (min(n_ref, n_pred) - n_correct)

Scoring region is the annotated span of each episode minus `ignore`/`unknown`
regions (we cannot judge what we did not annotate). Annotation covers ~95% of
episode time here, so false alarm is meaningful rather than an artefact of gaps.

Usage:
    python evaluate_der.py --exports-dir ..\\out\\transcriber_exports --ref ..\\out\\reference_done.csv
    python evaluate_der.py ... --collar 0.25
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

EXCLUDED = {"ignore", "unknown", ""}


def main() -> int:
    args = parse_args()
    reference, excluded = load_reference(args.ref)

    episodes = []
    for path in sorted(args.exports_dir.glob("*.json")):
        show_id = path.stem
        if show_id not in reference:
            continue
        predicted = load_prediction(path)
        if predicted:
            episodes.append((show_id, predicted))

    if not episodes:
        print("No episodes with both a prediction and reference found.")
        return 1

    if args.sweep:
        return sweep(args, reference, excluded, episodes)

    totals = defaultdict(float)
    rows = []
    for show_id, predicted in episodes:
        result = score_episode(reference[show_id], excluded[show_id], shift_segments(predicted, args.shift), args.collar)
        rows.append((show_id, result))
        for key, value in result.items():
            totals[key] += value

    header = f"{'episode':<48} {'DER':>7} {'MISS':>7} {'FA':>7} {'CONF':>7} {'ref s':>8}"
    print(f"collar: {args.collar:.2f}s")
    print(header)
    print("-" * len(header))
    for show_id, r in rows:
        print(f"{show_id:<48} {pct(r['error'], r['ref']):>6}% {pct(r['miss'], r['ref']):>6}% "
              f"{pct(r['fa'], r['ref']):>6}% {pct(r['conf'], r['ref']):>6}% {r['ref']:>8.0f}")
    print("-" * len(header))
    print(f"{'TOTAL':<48} {pct(totals['error'], totals['ref']):>6}% {pct(totals['miss'], totals['ref']):>6}% "
          f"{pct(totals['fa'], totals['ref']):>6}% {pct(totals['conf'], totals['ref']):>6}% {totals['ref']:>8.0f}")
    return 0


def pct(value: float, total: float) -> str:
    return f"{value / total * 100:.1f}" if total > 0 else "-"


def shift_segments(segs, shift: float):
    """Move every predicted segment along the timeline. Nothing is clipped at zero: a
    transcript whose times are late by a second is late at 0:03 as well, and clamping
    would quietly repair exactly the region the sweep is trying to measure."""
    return segs if shift == 0 else [(s + shift, e + shift, spk) for s, e, spk in segs]


def sweep(args, reference, excluded, episodes) -> int:
    """DER as a function of a constant time shift.

    DER on its own cannot separate a timing error from a diarization error - both show up
    as MISS and CONF. This can: a transcript whose speaker labels are right but whose clock
    is off has a clear minimum at the size of that offset, and one whose clustering is bad
    stays flat and high wherever you slide it. After a clock fix the minimum should sit at
    zero; if it sits at -1.2 s, the times are still late by 1.2 s.

    Reported per episode as well as in total, because a shared minimum means a systematic
    offset in the pipeline while scattered ones mean per-recording noise.
    """
    start, stop, step = args.sweep
    shifts = []
    value = start
    while value <= stop + 1e-9:
        shifts.append(round(value, 3))
        value += step

    per_episode: dict[str, list[float]] = {show_id: [] for show_id, _ in episodes}
    totals_by_shift = []
    for shift in shifts:
        totals = defaultdict(float)
        for show_id, predicted in episodes:
            result = score_episode(reference[show_id], excluded[show_id], shift_segments(predicted, shift), args.collar)
            per_episode[show_id].append(result["error"] / result["ref"] if result["ref"] > 0 else float("inf"))
            for key, val in result.items():
                totals[key] += val
        totals_by_shift.append(totals)

    print(f"collar: {args.collar:.2f}s   shifts: {shifts[0]:+.2f}..{shifts[-1]:+.2f}s step {step:.2f}s")
    header = f"{'shift':>8} {'DER':>7} {'MISS':>7} {'FA':>7} {'CONF':>7}"
    print(header)
    print("-" * len(header))
    best_index = min(range(len(shifts)), key=lambda i: totals_by_shift[i]["error"] / totals_by_shift[i]["ref"])
    for i, shift in enumerate(shifts):
        t = totals_by_shift[i]
        mark = "  <-- best" if i == best_index else ""
        print(f"{shift:>+7.2f}s {pct(t['error'], t['ref']):>6}% {pct(t['miss'], t['ref']):>6}% "
              f"{pct(t['fa'], t['ref']):>6}% {pct(t['conf'], t['ref']):>6}%{mark}")
    print("-" * len(header))
    print(f"best overall shift: {shifts[best_index]:+.2f}s")
    # MISS+FA is the only part of DER that answers a timing question. It asks whether we
    # think someone is talking when the reference says someone is, and nothing about who.
    # CONF, the rest of DER, moves under a shift for reasons that have nothing to do with
    # the clock - slide a badly-clustered episode far enough and its wrong labels stop
    # overlapping the turns they were wrong about, which reads as improvement.
    timing_index = min(range(len(shifts)),
                       key=lambda i: (totals_by_shift[i]["miss"] + totals_by_shift[i]["fa"]) / totals_by_shift[i]["ref"])
    t = totals_by_shift[timing_index]
    print(f"best shift by MISS+FA only (timing): {shifts[timing_index]:+.2f}s "
          f"at {pct(t['miss'] + t['fa'], t['ref'])}%")
    print()
    print(f"{'episode':<48} {'best shift':>11} {'DER there':>10} {'DER at 0':>9}")
    zero_index = min(range(len(shifts)), key=lambda i: abs(shifts[i]))
    for show_id, ders in per_episode.items():
        i = min(range(len(ders)), key=lambda k: ders[k])
        print(f"{show_id:<48} {shifts[i]:>+10.2f}s {ders[i] * 100:>9.1f}% {ders[zero_index] * 100:>8.1f}%")
    return 0


def score_episode(ref_segs, excl_segs, pred_segs, collar: float) -> dict[str, float]:
    ref_speakers = sorted({s[2] for s in ref_segs})
    pred_speakers = sorted({s[2] for s in pred_segs})

    # Optimal one-to-one mapping, chosen to maximise total overlap.
    overlap = defaultdict(float)
    for ps, pe, p in pred_segs:
        for rs, re_, r in ref_segs:
            o = min(pe, re_) - max(ps, rs)
            if o > 0:
                overlap[(p, r)] += o
    mapping = optimal_mapping(pred_speakers, ref_speakers, overlap)

    # Regions the scorer must ignore: annotator-excluded spans, plus a collar
    # around every reference boundary if one was asked for.
    blocked = list(excl_segs)
    if collar > 0:
        for rs, re_, _ in ref_segs:
            blocked.append((rs - collar, rs + collar))
            blocked.append((re_ - collar, re_ + collar))
    blocked = merge(blocked)

    bounds = set()
    for s, e, _ in ref_segs:
        bounds.update((s, e))
    for s, e, _ in pred_segs:
        bounds.update((s, e))
    for s, e in blocked:
        bounds.update((s, e))
    points = sorted(bounds)

    out = defaultdict(float)
    for t0, t1 in zip(points, points[1:]):
        d = t1 - t0
        if d <= 0:
            continue
        mid = (t0 + t1) / 2
        if any(s <= mid < e for s, e in blocked):
            continue
        active_ref = {r for s, e, r in ref_segs if s <= mid < e}
        active_pred = {p for s, e, p in pred_segs if s <= mid < e}
        if not active_ref and not active_pred:
            continue
        n_ref, n_pred = len(active_ref), len(active_pred)
        n_correct = sum(1 for p in active_pred if mapping.get(p) in active_ref)

        out["ref"] += d * n_ref
        out["miss"] += d * max(0, n_ref - n_pred)
        out["fa"] += d * max(0, n_pred - n_ref)
        out["conf"] += d * (min(n_ref, n_pred) - n_correct)
    out["error"] = out["miss"] + out["fa"] + out["conf"]
    return out


def optimal_mapping(pred: list[str], ref: list[str], overlap: dict) -> dict[str, str]:
    """Max-overlap one-to-one assignment (Hungarian, on a negated cost matrix)."""
    if not pred or not ref:
        return {}
    n, m = len(pred), len(ref)
    size = max(n, m)
    # Pad to square; padding rows/cols cost 0 so they attract no real overlap.
    cost = [[-overlap.get((pred[i], ref[j]), 0.0) if i < n and j < m else 0.0 for j in range(size)] for i in range(size)]

    INF = float("inf")
    u = [0.0] * (size + 1)
    v = [0.0] * (size + 1)
    p = [0] * (size + 1)
    way = [0] * (size + 1)
    for i in range(1, size + 1):
        p[0] = i
        j0 = 0
        minv = [INF] * (size + 1)
        used = [False] * (size + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], INF, -1
            for j in range(1, size + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(size + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1

    mapping = {}
    for j in range(1, size + 1):
        i = p[j]
        if i <= n and j <= m and overlap.get((pred[i - 1], ref[j - 1]), 0.0) > 0:
            mapping[pred[i - 1]] = ref[j - 1]
    return mapping


def merge(spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for s, e in sorted(spans):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def load_reference(path: Path):
    scored = defaultdict(list)
    excluded = defaultdict(list)
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        sample = f.read(4096)
        f.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;")
        except csv.Error:
            dialect = csv.excel
        for row in csv.DictReader(f, dialect=dialect):
            try:
                s, e = float(row["start_seconds"]), float(row["end_seconds"])
            except (TypeError, ValueError):
                continue
            if e <= s:
                continue
            person = (row.get("reference_person") or "").strip()
            status = (row.get("annotation_status") or "").strip().lower()
            if person.lower() in EXCLUDED or status in {"ignore", "unknown"}:
                excluded[row["show_id"]].append((s, e))
            else:
                scored[row["show_id"]].append((s, e, person))
    return scored, excluded


# The store build trimmed the export: atMs became startMs and speakerId was dropped in
# favour of the visible label, which is 1:1 with the id and so carries the same identity.
# Old names are read first, so exports archived before the change score exactly as they
# did then. Note the explicit None checks: a line at 0 ms is falsy.
def load_prediction(path: Path) -> list[tuple[float, float, str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for line in data.get("lines", []):
        s = line.get("atMs")
        if s is None:
            s = line.get("startMs")
        e = line.get("endMs")
        spk = line.get("speakerId") or line.get("speaker")
        if s is None or e is None or not spk or e <= s:
            continue
        out.append((s / 1000, e / 1000, spk))
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exports-dir", type=Path, required=True)
    parser.add_argument("--ref", type=Path, required=True)
    parser.add_argument("--collar", type=float, default=0.0, help="forgiveness collar in seconds around reference boundaries")
    parser.add_argument("--shift", type=float, default=0.0,
                        help="seconds added to every predicted segment before scoring (positive = later)")
    parser.add_argument("--sweep", nargs=3, type=float, metavar=("FROM", "TO", "STEP"),
                        help="score at each shift in this range and report the one that minimises DER")
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(main())
