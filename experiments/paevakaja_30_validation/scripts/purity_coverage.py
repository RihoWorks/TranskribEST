#!/usr/bin/env python3
"""Purity and coverage per clustering, because DER adds two opposite mistakes.

Merging two people and splitting one person both raise DER, and the choice between
two clusterers usually turns on which of the two they do. Purity is time-weighted:
for each predicted cluster, how much of its speech belongs to its dominant reference
speaker. Coverage is the mirror: for each reference speaker, how much of their speech
sits in their dominant cluster.

Low purity means people were welded together, which a reader cannot repair by
clicking - the line is attributed to someone who did not say it. Low coverage means
one person is spread over several labels, which a reader CAN repair by merging. They
are not equally bad, and the number that hides this is DER.

Usage:
    python purity_coverage.py --ref ../out/reference_30.csv ../out/pools/*.json
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import evaluate_der as der
from replay_clustering import load_dump
from spectral_variant import label_lines
from validate_hdbscan import cluster, show_id_of


def purity_coverage(pred, ref_segs):
    """pred and ref_segs are (start_s, end_s, label) triples. Overlap is measured in
    seconds, so a long turn counts for more than a short one."""
    overlap = defaultdict(float)
    pred_total = defaultdict(float)
    ref_total = defaultdict(float)
    for ps, pe, pl in pred:
        for rs, re_, rl in ref_segs:
            lo, hi = max(ps, rs), min(pe, re_)
            if hi > lo:
                overlap[(pl, rl)] += hi - lo
                pred_total[pl] += hi - lo
                ref_total[rl] += hi - lo
    if not overlap:
        return float("nan"), float("nan")

    best_for_pred = defaultdict(float)
    best_for_ref = defaultdict(float)
    for (pl, rl), value in overlap.items():
        best_for_pred[pl] = max(best_for_pred[pl], value)
        best_for_ref[rl] = max(best_for_ref[rl], value)

    purity = sum(best_for_pred.values()) / sum(pred_total.values())
    coverage = sum(best_for_ref.values()) / sum(ref_total.values())
    return purity * 100, coverage * 100


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("exports", nargs="+")
    parser.add_argument("--ref", required=True)
    parser.add_argument("--mcs", type=int, default=10)
    parser.add_argument("--min-samples", type=int, default=10)
    args = parser.parse_args()

    reference, _ = der.load_reference(Path(args.ref))
    head = (f"{'episode':<30}{'shipped: pur / cov':>22}{'hdbscan: pur / cov':>22}"
            f"{'d.pur':>7}{'d.cov':>7}")
    print(head)
    print("-" * len(head))
    d_pur, d_cov = [], []

    for path in sorted(args.exports):
        data, diar, emb, weights, turns, cannot = load_dump(path)
        show = show_id_of(data)
        if show not in reference:
            continue
        lines = data["lines"]
        ref_segs = reference[show]

        shipped_pred = [(l["startMs"] / 1000, l["endMs"] / 1000, l["speaker"]) for l in lines
                        if l.get("startMs") is not None and l.get("endMs") is not None and l["endMs"] > l["startMs"]]
        sp, sc = purity_coverage(shipped_pred, ref_segs)

        labels, _ = cluster(emb, args.mcs, args.min_samples)
        hp, hc = purity_coverage(label_lines(labels, turns, lines), ref_segs)

        d_pur.append(hp - sp)
        d_cov.append(hc - sc)
        print(f"{Path(path).stem[:29]:<30}{sp:>13.1f} /{sc:>7.1f}{hp:>13.1f} /{hc:>7.1f}"
              f"{hp - sp:>+7.1f}{hc - sc:>+7.1f}", flush=True)

    print(f"\nmean change with HDBSCAN: purity {np.mean(d_pur):+.1f}, coverage {np.mean(d_cov):+.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
