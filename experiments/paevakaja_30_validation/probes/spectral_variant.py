#!/usr/bin/env python3
"""Non-greedy clustering on the exported pools, scored the way the user sees it.

Average linkage decides one merge at a time and never reconsiders, so a three-segment
difference in the pool changes which pair goes first and cascades: measured on four
runs of nr-22088, identical-looking pools gave 4.0% to 13.8% DER. Spectral clustering
decides from the whole affinity matrix at once, which removes the merge order as a
variable.

Refinement follows the usual diarization recipe (Wang et al., "Speaker Diarization
with LSTM"): row thresholding, symmetrisation, diffusion, row-max normalisation, then
eigengap for the speaker count.

Scored at LINE level, not turn level. Turn level treats every pooled cluster as equal,
but a cluster too small to win any transcript line never reaches the user - one run
here had 31 clusters in the pool and 19 in the transcript. Turn-level DER ranked that
run the same as far worse ones; line level put it first, and line level is what the
export shows.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans

sys.path.insert(0, str(Path(__file__).parent))
import evaluate_der as der
from replay_clustering import (CLUSTER_MERGE_SIM, average_linkage, derive_merge_threshold,
                               load_dump, sample_pair_similarities)


def label_lines(labels, turns, lines):
    """Give each transcript line the speaker of the turns it overlaps most - the same
    question the offscreen answers when it maps turns onto lines."""
    out = []
    for line in lines:
        start, end = line.get("startMs"), line.get("endMs")
        if start is None or end is None or end <= start:
            continue
        weight = {}
        for turn in turns:
            lo, hi = max(start, turn["startMs"]), min(end, turn["endMs"])
            if hi > lo:
                speaker = int(labels[turn["segmentIndex"]])
                weight[speaker] = weight.get(speaker, 0) + (hi - lo)
        if not weight:
            continue
        best = max(weight.items(), key=lambda kv: kv[1])[0]
        out.append((start / 1000, end / 1000, f"speaker-{best}"))
    return out


def score_lines(labels, turns, lines, reference, excluded, show_id, collar=0.25):
    pred = label_lines(labels, turns, lines)
    result = der.score_episode(reference[show_id], excluded[show_id], pred, collar)
    return result["error"] / result["ref"] * 100 if result["ref"] > 0 else float("nan")


def refine_affinity(sim, percentile=95.0):
    a = np.clip(sim.copy(), 0.0, None)
    np.fill_diagonal(a, 1.0)
    # Keep each row's strongest links and damp the rest: a segment's identity is
    # decided by its nearest neighbours, and the long tail of weak similarities is
    # what lets unrelated groups leak into each other.
    cut = np.percentile(a, percentile, axis=1, keepdims=True)
    a = np.where(a < cut, a * 0.01, a)
    a = np.maximum(a, a.T)
    a = a @ a.T
    a = a / np.max(a, axis=1, keepdims=True).clip(1e-12)
    return np.maximum(a, a.T)


def eigengap_count(affinity, max_speakers=40):
    degree = affinity.sum(axis=1).clip(1e-12)
    d_inv = 1.0 / np.sqrt(degree)
    laplacian = np.eye(len(affinity)) - (affinity * d_inv[:, None]) * d_inv[None, :]
    values, vectors = np.linalg.eigh(laplacian)
    limit = min(max_speakers, len(values) - 1)
    gaps = np.diff(values[: limit + 1])
    # Never propose one speaker: a recording we were asked to diarize has at least two,
    # and the largest gap is almost always the trivial one at the very front.
    k = int(np.argmax(gaps[1:])) + 2
    return k, values, vectors


def spectral(emb, max_speakers=40, percentile=95.0, k=None):
    sim = emb @ emb.T
    affinity = refine_affinity(sim, percentile)
    estimated, _, vectors = eigengap_count(affinity, max_speakers)
    k = k or estimated
    space = vectors[:, :k]
    norms = np.linalg.norm(space, axis=1, keepdims=True).clip(1e-12)
    labels = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(space / norms)
    return labels, k, estimated


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("exports", nargs="+")
    parser.add_argument("--ref", required=True)
    parser.add_argument("--show-id", default="paevakaja-nr-22088")
    parser.add_argument("--percentile", type=float, default=95.0)
    parser.add_argument("--k", type=int, nargs="+",
                        help="fixed speaker counts to try instead of trusting the eigengap")
    args = parser.parse_args()

    if args.k:
        reference, excluded = der.load_reference(Path(args.ref))
        print(f"{'pool':<10}{'shipped':>10}" + "".join(f"{'k=' + str(k):>10}" for k in args.k))
        print("-" * (20 + 10 * len(args.k)))
        for path in args.exports:
            data, diar, emb, weights, turns, cannot = load_dump(path)
            lines = data["lines"]
            pred = [(l["startMs"] / 1000, l["endMs"] / 1000, l["speaker"]) for l in lines
                    if l.get("startMs") is not None and l.get("endMs") is not None and l["endMs"] > l["startMs"]]
            r = der.score_episode(reference[args.show_id], excluded[args.show_id], pred, 0.25)
            row = f"{Path(path).parent.name:<10}{r['error'] / r['ref'] * 100:>9.1f}%"
            for k in args.k:
                labels, _, _ = spectral(emb, percentile=args.percentile, k=k)
                value = score_lines(labels, turns, lines, reference, excluded, args.show_id)
                row += f"{value:>9.1f}%"
            print(row, flush=True)
        return 0

    reference, excluded = der.load_reference(Path(args.ref))
    print(f"{'pool':<10}{'shipped':>18}{'replay AHC':>16}{'spectral':>20}")
    print(f"{'':<10}{'clus / DER':>18}{'clus / DER':>16}{'k / clus / DER':>20}")
    print("-" * 66)

    for path in args.exports:
        data, diar, emb, weights, turns, cannot = load_dump(path)
        lines = data["lines"]
        tag = Path(path).parent.name

        # The shipped labels are already on the export's own lines, so they are scored
        # directly rather than reconstructed - this row is the ground truth for what
        # the user actually got.
        pred = [
            (l["startMs"] / 1000, l["endMs"] / 1000, l["speaker"])
            for l in lines
            if l.get("startMs") is not None and l.get("endMs") is not None and l["endMs"] > l["startMs"]
        ]
        r = der.score_episode(reference[args.show_id], excluded[args.show_id], pred, 0.25)
        shipped = r["error"] / r["ref"] * 100
        shipped_clusters = diar.get("clusters")

        bar = derive_merge_threshold(sample_pair_similarities(emb)) or CLUSTER_MERGE_SIM
        ahc_labels, ahc_count = average_linkage(emb, weights, cannot, bar)
        ahc = score_lines(ahc_labels, turns, lines, reference, excluded, args.show_id)

        sp_labels, k, estimated = spectral(emb, percentile=args.percentile)
        sp = score_lines(sp_labels, turns, lines, reference, excluded, args.show_id)

        print(f"{tag:<10}{shipped_clusters:>9} /{shipped:>7.1f}%{ahc_count:>8} /{ahc:>6.1f}%"
              f"{k:>6} /{len(set(sp_labels)):>4} /{sp:>6.1f}%", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
