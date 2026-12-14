#!/usr/bin/env python3
"""Does HDBSCAN hold up across episodes, or was it fitted to nr-22088?

min_cluster_size=10 was chosen on four pools of one episode, which is exactly the
way a constant gets fitted to its test set. This scores it against the clustering
that actually shipped, on whatever pools are given, at LINE level - the metric the
export shows and the only one that tracks what a reader sees.

The episode id comes from the export's own source URL, so a file can be named
anything.

Usage:
    python validate_hdbscan.py --ref ../out/reference_30.csv ../out/pools/*.json
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.cluster import HDBSCAN

sys.path.insert(0, str(Path(__file__).parent))
import evaluate_der as der
from replay_clustering import load_dump
from spectral_variant import label_lines


def show_id_of(data):
    return data.get("source", "").rstrip("/").split("/")[-1]


def cluster(emb, min_cluster_size, min_samples):
    """HDBSCAN on cosine distance, noise folded into the nearest cluster centroid.
    Leaving noise as singletons scores about half a point worse and an oracle that
    places it perfectly gains only 0.2-0.6, so this end of the pipeline is not where
    the remaining error lives."""
    dist = np.clip(1.0 - emb @ emb.T, 0.0, None)
    np.fill_diagonal(dist, 0.0)
    raw = HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples,
                  metric="precomputed", copy=True).fit_predict(dist)
    real = [c for c in sorted(set(raw)) if c >= 0]
    if not real:
        return np.zeros(len(emb), dtype=int), 0
    labels = raw.copy()
    centroids = np.array([emb[raw == c].mean(axis=0) for c in real])
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True).clip(1e-12)
    noise = np.where(raw < 0)[0]
    if len(noise):
        labels[noise] = np.array(real)[np.argmax(emb[noise] @ centroids.T, axis=1)]
    return labels, len(real)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("exports", nargs="+")
    parser.add_argument("--ref", required=True)
    parser.add_argument("--mcs", type=int, default=10)
    parser.add_argument("--min-samples", type=int, default=10)
    parser.add_argument("--collar", type=float, default=0.25)
    args = parser.parse_args()

    reference, excluded = der.load_reference(Path(args.ref))
    print(f"HDBSCAN min_cluster_size={args.mcs} min_samples={args.min_samples}, collar {args.collar}\n")
    head = f"{'episode':<30}{'segm':>6}{'ref spk':>8}{'shipped':>18}{'hdbscan':>18}{'delta':>8}"
    print(head)
    print("-" * len(head))

    deltas = []
    for path in sorted(args.exports):
        data, diar, emb, weights, turns, cannot = load_dump(path)
        show = show_id_of(data)
        if show not in reference:
            print(f"{show:<30}  not in reference, skipped")
            continue
        lines = data["lines"]
        ref_spk = len({s[2] for s in reference[show]})

        pred = [(l["startMs"] / 1000, l["endMs"] / 1000, l["speaker"]) for l in lines
                if l.get("startMs") is not None and l.get("endMs") is not None and l["endMs"] > l["startMs"]]
        r = der.score_episode(reference[show], excluded[show], pred, args.collar)
        shipped = r["error"] / r["ref"] * 100

        labels, found = cluster(emb, args.mcs, args.min_samples)
        r2 = der.score_episode(reference[show], excluded[show],
                               label_lines(labels, turns, lines), args.collar)
        hd = r2["error"] / r2["ref"] * 100
        deltas.append(hd - shipped)

        tag = Path(path).stem[:29]
        print(f"{tag:<30}{len(emb):>6}{ref_spk:>8}"
              f"{diar.get('clusters', 0):>10} /{shipped:>6.1f}%{found:>10} /{hd:>6.1f}%{hd - shipped:>+8.1f}", flush=True)

    if deltas:
        better = sum(1 for d in deltas if d < -0.05)
        worse = sum(1 for d in deltas if d > 0.05)
        print(f"\nHDBSCAN better on {better}/{len(deltas)}, worse on {worse}, "
              f"mean delta {np.mean(deltas):+.1f} points, median {np.median(deltas):+.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
