#!/usr/bin/env python3
"""Is "uniform subsample + assign the rest" the cheap way past the segment ceiling?

The full pass is O(n^2): 11.6 s at 5000 segments and 190 s at 20000 on this machine,
against a 60 s offline budget. Subsampling to a fixed size makes the quadratic part a
constant and leaves only a linear assignment, so the cost stops depending on how long
the recording is.

The question is not whether the median DER survives. It is whether the ANSWER IS
STABLE - HDBSCAN was chosen over average linkage precisely because the same recording
had to give the same result, and drawing a random subsample puts run-to-run variance
back in through a different door. So every rate is drawn many times and the spread is
the number that matters.

Read the rate, not the pool size. What decides whether a short speaker survives is the
RATE - a 20-second speaker has ~40 segments, and at r=0.25 ten of them are left, which
is exactly `min_cluster_size`. Real use subsamples to a fixed 5000, so a 3-hour
recording of 20000 segments runs at r=0.25 too. The r=0.25 row is therefore a fair
proxy for that case rather than a pessimistic one. (Smaller absolute samples do make
min_samples=12 reach a little further, but that is second order next to the mass.)

Usage:
    python subsample_variant.py --ref ../out/reference_30.csv ../out/pools/*.json
"""

import argparse
import statistics as st
import sys
from pathlib import Path

import numpy as np
from sklearn.cluster import HDBSCAN

sys.path.insert(0, str(Path(__file__).parent))
import evaluate_der as der
from replay_clustering import load_dump
from spectral_variant import label_lines

MIN_CLUSTER_SIZE = 10
MIN_SAMPLES = 12


def show_id_of(data):
    return data.get("source", "").rstrip("/").split("/")[-1]


def hdbscan_labels(emb, mcs=MIN_CLUSTER_SIZE, ms=MIN_SAMPLES):
    """Raw HDBSCAN labels, -1 for noise. `copy=True` matters: with metric="precomputed"
    sklearn mutates the distance matrix in place, and reusing one across variants
    silently contaminated a whole sweep once."""
    dist = np.clip(1.0 - emb @ emb.T, 0.0, None)
    np.fill_diagonal(dist, 0.0)
    return HDBSCAN(min_cluster_size=mcs, min_samples=ms, metric="precomputed", copy=True).fit_predict(dist)


def fold_noise(emb, raw):
    """Noise into the nearest cluster centroid - what the worker does at the end."""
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


def assign_rest(emb, picked, picked_labels, how, k=5):
    """Label every segment outside the subsample from the ones inside it.

    "centroid" is the blind averaging this whole design was meant to avoid, kept only
    so the cost of avoiding it is visible. "knn" votes among the k nearest clustered
    segments, which is what a density method should do.
    """
    labels = np.empty(len(emb), dtype=int)
    labels[picked] = picked_labels
    rest = np.setdiff1d(np.arange(len(emb)), picked)
    if len(rest) == 0:
        return labels
    clusters = sorted(set(picked_labels))
    if how == "centroid":
        centroids = np.array([emb[picked][picked_labels == c].mean(axis=0) for c in clusters])
        centroids /= np.linalg.norm(centroids, axis=1, keepdims=True).clip(1e-12)
        labels[rest] = np.array(clusters)[np.argmax(emb[rest] @ centroids.T, axis=1)]
        return labels
    sim = emb[rest] @ emb[picked].T
    top = np.argpartition(-sim, min(k, sim.shape[1] - 1), axis=1)[:, :k]
    for row, cands in enumerate(top):
        votes = {}
        for c in cands:
            votes[picked_labels[c]] = votes.get(picked_labels[c], 0) + sim[row, c]
        labels[rest[row]] = max(votes.items(), key=lambda kv: kv[1])[0]
    return labels


def score(labels, turns, lines, reference, excluded, show, collar):
    result = der.score_episode(reference[show], excluded[show], label_lines(labels, turns, lines), collar)
    return result["error"] / result["ref"] * 100 if result["ref"] > 0 else float("nan")


def intrinsic_dimension(emb, k=10):
    """Levina-Bickel MLE. Says how much a subsample inflates k-NN distances: at rate r
    they grow by r^(-1/d), so a low d is what makes subsampling safe at all."""
    sim = emb @ emb.T
    np.fill_diagonal(sim, -np.inf)
    dist = np.sqrt(np.clip(2 - 2 * sim, 1e-12, None))
    nn = np.sort(np.partition(dist, k, axis=1)[:, :k + 1], axis=1)
    tk = nn[:, k][:, None]
    ratios = np.log(tk / np.clip(nn[:, 1:k], 1e-12, None))
    return float(1.0 / np.mean(ratios.sum(axis=1) / (k - 1)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pools", nargs="+")
    parser.add_argument("--ref", required=True)
    parser.add_argument("--collar", type=float, default=0.25)
    parser.add_argument("--draws", type=int, default=20)
    parser.add_argument("--rates", type=float, nargs="+", default=[0.5, 0.38, 0.25])
    args = parser.parse_args()

    reference, excluded = der.load_reference(Path(args.ref))
    print(f"HDBSCAN mcs={MIN_CLUSTER_SIZE} min_samples={MIN_SAMPLES}, collar {args.collar}, "
          f"{args.draws} random draws per rate\n")

    head = (f"{'pool':<26}{'n':>6}{'full':>7}{'rate':>7}{'kept':>6}{'median':>8}{'min':>7}"
            f"{'max':>7}{'spread':>8}{'syst':>7}{'cent':>7}{'clus':>6}")
    print(head)
    print("-" * len(head))

    spreads = {r: [] for r in args.rates}
    deltas = {r: [] for r in args.rates}
    syst_deltas = {r: [] for r in args.rates}
    cent_deltas = {r: [] for r in args.rates}
    dims = []

    for path in sorted(args.pools):
        data, diar, emb, weights, turns, cannot = load_dump(path)
        show = show_id_of(data)
        if show not in reference:
            print(f"{Path(path).stem[:25]:<26}  not in reference, skipped")
            continue
        lines = data["lines"]
        n = len(emb)
        dims.append(intrinsic_dimension(emb))

        full_labels, full_clusters = fold_noise(emb, hdbscan_labels(emb))
        full = score(full_labels, turns, lines, reference, excluded, show, args.collar)

        for rate in args.rates:
            keep = max(MIN_SAMPLES * 3, int(round(n * rate)))
            if keep >= n:
                continue
            values, counts = [], []
            for draw in range(args.draws):
                rng = np.random.default_rng(draw)
                picked = np.sort(rng.choice(n, size=keep, replace=False))
                sub_labels, sub_clusters = fold_noise(emb[picked], hdbscan_labels(emb[picked]))
                labels = assign_rest(emb, picked, sub_labels, "knn")
                values.append(score(labels, turns, lines, reference, excluded, show, args.collar))
                counts.append(sub_clusters)

            # Deterministic systematic sampling: evenly spaced in time, one value per
            # phase offset. Same uniformity as a random draw, but the same recording
            # always gives the same subsample - the property that made HDBSCAN worth
            # having in the first place.
            #
            # The stride is fractional on purpose. An integer `n // keep` floors to 2 at
            # rate 0.38, which takes every second segment and then truncates at `keep` -
            # covering only the first 76% of the episode and leaving its last quarter
            # unsampled. That scored ~20% and looked like a verdict on systematic
            # sampling. It was a verdict on the sampler.
            syst = []
            for offset in range(5):
                picked = np.unique((np.arange(keep) * n // keep + offset) % n)
                sub_labels, _ = fold_noise(emb[picked], hdbscan_labels(emb[picked]))
                syst.append(score(assign_rest(emb, picked, sub_labels, "knn"),
                                  turns, lines, reference, excluded, show, args.collar))

            rng = np.random.default_rng(0)
            picked = np.sort(rng.choice(n, size=keep, replace=False))
            sub_labels, _ = fold_noise(emb[picked], hdbscan_labels(emb[picked]))
            cent = score(assign_rest(emb, picked, sub_labels, "centroid"),
                         turns, lines, reference, excluded, show, args.collar)

            spread = max(values) - min(values)
            spreads[rate].append(spread)
            deltas[rate].append(st.median(values) - full)
            syst_deltas[rate].append(st.median(syst) - full)
            cent_deltas[rate].append(cent - full)
            print(f"{Path(path).stem[:25]:<26}{n:>6}{full:>6.1f}%{rate:>7.2f}{keep:>6}"
                  f"{st.median(values):>7.1f}%{min(values):>6.1f}%{max(values):>6.1f}%{spread:>7.1f}"
                  f"{st.median(syst):>6.1f}%{cent:>6.1f}%{st.median(counts):>6.0f}", flush=True)

    print("\n" + "=" * 78)
    print(f"intrinsic dimension (Levina-Bickel, k=10): median {st.median(dims):.1f}, "
          f"range {min(dims):.1f}-{max(dims):.1f}")
    print(f"  -> a subsample at rate r inflates k-NN distances by r^(-1/d): "
          f"{0.25 ** (-1 / st.median(dims)):.2f}x at r=0.25\n")
    for rate in args.rates:
        if not spreads[rate]:
            continue
        print(f"rate {rate:.2f}: DER vs full pass {st.median(deltas[rate]):+.1f} points (median), "
              f"random-draw spread median {st.median(spreads[rate]):.1f} / worst {max(spreads[rate]):.1f}")
        print(f"           systematic sampling {st.median(syst_deltas[rate]):+.1f}, "
              f"centroid assignment {st.median(cent_deltas[rate]):+.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
