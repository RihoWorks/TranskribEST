#!/usr/bin/env python3
"""Cluster in a projected space instead of throwing segments away.

Subsampling was measured dead (see subsample_variant.py): it destroys mass, and mass is
what a short speaker has too little of already. Projection destroys neither segments nor
weight - only ambient dimensions, of which there are 192 for data whose intrinsic
dimension measures 3.3.

It is not free: the metric changes, so this is exact HDBSCAN in a different space rather
than the same answer computed faster. That is what the sweep has to earn.

No whitening - dividing by the singular values would rescale quiet directions up to
match loud ones, which is the opposite of the intent. Re-normalised to unit length after
projection, because the distance is cosine and otherwise vector length starts carrying a
meaning it never had.

Two bases:
  global - one basis fitted across every pool, of the kind an extension would ship.
  local  - fitted on the recording's own pool at Stop. No shipped artefact, adapts to
           the material, deterministic given the pool, and cannot be fitted to a test set.

Usage:
    python pca_variant.py --ref ../out/reference_30.csv ../out/pools/*.json
"""

import argparse
import statistics as st
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import evaluate_der as der
from replay_clustering import load_dump
from spectral_variant import label_lines
from subsample_variant import hdbscan_labels, fold_noise, show_id_of

DIMS = [16, 24, 32, 40, 48, 56, 64, 96, 128]


def basis_of(embeddings):
    mean = embeddings.mean(axis=0)
    _, _, vt = np.linalg.svd(embeddings - mean, full_matrices=False)
    return mean, vt


def project(emb, mean, vt, d):
    x = (emb - mean) @ vt[:d].T
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-12)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pools", nargs="+")
    parser.add_argument("--ref", required=True)
    parser.add_argument("--collar", type=float, default=0.25)
    args = parser.parse_args()

    reference, excluded = der.load_reference(Path(args.ref))

    pools = []
    for path in sorted(args.pools):
        try:
            data, diar, emb, weights, turns, cannot = load_dump(path)
        except SystemExit:
            continue
        show = show_id_of(data)
        if show in reference:
            pools.append((Path(path).stem[:25], data, emb, turns, show))
    if not pools:
        sys.exit("no pools with a reference")

    global_mean, global_vt = basis_of(np.vstack([e for _, _, e, _, _ in pools]))

    def score(labels, turns, lines, show):
        r = der.score_episode(reference[show], excluded[show], label_lines(labels, turns, lines), args.collar)
        return r["error"] / r["ref"] * 100 if r["ref"] > 0 else float("nan")

    results = {("global", d): [] for d in DIMS}
    results.update({("local", d): [] for d in DIMS})
    baselines = []

    for kind in ("global", "local"):
        head = f"{kind + ' basis':<26}{'n':>6}{'ref':>5}{'d=192':>8}" + "".join(f"{'d' + str(d):>8}" for d in DIMS)
        print(head)
        print("-" * len(head))
        for index, (tag, data, emb, turns, show) in enumerate(pools):
            lines = data["lines"]
            ref_spk = len({s[2] for s in reference[show]
                           if s[2].strip().lower() not in {"ignore", "unknown", ""}})
            full_labels, full_k = fold_noise(emb, hdbscan_labels(emb))
            full = score(full_labels, turns, lines, show)
            if kind == "global":
                baselines.append(full)
            mean, vt = (global_mean, global_vt) if kind == "global" else basis_of(emb)
            row = f"{tag:<26}{len(emb):>6}{ref_spk:>5}{full:>7.1f}%"
            for d in DIMS:
                p = project(emb, mean, vt, d)
                labels, k = fold_noise(p, hdbscan_labels(p))
                value = score(labels, turns, lines, show)
                results[(kind, d)].append(value - full)
                row += f"{value:>7.1f}%"
            print(row, flush=True)
        print()

    width = 74
    print("=" * width)
    print(f"{'':10}{'median':>10}{'worst':>9}{'|d|>1p':>9}{'|d|>3p':>9}{'speedup':>10}   worst pool")
    for kind in ("global", "local"):
        print(f"{kind} basis")
        for d in DIMS:
            deltas = results[(kind, d)]
            worst = max(deltas, key=abs)
            culprit = pools[deltas.index(worst)][0][:18] if abs(worst) > 1 else ""
            print(f"  d={d:<7}{st.median(deltas):>+9.1f}p{worst:>+8.1f}p"
                  f"{sum(1 for x in deltas if abs(x) > 1):>9}{sum(1 for x in deltas if abs(x) > 3):>9}"
                  f"{192 / d:>9.1f}x   {culprit}")
    print("=" * width)
    print(f"baseline (d=192) DER: median {st.median(baselines):.1f}%, worst {max(baselines):.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
