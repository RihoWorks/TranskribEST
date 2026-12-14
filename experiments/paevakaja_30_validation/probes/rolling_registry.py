#!/usr/bin/env python3
"""Rolling registry + sliding-window HDBSCAN, simulated against the Stop-time pass.

The proposed architecture, in time order:

  1. a new segment is compared to every stored profile; above THRESHOLD_OLD it is
     assigned there, the profile is nudged toward it, and it never reaches HDBSCAN;
  2. below the threshold it goes into a sliding buffer of unknowns;
  3. HDBSCAN runs on that buffer alone; a dense group that matches no existing profile
     becomes a new speaker, and on eviction its mean is written as a permanent profile.

The open-loop version of step 1 measures very well - a profile built from 30 s of speech
puts 97.5% of accepted segments on the right speaker. But that measurement fixes the
profiles and judges each segment alone. The real thing is a CLOSED LOOP: a wrong match
moves the profile toward the wrong voice, which makes the next wrong match easier. That
cannot be read off the open-loop number, so it is simulated here instead.

`--freeze` isolates exactly that: profiles are written once and never updated. If the
loop is stable, freezing should not matter much; if it drifts, freezing is better.

Usage:
    python rolling_registry.py --ref ../out/reference_30.csv ../out/pools/*.json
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

MIN_CLUSTER_SIZE = 10
MIN_SAMPLES = 12


def rolling_labels(emb, turns, threshold, window_ms, update, run_every, min_cluster_size=MIN_CLUSTER_SIZE):
    """Returns a label per segment, decided in time order and never revisited."""
    start_of = {}
    for turn in turns:
        index = turn["segmentIndex"]
        if index not in start_of:
            start_of[index] = turn["startMs"]
    order = sorted(start_of, key=lambda i: start_of[i])

    profiles = []            # unit vectors, one per known speaker
    labels = np.full(len(emb), -1, dtype=int)
    buffer = []              # (segmentIndex, timeMs) still unexplained
    last_run = None

    def best_profile(vector):
        if not profiles:
            return None, -1.0
        sims = np.stack(profiles) @ vector
        index = int(sims.argmax())
        return index, float(sims[index])

    def flush(now_ms, force=False):
        """Cluster the buffer, name any dense group that is nobody we know, and evict."""
        nonlocal buffer
        # HDBSCAN needs at least min_samples points to read a density at all. A buffer
        # that thin is the ordinary case, not an edge case: it holds only the segments the
        # threshold REJECTED, which are scattered leftovers rather than three minutes of
        # continuous speech. Below that it is left to fill.
        if len(buffer) < MIN_SAMPLES:
            if force:
                for i, _ in buffer:
                    index, _sim = best_profile(emb[i])
                    if index is None:
                        profiles.append(emb[i] / (np.linalg.norm(emb[i]) or 1))
                        labels[i] = len(profiles) - 1
                    else:
                        labels[i] = index
                buffer = []
            return
        idx = np.array([i for i, _ in buffer])
        sub = emb[idx]
        raw = hdbscan_labels(sub, min_cluster_size, MIN_SAMPLES)
        for cluster in sorted({c for c in raw if c >= 0}):
            members = idx[raw == cluster]
            centroid = emb[members].mean(axis=0)
            centroid /= np.linalg.norm(centroid) or 1
            # A dense group that already matches somebody IS that somebody: the threshold
            # rejected its individual segments, not the group's average.
            index, sim = best_profile(centroid)
            if index is not None and sim >= threshold:
                labels[members] = index
            else:
                profiles.append(centroid)
                labels[members] = len(profiles) - 1
        # Anything the buffer could not explain leaves with its nearest profile, or
        # starts one if there is nothing at all yet.
        leftover = idx[raw < 0]
        for i in leftover:
            index, sim = best_profile(emb[i])
            if index is None:
                profiles.append(emb[i] / (np.linalg.norm(emb[i]) or 1))
                labels[i] = len(profiles) - 1
            else:
                labels[i] = index
        buffer = [(i, t) for i, t in buffer if t >= now_ms - window_ms] if not force else []

    for index in order:
        now = start_of[index]
        vector = emb[index]
        best, sim = best_profile(vector)
        if best is not None and sim >= threshold:
            labels[index] = best
            if update > 0:
                profiles[best] = profiles[best] * (1 - update) + vector * update
                profiles[best] /= np.linalg.norm(profiles[best]) or 1
            continue
        buffer.append((index, now))
        if last_run is None:
            last_run = now
        if now - last_run >= run_every:
            last_run = now
            flush(now)
    flush(order[-1] if order else 0, force=True)

    unresolved = labels < 0
    if unresolved.any() and profiles:
        sims = emb[unresolved] @ np.stack(profiles).T
        labels[unresolved] = sims.argmax(axis=1)
    labels[labels < 0] = 0
    return labels, len(profiles)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pools", nargs="+")
    parser.add_argument("--ref", required=True)
    parser.add_argument("--collar", type=float, default=0.25)
    parser.add_argument("--window", type=float, default=180.0, help="buffer length, seconds")
    parser.add_argument("--run-every", type=float, default=30.0, help="how often the buffer is clustered")
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.65, 0.75, 0.85])
    parser.add_argument("--updates", type=float, nargs="+", default=[0.0, 0.05, 0.15])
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
            pools.append((Path(path).stem[:24], data, emb, turns, show))

    def score(labels, turns, lines, show):
        r = der.score_episode(reference[show], excluded[show], label_lines(labels, turns, lines), args.collar)
        return r["error"] / r["ref"] * 100 if r["ref"] > 0 else float("nan")

    stop = {}
    print("Stop-time HDBSCAN (the thing to beat)\n")
    print(f"{'pool':<26}{'DER':>8}{'clusters':>10}{'ref':>6}")
    for tag, data, emb, turns, show in pools:
        labels, k = fold_noise(emb, hdbscan_labels(emb))
        value = score(labels, turns, data["lines"], show)
        ref_n = len({s[2] for s in reference[show] if s[2].strip().lower() not in {"ignore", "unknown", ""}})
        stop[tag] = value
        print(f"{tag:<26}{value:>7.1f}%{k:>10}{ref_n:>6}")
    print(f"{'median':<26}{st.median(stop.values()):>7.1f}%\n")

    print(f"Rolling registry, {args.window:.0f}s buffer, clustered every {args.run_every:.0f}s\n")
    head = f"{'threshold':>10}{'update':>8}{'median':>9}{'worst':>8}{'vs Stop':>9}{'speakers':>10}   per-pool delta"
    print(head)
    print("-" * len(head))
    for threshold in args.thresholds:
        for update in args.updates:
            values, counts, deltas = [], [], []
            for tag, data, emb, turns, show in pools:
                labels, k = rolling_labels(emb, turns, threshold, args.window * 1000, update, args.run_every * 1000)
                value = score(labels, turns, data["lines"], show)
                values.append(value)
                counts.append(k)
                deltas.append(value - stop[tag])
            print(f"{threshold:>10.2f}{update:>8.2f}{st.median(values):>8.1f}%{max(values):>7.1f}%"
                  f"{st.median(deltas):>+8.1f}p{st.median(counts):>10.0f}   "
                  + " ".join(f"{d:+.0f}" for d in deltas), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
