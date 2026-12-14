#!/usr/bin/env python3
"""Replay the diarization clustering offline, from an export's embedding dump.

The point is to stop paying an hour of real-time listening for every clustering
experiment. `diagnostics.diarization.dump` carries everything the clusterer saw -
embeddings, per-segment weights, turns, cannot-link pairs - so a variant can be
scored against the same input as many times as we like, deterministically.

Faithful port of src/workers/speaker/clustering.ts `clusterSegmentsToGroups`:
average linkage over sum-of-cosine / (|A|*|B|), then `absorbBriefSegmentGroups`.
Verified against the export's own `clusters` count before any variant is trusted -
if the replica does not reproduce the shipped number, nothing below means anything.

Usage:
    python replay_clustering.py <export.json> [--ref ../out/reference_30.csv]
    python replay_clustering.py <export.json> --sweep 0.35 0.65 0.01
"""

import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np

OFFLINE_MIN_SPEAKER_SECONDS = 1.2
MICRO_CLUSTER_SECONDS = 0.4
MICRO_CLUSTER_MERGE_SIM = 0.24
SMALL_CLUSTER_MERGE_SIM = 0.36
CLUSTER_MERGE_SIM = 0.6

MERGE_SIM_BINS = 80
MERGE_SIM_MIN = 0.35
MERGE_SIM_MAX = 0.85
MERGE_SIM_VALLEY_RATIO = 0.75
MERGE_SIM_MIN_SAMPLES = 500


def load_dump(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    # The export's diagnostics block was slimmed on 2026-08-08 and `diarization`
    # became `speakers`; pools recorded before that are still worth replaying, so
    # both names are accepted.
    diagnostics = data.get("diagnostics", {})
    diar = diagnostics.get("diarization") or diagnostics.get("speakers") or {}
    dump = diar.get("dump")
    if not dump:
        sys.exit(f"{path}: no diagnostics.diarization.dump (EXPORT_DIARIZATION_EMBEDDINGS off?)")
    raw = np.frombuffer(base64.b64decode(dump["embeddings"]), dtype=np.float32)
    emb = raw.reshape(dump["count"], dump["dim"]).astype(np.float64)
    # Embeddings ship L2-normalised; renormalise defensively so cosine is a dot product.
    emb /= np.linalg.norm(emb, axis=1, keepdims=True).clip(1e-12)
    weights = np.array(dump["weights"], dtype=np.float64)
    cannot = set()
    for key in dump.get("cannotLink", []):
        a, b = key.split(":")
        cannot.add((int(a), int(b)))
    return data, diar, emb, weights, dump["turns"], cannot


def derive_merge_threshold(sims):
    """Otsu over the pairwise histogram, gated on a genuine valley. Port of
    deriveMergeThreshold; returns None where the worker would fall back."""
    if len(sims) < MERGE_SIM_MIN_SAMPLES:
        return None
    # The histogram spans the whole cosine range, NOT [MERGE_SIM_MIN, MERGE_SIM_MAX] -
    # those two only clamp the value that comes out. Getting this wrong put the bar at
    # 0.5625 instead of 0.425 and the replica 14 clusters off.
    idx = np.clip((np.floor((np.asarray(sims) + 1) / 2 * MERGE_SIM_BINS)).astype(int), 0, MERGE_SIM_BINS - 1)
    bins = np.bincount(idx, minlength=MERGE_SIM_BINS).astype(np.float64)
    total = bins.sum()
    centres = np.arange(MERGE_SIM_BINS) + 0.5
    sum_all = float((bins * centres).sum())

    best_bin, best_between = -1, -1.0
    w_low = s_low = 0.0
    for i in range(MERGE_SIM_BINS - 1):
        w_low += bins[i]
        s_low += bins[i] * centres[i]
        w_high = total - w_low
        if w_low == 0 or w_high == 0:
            continue
        mean_low = s_low / w_low
        mean_high = (sum_all - s_low) / w_high
        between = w_low * w_high * (mean_low - mean_high) ** 2
        if between > best_between:
            best_between, best_bin = between, i
    if best_bin < 0:
        return None

    padded = np.pad(bins, 1, mode="edge")
    smoothed = (padded[:-2] + padded[1:-1] + padded[2:]) / 3
    low_mode = int(np.argmax(smoothed[: best_bin + 1]))
    high_mode = best_bin + 1 + int(np.argmax(smoothed[best_bin + 1 :]))
    valley = float(smoothed[low_mode : high_mode + 1].min())
    shorter = float(min(smoothed[low_mode], smoothed[high_mode]))
    if shorter <= 0 or valley > MERGE_SIM_VALLEY_RATIO * shorter:
        return None
    raw = -1 + 2 * (best_bin + 1) / MERGE_SIM_BINS
    return float(np.clip(raw, MERGE_SIM_MIN, MERGE_SIM_MAX))


def sample_pair_similarities(emb, seed=0x5EED):
    """The worker's seeded sampler draws 4000 random pairs; the exact sequence does
    not matter here, only that the histogram sees the same distribution."""
    n = len(emb)
    wanted = int(min(4000, n * (n - 1) / 2))
    rng = np.random.default_rng(seed)
    i = rng.integers(0, n, wanted * 2)
    j = rng.integers(0, n, wanted * 2)
    keep = i != j
    i, j = i[keep][:wanted], j[keep][:wanted]
    return np.einsum("ij,ij->i", emb[i], emb[j])


def average_linkage(emb, weights, cannot, merge_sim, target=0, absorb=True):
    """Port of clusterSegmentsToGroups. O(n^2) memory, O(n^3) time - the same wall
    the extension hits, kept deliberately so the replica is honest about cost."""
    n = len(emb)
    sim = emb @ emb.T
    np.fill_diagonal(sim, 0.0)
    link = sim.copy()
    blocked = np.zeros((n, n), dtype=bool)
    for a, b in cannot:
        if a < n and b < n:
            blocked[a, b] = blocked[b, a] = True

    members = [[i] for i in range(n)]
    sums = emb * np.maximum(weights, 0.1)[:, None]
    group_weight = np.maximum(weights, 0.1).copy()
    alive = list(range(n))

    while len(alive) > 1:
        idx = np.array(alive)
        sub = link[np.ix_(idx, idx)]
        counts = np.array([len(members[i]) for i in alive], dtype=np.float64)
        avg = sub / np.outer(counts, counts)
        mask = blocked[np.ix_(idx, idx)] | np.tri(len(idx), dtype=bool)
        avg_masked = np.where(mask, -np.inf, avg)
        flat = int(np.argmax(avg_masked))
        a_local, b_local = divmod(flat, len(idx))
        best = avg_masked[a_local, b_local]
        if not np.isfinite(best):
            break
        if (len(alive) <= target) if target > 0 else (best < merge_sim):
            break
        a, b = alive[a_local], alive[b_local]
        link[a, :] += link[b, :]
        link[:, a] = link[a, :]
        blocked[a, :] |= blocked[b, :]
        blocked[:, a] = blocked[a, :]
        members[a] = members[a] + members[b]
        sums[a] += sums[b]
        group_weight[a] += group_weight[b]
        alive.remove(b)

    if target == 0 and absorb:
        alive = absorb_brief(alive, members, sums, group_weight)
    labels = np.zeros(n, dtype=int)
    for group_index, a in enumerate(alive):
        labels[members[a]] = group_index
    return labels, len(alive)


def absorb_brief(alive, members, sums, group_weight):
    changed = True
    while changed and len(alive) > 1:
        changed = False
        for source in list(reversed(alive)):
            if group_weight[source] >= OFFLINE_MIN_SPEAKER_SECONDS:
                continue
            required = MICRO_CLUSTER_MERGE_SIM if group_weight[source] < MICRO_CLUSTER_SECONDS else SMALL_CLUSTER_MERGE_SIM
            strongest = max(group_weight[a] for a in alive)
            src_c = sums[source] / max(np.linalg.norm(sums[source]), 1e-12)
            best, best_sim = -1, -np.inf
            for target in alive:
                if target == source:
                    continue
                established = group_weight[target] >= OFFLINE_MIN_SPEAKER_SECONDS or group_weight[target] >= strongest
                if not established or group_weight[target] < group_weight[source]:
                    continue
                tgt_c = sums[target] / max(np.linalg.norm(sums[target]), 1e-12)
                s = float(src_c @ tgt_c)
                if s > best_sim:
                    best_sim, best = s, target
            if best < 0 or best_sim < required:
                continue
            members[best] = members[best] + members[source]
            sums[best] += sums[source]
            group_weight[best] += group_weight[source]
            alive.remove(source)
            changed = True
            break
    return alive


def score_turns(labels, turns, ref_path, show_id, collar=0.25):
    """DER for a clustering, scored on the TURNS rather than the transcript lines.
    Turn-level isolates the clustering from the line mapping, so two variants differ
    only by what we changed; it is NOT comparable to the numbers evaluate_der.py
    prints for a shipped export, which score lines."""
    import evaluate_der as der

    reference, excluded = der.load_reference(Path(ref_path))
    if show_id not in reference:
        return None
    pred = [
        (turn["startMs"] / 1000, turn["endMs"] / 1000, f"speaker-{labels[turn['segmentIndex']]}")
        for turn in turns
        if turn["endMs"] > turn["startMs"]
    ]
    result = der.score_episode(reference[show_id], excluded[show_id], pred, collar)
    return result["error"] / result["ref"] * 100 if result["ref"] > 0 else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("export", help="transcript JSON carrying diagnostics.diarization.dump")
    parser.add_argument("--sweep", nargs=3, type=float, metavar=("FROM", "TO", "STEP"))
    parser.add_argument("--ref", help="reference CSV; adds turn-level DER to every row")
    parser.add_argument("--show-id", default="paevakaja-nr-22088")
    args = parser.parse_args()

    _, diar, emb, weights, turns, cannot = load_dump(args.export)
    print(f"segments {len(emb)}  dim {emb.shape[1]}  cannot-link {len(cannot)}")
    print(f"shipped: path={diar.get('path')} bar={diar.get('mergeSim')} "
          f"({diar.get('mergeSimSource')}) clusters={diar.get('clusters')}")

    sims = sample_pair_similarities(emb)
    derived = derive_merge_threshold(sims)
    print(f"replay derives bar: {derived if derived is not None else 'not separable -> ' + str(CLUSTER_MERGE_SIM)}")

    if args.sweep:
        lo, hi, step = args.sweep
        for bar in np.arange(lo, hi + 1e-9, step):
            labels, count = average_linkage(emb, weights, cannot, float(bar))
            row = f"  bar {bar:.3f} -> {count:3d} clusters"
            if args.ref:
                value = score_turns(labels, turns, args.ref, args.show_id)
                row += f"   DER {value:.1f}%" if value is not None else "   DER n/a"
            print(row, flush=True)
        return 0

    bar = derived if derived is not None else CLUSTER_MERGE_SIM
    labels, count = average_linkage(emb, weights, cannot, bar)
    shipped = diar.get("clusters")
    verdict = "MATCH" if count == shipped else f"MISMATCH (shipped {shipped})"
    print(f"replay at bar {bar:.3f} -> {count} clusters   {verdict}")
    if args.ref:
        value = score_turns(labels, turns, args.ref, args.show_id)
        print(f"turn-level DER: {value:.1f}%" if value is not None else "turn-level DER: n/a")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
