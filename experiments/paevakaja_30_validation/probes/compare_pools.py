#!/usr/bin/env python3
"""Compare the embedding pools of two or more runs of the same episode.

Clustering can only separate what the embeddings already separate. When two runs of
the same audio score 5% and 14%, the question is whether the pools differ in
separability or whether the clusterer merely landed differently on equivalent input -
and that is answerable without clustering at all.

Each segment is labelled with the reference speaker its turns overlap most, so
sampled pairs can be split into same-speaker and different-speaker. A pool whose two
distributions sit apart is one any reasonable threshold can cluster; a pool whose
distributions overlap cannot be rescued downstream, and the fault is upstream in how
segments were cut and embedded.

`separability` below is 1 - overlap area of the two histograms: 1.0 means the two
never share a bin, 0.0 means they are the same distribution.

Usage:
    python compare_pools.py a.json b.json --ref ../out/reference_30.csv
"""

import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np

import evaluate_der as der


def load_pool(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    diar = data.get("diagnostics", {}).get("diarization", {})
    dump = diar.get("dump")
    if not dump:
        sys.exit(f"{path}: no diagnostics.diarization.dump")
    raw = np.frombuffer(base64.b64decode(dump["embeddings"]), dtype=np.float32)
    emb = raw.reshape(dump["count"], dump["dim"]).astype(np.float64)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True).clip(1e-12)
    return data, diar, emb, np.array(dump["weights"]), dump["turns"]


def reference_speaker_per_segment(turns, count, reference):
    """Majority reference speaker by overlapped time, per segment. Segments whose
    turns fall entirely in unannotated or ignored regions stay unlabelled and are
    dropped - judging them would be judging our own guess."""
    overlap = [{} for _ in range(count)]
    for turn in turns:
        s, e = turn["startMs"] / 1000, turn["endMs"] / 1000
        if e <= s:
            continue
        for rs, re_, person in reference:
            lo, hi = max(s, rs), min(e, re_)
            if hi > lo:
                bucket = overlap[turn["segmentIndex"]]
                bucket[person] = bucket.get(person, 0.0) + (hi - lo)
    labels = np.full(count, -1, dtype=int)
    names = {}
    for index, bucket in enumerate(overlap):
        if not bucket:
            continue
        person = max(bucket.items(), key=lambda kv: kv[1])[0]
        labels[index] = names.setdefault(person, len(names))
    return labels, len(names)


def separability(emb, labels, samples=200_000, seed=17):
    keep = labels >= 0
    emb, labels = emb[keep], labels[keep]
    n = len(emb)
    rng = np.random.default_rng(seed)
    i = rng.integers(0, n, samples)
    j = rng.integers(0, n, samples)
    ok = i != j
    i, j = i[ok], j[ok]
    sims = np.einsum("ij,ij->i", emb[i], emb[j])
    same = sims[labels[i] == labels[j]]
    diff = sims[labels[i] != labels[j]]
    edges = np.linspace(-1, 1, 81)
    h_same, _ = np.histogram(same, bins=edges, density=True)
    h_diff, _ = np.histogram(diff, bins=edges, density=True)
    width = edges[1] - edges[0]
    overlap_area = float(np.minimum(h_same, h_diff).sum() * width)
    return {
        "labelled": int(keep.sum()),
        "same_n": len(same),
        "diff_n": len(diff),
        "same_mean": float(same.mean()) if len(same) else float("nan"),
        "diff_mean": float(diff.mean()) if len(diff) else float("nan"),
        "gap": float(same.mean() - diff.mean()) if len(same) and len(diff) else float("nan"),
        "separability": 1.0 - overlap_area,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("exports", nargs="+")
    parser.add_argument("--ref", required=True)
    parser.add_argument("--show-id", default="paevakaja-nr-22088")
    args = parser.parse_args()

    reference, _ = der.load_reference(Path(args.ref))
    if args.show_id not in reference:
        sys.exit(f"{args.show_id} not in {args.ref}")
    ref_segs = reference[args.show_id]
    ref_people = len({s[2] for s in ref_segs})

    print(f"reference: {ref_people} speakers\n")
    header = f"{'export':<34}{'segm':>6}{'lbl':>6}{'spk':>5}{'same':>8}{'diff':>8}{'gap':>7}{'separ':>8}{'bar':>7}{'clus':>6}"
    print(header)
    print("-" * len(header))
    for path in args.exports:
        _, diar, emb, weights, turns = load_pool(path)
        labels, speakers = reference_speaker_per_segment(turns, len(emb), ref_segs)
        stats = separability(emb, labels)
        print(
            f"{Path(path).name[:33]:<34}{len(emb):>6}{stats['labelled']:>6}{speakers:>5}"
            f"{stats['same_mean']:>8.3f}{stats['diff_mean']:>8.3f}{stats['gap']:>7.3f}"
            f"{stats['separability']:>8.3f}{diar.get('mergeSim', float('nan')):>7.3f}{diar.get('clusters', 0):>6}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
