"""Does "how tight is this cluster" separate one person from two?

The question behind it: naming a cluster freezes it as a voice print. If the cluster
held two people, the print is a permanent blend and poisons every later recording.
A gate before storing would need coherence to actually separate the two cases.

Pure  = one reference speaker's segments.
Blend = two reference speakers' segments together, at the mass ratios that really occur.
"""
import base64, csv, glob, io, json, os, sys
import numpy as np
from pathlib import Path

BASE = str(Path(__file__).resolve().parents[1])


def load_reference():
    rows = list(csv.DictReader(io.open(os.path.join(BASE, "reference", "blind_validation_30_raw_rttm_segments.csv"), encoding="utf-8-sig")))
    by_show = {}
    for r in rows:
        by_show.setdefault(r["show_id"], []).append(
            (float(r["start_seconds"]), float(r["end_seconds"]), r["speaker_cluster"])
        )
    for v in by_show.values():
        v.sort()
    return by_show


def load_pool(path):
    d = json.load(io.open(path, encoding="utf-8"))
    dump = (d.get("diagnostics", {}).get("diarization") or {}).get("dump")
    if not dump:
        return None
    raw = np.frombuffer(base64.b64decode(dump["embeddings"]), dtype=np.float32)
    emb = raw.reshape(dump["count"], dump["dim"]).astype(np.float64)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12
    return emb, np.array(dump["weights"], dtype=np.float64), dump["turns"]


def coherence(emb, weights, idx):
    """Weighted mean cosine of members to their own centroid."""
    if len(idx) < 2:
        return None
    e, w = emb[idx], np.maximum(weights[idx], 0.1)
    c = (e * w[:, None]).sum(0)
    c /= np.linalg.norm(c) + 1e-12
    return float((e @ c * w).sum() / w.sum())


def match_show(name, shows):
    stem = os.path.splitext(os.path.basename(name))[0]
    for s in shows:
        if stem in s or s in stem:
            return s
    core = stem.replace("paevakaja-", "").split("_")[0]
    for s in shows:
        if core and core in s:
            return s
    return None


def main():
    ref = load_reference()
    pure, blend, minority = [], [], []
    for path in sorted(glob.glob(os.path.join(BASE, "out", "pools", "*.json"))):
        show = match_show(path, ref)
        loaded = load_pool(path)
        if not show or not loaded:
            print(f"skip {os.path.basename(path)}  (show={show}, dump={'yes' if loaded else 'no'})")
            continue
        emb, weights, turns = loaded
        segs = ref[show]

        # Segment -> reference speaker, by the turn's midpoint.
        owner = {}
        for t in turns:
            mid = (t["startMs"] + t["endMs"]) / 2000.0
            for s, e, spk in segs:
                if s <= mid <= e:
                    owner.setdefault(t["segmentIndex"], spk)
                    break
        groups = {}
        for i, spk in owner.items():
            groups.setdefault(spk, []).append(i)
        groups = {k: v for k, v in groups.items() if len(v) >= 8}
        if len(groups) < 2:
            continue

        for idx in groups.values():
            c = coherence(emb, weights, idx)
            if c is not None:
                pure.append(c)
        keys = sorted(groups)
        for a in range(len(keys)):
            for b in range(a + 1, len(keys)):
                ia, ib = groups[keys[a]], groups[keys[b]]
                c = coherence(emb, weights, ia + ib)
                if c is not None:
                    wa, wb = weights[ia].sum(), weights[ib].sum()
                    # How much of the blend is the minority speaker. A 50/50 mix is the
                    # one that ruins a voice print; a 97/3 mix is barely a blend at all.
                    blend.append(c)
                    minority.append(min(wa, wb) / (wa + wb))
        print(f"{os.path.basename(path):42s} speakers={len(groups):3d}  pure={len(groups)} blends={len(keys)*(len(keys)-1)//2}")

    pure, blend, minority = np.array(pure), np.array(blend), np.array(minority)
    print(f"\npure  n={len(pure):5d}  median={np.median(pure):.3f}  p05={np.percentile(pure,5):.3f}  p25={np.percentile(pure,25):.3f}  min={pure.min():.3f}")
    print(f"blend n={len(blend):5d}  median={np.median(blend):.3f}  p75={np.percentile(blend,75):.3f}  p95={np.percentile(blend,95):.3f}  max={blend.max():.3f}")

    print("\n  gate   keeps pure   rejects blend")
    for g in np.arange(0.40, 0.86, 0.05):
        print(f"  {g:.2f}   {(pure>=g).mean()*100:8.1f}%   {(blend<g).mean()*100:12.1f}%")

    # Best single cut by Youden's J.
    cuts = np.unique(np.concatenate([pure, blend]))
    j = [( (pure>=c).mean() + (blend<c).mean() - 1, c) for c in cuts]
    best = max(j)
    print(f"\nbest cut {best[1]:.3f}: keeps {(pure>=best[1]).mean()*100:.1f}% of pure, rejects {(blend<best[1]).mean()*100:.1f}% of blends")
    gate = 0.75
    survivors = blend >= gate
    print(f"\nblends that would still pass a {gate} gate: {survivors.sum()} of {len(blend)} ({survivors.mean()*100:.1f}%)")
    print("\n  minority share   blends   rejected by 0.75 gate   median coherence")
    for lo, hi in [(0.0,0.05),(0.05,0.15),(0.15,0.30),(0.30,0.50)]:
        m = (minority>=lo)&(minority<hi)
        if m.sum()==0: continue
        print(f"  {lo:.2f}-{hi:.2f}      {m.sum():6d}   {(blend[m]<gate).mean()*100:19.1f}%   {np.median(blend[m]):14.3f}")


main()


def by_minority():
    pass
