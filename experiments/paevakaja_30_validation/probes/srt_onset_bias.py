"""Onset bias, matched tightly: a line that opens a stretch of speech, against the
nearest reference onset within 1.5 s. Ends measured the same way against offsets."""
import csv, json, statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPORTS = ROOT / "out" / "transcriber_exports_30_2026_08_03"
REF = ROOT / "reference" / "blind_validation_30_raw_rttm_segments.csv"

ref = {}
with open(REF, encoding="utf-8-sig") as fh:
    for row in csv.DictReader(fh):
        ref.setdefault(row["show_id"], []).append([float(row["start_seconds"]) * 1000, float(row["end_seconds"]) * 1000])

def merge(spans, gap):
    out = []
    for s, e in sorted(spans):
        if out and s <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out

def nearest(points, t, w=1500):
    best = None
    for p in points:
        d = t - p
        if abs(d) <= w and (best is None or abs(d) < abs(best)):
            best = d
    return best

per_ep, starts, ends, word_only = [], [], [], []
for path in sorted(EXPORTS.glob("*.json")):
    show = path.stem
    if show not in ref:
        cand = [k for k in ref if k.endswith(show.replace("paevakaja-", "", 1))]
        if not cand:
            continue
        show = cand[0]
    lines = [l for l in json.loads(path.read_text(encoding="utf-8"))["lines"]
             if l.get("startMs") is not None and l.get("endMs") is not None]
    speech = merge(ref[show], 300)
    onsets = [s for s, _ in speech]
    offsets = [e for _, e in speech]
    ep = []
    for l in lines:
        d = nearest(onsets, l["startMs"])
        if d is not None:
            starts.append(d); ep.append(d)
            if l.get("timingSource") == "word":
                word_only.append(d)
        d2 = nearest(offsets, l["endMs"])
        if d2 is not None:
            ends.append(d2)
    if ep:
        per_ep.append((show, len(ep), st.median(ep)))

def show(name, xs):
    xs = sorted(xs); q = lambda p: xs[int(len(xs) * p)]
    print(f"{name:32} n={len(xs):5}  p10={q(.10):>6.0f}  p25={q(.25):>6.0f}  med={st.median(xs):>6.0f}  "
          f"p75={q(.75):>6.0f}  p90={q(.90):>6.0f}")

print("ms, positive = our timestamp is LATER than the reference\n")
show("line start vs speech onset", starts)
show("  ...word-timed lines only", word_only)
show("line end   vs speech offset", ends)

print("\nper-episode median start offset:")
meds = [m for _, _, m in per_ep]
print(f"  min {min(meds):.0f}  median {st.median(meds):.0f}  max {max(meds):.0f}  "
      f"(spread {max(meds)-min(meds):.0f} ms over {len(per_ep)} episodes)")

for shift in (0, 200, 300, 400, 442, 500):
    a = [d - shift for d in starts]
    print(f"shift -{shift:>3} ms: |err|<=250 {100*sum(1 for d in a if abs(d)<=250)/len(a):>5.1f}%   "
          f"|err|<=500 {100*sum(1 for d in a if abs(d)<=500)/len(a):>5.1f}%   "
          f"early {100*sum(1 for d in a if d<0)/len(a):>5.1f}%")
