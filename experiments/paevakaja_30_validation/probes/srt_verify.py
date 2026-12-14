"""Build the SRT exactly as overlay.ts now does, then check the cues.

Validity: ascending, no overlap, no zero-width, parseable timestamps.
Accuracy: cue start vs the reference speech onset it belongs to.
"""
import csv, json, re, statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPORTS = ROOT / "out" / "transcriber_exports_30_2026_08_03"
REF = ROOT / "reference" / "blind_validation_30_raw_rttm_segments.csv"
LEAD, MIN_CUE, WRAP = 400, 1000, 42

def cues(lines):
    placed = sorted(
        ({"line": l, "startMs": max(0, l["startMs"] - LEAD), "endMs": l.get("endMs", l["startMs"])}
         for l in lines if l.get("startMs") is not None),
        key=lambda e: e["startMs"])
    out, last_label = [], None
    for i, e in enumerate(placed):
        start = max(e["startMs"], out[-1]["end"] if out else 0)
        nxt = placed[i + 1]["startMs"] if i + 1 < len(placed) else None
        wanted = max(e["endMs"], start + MIN_CUE)
        end = max(start + 1, wanted if nxt is None else min(wanted, nxt))
        label = e["line"].get("speaker")
        prefix = f"{label}: " if label and label != last_label else ""
        last_label = label or last_label
        out.append({"start": start, "end": end, "text": wrap(prefix + e["line"]["text"]), "src": e["line"]})
    return out

def wrap(text):
    rows, row = [], ""
    for w in text.split():
        if not row:
            row = w
        elif len(row) + 1 + len(w) <= WRAP:
            row += " " + w
        else:
            rows.append(row); row = w
    if row:
        rows.append(row)
    return "\n".join(rows)

def ts(ms):
    t = max(0, round(ms))
    return f"{t//3600000:02}:{t//60000%60:02}:{t//1000%60:02},{t%1000:03}"

TS = re.compile(r"^(\d{2}):(\d{2}):(\d{2}),(\d{3}) --> (\d{2}):(\d{2}):(\d{2}),(\d{3})$")

ref = {}
with open(REF, encoding="utf-8-sig") as fh:
    for row in csv.DictReader(fh):
        ref.setdefault(row["show_id"], []).append([float(row["start_seconds"]) * 1000, float(row["end_seconds"]) * 1000])

def merge(spans, gap=300):
    out = []
    for s, e in sorted(spans):
        if out and s <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out

bad = dict(order=0, overlap=0, zero=0, badts=0, empty=0)
deltas, durs, cps, total = [], [], [], 0
sample_written = False
for path in sorted(EXPORTS.glob("*.json")):
    show = path.stem
    if show not in ref:
        cand = [k for k in ref if k.endswith(show.replace("paevakaja-", "", 1))]
        if not cand:
            continue
        show = cand[0]
    data = json.loads(path.read_text(encoding="utf-8"))
    cs = cues(data["lines"])
    total += len(cs)

    # render + re-parse, the way a player would
    blocks = [f"{i+1}\n{ts(c['start'])} --> {ts(c['end'])}\n{c['text']}\n" for i, c in enumerate(cs)]
    text = "\ufeff" + "\n".join(blocks)
    if not sample_written:
        Path("sample.srt").write_text(text, encoding="utf-8")
        sample_written = True
    for block in text.lstrip("\ufeff").strip().split("\n\n"):
        rows = block.split("\n")
        if not TS.match(rows[1]):
            bad["badts"] += 1
        if len("\n".join(rows[2:]).strip()) == 0:
            bad["empty"] += 1

    for a, b in zip(cs, cs[1:]):
        if b["start"] < a["start"]:
            bad["order"] += 1
        if b["start"] < a["end"]:
            bad["overlap"] += 1
    bad["zero"] += sum(1 for c in cs if c["end"] <= c["start"])

    onsets = [s for s, _ in merge(ref[show])]
    for c in cs:
        d = min((c["start"] - o for o in onsets if abs(c["start"] - o) <= 1500), key=abs, default=None)
        if d is not None:
            deltas.append(d)
        durs.append((c["end"] - c["start"]) / 1000)
        raw = len(c["text"].replace("\n", " "))
        cps.append(raw / max(0.001, (c["end"] - c["start"]) / 1000))

print(f"{total} cues from 30 episodes")
print("format errors:", bad)
q = lambda xs, p: sorted(xs)[int(len(xs) * p)]
print(f"\ncue start vs reference onset (n={len(deltas)}, + = late):")
print(f"  p10 {q(deltas,.10):>6.0f}  p25 {q(deltas,.25):>6.0f}  med {st.median(deltas):>6.0f}  "
      f"p75 {q(deltas,.75):>6.0f}  p90 {q(deltas,.90):>6.0f}")
print(f"  |err| <= 250 ms: {100*sum(1 for d in deltas if abs(d)<=250)/len(deltas):.1f}%   "
      f"<= 500 ms: {100*sum(1 for d in deltas if abs(d)<=500)/len(deltas):.1f}%   "
      f"late by >0: {100*sum(1 for d in deltas if d>0)/len(deltas):.1f}%")
print(f"\nduration: min {min(durs):.2f}s  med {st.median(durs):.2f}s  p90 {q(durs,.9):.2f}s  max {max(durs):.2f}s")
print(f"  under 1 s: {sum(1 for d in durs if d < 1)}   over 7 s: {sum(1 for d in durs if d > 7)}")
print(f"chars/sec: med {st.median(cps):.1f}  p90 {q(cps,.9):.1f}  p99 {q(cps,.99):.1f}  max {max(cps):.1f}")
