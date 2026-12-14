"""Where do split words remain after repair?

Aligns each capture's words to ERR's transcript and finds the places where we print two or
three pieces and the reference prints one word. Each is classified by why the repair left it:
the merged form is missing from the wordlist, the gates refused it (reimplemented from
segmenter.worker.ts - keep in step), it straddles two lines, or punctuation or a capital
stopped it. Also counts the reverse, one word of ours against two of the reference.

ERR's transcript is itself machine output, so a "split" can be the reference's own spelling
("kas või" is correct apart).

    python split_words.py [exports-dir]      default: out/pools_30_08_2026
"""
import json, re, sys, difflib
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
E = ROOT / "experiments/paevakaja_30_validation/out"
counts = {}
for line in (ROOT / "public/wordlist/et.txt").read_text(encoding="utf8").splitlines():
    p = line.split()
    if p:
        counts[p[0]] = int(p[1]) if len(p) > 1 and p[1].isdigit() else 1

STRIP = re.compile(r"[^\w\-]", re.U)
INFL = {"le","lt","ga","ks","st","sse","ni","na","id","da","des","nud","tud","sid","vad","mas","mast","ksid","ne","se","sed","gi","ki"}
norm = lambda w: STRIP.sub("", w).lower().replace("_", "")

def gate(a, b, first, second):
    if re.search(r"[^\w]$", first, re.U): return "punctuation"
    if second[:1] != second[:1].lower() or second[:1] == second[:1].upper(): return "capitalised tail"
    m = counts.get(a + b, 0)
    ac, bc = counts.get(a, 0), counts.get(b, 0)
    if m <= 0:
        if ac <= 0 or bc <= 0: return "not in list, a piece is no word"
        if b in INFL: return "not in list, tail is an ending"
        return "not in list, two real words"
    broken = ac <= 0 and len(a) >= 2
    stranded = not (bc > 0 and b not in INFL) and len(b) <= 4
    anchor = min(ac, bc) if ac > 0 and bc > 0 else (bc if ac <= 0 else max(bc, 1))
    ratio = 0.75 if ac > 0 and bc > 0 else 0.35
    strong = m >= 20 and m >= anchor * ratio
    return "would join" if (broken or stranded or strong) else "gate refused"

tot = Counter(); over = Counter(); ref_words = 0; examples = {}
for f in sorted((Path(sys.argv[1]) if len(sys.argv) > 1 else E / "pools_30_08_2026").glob("*.json")):
    ref_file = E / "err_transcripts" / (f.stem + ".jsonl")
    if not ref_file.exists(): continue
    ref = [norm(w) for l in ref_file.read_text(encoding="utf8").splitlines() if l.strip() for w in json.loads(l)["content"].split()]
    ref = [w for w in ref if w]
    ref_words += len(ref)
    hyp, raw, line_of = [], [], []
    for i, line in enumerate(json.load(open(f, encoding="utf8"))["lines"]):
        for w in line["text"].split():
            if norm(w):
                hyp.append(norm(w)); raw.append(w); line_of.append(i)
    sm = difflib.SequenceMatcher(None, hyp, ref, autojunk=False)
    for op, h1, h2, r1, r2 in sm.get_opcodes():
        if op != "replace": continue
        # Find hyp runs inside the replace block that concatenate to one ref word.
        for j in range(h1, h2 - 1):
            for k in (2, 3):
                if j + k > h2: break
                joined = "".join(hyp[j:j + k])
                if joined in ref[r1:r2]:
                    if len(set(line_of[j:j + k])) > 1:
                        why = "across lines"
                    elif k == 3:
                        why = "three pieces"
                    else:
                        why = gate(hyp[j], hyp[j + 1], raw[j], raw[j + 1])
                    tot[why] += 1
                    examples.setdefault(why, []).append(" ".join(raw[j:j + k]) + " -> " + joined)
                    break
        # Over-joins: one hyp word equal to two ref words.
        for j in range(h1, h2):
            for r in range(r1, r2 - 1):
                if "-" not in hyp[j] and hyp[j] == ref[r] + ref[r + 1] and len(ref[r]) > 1:
                    over[hyp[j]] += 1

n = sum(tot.values())
print(f"reference words {ref_words}, residual splits {n} ({n / ref_words * 1000:.1f} per 1000 words)\n")
for why, c in tot.most_common():
    print(f"{why:18} {c:5}  {c / n * 100:5.1f}%   e.g. {' | '.join(examples[why][:8])}")
print(f"\nwords joined that the reference writes apart: {sum(over.values())}  e.g. {', '.join(list(over)[:12])}")
