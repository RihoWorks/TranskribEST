"""WER/CER for both encoder arms against the ERR reference transcripts.

Uses the same normalization as evaluate_asr_against_err.py so these numbers sit on the
same scale as everything else in out/asr_eval_30.csv - lowercase, punctuation stripped.
"""

import json
import re
import string
from pathlib import Path

import jiwer

HERE = Path(__file__).parent
REFS = HERE / "../paevakaja_30_validation/out/err_transcripts"
PUNCT = string.punctuation + "„“”’‘…–—"


def normalize(text: str) -> str:
    text = text.lower().translate(str.maketrans({c: " " for c in PUNCT}))
    return re.sub(r"\s+", " ", text, flags=re.UNICODE).strip()


def reference(show: str) -> str | None:
    path = REFS / f"{show}.jsonl"
    if not path.exists():
        return None
    parts = [json.loads(line).get("content", "") for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return normalize(" ".join(parts))


runs = json.loads((HERE / "encoder_precision_out.json").read_text(encoding="utf-8"))
print(f"{'episode':46s} {'ref w':>6s} {'int8 WER':>9s} {'fp32 WER':>9s} {'delta':>8s}")
totals = {"int8": [0, 0], "fp32": [0, 0]}
missing = []
for run in runs:
    ref = reference(run["show"])
    if not ref:
        missing.append(run["show"])
        continue
    ref_words = ref.split()
    row = []
    for arm in ("int8", "fp32"):
        hyp = normalize(run[arm]["text"])
        measures = jiwer.process_words(ref, hyp)
        errors = measures.substitutions + measures.deletions + measures.insertions
        totals[arm][0] += errors
        totals[arm][1] += len(ref_words)
        row.append(errors / len(ref_words))
    print(f"{run['show'][:44]:46s} {len(ref_words):6d} {row[0]:9.4f} {row[1]:9.4f} {row[1] - row[0]:+8.4f}")

print()
for arm in ("int8", "fp32"):
    e, n = totals[arm]
    print(f"{arm}: {e} errors over {n} reference words -> WER {e / n:.4f}")
d = totals["fp32"][0] - totals["int8"][0]
print(f"\nfp32 makes {d:+d} errors against int8 ({d / totals['int8'][1] * 100:+.3f} WER points)")
if missing:
    print(f"\nno reference for: {', '.join(missing)}")
