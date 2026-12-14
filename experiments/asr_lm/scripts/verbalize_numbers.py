#!/usr/bin/env python3
"""Rewrite written numbers as the words the recognizer would actually say.

Corpora are written for readers - "2020. aastal", "134 miljonit eurot" - while the
acoustic model spells numbers out and cannot emit a digit at all. An LM trained on the
written form spends its capacity on contexts that never occur at inference.

The morphology needed to go the other way is in alumae/kiirkirjutaja's words2numbers.py
(MIT), which is a pynini transducer running spoken -> written. A transducer inverts, so
the machinery is free; what is not free is that inversion of a many-to-one mapping is
ambiguous, and that the grammar carries an identity path for text it does not recognize.
Inverted, that identity path is cheaper than any real conversion and shortestpath takes
it every time. This module is the two answers to that.

**Identity is rejected, not outranked.** Rather than surgery on someone else's grammar,
take the n-best list and drop every candidate that still contains a digit. The real
verbalizations were always in the lattice - "kahe tuhande üheksandal" sits right behind
"2009." - so refusing the digits is enough to reach them.

**Case is not disambiguated, on purpose.** "600 eurot" offers kuuesaja, kuussaja,
kuuesada and kuussada; only one agrees with the context and nothing here knows which.
That is deliberate: this corpus feeds a language model, and a numeral in the wrong case
is still Estonian the acoustic model can produce, while a digit is a token sequence it
cannot. Picking wrong is a small corruption; leaving digits is an impossibility. The bar
is "some real word form", not "the right one".

Run inside the image built from experiments/asr_lm/docker/Dockerfile.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
from pathlib import Path

import pynini
import words2numbers


DIGIT = re.compile(r"\d")
# "13 209" is one number written with a thousands separator, and the space stops the
# grammar reading it as one. Joined before anything else, or it verbalizes as two.
THOUSANDS = re.compile(r"(?<=\d) (?=\d{3}\b)")
# Digit runs carrying a written suffix - 90%-lise, 23-aastane, 16.-18. - are outside the
# grammar entirely: they return no candidates at all rather than a wrong one.
SUFFIXED = re.compile(r"\d+\s*(?:%|-)\s*\w")


def build_verbalizer() -> "pynini.Fst":
    return words2numbers.words2num_fst().copy().invert().optimize()


def verbalize(fst: "pynini.Fst", text: str, depth: int = 12) -> str | None:
    """Best candidate that contains no digits, or None if the grammar offers none."""
    joined = THOUSANDS.sub("", text)
    try:
        lattice = (joined @ fst).project("output").rmepsilon()
        paths = pynini.shortestpath(lattice, nshortest=depth, unique=True)
        candidates = list(paths.paths().ostrings())
    except Exception:
        return None
    for candidate in candidates:
        if not DIGIT.search(candidate):
            return candidate
    return None


# A number standing on its own: not touching a letter on either side, optionally with a
# thousands space, a decimal comma, or a trailing ordinal period. "EstLink 2" matches,
# "NO9" and "50aastastele" deliberately do not - digits fused to a word are a different
# problem and verbalizing them produces nonsense like "viiskümmendaastastele".
SPAN = re.compile(r"(?<![^\W\d])\d+(?: \d{3})*(?:,\d+)?\.?(?![^\W\d])")


def verbalize_spans(fst: "pynini.Fst", text: str) -> tuple[str, int, int]:
    """Rewrite each number where it stands, and report how many were reachable.

    Whole-sentence application was the wrong unit: one unparseable number - a date range,
    a digit glued to a product name - made the entire sentence yield no digit-free
    candidate, and sentences hold more than one number often enough to matter. A span at
    a time keeps the rest of the sentence when one number is beyond the grammar.
    """
    converted = failed = 0
    pieces: list[str] = []
    position = 0
    for match in SPAN.finditer(text):
        pieces.append(text[position : match.start()])
        spoken = verbalize(fst, match.group(0))
        if spoken:
            pieces.append(spoken)
            converted += 1
        else:
            pieces.append(match.group(0))
            failed += 1
        position = match.end()
    pieces.append(text[position:])
    return "".join(pieces), converted, failed


def main() -> int:
    args = parse_args()
    fst = build_verbalizer()

    if args.corpus:
        return report_corpus(fst, args.corpus, args.limit)

    for text in args.text or DEMO:
        result = verbalize(fst, text)
        status = "ok" if result else "NO CANDIDATE"
        print(f"  {text}")
        print(f"    -> {result if result else '***'}  [{status}]")
    return 0


def report_corpus(fst: "pynini.Fst", corpus: Path, limit: int) -> int:
    total = digit_samples = clean = spans_ok = spans_bad = 0
    leftovers: list[str] = []
    for line in io.open(corpus, encoding="utf-8"):
        if limit and total >= limit:
            break
        total += 1
        text = json.loads(line).get("text", "")
        if not DIGIT.search(text):
            continue
        digit_samples += 1
        rewritten, ok, bad = verbalize_spans(fst, text)
        spans_ok += ok
        spans_bad += bad
        if not DIGIT.search(rewritten):
            clean += 1
        elif len(leftovers) < 12:
            for match in DIGIT.finditer(rewritten):
                start = max(0, match.start() - 28)
                leftovers.append(rewritten[start : match.start() + 28].replace("\n", " "))
                break

    spans = spans_ok + spans_bad
    print(f"samples read:            {total}")
    print(f"containing digits:       {digit_samples} ({share(digit_samples, total)})")
    print(f"  no digits left after:  {clean} ({share(clean, digit_samples)})")
    print(f"number spans found:      {spans}")
    print(f"  verbalized:            {spans_ok} ({share(spans_ok, spans)})")
    print(f"  beyond the grammar:    {spans_bad} ({share(spans_bad, spans)})")
    if leftovers:
        print("\nwhat still holds a digit:")
        for text in leftovers:
            print(f"  ...{text}...")
    return 0


def share(part: int, whole: int) -> str:
    return f"{100 * part / whole:.1f}%" if whole else "n/a"


DEMO = [
    "2009.",
    "75000",
    "600 eurot",
    "134 miljonit eurot",
    "13 209 last",
    "2020. aastal",
    "1,58",
    "kohalolijaks registreerus 63 Riigikogu liiget, puudub 38",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", nargs="*", help="Phrases to verbalize; omit for a demo set")
    parser.add_argument("--corpus", type=Path, help="JSONL with a 'text' field, for coverage")
    parser.add_argument("--limit", type=int, default=2000)
    return parser.parse_args()


if __name__ == "__main__":
    sys.exit(main())
