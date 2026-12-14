#!/usr/bin/env python3
"""Ask whether alumae/kiirkirjutaja's numeral FST can be run backwards.

The corpus problem: written Estonian says "2020. aastal", the recognizer says "kahe
tuhande kahekuemnendal aastal", and an LM trained on the former scores contexts the
acoustic model cannot produce. Going from digits to spoken words needs Estonian numeral
morphology - cases, ordinals, agreement - which is the expensive part to write.

It is already written. words2numbers.py is a pynini transducer, MIT licensed, and a
transducer has two sides. This script inverts it and reports what comes back.

Two things can go wrong and both matter. Inversion of a many-to-one mapping is one-to-
many: several spoken forms produce "2020.", so running it backwards gives a set, and
shortestpath picks by weight rather than by context. The output may therefore be a valid
verbalization in the wrong case. Second, the forward grammar may simply not accept some
written forms it was never asked to produce.

Run inside the image built from experiments/asr_lm/docker/Dockerfile.
"""

from __future__ import annotations

import sys

import pynini
import words2numbers


# What the recognizer emits, and what the FST should turn it into. These are the forward
# direction and they only establish that the grammar loaded and works at all.
FORWARD = [
    "kahe tuhande kahekümnendal aastal",
    "kolmteist tuhat kakssada üheksa last",
    "sada kolmkümmend neli miljonit eurot",
    "kakskümmend kolm aastat vana",
    "üks koma viiskümmend kaheksa",
]

# What corpora actually contain. Every one of these was read out of a real Riigikogu
# stenogram or an ERR machine transcript earlier today, so this is the shape of the
# problem rather than a constructed test.
BACKWARD = [
    "2020. aastal",
    "13 209 last",
    "1,58",
    "90%-lise tõenäosusega",
    "23-aastane",
    "134 miljonit eurot",
    "75000",
    "2009.",
    "16.-18.",
    "600 eurot",
]


def apply_fst(fst: "pynini.Fst", text: str) -> str | None:
    """words2num's own call, minus the fallback that hides failure as the input."""
    try:
        lattice = text @ fst
        return pynini.shortestpath(lattice).string()
    except Exception:
        return None


def alternatives(fst: "pynini.Fst", text: str, count: int) -> list[str]:
    """How ambiguous the backwards direction is, which is the whole question.

    Projected to the output side first: `unique=True` needs an acceptor, and a composed
    lattice is still a transducer. Without the projection every call raises and the
    ambiguity - the thing being measured - reads as zero.
    """
    try:
        lattice = (text @ fst).project("output").rmepsilon()
        paths = pynini.shortestpath(lattice, nshortest=count, unique=True)
        return list(paths.paths().ostrings())
    except Exception:
        return []


def main() -> int:
    forward = words2numbers.words2num_fst()
    backward = forward.copy().invert().optimize()

    print("=" * 78)
    print("FORWARD  spoken -> written   (does the grammar work at all)")
    print("=" * 78)
    for text in FORWARD:
        result = apply_fst(forward, text)
        print(f"  {text}")
        print(f"    -> {result if result is not None else '*** REJECTED ***'}")

    # Most backward cases came back unchanged, which has two very different causes. If
    # the grammar cannot read the written form at all, inversion is a dead end. If it
    # can, but an identity path through the FST is cheaper than the real conversion,
    # then inversion works and the fallback simply has to be taken away. Bare numerals -
    # no surrounding words, no separators - separate the two.
    print()
    print("=" * 78)
    print("BACKWARD, bare  (format mismatch or cheaper identity path?)")
    print("=" * 78)
    for text in ["2009", "13209", "134", "23", "600", "75000", "1,58", "2020."]:
        result = apply_fst(backward, text)
        marker = "identity" if result == text else "converted"
        print(f"  {text:<10} -> {result!s:<52} [{marker}]")

    print()
    print("=" * 78)
    print("BACKWARD  written -> spoken   (the direction the corpus needs)")
    print("=" * 78)
    for text in BACKWARD:
        result = apply_fst(backward, text)
        print(f"  {text}")
        if result is None:
            print("    -> *** REJECTED ***")
            continue
        print(f"    -> {result}")
        others = [other for other in alternatives(backward, text, 5) if other != result]
        for other in others[:4]:
            print(f"       also: {other}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
