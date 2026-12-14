#!/usr/bin/env python3
"""Repair ASR-split words in TranskribEST exports, and show exactly what changed.

This is the offline reference for `src/workers/segmenter.worker.ts`. Keep the two
in step - the constants and the join rule below mirror the shipped worker, and the
whole point of this script is to put a number on a change before it ships.

The ASR sometimes emits one word as two tokens ("So ome" -> Soome, "peato imetaja"
-> peatoimetaja). It is ASR-internal rather than a pipeline artefact: almost every
case has a lowercase second half, i.e. no line or sentence boundary was involved.

Run it for the rate rather than quoting one - it changes with the wordlist, with
the rule, and with the material, and a number frozen into a comment outlives all
three. One that sat here for months turned out to have been measured against a
wordlist missing every Estonian diacritic.

The wordlist is `public/wordlist/et.txt` in `word count` format (built by
`npm run wordlist`); a countless one-word-per-line list still loads,
with every count 1, which disables the frequency branch.

**The rule.** A pair is first gated on shape - no punctuation between the halves, a
lowercase tail, and `a + b` present in the list - and then needs one of:

  * **broken stem** - the head is not a word and is at least MIN_BROKEN_HEAD long
    ("peato|imetaja"). The length floor matters: a lone letter is not evidence of a
    broken stem, and without it "s on" welded into "son".
  * **stranded ending** - the tail is not a word and is at most MAX_STRANDED_TAIL
    long ("Valga|s", "ka|ardi").
  * **frequency** - the merged form is common enough, relative to its halves, that
    it beats reading them apart. This is what lets "is tungi" -> "istungi" through:
    both halves are real words, so neither shape branch fires. A separate short-head
    branch used to sit alongside this one; it was measured to fire on nothing the
    frequency rule did not already catch (151 joins either way) and was removed.

The anchor for that ratio is the subtle part. A half that is ABSENT from the list
carries no frequency evidence, so it must not be anchored through a floor of 1 -
that made the ratio vacuous and welded "s on" -> "son", "l on" -> "lon". When the
head is missing, the merged count is compared against the TAIL instead.

Surviving candidates go through a Viterbi pass rather than a left-to-right greedy
walk, scored by unigram log frequency, so overlapping candidates in "a b c" pick the
better split instead of whichever came first.

That still leaves compounds the ASR wrote apart with two real, individually-frequent
halves ("uus arenduspartner") - joining those would corrupt correct text.

Usage:
    python rejoin_split_words.py --exports-dir ..\\out\\transcriber_exports --wordlist ..\\..\\..\\public\\wordlist\\et.txt
    python rejoin_split_words.py ... --write        # rewrite the exports in place
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

# Mirrors of the worker's constants. Change them together.
MAX_STRANDED_TAIL = 4
MIN_BROKEN_HEAD = 2
STRONG_JOIN_MIN_COUNT = 20
STRONG_JOIN_RATIO = 0.75
SHORT_HEAD_JOIN_RATIO = 0.35

# Estonian case and verb endings the wordlist believes are words, because the
# OpenSubtitles corpus contains every suffix as a standalone token often enough to
# clear the count cutoff ("lt" 753, "ga" 5337, "st" 3829). The stranded-ending
# branch asks "is the tail already a word", gets yes, and declines to repair
# "julge|lt" or "kysi|da". A frequency cut cannot separate them - sorted by count
# the fragments interleave with real words ("edu" 5342, "ga" 5337, "vea" 5220,
# "le" 5133) - but the endings are a closed class, so they are simply listed.
#
# Consulted ONLY for the "is the tail a word" test. Pronouns and particles that
# look like endings are deliberately absent (ma, ta, te, me, sa, ka), as is "mine",
# which is the imperative of "minema".
INFLECTIONAL_TAILS = {
    "le", "lt", "ga", "ks", "st", "sse", "ni", "na", "id",
    "da", "des", "nud", "tud", "sid", "vad", "mas", "mast", "ksid",
    "ne", "se", "sed", "gi", "ki",
}

# Letters, digits and the hyphen survive; underscore does not (the worker's
# \p{L}\p{N} does not match it either).
STRIP_RE = re.compile(r"[^\w\-]|_", re.UNICODE)
# Any trailing punctuation ends the candidate - a comma is just as much a boundary as
# a full stop ("tööjõu," + "orjatööjõuga," must not weld into one token), and a
# trailing hyphen marks a suspended compound ("uurimis- ja").
PUNCT_END_RE = re.compile(r"(?:[^\w]|_)$", re.UNICODE)
TAIL_PUNCT_RE = re.compile(r"[.,!?;:]+$")


class WordStats:
    """Word -> corpus count, plus the total needed to turn a count into a log prob."""

    def __init__(self, counts: dict[str, int]):
        self.counts = counts
        self.total = max(1, sum(counts.values()))

    @classmethod
    def load(cls, path: Path) -> "WordStats":
        counts: dict[str, int] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            trimmed = line.strip()
            if not trimmed:
                continue
            parts = trimmed.split(None, 1)
            count = 1
            if len(parts) > 1:
                try:
                    parsed = int(parts[1].split()[0])
                    count = parsed if parsed > 0 else 1
                except ValueError:
                    count = 1
            counts[parts[0]] = count
        return cls(counts)

    def count(self, word: str) -> int:
        return self.counts.get(word, 0)

    def score(self, word: str) -> float:
        """Unigram log probability, add-one style so an unknown token is merely very
        unlikely rather than impossible - the DP needs a finite score for every path."""
        return math.log(_nonzero(self.count(word)) / (self.total + max(1, len(self.counts))))


def _nonzero(count: int) -> int:
    return count if count > 0 else 1


def _normalize(word: str) -> str:
    return STRIP_RE.sub("", word).lower()


def join_candidate(first: str, second: str | None, vocab: WordStats) -> tuple[str, float, str] | None:
    """The gate. Returns (joined token, its score, which branch fired) or None."""
    if second is None or PUNCT_END_RE.search(first):
        return None
    # Genuine splits always left the tail lowercase; a capitalised one is a name or an
    # abbreviation ("Ott Karu", "LH V").
    if not second[0].islower():
        return None

    a, b = _normalize(first), _normalize(second)
    merged = a + b
    merged_count = vocab.count(merged)
    if not a or not b or merged_count <= 0:
        return None

    a_count, b_count = vocab.count(a), vocab.count(b)
    broken_head = a_count <= 0 and len(a) >= MIN_BROKEN_HEAD
    # An inflectional ending counts as "not a word" here however often the corpus
    # used it as one; only this test is affected, the frequency branch below still
    # compares real counts.
    tail_is_word = b_count > 0 and b not in INFLECTIONAL_TAILS
    stranded_tail = not tail_is_word and len(b) <= MAX_STRANDED_TAIL
    # A missing head is not evidence for joining: anchoring it through a floor of 1
    # would let any frequent merged word beat any real tail ("s on" -> "son"). With the
    # head absent, compare against the tail's frequency instead.
    if a_count > 0 and b_count > 0:
        anchor, ratio = min(a_count, b_count), STRONG_JOIN_RATIO
    elif a_count <= 0:
        anchor, ratio = b_count, SHORT_HEAD_JOIN_RATIO
    else:
        anchor, ratio = _nonzero(b_count), SHORT_HEAD_JOIN_RATIO
    strong_joined = merged_count >= STRONG_JOIN_MIN_COUNT and merged_count >= anchor * ratio

    if not (broken_head or stranded_tail or strong_joined):
        return None

    branch = "broken" if broken_head else "stranded" if stranded_tail else "strong"
    # Carry the tail's own trailing punctuation across ("imetaja," -> "peatoimetaja,").
    tail_punct = TAIL_PUNCT_RE.search(second)
    tail_punct = tail_punct.group(0) if tail_punct else ""
    token = first + second[: len(second) - len(tail_punct)] + tail_punct
    return token, vocab.score(merged), branch


def rejoin_text(text: str, vocab: WordStats) -> tuple[str, list[tuple[str, str, str]]]:
    """Viterbi over "keep this token" vs "join it with the next", scored by unigram log
    frequency. A joined candidate is one lexical item, so it gets the usual language-
    model advantage over two unlikely adjacent pieces - while the gate above keeps
    ordinary two-word phrases out of the race in the first place."""
    words = [w for w in text.split() if w]
    best: list[tuple[float, list[str], list[tuple[str, str, str]]] | None] = [(0.0, [], [])] + [None] * len(words)

    for i, word in enumerate(words):
        current = best[i]
        if current is None:
            continue

        # Order matters only for ties: the worker fills the joined slot from the
        # previous step first and then compares the kept path with a strict >.
        candidate = join_candidate(word, words[i + 1] if i + 1 < len(words) else None, vocab)
        if candidate is not None:
            token, score, branch = candidate
            joined = (
                current[0] + score,
                current[1] + [token],
                current[2] + [(f"{word} {words[i + 1]}", token, branch)],
            )
            nxt = best[i + 2]
            if nxt is None or joined[0] > nxt[0]:
                best[i + 2] = joined

        kept = (current[0] + vocab.score(_normalize(word)), current[1] + [word], current[2])
        nxt = best[i + 1]
        if nxt is None or kept[0] > nxt[0]:
            best[i + 1] = kept

    end = best[len(words)]
    return (" ".join(end[1]), end[2]) if end is not None else (text, [])


def main() -> int:
    args = parse_args()
    vocab = WordStats.load(args.wordlist)
    print(f"wordlist: {len(vocab.counts)} forms, total count {vocab.total}")
    if not any(c > 1 for c in vocab.counts.values()):
        print("WARNING: no counts in this list - the frequency branch is disabled")
    print()

    total_words = 0
    all_joins: list[tuple[str, str, str, str]] = []
    for path in sorted(args.exports_dir.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        changed = False
        for line in data.get("lines", []):
            text = line.get("text", "")
            total_words += len(text.split())
            fixed, joins = rejoin_text(text, vocab)
            if joins:
                all_joins.extend((path.stem, before, after, branch) for before, after, branch in joins)
                line["text"] = fixed
                changed = True
        if changed and args.write:
            path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"words scanned: {total_words}")
    print(f"joins made:    {len(all_joins)}  ({len(all_joins) / max(1, total_words) * 100:.2f}%)")
    print(f"by branch:     {dict(Counter(branch for *_, branch in all_joins))}")
    if all_joins:
        print("\nevery join, for eyeballing:")
        for show_id, before, after, branch in all_joins:
            print(f"  {before!r:<44} -> {after!r:<34} [{branch:<8}] {show_id[:30]}")
    print("\nexports rewritten in place." if args.write else "\ndry run - pass --write to apply.")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exports-dir", type=Path, required=True)
    parser.add_argument("--wordlist", type=Path, required=True, help="public/wordlist/et.txt, `word count` per line")
    parser.add_argument("--write", action="store_true", help="rewrite the export files instead of a dry run")
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(main())
