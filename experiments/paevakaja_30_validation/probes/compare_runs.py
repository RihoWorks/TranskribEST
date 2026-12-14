#!/usr/bin/env python3
"""Compare two TranskribEST exports of the SAME episode (paired A/B test).

Same audio in, so the ASR text should be near-identical between runs and any
difference is the pipeline's own segmentation/speaker decisions. That makes this
a clean way to see what a code change actually did, with no episode-to-episode
confound.

Reports:
  1. text drift      - is the transcript itself the same? (if not, everything
                       below is comparing apples to oranges)
  2. segmentation    - line count, continuation breaks, line lengths, and the
                       mid-word break heuristic (short capitalised token right
                       after a line that didn't end on .!?)
  3. moved breaks    - the actual line boundaries that differ, quoted, so the
                       heuristic doesn't have to be trusted blindly
  4. speakers        - cluster count and how speech time is distributed

Usage:
    python compare_runs.py --before ..\\out\\baseline_merge_sim_0.5\\ep.json --after ..\\out\\transcriber_exports\\ep.json
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
from collections import Counter
from pathlib import Path

# A broken word's tail gets capitalised by the punctuation stage, so a short
# capitalised token opening a line that continues an unfinished one is the
# signature we're looking for ("suurene" | "Va").
MIDWORD_MAX_TAIL_CHARS = 4


def main() -> int:
    args = parse_args()
    before = load(args.before)
    after = load(args.after)

    section("1. TEXT DRIFT")
    text_before = " ".join(line["text"] for line in before)
    text_after = " ".join(line["text"] for line in after)
    norm_before = normalize(text_before)
    norm_after = normalize(text_after)
    if norm_before == norm_after:
        print("  identical after normalization - only segmentation/speakers changed")
    else:
        ratio = difflib.SequenceMatcher(None, norm_before, norm_after).ratio()
        print(f"  chars: {len(norm_before)} -> {len(norm_after)}   similarity: {ratio:.4f}")
        print("  NOT identical: ASR output differs between runs, so treat the rest as indicative only.")

    section("2. SEGMENTATION")
    row("lines", len(before), len(after))
    row("continuation breaks (prev line has no .!?)", continuations(before), continuations(after))
    row("mid-word suspects", len(midword(before)), len(midword(after)))
    row("lines of 1-2 words", short_lines(before), short_lines(after))
    words_before = [len(line["text"].split()) for line in before]
    words_after = [len(line["text"].split()) for line in after]
    row("median words per line", median(words_before), median(words_after))

    for label, lines in (("BEFORE", before), ("AFTER", after)):
        hits = midword(lines)
        if hits:
            print(f"\n  {label} mid-word suspects:")
            for prev, nxt in hits[:10]:
                print(f"    ...{prev[-40:]!r}  ||  {nxt[:40]!r}")

    section("3. LINE BREAKS THAT MOVED")
    moved_before, moved_after = moved_breaks(before, after)
    print(f"  breaks only in BEFORE: {len(moved_before)}   only in AFTER: {len(moved_after)}")
    for label, items in (("only BEFORE (gone now)", moved_before), ("only AFTER (new)", moved_after)):
        if items:
            print(f"\n  {label}:")
            for prev, nxt in items[:12]:
                print(f"    ...{prev[-40:]!r}  ||  {nxt[:40]!r}")

    section("4. SPEAKERS")
    row("distinct speakers", len(speaker_time(before)), len(speaker_time(after)))
    row("speakers with >= 3s", thick(before), thick(after))
    for label, lines in (("BEFORE", before), ("AFTER", after)):
        times = speaker_time(lines)
        top = ", ".join(f"{s}:{t:.0f}s" for s, t in sorted(times.items(), key=lambda kv: -kv[1])[:8])
        print(f"  {label}: {top}")
    return 0


def moved_breaks(before: list[dict], after: list[dict]) -> tuple[list, list]:
    """Line boundaries present in one run but not the other, matched on the text
    either side so a shifted-but-equivalent break isn't reported as a change."""

    def keys(lines):
        out = {}
        for a, b in zip(lines, lines[1:]):
            tail = normalize(a["text"]).split()[-3:]
            head = normalize(b["text"]).split()[:3]
            out[(" ".join(tail), " ".join(head))] = (a["text"], b["text"])
        return out

    kb, ka = keys(before), keys(after)
    only_before = [kb[k] for k in kb.keys() - ka.keys()]
    only_after = [ka[k] for k in ka.keys() - kb.keys()]
    return only_before, only_after


def midword(lines: list[dict]) -> list[tuple[str, str]]:
    hits = []
    for a, b in zip(lines, lines[1:]):
        prev, nxt = a["text"].strip(), b["text"].strip()
        tokens = nxt.split()
        if not tokens or not prev:
            continue
        first = tokens[0].strip(".,!?;:")
        if prev[-1] in ".!?":
            continue
        if first[:1].isupper() and len(first) <= MIDWORD_MAX_TAIL_CHARS:
            hits.append((prev, nxt))
    return hits


def continuations(lines: list[dict]) -> int:
    return sum(1 for a in lines[:-1] if a["text"].strip()[-1:] not in ".!?")


def short_lines(lines: list[dict]) -> int:
    return sum(1 for line in lines if len(line["text"].split()) <= 2)


def speaker_time(lines: list[dict]) -> dict[str, float]:
    times: Counter[str] = Counter()
    for line in lines:
        if line["start"] is not None and line["end"] is not None:
            times[line["speaker"]] += line["end"] - line["start"]
    return dict(times)


def thick(lines: list[dict]) -> int:
    return sum(1 for seconds in speaker_time(lines).values() if seconds >= 3.0)


def median(values: list[int]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    return float(ordered[mid]) if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[.,!?;:]", "", text.lower())).strip()


def load(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for line in data.get("lines", []):
        # Old export names first, new ones as fallback: atMs -> startMs, speakerId -> speaker.
        start = line.get("atMs")
        if start is None:
            start = line.get("startMs")
        end = line.get("endMs")
        out.append(
            {
                "text": line.get("text", ""),
                "speaker": line.get("speakerId") or line.get("speaker") or "?",
                "start": start / 1000 if start is not None else None,
                "end": end / 1000 if end is not None else None,
            }
        )
    return out


def section(title: str) -> None:
    print()
    print("=" * 72)
    print(title)
    print("=" * 72)


def row(label: str, before, after) -> None:
    if isinstance(before, float) or isinstance(after, float):
        delta = f"{after - before:+.1f}"
        print(f"  {label:<44} {before:>8.1f} -> {after:>8.1f}  ({delta})")
    else:
        print(f"  {label:<44} {before:>8} -> {after:>8}  ({after - before:+d})")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(main())
