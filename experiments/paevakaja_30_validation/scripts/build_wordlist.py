#!/usr/bin/env python3
"""Build the Estonian wordlist the split-word rejoiner checks against.

Two sources, because neither alone is enough:

  1. hermitdave/FrequencyWords `et_full.txt` (MIT, derived from OpenSubtitles) -
     ~968k surface forms of spoken Estonian. Spoken register matches transcription
     better than written corpora would.
  2. The fetched ERR Paevakaja transcripts - supplies the broadcast-domain proper
     nouns (Estonian politicians, place names, programme names) that a subtitle
     corpus will not contain.

On the frequency cutoff: it does NOT cleanly separate good from junk. At count 1
you still find legitimate compounds (`jõuludekoratsioon`, `sisestuspuhvrid`) and at
count 5 you still find foreign names (`bissonette`). The cutoff is therefore a
size/recall dial, not a quality filter - precision is protected by the rejoin rule
instead (the second half must not be a standalone word), not by this list.

Usage:
    python build_wordlist.py --frequency et_full.txt --transcripts ..\\out\\err_transcripts \\
        --min-count 2 --output ..\\out\\wordlist.txt
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

PUNCT_RE = re.compile(r"[^\w\s\-]", re.UNICODE)
# Estonian alphabet only: drops the frequency list's transliteration noise and
# anything carrying digits or foreign diacritics. Must start and end on a letter,
# with hyphens only between parts - the subtitle corpus is full of dialogue dashes
# ("-ei", "--aga") that are punctuation, not words.
ESTONIAN_RE = re.compile(r"^[a-zõäöüšž]+(-[a-zõäöüšž]+)*$")


def main() -> int:
    args = parse_args()
    vocab: set[str] = set()

    frequency_kept = 0
    if args.frequency:
        for line in args.frequency.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.split()
            if len(parts) != 2 or not parts[1].isdigit():
                continue
            word, count = parts[0].lower(), int(parts[1])
            if count >= args.min_count and len(word) > 1 and ESTONIAN_RE.match(word):
                vocab.add(word)
                frequency_kept += 1

    domain_added = 0
    if args.transcripts:
        for path in sorted(args.transcripts.glob("*.jsonl")):
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                for word in PUNCT_RE.sub("", json.loads(line).get("content", "").lower()).split():
                    if len(word) > 1 and ESTONIAN_RE.match(word) and word not in vocab:
                        vocab.add(word)
                        domain_added += 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(sorted(vocab)) + "\n", encoding="utf-8")
    print(f"frequency list (>= {args.min_count}): {frequency_kept}")
    print(f"domain-only additions:          {domain_added}")
    print(f"total:                          {len(vocab)}   ({args.output.stat().st_size / 1024:.0f} KB)")
    print(f"written: {args.output}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frequency", type=Path, help="hermitdave FrequencyWords et_full.txt")
    parser.add_argument("--transcripts", type=Path, help="Folder of ERR *.jsonl transcripts")
    parser.add_argument("--min-count", type=int, default=2, help="Minimum frequency-list count to keep")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(main())
