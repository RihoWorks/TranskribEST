#!/usr/bin/env python3
"""Ask whether the LM would make better word-boundary decisions than the wordlist does.

The repair gate is a lexicon test: it joins two words only when the merged form is in
`public/wordlist/et.txt`. That fails on productive Estonian compounds - `üraskikahjustusega`
is well formed and no finite list contains it - and the list cannot be fixed, because
compounding is infinite.

A subword LM has no such limit: it scores pieces, so it never meets an unknown word. This
measures whether that theoretical advantage shows up in practice, BEFORE anything is built
in the browser. For each adjacent word pair in a finished transcript it scores the line
twice - as printed, and with the pair welded - and reports the difference.

  delta > 0   the model prefers the words joined
  delta < 0   the model prefers them apart

Deliberately not a decision rule yet. The output is a ranked list to read: if the pairs at
the top are recognisably split words and the ones at the bottom are ordinary word pairs,
the signal is real and a rescorer is worth building. If the top is noise, it is not, and
the JS inference work is saved.

One property makes the comparison fairer than it looks. Joining rarely changes the token
COUNT - "▁loa ▁taotlused" against "▁loa taotlused" is two pieces either way, with the
word-start marker moved rather than removed - so this is not the length-biased comparison
that shallow fusion had to fight. The script reports the token-count delta so that
assumption stays checked rather than assumed.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
from pathlib import Path

import torch

from piece_tokenizer import ApproximatePieceTokenizer, TokenTable
from rnn_lm import RnnLanguageModel

WORD = re.compile(r"^[A-Za-zÄÖÜÕäöüõŠšŽž-]+$")


def load_model(checkpoint: Path, device: str) -> tuple[RnnLanguageModel, int]:
    blob = torch.load(checkpoint, map_location=device, weights_only=False)
    config = blob["config"]
    model = RnnLanguageModel(
        vocab_size=config["vocab_size"],
        embedding_dim=config["embedding_dim"],
        hidden_size=config["hidden_size"],
        num_layers=config["num_layers"],
        dropout=config["dropout"],
    )
    model.load_state_dict(blob["model"])
    model.to(device)
    model.eval()
    return model, int(config["sos_id"])


@torch.no_grad()
def sequence_logprob(model: RnnLanguageModel, sos_id: int, ids: list[int], device: str) -> float:
    """Total log probability of the token sequence, teacher-forced from <sos>."""
    if not ids:
        return 0.0
    tokens = torch.tensor([[sos_id, *ids]], dtype=torch.long, device=device)
    logits = model(tokens[:, :-1])
    logprobs = torch.log_softmax(logits, dim=-1)
    targets = tokens[:, 1:].unsqueeze(-1)
    return float(logprobs.gather(-1, targets).sum())


def main() -> int:
    args = parse_args()
    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    table = TokenTable.load(args.tokens)
    tokenizer = ApproximatePieceTokenizer(table)
    model, sos_id = load_model(args.checkpoint, device)

    export = json.load(io.open(args.transcript, encoding="utf-8"))
    rows: list[dict] = []
    for line in export["lines"]:
        words = line.get("text", "").split()
        if len(words) < 2:
            continue
        # Scored once per line, then reused for every pair in it: the split score is the
        # same sentence each time and the model is the slow part.
        split_ids = tokenizer.encode(" ".join(words))
        split_score = sequence_logprob(model, sos_id, split_ids, device)
        for index in range(len(words) - 1):
            first, second = words[index], words[index + 1]
            if not WORD.match(first) or not WORD.match(second):
                continue
            joined = [*words[:index], first + second, *words[index + 2 :]]
            joined_ids = tokenizer.encode(" ".join(joined))
            rows.append(
                {
                    "first": first,
                    "second": second,
                    "delta": sequence_logprob(model, sos_id, joined_ids, device) - split_score,
                    "token_delta": len(joined_ids) - len(split_ids),
                    "context": " ".join(words[max(0, index - 3) : index + 4]),
                }
            )

    rows.sort(key=lambda row: row["delta"], reverse=True)
    positive = sum(1 for row in rows if row["delta"] > 0)
    same_length = sum(1 for row in rows if row["token_delta"] == 0)

    print(f"pairs scored:        {len(rows)}")
    print(f"model prefers joined:{positive:6d} ({100 * positive / max(len(rows), 1):.1f}%)")
    print(f"same token count:    {same_length:6d} ({100 * same_length / max(len(rows), 1):.1f}%)")
    print(f"\nTOP {args.show} - the model wants these joined")
    for row in rows[: args.show]:
        print(f"  {row['delta']:+7.2f} ({row['token_delta']:+d})  {row['first']} {row['second']:<24} | {row['context']}")
    print(f"\nBOTTOM {args.show} - the model wants these apart")
    for row in rows[-args.show :]:
        print(f"  {row['delta']:+7.2f} ({row['token_delta']:+d})  {row['first']} {row['second']:<24} | {row['context']}")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nwrote {args.output}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("transcript", type=Path, help="TranskribEST JSON export")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--show", type=int, default=20)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


if __name__ == "__main__":
    sys.exit(main())
