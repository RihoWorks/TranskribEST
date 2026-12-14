#!/usr/bin/env python3
"""Measure the approximate tokenizer against the acoustic model's own segmentation.

TalTech's ONNX release ships tokens.txt without the SentencePiece model that produced
it, so `piece_tokenizer.ApproximatePieceTokenizer` guesses at the segmentation. Whether
that guess matters has never been measured, and the usual way to find out - obtain the
original tokenizer and diff - needs a file nobody has.

There is a second copy of that tokenizer, and it is already on this machine. The
transducer was TRAINED on SentencePiece-encoded targets, so the token sequence it emits
is that tokenizer's answer for the text it just produced. Decode audio, take the pieces
the recognizer emitted, re-encode its own text with our approximation, and compare. No
external file required.

This is a proxy, not the tokenizer itself: a transducer can emit an unusual segmentation
that SentencePiece would not choose, so perfect agreement is not the expected result. A
HIGH rate says the approximation is close enough to train through. A low one says the
corpus work should wait for the real model.

Greedy on purpose. With shallow fusion on, the LM reranks paths and the segmentation
would partly reflect the LM we are trying to validate the input of.
"""

from __future__ import annotations

import argparse
import json
import sys
from difflib import SequenceMatcher
from pathlib import Path

import soundfile

try:
    import sherpa_onnx
except ModuleNotFoundError:
    # Same vendored wheel decode_ab.py uses, for the same reason: the native experiment
    # dependency stays out of the extension's runtime packages.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vendor"))
    import sherpa_onnx

from piece_tokenizer import ApproximatePieceTokenizer, TokenTable


def main() -> int:
    args = parse_args()
    table = TokenTable.load(args.model_dir / "tokens.txt")
    tokenizer = ApproximatePieceTokenizer(table)
    recognizer = build_recognizer(args.model_dir, args.threads)

    segments = decode(recognizer, args.audio)
    comparisons = [compare(tokenizer, segment) for segment in segments if segment["text"].strip()]

    matched = sum(1 for row in comparisons if row["identical"])
    emitted = sum(len(row["emitted"]) for row in comparisons)
    agreed = sum(row["agreed"] for row in comparisons)

    print(f"audio:     {args.audio}")
    print(f"segments:  {len(comparisons)}")
    print(f"identical: {matched} ({percent(matched, len(comparisons))})")
    print(f"pieces:    {emitted} emitted, {agreed} matched in place ({percent(agreed, emitted)})")

    disagreements = [row for row in comparisons if not row["identical"]]
    shown = 0
    for row in disagreements:
        for difference in row["differences"]:
            if shown >= args.examples:
                break
            print(f"  recognizer: {difference['recognizer']!r}")
            print(f"  ours:       {difference['ours']!r}")
            print()
            shown += 1

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(
                {
                    "audio": str(args.audio),
                    "segments": len(comparisons),
                    "identical": matched,
                    "pieces_emitted": emitted,
                    "pieces_agreed": agreed,
                    "disagreements": disagreements,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\noutput:    {args.output}")
    return 0


def build_recognizer(model_dir: Path, threads: int) -> "sherpa_onnx.OnlineRecognizer":
    return sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=str(model_dir / "tokens.txt"),
        encoder=str(model_dir / "encoder.onnx"),
        decoder=str(model_dir / "decoder.onnx"),
        joiner=str(model_dir / "joiner.onnx"),
        num_threads=threads,
        provider="cpu",
        decoding_method="greedy_search",
        enable_endpoint_detection=True,
        rule1_min_trailing_silence=2.4,
        rule2_min_trailing_silence=1.2,
        rule3_min_utterance_length=300.0,
    )


def decode(recognizer: "sherpa_onnx.OnlineRecognizer", audio: Path) -> list[dict]:
    samples, sample_rate = soundfile.read(str(audio), dtype="float32", always_2d=True)
    mono = samples[:, 0]
    stream = recognizer.create_stream()
    segments: list[dict] = []

    def take() -> None:
        # get_result() is the plain string in this build; the pieces come from
        # get_result_all(), which is the only reason this script exists.
        result = recognizer.get_result_all(stream)
        if result.text.strip():
            segments.append({"text": result.text, "tokens": list(result.tokens)})

    step = sample_rate  # one second at a time, so endpoints land where they would live
    for start in range(0, len(mono), step):
        stream.accept_waveform(sample_rate, mono[start : start + step])
        while recognizer.is_ready(stream):
            recognizer.decode_stream(stream)
        if recognizer.is_endpoint(stream):
            take()
            recognizer.reset(stream)
    # The same 600 ms tail the extension feeds, so the last word finishes.
    stream.accept_waveform(sample_rate, [0.0] * int(0.6 * sample_rate))
    stream.input_finished()
    while recognizer.is_ready(stream):
        recognizer.decode_stream(stream)
    take()
    return segments


def canonical(piece: str) -> str:
    """One spelling for the word-start marker.

    sherpa's Python API hands back pieces with a leading ASCII space where the token
    table writes U+2581. Comparing the two spellings directly would score every
    word-initial piece as a disagreement and say nothing at all about segmentation.
    """
    return "▁" + piece[1:] if piece.startswith(" ") else piece


def compare(tokenizer: ApproximatePieceTokenizer, segment: dict) -> dict:
    emitted = [
        canonical(piece)
        for piece in segment["tokens"]
        if piece not in ("<blk>", "<sos/eos>")
    ]
    ours = tokenizer.pieces(tokenizer.encode(segment["text"]))
    matcher = SequenceMatcher(a=emitted, b=ours, autojunk=False)
    agreed = sum(block.size for block in matcher.get_matching_blocks())
    return {
        "text": segment["text"],
        "emitted": emitted,
        "ours": ours,
        "agreed": agreed,
        "identical": emitted == ours,
        "differences": [
            {
                "recognizer": " ".join(emitted[i1:i2]),
                "ours": " ".join(ours[j1:j2]),
            }
            for tag, i1, i2, j1, j2 in matcher.get_opcodes()
            if tag != "equal"
        ],
    }


def percent(part: int, whole: int) -> str:
    return f"{100 * part / whole:.1f}%" if whole else "n/a"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, help="Mono 16 kHz WAV")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--examples", type=int, default=8)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(main())
