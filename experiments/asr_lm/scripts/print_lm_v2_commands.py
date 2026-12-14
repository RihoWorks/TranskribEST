#!/usr/bin/env python3
"""Print copy-paste commands for the ASR LM v2 workflow."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[3]
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    output_dir = resolve_path(config.get("output_dir", "experiments/asr_lm/out/lm_v2"), repo_root)
    tokens = resolve_path(config["tokens"], repo_root)
    corpus_dir = output_dir / "corpus"
    model_dir = output_dir / "model"
    onnx_path = model_dir / "with-state.onnx"
    model_source = resolve_path(args.model_dir, repo_root)

    commands = [
        [
            "python",
            "experiments/asr_lm/scripts/build_lm_corpus_v2.py",
            "--config",
            str(args.config),
        ],
        [
            "python",
            "experiments/asr_lm/scripts/train_rnn_lm.py",
            "--train",
            str(corpus_dir / "train.jsonl"),
            "--valid",
            str(corpus_dir / "valid.jsonl"),
            "--tokens",
            str(tokens),
            "--output-dir",
            str(model_dir),
            "--device",
            args.device,
            "--epochs",
            str(args.epochs),
        ],
        [
            "python",
            "experiments/asr_lm/scripts/export_onnx.py",
            "--checkpoint",
            str(model_dir / "best.pt"),
            "--output",
            str(onnx_path),
        ],
    ]
    if args.audio:
        commands.append(
            [
                "python",
                "experiments/asr_lm/scripts/decode_ab.py",
                str(args.audio),
                "--model-dir",
                str(model_source),
                "--lm",
                str(onnx_path),
                "--lm-scale",
                "0.005",
                "--lm-scale",
                "0.01",
                "--lm-scale",
                "0.02",
                "--output",
                str(output_dir / "decode_ab.json"),
            ]
        )
    if args.reference:
        commands.append(
            [
                "python",
                "experiments/asr_lm/scripts/score_ab.py",
                "--runs",
                str(output_dir / "decode_ab.json"),
                "--reference",
                str(args.reference),
                "--output",
                str(output_dir / "scores.json"),
            ]
        )
    for index, command in enumerate(commands, 1):
        print(f"{index}. {shell_join(command)}")
    return 0


def resolve_path(raw: str | Path, repo_root: Path) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else repo_root / path


def shell_join(command: list[str]) -> str:
    return " ".join(quote(str(value)) for value in command)


def quote(value: str) -> str:
    if not value or any(character.isspace() for character in value):
        return '"' + value.replace('"', '\\"') + '"'
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model-dir", default="models/streaming-zipformer-et-en")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--audio", type=Path, help="Optional 16 kHz mono WAV for A/B decode command.")
    parser.add_argument("--reference", type=Path, help="Optional TXT/JSON/JSONL reference for score command.")
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(main())
