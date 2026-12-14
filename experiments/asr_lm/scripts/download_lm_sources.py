#!/usr/bin/env python3
"""Prepare local source data for the next ASR shallow-fusion LM.

This script does not train a model. It creates a held-out-safe Paevakaja source
set and writes the LM-v2 config that build_lm_corpus_v2.py consumes.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[3]
# The annotation project lives outside this repo.
DEFAULT_SOURCE_ROOT = os.environ.get("PAEVAKAJA_SOURCE_ROOT")
DEFAULT_SAMPLE_MANIFEST = Path("projects/paevakaja_1000/data/manifests/sample_1000.jsonl")
DEFAULT_HELDOUT = Path("experiments/paevakaja_30_validation/out/err_transcripts")
DEFAULT_OUTPUT = Path("experiments/asr_lm/out/lm_v2_sources")
DEFAULT_TOKENS = Path("models/streaming-zipformer-et-en/tokens.txt")


def main() -> int:
    args = parse_args()
    source_root = args.source_root
    sample_manifest = resolve_source_path(source_root, args.sample_manifest)
    heldout_path = resolve_repo_path(args.heldout_path)
    output_dir = resolve_repo_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    eligible_manifest = audit_synopses(
        sample_manifest=sample_manifest,
        heldout_path=heldout_path,
        output_dir=output_dir / "paevakaja_1000_synopses",
        tokens=resolve_repo_path(args.tokens),
    )
    fetch_manifest = eligible_manifest
    if args.max_episodes:
        fetch_manifest = limit_manifest(eligible_manifest, output_dir / f"fetch_first_{args.max_episodes}.jsonl", args.max_episodes)

    if not args.no_fetch:
        fetch_err_transcripts(fetch_manifest, output_dir, args.sleep, args.force)

    config_path = write_lm_config(
        output_dir=output_dir,
        tokens=resolve_repo_path(args.tokens),
        heldout_path=heldout_path,
        include_synopses=not args.no_synopses,
    )
    print(f"\nLM source setup ready")
    print(f"  eligible manifest: {eligible_manifest}")
    print(f"  transcripts:       {output_dir / 'err_transcripts'}")
    print(f"  lm config:         {config_path}")
    print("\nNext:")
    print(f"  python experiments/asr_lm/scripts/build_lm_corpus_v2.py --config {config_path}")
    return 0


def audit_synopses(sample_manifest: Path, heldout_path: Path, output_dir: Path, tokens: Path) -> Path:
    command = [
        sys.executable,
        str(Path(__file__).with_name("audit_corpus.py")),
        "--source",
        str(sample_manifest),
        "--name",
        "paevakaja_1000_synopses",
        "--text-key",
        "synopsis",
        "--id-key",
        "slug",
        "--tokens",
        str(tokens),
        "--exclude-path",
        str(heldout_path),
        "--source-kind",
        "weak_metadata",
        "--license-status",
        "local_research_only",
        "--output-dir",
        str(output_dir),
    ]
    run(command)
    return output_dir / "eligible.jsonl"


def fetch_err_transcripts(manifest: Path, output_dir: Path, sleep: float, force: bool) -> None:
    command = [
        sys.executable,
        str(REPO_ROOT / "experiments/paevakaja_30_validation/scripts/fetch_err_transcripts.py"),
        "--sample-manifest",
        str(manifest),
        "--output-dir",
        str(output_dir),
        "--sleep",
        str(sleep),
    ]
    if force:
        command.append("--force")
    run(command)


def limit_manifest(source: Path, target: Path, limit: int) -> Path:
    count = 0
    with source.open("r", encoding="utf-8-sig") as src, target.open("w", encoding="utf-8", newline="\n") as dst:
        for line in src:
            if not line.strip():
                continue
            dst.write(line)
            count += 1
            if count >= limit:
                break
    print(f"limited fetch manifest: {target} ({count} episodes)")
    return target


def write_lm_config(output_dir: Path, tokens: Path, heldout_path: Path, include_synopses: bool) -> Path:
    sources: list[dict[str, Any]] = [
        {
            "name": "paevakaja_err_silver_train",
            "path": str(output_dir / "err_transcripts"),
            "text_keys": ["content", "text", "transcript"],
            "id_keys": ["show_id", "slug", "id"],
            "group_files": True,
            "source_kind": "silver_transcript",
            "license_status": "local_research_only",
        }
    ]
    if include_synopses:
        sources.append(
            {
                "name": "paevakaja_1000_synopses",
                "path": str(output_dir / "paevakaja_1000_synopses" / "eligible.jsonl"),
                "text_keys": ["text"],
                "id_keys": ["id"],
                "group_files": False,
                "source_kind": "weak_metadata",
                "license_status": "local_research_only",
            }
        )

    config = {
        "tokens": str(tokens),
        "output_dir": str(REPO_ROOT / "experiments/asr_lm/out/lm_v2"),
        "validation_percent": 5,
        "max_tokens": 128,
        "verbalize_numbers": False,
        "exclude_paths": [str(heldout_path)],
        "sources": sources,
    }
    path = output_dir / "lm_v2_config.json"
    path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def run(command: list[str]) -> None:
    print("run:", shell_join(command))
    subprocess.run(command, check=True)


def resolve_repo_path(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def resolve_source_path(source_root: Path, path: Path) -> Path:
    return path if path.is_absolute() else source_root / path


def shell_join(command: list[str]) -> str:
    return " ".join(quote(str(value)) for value in command)


def quote(value: str) -> str:
    if not value or any(character.isspace() for character in value):
        return '"' + value.replace('"', '\\"') + '"'
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root", type=Path, default=DEFAULT_SOURCE_ROOT, required=DEFAULT_SOURCE_ROOT is None
    )
    parser.add_argument("--sample-manifest", type=Path, default=DEFAULT_SAMPLE_MANIFEST)
    parser.add_argument("--heldout-path", type=Path, default=DEFAULT_HELDOUT)
    parser.add_argument("--tokens", type=Path, default=DEFAULT_TOKENS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-episodes", type=int, help="Smoke run: fetch only the first N eligible episodes.")
    parser.add_argument("--sleep", type=float, default=0.4)
    parser.add_argument("--force", action="store_true", help="Refetch cached ERR transcript JSONL files.")
    parser.add_argument("--no-fetch", action="store_true", help="Only audit and write config; do not call ERR.")
    parser.add_argument("--no-synopses", action="store_true", help="Do not include weak Paevakaja synopses in the LM config.")
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(main())
