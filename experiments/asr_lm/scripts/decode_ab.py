#!/usr/bin/env python3
"""Decode one WAV with greedy, beam, and beam plus shallow-fusion LM."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

try:
    import sherpa_onnx
except ModuleNotFoundError:
    # `pip install --target experiments/asr_lm/vendor sherpa-onnx` keeps the
    # native experiment dependency away from the extension's runtime packages.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vendor"))
    import sherpa_onnx


TAIL_PADDING_SECONDS = 0.6
CHUNK_SAMPLES = 1600


def main() -> int:
    args = parse_args()
    audio, sample_rate = sf.read(args.audio, dtype="float32", always_2d=True)
    samples = audio.mean(axis=1)
    if sample_rate != 16000:
        raise SystemExit(f"Expected 16 kHz audio, got {sample_rate}. Convert it before this A/B run.")
    scales = args.lm_scale or [0.05, 0.1, 0.2, 0.35]
    variants = [("greedy", "greedy_search", "", 0.0), ("beam", "modified_beam_search", "", 0.0)]
    variants.extend((f"lm-{scale:g}", "modified_beam_search", str(args.lm), scale) for scale in scales)
    results = {}
    for name, method, lm, scale in variants:
        print(f"running {name} ...", flush=True)
        results[name] = decode(samples, args, method, lm, scale)
        print(f"  {results[name]['wall_seconds']:.1f}s, {results[name]['word_count']} words")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"output: {args.output}")
    return 0


def decode(samples: np.ndarray, args, method: str, lm: str, lm_scale: float) -> dict:
    recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=str(args.model_dir / "tokens.txt"),
        encoder=str(args.model_dir / "encoder.onnx"),
        decoder=str(args.model_dir / "decoder.onnx"),
        joiner=str(args.model_dir / "joiner.onnx"),
        num_threads=args.threads,
        enable_endpoint_detection=True,
        rule1_min_trailing_silence=2.4,
        rule2_min_trailing_silence=2.2,
        rule3_min_utterance_length=20.0,
        decoding_method=method,
        max_active_paths=args.max_active_paths,
        lm=lm,
        lm_scale=lm_scale,
        lm_shallow_fusion=True,
    )
    stream = recognizer.create_stream()
    segments: list[dict] = []
    started = time.perf_counter()
    for offset in range(0, len(samples), CHUNK_SAMPLES):
        stream.accept_waveform(16000, samples[offset : offset + CHUNK_SAMPLES])
        while recognizer.is_ready(stream):
            recognizer.decode_stream(stream)
        if recognizer.is_endpoint(stream):
            chunk_end = min(offset + CHUNK_SAMPLES, len(samples)) / 16000
            flush_segment(recognizer, stream, segments, chunk_end)
            recognizer.reset(stream)
    stream.accept_waveform(16000, np.zeros(int(16000 * TAIL_PADDING_SECONDS), dtype=np.float32))
    stream.input_finished()
    while recognizer.is_ready(stream):
        recognizer.decode_stream(stream)
    text = result_text(recognizer, stream)
    if text:
        segments.append({"at": len(samples) / 16000, "text": text})
    joined = " ".join(segment["text"] for segment in segments)
    return {
        "method": method,
        "lm": lm,
        "lm_scale": lm_scale,
        "wall_seconds": time.perf_counter() - started,
        "audio_seconds": len(samples) / 16000,
        "word_count": len(joined.split()),
        "segments": segments,
        "text": joined,
    }


def flush_segment(recognizer, stream, segments: list[dict], at: float) -> None:
    stream.accept_waveform(16000, np.zeros(int(16000 * TAIL_PADDING_SECONDS), dtype=np.float32))
    while recognizer.is_ready(stream):
        recognizer.decode_stream(stream)
    text = result_text(recognizer, stream)
    if text:
        segments.append({"at": at, "text": text})


def result_text(recognizer, stream) -> str:
    result = recognizer.get_result(stream)
    return (result if isinstance(result, str) else result.text).strip()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--lm", type=Path, required=True)
    parser.add_argument("--lm-scale", type=float, action="append", help="Repeatable; defaults to 0.05, 0.1, 0.2, 0.35")
    parser.add_argument("--max-active-paths", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("out/decode_ab.json"))
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(main())
