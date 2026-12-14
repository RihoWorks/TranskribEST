"""Do stream resets cut words in half?

At every endpoint the worker feeds 0.6 s of silence, reads the result and resets the stream
(finalizeStream in sherpa-asr.worker.js). A reset inside a word ends the word early and
starts its remainder as a new one. TalTech's own server decodes with endpointing off.

This replays the thirty episodes through native sherpa-onnx with the shipped model and
greedy decoding, the worker's endpoint handling, and one of three endpoint settings, and
writes export-shaped JSON with one line per stream segment - so split_words.py counts the
splits that sit exactly on a reset as "across lines".

    python endpoint_splits.py <variant> [--limit N]
    variants: shipped (rules 2.4 / 2.2 / 20 s), no-rule3, off,
              pause-<dB>: no-rule3 plus the worker's quiet-audio pause reset at that
              threshold, armed after PAUSE_STRESS_AFTER_S and without the VAD's pause -
              a stress test that resets far more often than the worker would.
              padpause-<dB>: the same, but padded like an endpoint.
"""
import csv, json, sys, time
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "experiments/asr_lm/vendor"))
import sherpa_onnx  # noqa: E402

MODEL = ROOT / "models/streaming-zipformer-et-en"
OUT = HERE.parent / "out/endpoint_splits"
RATE = 16000
CHUNK = RATE // 10  # the offscreen posts roughly 100 ms frames
TAIL_PADDING_SECONDS = 0.6

# The worker's pause reset (sherpa-asr.worker.js, trackQuiet); keep in step.
PAUSE_QUIET_MS = 600
PAUSE_SLICE = RATE // 100
PAUSE_HALF_LIFE_MS = 3000
PAUSE_STRESS_AFTER_S = 10

VARIANTS = {
    "shipped": dict(enable_endpoint_detection=True, rule3_min_utterance_length=20.0),
    "no-rule3": dict(enable_endpoint_detection=True, rule3_min_utterance_length=1e9),
    "off": dict(enable_endpoint_detection=False, rule3_min_utterance_length=20.0),
}


def recognizer(variant):
    if variant.startswith(("pause-", "padpause-")):
        variant = "no-rule3"
    return sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=str(MODEL / "tokens.txt"),
        encoder=str(MODEL / "encoder.onnx"),
        decoder=str(MODEL / "decoder.onnx"),
        joiner=str(MODEL / "joiner.onnx"),
        num_threads=2,
        sample_rate=RATE,
        feature_dim=80,
        decoding_method="greedy_search",
        rule1_min_trailing_silence=2.4,
        rule2_min_trailing_silence=2.2,
        **VARIANTS[variant],
    )


def text_of(rec, stream):
    result = rec.get_result(stream)
    return " ".join((result if isinstance(result, str) else result.text).split())


def transcribe(rec, audio, quiet_db=None, pad_pause=False):
    stream = rec.create_stream()
    segments = []
    state = {"age": 0, "quiet": 0.0, "level": 0.0, "pause_resets": 0}
    decay = 0.5 ** (10 / PAUSE_HALF_LIFE_MS)
    factor = 10 ** (-(quiet_db or 0) / 20)

    def finalize(pad=True):
        if pad:
            stream.accept_waveform(RATE, np.zeros(int(RATE * TAIL_PADDING_SECONDS), dtype=np.float32))
            while rec.is_ready(stream):
                rec.decode_stream(stream)
        text = text_of(rec, stream)
        if text:
            segments.append(text)
        rec.reset(stream)
        state["age"] = 0

    for start in range(0, len(audio), CHUNK):
        frame = audio[start:start + CHUNK]
        stream.accept_waveform(RATE, frame)
        state["age"] += len(frame)
        if quiet_db is not None:
            quiet = True
            for s0 in range(0, len(frame), PAUSE_SLICE):
                rms = float(np.sqrt(np.mean(frame[s0:s0 + PAUSE_SLICE] ** 2)))
                state["level"] = max(rms, state["level"] * decay)
                if rms > state["level"] * factor:
                    quiet = False
            state["quiet"] = state["quiet"] + len(frame) / RATE * 1000 if quiet else 0.0
        while rec.is_ready(stream):
            rec.decode_stream(stream)
        if rec.is_endpoint(stream):
            finalize()
        elif quiet_db is not None and state["age"] >= PAUSE_STRESS_AFTER_S * RATE and state["quiet"] >= PAUSE_QUIET_MS:
            state["pause_resets"] += 1
            finalize(pad=pad_pause)
    finalize()
    return segments, state["pause_resets"]


def episodes():
    seen = {}
    with open(HERE.parent / "out/reference_30.csv", encoding="utf8") as f:
        for row in csv.DictReader(f):
            seen.setdefault(row["show_id"], row["audio_path"])
    have = {p.stem for p in (HERE.parent / "out/err_transcripts").glob("*.jsonl")}
    return [(show, path) for show, path in seen.items() if show in have]


def main():
    variant = sys.argv[1]
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    rec = recognizer(variant)
    out = OUT / variant
    out.mkdir(parents=True, exist_ok=True)
    for show, path in episodes()[:limit]:
        target = out / f"{show}.json"
        if target.exists():
            continue
        audio, rate = sf.read(path, dtype="float32", always_2d=True)
        audio = audio.mean(axis=1)
        assert rate == RATE, f"{path}: {rate} Hz"
        began = time.time()
        quiet_db = float(variant.split("-")[1]) if variant.startswith(("pause-", "padpause-")) else None
        segments, pause_resets = transcribe(rec, audio, quiet_db, variant.startswith("padpause-"))
        target.write_text(json.dumps({"lines": [{"text": s} for s in segments]}, ensure_ascii=False), encoding="utf8")
        print(f"{variant} {show}: {len(segments)} segments, {pause_resets} pause resets, {len(audio) / RATE / 60:.1f} min in {time.time() - began:.0f} s", flush=True)


if __name__ == "__main__":
    main()
