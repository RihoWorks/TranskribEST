"""Why does the recognizer go silent for ten seconds in the middle of speech?

Live captures of one Algorutm episode showed holes at the same audio positions on three
runs from the start: no partial and no segment for 5-20 s, with the hypothesis empty, the
audio not quiet and every frame delivered. Every hole began on a freshly reset stream, so
the suspects are the reset itself and the 0.6 s of digital silence the worker feeds before
it (finalizeStream in sherpa-asr.worker.js).

This replays one audio file through native sherpa-onnx with the shipped model, greedy
decoding and the worker's own endpoint handling, and reports where the recognizer stopped
producing new text. One variant per run:

    python asr_holes.py <wav> <variant> [--quiet-db 32]
    variants: shipped        - pad at the endpoint and at the pause reset (what ships)
              endpoint-nopad - pad only at the pause reset
              nopad          - never pad
              no-reset       - endpointing and the pause reset off entirely
              reset-stuck    - reset the stream when stuck
              fresh          - a new stream when stuck (what ships since 0.3.2)
              fresh-replay   - a new stream, fed the last STUCK_S of audio again
              fresh-replay-empty - the same, only when the stuck stream gave nothing

Kept to one thread and one process on purpose: this runs on the machine someone is using.
"""
import os
import sys
import time
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "experiments/asr_lm/vendor"))

MODEL = ROOT / "models/streaming-zipformer-et-en"
RATE = 16000
CHUNK = RATE // 10  # the offscreen posts roughly 100 ms frames
TAIL_PADDING_SECONDS = 0.6
GAP_REPORT_S = 4.0

# The worker's pause reset (sherpa-asr.worker.js); keep in step.
PAUSE_AFTER_S = 60
PAUSE_QUIET_MS = 600
PAUSE_SLICE = RATE // 100
PAUSE_HALF_LIFE_MS = 3000

VARIANTS = {
    "shipped": dict(endpoint=True, pad_endpoint=True, pause=True, pad_pause=True),
    "endpoint-nopad": dict(endpoint=True, pad_endpoint=False, pause=True, pad_pause=True),
    "nopad": dict(endpoint=True, pad_endpoint=False, pause=True, pad_pause=False),
    "no-reset": dict(endpoint=False, pad_endpoint=False, pause=False, pad_pause=False),
    # Overlapping speech knocks the decoder into emitting only blanks, and it does not come
    # back on its own: one hole ran 25 s, through 20 s of clean single-speaker audio. Blank
    # frames are what the endpoint rules count as silence, so endpoints fire and reset the
    # stream several times inside a hole without curing it. These two ask whether a reset is
    # simply the wrong tool: "reset-stuck" does what the endpoint already does, "fresh"
    # throws the stream away and builds a new one.
    "reset-stuck": dict(endpoint=True, pad_endpoint=True, pause=True, pad_pause=True, stuck="reset"),
    "fresh": dict(endpoint=True, pad_endpoint=True, pause=True, pad_pause=True, stuck="new"),
    # "fresh", and the new stream is fed the last STUCK_S of audio again: the stuck one gave
    # may have missed speech while the hole was being noticed. Always replaying can repeat
    # words the old stream already gave.
    "fresh-replay": dict(endpoint=True, pad_endpoint=True, pause=True, pad_pause=True, stuck="new", replay=True),
    # Replayed only when the stuck stream gave nothing at all. "Stuck" means no new text for
    # STUCK_S, not an empty hypothesis: words still in it come out at the switch, some of
    # them said inside the window a replay would hear again, and came out twice.
    "fresh-replay-empty": dict(
        endpoint=True, pad_endpoint=True, pause=True, pad_pause=True, stuck="new", replay="empty"
    ),
}

# Loud audio that has produced no new text for this long counts as stuck.
STUCK_S = 3.0


def recognizer(endpoint):
    import sherpa_onnx

    return sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=str(MODEL / "tokens.txt"),
        encoder=str(MODEL / "encoder.onnx"),
        decoder=str(MODEL / "decoder.onnx"),
        joiner=str(MODEL / "joiner.onnx"),
        num_threads=1,
        sample_rate=RATE,
        feature_dim=80,
        decoding_method="greedy_search",
        enable_endpoint_detection=endpoint,
        rule1_min_trailing_silence=2.4,
        rule2_min_trailing_silence=2.2,
        # The shipped worker disables rule 3; it was cutting the stream every 20 s.
        rule3_min_utterance_length=1e9,
    )


def text_of(rec, stream):
    result = rec.get_result(stream)
    return " ".join((result if isinstance(result, str) else result.text).split())


def replay(rec, audio, cfg, quiet_db):
    """Feed the file in 100 ms frames and note every moment new text appeared."""
    stream = rec.create_stream()
    decay = 0.5 ** (10 / PAUSE_HALF_LIFE_MS)
    factor = 10 ** (-quiet_db / 20)
    level = 0.0
    quiet_run = 0.0
    age = 0
    last_text = ""
    last_output_s = 0.0
    # Quiet audio since the last output. A gap that is mostly quiet is a pause between
    # sentences and not interesting; a gap with speech through it is the hole being hunted.
    gap_quiet_ms = 0.0
    last_stuck_s = -STUCK_S
    gaps = []
    segments = []
    counts = {"endpoints": 0, "pause_resets": 0, "stuck": 0}
    # The last STUCK_S of audio fed, for a replacement stream to hear again.
    recent = []
    # Every stuck switch: when, what the old stream gave, what the replay gave at once.
    stuck_log = []

    def report_gap(at_s):
        if at_s - last_output_s >= GAP_REPORT_S:
            gaps.append((last_output_s, at_s - last_output_s, gap_quiet_ms / 1000))

    def note_output(at_s):
        nonlocal last_output_s, gap_quiet_ms
        report_gap(at_s)
        last_output_s = at_s
        gap_quiet_ms = 0.0

    def finalize(at_s, pad):
        nonlocal last_text, age
        if pad:
            stream.accept_waveform(RATE, np.zeros(int(RATE * TAIL_PADDING_SECONDS), dtype=np.float32))
            while rec.is_ready(stream):
                rec.decode_stream(stream)
        text = text_of(rec, stream)
        rec.reset(stream)
        last_text = ""
        age = 0
        if text:
            segments.append((at_s, text))
            note_output(at_s)
        return text

    for start in range(0, len(audio), CHUNK):
        frame = audio[start:start + CHUNK]
        at_s = (start + len(frame)) / RATE
        stream.accept_waveform(RATE, frame)
        age += len(frame)
        recent.append(frame)
        while sum(len(each) for each in recent) - len(recent[0]) >= int(STUCK_S * RATE):
            recent.pop(0)

        quiet = True
        for s0 in range(0, len(frame), PAUSE_SLICE):
            slice_ = frame[s0:s0 + PAUSE_SLICE]
            rms = float(np.sqrt(np.mean(slice_ ** 2)))
            level = max(rms, level * decay)
            if rms > level * factor:
                quiet = False
            else:
                gap_quiet_ms += len(slice_) / RATE * 1000
        quiet_run = quiet_run + len(frame) / RATE * 1000 if quiet else 0.0

        while rec.is_ready(stream):
            rec.decode_stream(stream)

        text = text_of(rec, stream)
        if text and text != last_text:
            note_output(at_s)
        last_text = text

        if cfg["endpoint"] and rec.is_endpoint(stream):
            counts["endpoints"] += 1
            finalize(at_s, cfg["pad_endpoint"])
            continue

        if cfg["pause"] and age >= PAUSE_AFTER_S * RATE and quiet_run >= PAUSE_QUIET_MS:
            counts["pause_resets"] += 1
            finalize(at_s, cfg["pad_pause"])
            continue

        stalled = at_s - last_output_s
        if (
            cfg.get("stuck")
            and stalled >= STUCK_S
            and at_s - last_stuck_s >= STUCK_S
            and gap_quiet_ms < stalled * 1000 / 2
        ):
            counts["stuck"] += 1
            last_stuck_s = at_s
            done = finalize(at_s, True)
            replayed = None
            if cfg["stuck"] == "new":
                # Everything the stream carries goes with it, not just the decoder's result.
                stream = rec.create_stream()
                if cfg.get("replay") is True or (cfg.get("replay") == "empty" and not done):
                    stream.accept_waveform(RATE, np.concatenate(recent))
                    while rec.is_ready(stream):
                        rec.decode_stream(stream)
                    replayed = text_of(rec, stream)
            stuck_log.append((at_s, done, replayed))

    # If the final flush gave no text, the open gap still runs to the end of the file.
    end_s = len(audio) / RATE
    if not finalize(end_s, True):
        report_gap(end_s)
    return gaps, segments, counts, stuck_log


def clock(seconds):
    return "%02d:%02d" % (int(seconds) // 60, int(seconds) % 60)


def main():
    if len(sys.argv) < 3 or sys.argv[2] not in VARIANTS:
        print(__doc__)
        return 1
    wav = Path(sys.argv[1])
    name = sys.argv[2]
    quiet_db = 32.0
    if "--quiet-db" in sys.argv:
        quiet_db = float(sys.argv[sys.argv.index("--quiet-db") + 1])

    try:
        import psutil

        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass

    import soundfile as sf

    audio, rate = sf.read(str(wav), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    assert rate == RATE, f"expected {RATE} Hz, got {rate}"

    started = time.time()
    rec = recognizer(VARIANTS[name]["endpoint"])
    gaps, segments, counts, stuck_log = replay(rec, audio, VARIANTS[name], quiet_db)
    took = time.time() - started

    print(f"variant {name}  audio {clock(len(audio) / RATE)}  took {took:.0f}s")
    print(
        f"endpoints {counts['endpoints']}  pause resets {counts['pause_resets']}"
        f"  stuck {counts['stuck']}  segments {len(segments)}"
    )
    words = sum(len(text.split()) for _, text in segments)
    print(f"words {words}")
    # A gap that is nearly all quiet is a pause between sentences, which every recording is
    # full of. A hole is a gap the speech ran straight through.
    holes = [g for g in gaps if g[2] < g[1] / 2]
    print(f"gaps over {GAP_REPORT_S:.0f}s with no new text: {len(gaps)}, of them holes (under half quiet): {len(holes)}")
    for at, length, quiet in gaps:
        mark = "HOLE" if quiet < length / 2 else "pause"
        print(f"  {clock(at)}  {length:5.1f}s  quiet {quiet:5.1f}s  {mark}")

    out = wav.with_name(f"{wav.stem}.{name}.txt")
    with open(out, "w", encoding="utf8") as f:
        for at, text in segments:
            f.write(f"[{clock(at)}.{int(at * 10) % 10}] {text}\n")
    print(f"transcript -> {out}")
    if stuck_log:
        log = wav.with_name(f"{wav.stem}.{name}.stuck.txt")
        with open(log, "w", encoding="utf8") as f:
            for at, done, replayed in stuck_log:
                again = "-" if replayed is None else repr(replayed)
                f.write(f"[{clock(at)}.{int(at * 10) % 10}] gave {done!r}  replay {again}\n")
        print(f"stuck switches -> {log}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
