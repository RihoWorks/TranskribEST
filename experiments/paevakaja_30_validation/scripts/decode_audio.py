"""FLAC (or anything soundfile reads) -> raw little-endian float32, 16 kHz mono.

The pool harness needs exactly what the extension gets from a tab: one channel at
TARGET_SAMPLE_RATE. The standardized_audio set is already 16 kHz mono, so this is
usually a format change and nothing else; the resample path is here for the files
that are not.

    python decode_audio.py in.flac out.f32
"""
import os
import sys

import numpy as np
import soundfile as sf

TARGET_RATE = 16000


def decode(src: str, dst: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    audio, rate = sf.read(src, dtype="float32", always_2d=True)
    # Mean, not channel 0: a stereo broadcast can carry one speaker louder on one side,
    # and dropping a channel would quietly change who the embedder hears.
    mono = audio.mean(axis=1)
    if rate != TARGET_RATE:
        import librosa

        mono = librosa.resample(mono, orig_sr=rate, target_sr=TARGET_RATE)
    mono.astype("<f4").tofile(dst)
    print(f"{len(mono) / TARGET_RATE:.1f}s -> {dst}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    decode(sys.argv[1], sys.argv[2])
