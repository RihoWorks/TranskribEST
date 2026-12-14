"""Can ECAPA tell who spoke from under 1.5 s of speech, if it only has to choose among the
people in this recording?

MIN_AUDIO_SECONDS denies an embedding to anything under 1.5 s. A measurement from August
(TUNING.md, "ECAPA is not unusable below MIN_AUDIO_SECONDS") said the ranking survives far
below that - 95.5% right speaker of four on 0.6 s crops - but it was four speakers from two
recordings and its script is lost. This repeats it on the thirty annotated episodes, and
adds the case that actually matters: a real short interjection inside someone else's turn.

Two measurements, both closed-set within one episode:

  crops         fixed-length crops from the middle of long annotated turns, scored against
                each person's centroid built from their OTHER turns (disjoint audio).
  interjections real annotated turns under 1.5 s whose previous turn is someone else,
                scored two ways: among everyone, and against just the surrounding speaker.

Features follow src/workers/fbank.ts (torchaudio kaldi fbank defaults, 80 mel, no dither,
per-utterance CMN) and the model is the shipped ECAPA ONNX. One thread, one process, low
priority - this runs on a machine someone is using.

    python short_embedding_id.py
"""
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_var] = "1"

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MODEL = ROOT / "public/models/ecapa/voxceleb_ECAPA512_LM.onnx"
BLOCKS = HERE.parent / "reference/blind_validation_30_annotation_blocks.csv"
OUT = HERE.parent / "out/short_embedding_id.txt"
RATE = 16000

CROPS = (0.4, 0.6, 0.8, 1.0, 1.5, 3.0)
TEST_TURN_MIN = 3.4  # a turn long enough to cut the longest crop from its middle
CENTROID_TURN_MIN = 2.0
CENTROID_MAX_SECONDS = 8.0  # MAX_AUDIO_SECONDS in the worker
INTERJECTION_MAX = 1.5
INTERJECTION_MIN = 0.25
INTERJECTION_BUCKETS = ((0.25, 0.5), (0.5, 0.8), (0.8, 1.5))
UNJUDGED = {"ignore", "unknown", ""}


def low_priority():
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
    else:
        os.nice(10)


class Embedder:
    def __init__(self):
        import onnxruntime as ort
        import torch

        torch.set_num_threads(1)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(MODEL), options, providers=["CPUExecutionProvider"])
        self.torch = torch

    def __call__(self, audio):
        from torchaudio.compliance import kaldi

        wave = self.torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))[None, :]
        feats = kaldi.fbank(wave, num_mel_bins=80, frame_length=25, frame_shift=10, dither=0.0, sample_frequency=RATE)
        feats = feats - feats.mean(dim=0, keepdim=True)
        emb = self.session.run(None, {"feats": feats.numpy()[None, :, :].astype(np.float32)})[0][0]
        return emb / max(np.linalg.norm(emb), 1e-9)


def load_blocks():
    by_show = defaultdict(list)
    paths = {}
    with open(BLOCKS, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f, delimiter=";"):
            by_show[row["show_id"]].append(
                {"s": float(row["start_seconds"]), "e": float(row["end_seconds"]), "p": row["reference_person"].strip()}
            )
            paths[row["show_id"]] = row["audio_path"]
    return {show: sorted(blocks, key=lambda b: b["s"]) for show, blocks in by_show.items()}, paths


def cut(audio, start, end):
    return audio[int(start * RATE):int(end * RATE)]


def middle(block, length):
    mid = (block["s"] + block["e"]) / 2
    return mid - length / 2, mid + length / 2


def episode(show, blocks, path, embed):
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    assert rate == RATE, f"{show}: {rate} Hz"
    judged = [b for b in blocks if b["p"] not in UNJUDGED]

    # One embedding per centroid-grade turn, so a centroid can leave any one turn out.
    turn_emb = {}
    for index, block in enumerate(judged):
        if block["e"] - block["s"] >= CENTROID_TURN_MIN:
            start = block["s"]
            end = min(block["e"], start + CENTROID_MAX_SECONDS)
            turn_emb[index] = embed(cut(audio, start, end))

    def centroids(excluding):
        sums = defaultdict(lambda: np.zeros(192, dtype=np.float64))
        counts = defaultdict(int)
        for index, emb in turn_emb.items():
            if index in excluding:
                continue
            person = judged[index]["p"]
            sums[person] += emb
            counts[person] += 1
        return {p: (v / np.linalg.norm(v)) for p, v in sums.items() if counts[p] > 0 and np.linalg.norm(v) > 0}

    crop_rows = []
    for index, block in enumerate(judged):
        if block["e"] - block["s"] < TEST_TURN_MIN:
            continue
        cents = centroids({index})
        person = block["p"]
        if person not in cents or len(cents) < 2:
            continue
        for length in CROPS:
            start, end = middle(block, length)
            emb = embed(cut(audio, start, end))
            sims = {p: float(emb @ c) for p, c in cents.items()}
            own = sims[person]
            other = max(v for p, v in sims.items() if p != person)
            crop_rows.append((length, own > other, own, other, len(cents)))

    inter_rows = []
    for index, block in enumerate(judged):
        length = block["e"] - block["s"]
        if not (INTERJECTION_MIN <= length < INTERJECTION_MAX) or index == 0:
            continue
        before = judged[index - 1]
        # Inside someone else's turn: the annotated turn right before is another person and
        # ends where this one starts, give or take a breath.
        if before["p"] == block["p"] or block["s"] - before["e"] > 1.0:
            continue
        cents = centroids({index})
        person, around = block["p"], before["p"]
        if person not in cents or around not in cents:
            continue
        emb = embed(cut(audio, block["s"], block["e"]))
        sims = {p: float(emb @ c) for p, c in cents.items()}
        best = max(sims, key=sims.get)
        inter_rows.append((length, best == person, sims[person] > sims[around], sims[person], sims[around], len(cents)))
    return crop_rows, inter_rows


def main():
    low_priority()
    blocks, paths = load_blocks()
    embed = Embedder()
    crops, inters = [], []
    for number, show in enumerate(sorted(blocks), 1):
        c, i = episode(show, blocks[show], paths[show], embed)
        crops += c
        inters += i
        print(f"[{number:2d}/30] {show:<44} crops {len(c):4d}  interjections {len(i):3d}", flush=True)

    lines = []
    lines.append(f"\nCROPS from the middle of long turns, closed set within the episode ({len(crops) // len(CROPS)} turns)")
    lines.append(f"candidates per decision: median {np.median([r[4] for r in crops]):.0f}, "
                 f"range {min(r[4] for r in crops)}-{max(r[4] for r in crops)}")
    lines.append("crop     right speaker   cos own   cos best other")
    for length in CROPS:
        rows = [r for r in crops if r[0] == length]
        lines.append(f"{length:4.1f} s   {100 * np.mean([r[1] for r in rows]):11.1f}%   "
                     f"{np.median([r[2] for r in rows]):7.3f}   {np.median([r[3] for r in rows]):14.3f}")

    lines.append(f"\nREAL INTERJECTIONS: annotated turns under {INTERJECTION_MAX} s right after someone else ({len(inters)})")
    lines.append("length        n   right among all   right vs surrounding speaker   cos own   cos surrounding")
    for lo, hi in INTERJECTION_BUCKETS:
        rows = [r for r in inters if lo <= r[0] < hi]
        if not rows:
            continue
        lines.append(f"{lo:.2f}-{hi:.2f} s {len(rows):5d}   {100 * np.mean([r[1] for r in rows]):14.1f}%   "
                     f"{100 * np.mean([r[2] for r in rows]):27.1f}%   {np.median([r[3] for r in rows]):7.3f}   "
                     f"{np.median([r[4] for r in rows]):15.3f}")
    rows = inters
    if rows:
        lines.append(f"all          {len(rows):5d}   {100 * np.mean([r[1] for r in rows]):14.1f}%   "
                     f"{100 * np.mean([r[2] for r in rows]):27.1f}%   {np.median([r[3] for r in rows]):7.3f}   "
                     f"{np.median([r[4] for r in rows]):15.3f}")

    text = "\n".join(lines)
    print(text)
    OUT.write_text(text.lstrip() + "\n", encoding="utf8")
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    sys.exit(main())
