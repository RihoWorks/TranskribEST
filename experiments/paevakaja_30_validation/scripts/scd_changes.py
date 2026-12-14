"""How well does TalTech's speaker change detector find the changes in our thirty episodes?

The detector (alumae/online_speaker_change_detector, exported to public/models/scd/) was
tried in the pipeline on 2026-08-02 and parked; its own paper reports F1 0.86 on Estonian
broadcast. Before it is used again, this measures it on the hand annotation - split by how
long the turns on either side of the change are, because the case it would be wanted for
is the short one: a name, a "jah", a one-line question.

Reference change: two consecutive annotated blocks with different people, neither of them
`ignore` or `unknown`, stamped at the start of the second (the convention the paper found
best). Hypothesis: the model's probability over a threshold, adjacent frames collapsed.
Features and stepping follow scripts/verify_scd_onnx.py on the scd-speaker-change branch.

    python scd_changes.py
"""
import os

# Never take the machine: one thread per library per process, a few processes, low
# priority. Set before numpy is imported, or its BLAS has already started its pool.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_var] = "1"
WORKERS = 4

import csv, json, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MODEL_DIR = ROOT / "public/models/scd"
BLOCKS = HERE.parent / "reference/blind_validation_30_annotation_blocks.csv"
THRESHOLDS = (0.3, 0.5, 0.7)
COLLARS = (0.25, 0.5)
MIN_GAP = 0.25
# Shorter of the two turns around a change, in seconds.
BUCKETS = ((0, 1), (1, 3), (3, 10), (10, 1e9))


def features(audio, meta):
    import librosa

    cfg = meta["mel"]
    mel = librosa.feature.melspectrogram(
        y=audio, sr=meta["sampleRate"], center=False, n_fft=cfg["nFft"], hop_length=cfg["hopLength"],
        fmin=cfg["fMin"], fmax=cfg["fMax"], n_mels=meta["numFbanks"],
    )
    mel = np.log(np.clip(mel, cfg["logEpsilon"], None)).astype(np.float64)
    # Causal sliding-window CMN over the last cmnWindow frames, current one included.
    window = cfg["cmnWindow"]
    cum = np.cumsum(mel, axis=1)
    t = np.arange(mel.shape[1])
    low = np.maximum(0, t - window + 1)
    before = np.where(low > 0, cum[:, np.maximum(low - 1, 0)], 0.0)
    return (mel - (cum - before) / (t - low + 1)).astype(np.float32)


def probabilities(feats, meta):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(MODEL_DIR / "scd.onnx"), options, providers=["CPUExecutionProvider"])
    fov, period = meta["encoderFov"], meta["detectionPeriod"]
    h = np.zeros((meta["lstmNumLayers"], 1, meta["lstmHiddenSize"]), dtype=np.float32)
    c = np.zeros_like(h)
    discard = (meta["labelDelay"] - fov // 2) // period
    out = []
    for i in range((feats.shape[1] - fov) // period + 1):
        prob, h, c = session.run(None, {"mel": feats[None, :, i * period:i * period + fov], "h0": h, "c0": c})
        if i >= discard:
            out.append(float(prob[0, 1]))
    probs = np.asarray(out)
    return np.arange(len(probs)) * period / 100.0, probs


def peaks(times, probs, threshold):
    hits = times[probs > threshold]
    return [t for i, t in enumerate(hits) if i == 0 or t - hits[i - 1] > MIN_GAP]


def reference(blocks):
    """(time, shorter adjacent turn) for every judgeable change, plus the judgeable spans."""
    changes = []
    for a, b in zip(blocks, blocks[1:]):
        if a["p"] in ("ignore", "unknown", "") or b["p"] in ("ignore", "unknown", ""):
            continue
        if a["p"] != b["p"]:
            changes.append((b["s"], min(a["e"] - a["s"], b["e"] - b["s"])))
    return changes


def low_priority():
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)  # below normal
    else:
        os.nice(10)


def episode(args):
    show, path, blocks = args
    import soundfile as sf

    meta = json.loads((MODEL_DIR / "scd.json").read_text(encoding="utf8"))
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    assert rate == meta["sampleRate"]
    times, probs = probabilities(features(audio, meta), meta)
    # A hypothesis inside an ignore/unknown stretch cannot be judged either way.
    unjudged = [(b["s"], b["e"]) for b in blocks if b["p"] in ("ignore", "unknown", "")]
    hyps = {thr: [t for t in peaks(times, probs, thr) if not any(s <= t <= e for s, e in unjudged)] for thr in THRESHOLDS}
    return show, reference(blocks), hyps


def match(hyp, ref, collar):
    """Greedy one-to-one inside the collar. Returns the matched reference indices."""
    used = set()
    for t in hyp:
        near = [i for i, (r, _) in enumerate(ref) if abs(r - t) <= collar and i not in used]
        if near:
            used.add(min(near, key=lambda i: abs(ref[i][0] - t)))
    return used


def main():
    by_show = defaultdict(list)
    paths = {}
    with open(BLOCKS, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f, delimiter=";"):
            by_show[row["show_id"]].append({"s": float(row["start_seconds"]), "e": float(row["end_seconds"]), "p": row["reference_person"].strip()})
            paths[row["show_id"]] = row["audio_path"]
    jobs = [(show, paths[show], sorted(blocks, key=lambda b: b["s"])) for show, blocks in by_show.items()]
    low_priority()
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=low_priority) as pool:
        results = list(pool.map(episode, jobs))

    all_ref = sum(len(r) for _, r, _ in results)
    print(f"{len(results)} episodes, {all_ref} reference changes\n")
    print("threshold  collar  hyp     P      R      F1")
    for thr in THRESHOLDS:
        for collar in COLLARS:
            tp = hyp_n = 0
            for _, ref, hyps in results:
                tp += len(match(hyps[thr], ref, collar))
                hyp_n += len(hyps[thr])
            p, r = tp / max(1, hyp_n), tp / max(1, all_ref)
            print(f"{thr:9} {collar:7} {hyp_n:5} {p:6.3f} {r:6.3f} {2 * p * r / max(1e-9, p + r):6.3f}")

    print("\nrecall by the shorter turn around the change, threshold 0.5")
    print("shorter turn   changes   collar 0.25   collar 0.5")
    for lo, hi in BUCKETS:
        row = []
        n = 0
        for collar in COLLARS:
            hit = total = 0
            for _, ref, hyps in results:
                found = match(hyps[0.5], ref, collar)
                for i, (_, short) in enumerate(ref):
                    if lo <= short < hi:
                        total += 1
                        hit += i in found
            row.append(hit / max(1, total))
            n = total
        label = f"{lo}-{hi} s" if hi < 1e9 else f"{lo}+ s"
        print(f"{label:14} {n:8} {row[0]:12.3f} {row[1]:12.3f}")


if __name__ == "__main__":
    sys.exit(main())
