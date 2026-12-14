"""Compare the VAD's measured speech regions against the line spans the pipeline ships.

Both are scored the same way against the manual reference: how much reference speech is
covered (recall), and how much predicted speech falls outside it (false alarm). Answers
one question only - are VAD boundaries a better timing spine than the current estimate -
before anything is rebuilt on them.

    python compare_vad_regions.py --exports-dir <dir> --ref <annotation_blocks.csv>
"""
import argparse
import csv
import json
from pathlib import Path


def load_reference(path: Path) -> dict[str, list[tuple[float, float]]]:
    out: dict[str, list[tuple[float, float]]] = {}
    with path.open(encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle, delimiter=";"):
            if row.get("reference_person") in ("ignore", "", None):
                continue
            out.setdefault(row["show_id"], []).append(
                (float(row["start_seconds"]), float(row["end_seconds"]))
            )
    return {k: merge(v) for k, v in out.items()}


def merge(spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Union of possibly overlapping spans, so coverage is never double counted."""
    out: list[tuple[float, float]] = []
    for start, end in sorted(spans):
        if end <= start:
            continue
        if out and start <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], end))
        else:
            out.append((start, end))
    return out


def total(spans: list[tuple[float, float]]) -> float:
    return sum(end - start for start, end in spans)


def intersect(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> float:
    i = j = 0
    acc = 0.0
    while i < len(a) and j < len(b):
        start, end = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if end > start:
            acc += end - start
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return acc


def score(name: str, pred: list[tuple[float, float]], ref: list[tuple[float, float]]) -> str:
    pred = merge(pred)
    covered = intersect(pred, ref)
    ref_s, pred_s = total(ref), total(pred)
    miss = (ref_s - covered) / ref_s * 100 if ref_s else 0.0
    fa = (pred_s - covered) / ref_s * 100 if ref_s else 0.0
    return "  %-14s %5d spans %8.1fs  MISS %5.1f%%  FA %5.1f%%" % (name, len(pred), pred_s, miss, fa)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exports-dir", type=Path, required=True)
    parser.add_argument("--ref", type=Path, required=True)
    args = parser.parse_args()

    reference = load_reference(args.ref)
    for path in sorted(args.exports_dir.glob("*.json")):
        ref = reference.get(path.stem)
        if not ref:
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        lines = []
        for line in data.get("lines", []):
            start = line.get("atMs")
            if start is None:
                start = line.get("startMs")
            end = line.get("endMs")
            if start is not None and end is not None and end > start:
                lines.append((start / 1000, end / 1000))
        regions = [
            (r["startMs"] / 1000, r["endMs"] / 1000)
            for r in data.get("diagnostics", {}).get("vadRegions", [])
            if r["endMs"] > r["startMs"]
        ]
        print(f"{path.stem}   reference {total(ref):.1f}s in {len(ref)} spans")
        print(score("lines", lines, ref))
        if regions:
            print(score("vad regions", regions, ref))
        else:
            print("  vad regions    (none in this export - captured before step 1)")
        print()


if __name__ == "__main__":
    main()
