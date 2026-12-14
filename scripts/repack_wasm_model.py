"""Swap model files inside an already-built sherpa-onnx WASM package.

The .data file emscripten's file_packager produces is a plain concatenation of the
preloaded files, and the loader JS carries a manifest of byte offsets:

    loadPackage({files:[{filename:"/decoder.onnx",start:3122,end:799811}, ...],
                 remote_package_size:156224624})

So replacing a model means rebuilding the concatenation and rewriting those numbers.
No emcc, no relink, no CMake - which matters because a relink would rebuild the whole
WASM module and needs the full toolchain and build tree in working order.

Verified before trusting it: the old offsets summed to exactly remote_package_size,
which they only do if the payload is uncompressed and contiguous.

Every byte that is not being replaced is copied out of the EXISTING .data rather than
re-read from disk, so a stale or mismatched file in models/ cannot silently get baked
in. Only the files named on the command line come from outside.

A leading `-` drops a file instead of replacing it: its bytes leave the concatenation and
its manifest entry goes with them, so nothing is left holding the name in the WASM
filesystem. Used to take `lm.onnx` back out after the shallow-fusion decoder was removed.

Usage:
  python scripts/repack_wasm_model.py <package_dir> name=path [name=path ...] [-name ...]

Example:
  python scripts/repack_wasm_model.py public/sherpa/zipformer-et-en \
      decoder.onnx=models/streaming-zipformer-et-en/decoder.onnx \
      joiner.onnx=models/streaming-zipformer-et-en/joiner.onnx

  python scripts/repack_wasm_model.py public/sherpa/zipformer-et-en -lm.onnx
"""
import json
import re
import shutil
import sys
from pathlib import Path

DATA = "sherpa-onnx-wasm-main-asr.data"
LOADER = "sherpa-onnx-wasm-main-asr.js"
MANIFEST = re.compile(r"loadPackage\(\{files:(\[.*?\]),remote_package_size:(\d+)\}\)")


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    pkg = Path(sys.argv[1])
    replacements = {}
    removals = set()
    for arg in sys.argv[2:]:
        if arg.startswith("-"):
            name = arg[1:]
            removals.add(name if name.startswith("/") else "/" + name)
            continue
        name, _, src = arg.partition("=")
        if not src:
            print(f"bad argument (expected name=path or -name): {arg}")
            return 2
        replacements[name if name.startswith("/") else "/" + name] = Path(src)
    if not replacements and not removals:
        print("nothing to do")
        return 2

    data_path = pkg / DATA
    loader_path = pkg / LOADER
    for p in (data_path, loader_path):
        if not p.is_file():
            print(f"missing {p}")
            return 1

    js = loader_path.read_text(encoding="utf-8", errors="surrogateescape")
    match = MANIFEST.search(js)
    if not match:
        print("could not find the loadPackage manifest in the loader JS")
        return 1
    # The manifest is valid JSON once the unquoted keys are quoted.
    entries = json.loads(re.sub(r"(\w+):", r'"\1":', match.group(1)))
    declared = int(match.group(2))

    blob = data_path.read_bytes()
    if len(blob) != declared:
        print(f"{DATA} is {len(blob)} bytes but the manifest declares {declared} - refusing")
        return 1
    end = max((e["end"] for e in entries), default=0)
    if end != declared:
        print(f"manifest ends at {end}, package is {declared} - not a plain concatenation, refusing")
        return 1

    unknown = (set(replacements) | removals) - {e["filename"] for e in entries}
    if unknown:
        print(f"not in this package: {', '.join(sorted(unknown))}")
        return 1

    pieces = []
    out_entries = []
    cursor = 0
    for e in entries:
        name = e["filename"]
        if name in removals:
            print(f"  {name:<16} {e['end'] - e['start']:,} bytes (dropped)")
            continue
        if name in replacements:
            payload = replacements[name].read_bytes()
            note = f"{e['end'] - e['start']:,} -> {len(payload):,} bytes  ({replacements[name]})"
        else:
            payload = blob[e["start"] : e["end"]]
            note = f"{len(payload):,} bytes (kept)"
        print(f"  {name:<16} {note}")
        pieces.append(payload)
        out_entries.append({"filename": name, "start": cursor, "end": cursor + len(payload)})
        cursor += len(payload)

    backup = data_path.with_suffix(data_path.suffix + ".bak")
    if not backup.exists():
        shutil.copy2(data_path, backup)
        shutil.copy2(loader_path, loader_path.with_suffix(loader_path.suffix + ".bak"))
        print(f"\nbacked up original package to *.bak")

    data_path.write_bytes(b"".join(pieces))
    files_js = ",".join(
        '{filename:"%s",start:%d,end:%d}' % (e["filename"], e["start"], e["end"]) for e in out_entries
    )
    js = js[: match.start()] + f"loadPackage({{files:[{files_js}],remote_package_size:{cursor}}})" + js[match.end() :]
    loader_path.write_text(js, encoding="utf-8", errors="surrogateescape")

    print(f"\n{DATA}: {declared:,} -> {cursor:,} bytes")
    print(f"{LOADER}: manifest rewritten")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
