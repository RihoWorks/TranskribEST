# Third-party components

TranskribEST itself is MIT licensed (see `LICENSE`). It **redistributes** the
models and runtimes below inside the built extension, so their notices travel with
it. Licences were checked against each project's own metadata on 2026-07-29; none
of the bundled models is gated.

## Models (shipped in `dist/`)

| Component | Source | Licence | Size |
|---|---|---|---|
| Estonian/English streaming ASR | [TalTechNLP/streaming-zipformer-large.et-en](https://huggingface.co/TalTechNLP/streaming-zipformer-large.et-en) | MIT | ~168 MB (baked into the sherpa WASM package) |
| Speaker embedding (ECAPA-TDNN 512) | [Wespeaker/wespeaker-ecapa-tdnn512-LM](https://huggingface.co/Wespeaker/wespeaker-ecapa-tdnn512-LM) | **CC-BY-4.0** | ~24 MB |
| Speaker segmentation | [onnx-community/pyannote-segmentation-3.0](https://huggingface.co/onnx-community/pyannote-segmentation-3.0) | MIT | ~6 MB |
| Voice activity detection | [snakers4/silero-vad](https://github.com/snakers4/silero-vad) | MIT | ~2 MB |

**CC-BY-4.0 requires attribution.** The WeSpeaker ECAPA model must be credited
wherever the extension is distributed or described; that is what this file is for.
The other three require their copyright notice and licence text to accompany the
distribution, which this file and the upstream links satisfy.

## Runtimes

| Component | Source | Licence |
|---|---|---|
| sherpa-onnx (ASR WASM engine) | [k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) | Apache-2.0 |
| ONNX Runtime Web (WASM binaries in `dist/vendor/`) | [microsoft/onnxruntime](https://github.com/microsoft/onnxruntime) | MIT |

## Data

| Component | Source | Licence |
|---|---|---|
| Estonian word list (split-word repair) | [hermitdave/FrequencyWords](https://github.com/hermitdave/FrequencyWords), `content/2018/et` | MIT |

The word list is derived from OpenSubtitles data. It is used only as a membership
test - "is this string an Estonian word" - to repair words the ASR split in two; no
subtitle text is redistributed.

## Not redistributed

ERR Arhiiv transcripts are fetched by the validation scripts under
`experiments/` for evaluation only. They are ERR's material, are not part of the
extension, and are not redistributed with it.
