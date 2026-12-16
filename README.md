# TranskribEST

**Live Estonian transcription with speaker diarization, running entirely on your own
machine.** A Chrome extension that transcribes the active tab's audio — Teams, Meet,
Zoom web, YouTube, podcasts, lectures, radio archives — and your microphone, or the
microphone alone, into an in-page panel, with each line attributed to a speaker.

No backend. No account. No cloud speech API. The audio never leaves the browser.

```text
tab/mic audio ─┬─► sherpa-onnx streaming Zipformer ASR ──► sentence segmentation ──┐
               │        (Estonian + English, WASM)          split-word repair      │
               │                                                                   ▼
               ├─► Silero VAD ──► commit gating                            transcript panel
               │                                                                   ▲
               └─► pyannote segmentation ──► ECAPA embeddings ──► clustering ──────┘
                        (rolling, 5 s window / 0.5 s step)      (at Stop)
```

Four models run locally on WebAssembly, orchestrated from an MV3 offscreen document.
The ASR model is Estonian-first but bilingual, so English that turns up mid-sentence is
transcribed too — there is no language to pick.

---

## Contents

- [Why bundle models at all](#why-bundle-models-at-all)
- [What works today](#what-works-today)
- [How it works](#how-it-works)
- [Requirements](#requirements)
- [Setup](#setup)
- [Build and load](#build-and-load)
- [Usage](#usage)
- [Permissions and privacy](#permissions-and-privacy)
- [Quality and evaluation](#quality-and-evaluation)
- [Known limitations](#known-limitations)
- [Repository layout](#repository-layout)
- [Third-party components and licences](#third-party-components-and-licences)
- [Prior work](#prior-work)
- [Licence](#licence)

---

## Why bundle models at all

The extension ships about 230 MB of models because Chrome has no on-device speech
recognition for Estonian. As of 2026-07-31, the Web Speech API's local mode
(`processLocally`) covered 17 languages, and Estonian was not among them. Without local
mode, the same API may send audio to a server, which this extension is built to avoid. It
also does not tell speakers apart.

Bundling the models keeps recognition and diarization on the user's machine, with no
account, no server and no download at run time.

## What works today

**Capture**

- Chrome MV3 extension: active-tab audio via `chrome.tabCapture`, microphone audio via
  `getUserMedia`, or both at once. With both, each source has its own recognizer, their
  lines are placed on one timeline, and the microphone is one speaker, "Mikrofon" — it is
  not diarized on its own yet. The microphone alone (a memo) is diarized like a tab.
- The tab stays audible: an `AudioWorkletNode` mono-downmixes a copy for the pipeline
  while playback continues untouched. Optional monitor mute.
- Silent-stream detection: protected (DRM) media that captures as silence is reported.

**Speech recognition**

- Streaming sherpa-onnx Zipformer in a WASM worker: continuous feed, live partial
  hypotheses, committed segments.
- Estonian and English from one bilingual model (TalTechNLP streaming Zipformer).
- Commits are gated by a **Silero VAD** pass, so a segment closes at a pause in speech
  rather than after a fixed word count. The endpoint pads with silence so the last word is
  not clipped, and a pause-driven commit holds back the words the decoder may still revise.
- **Split-word repair**: the ASR occasionally emits one word as two tokens
  (`peato|imetaja`, `So|ome`) because a streaming model must commit before hearing the
  rest of the word. A bundled Estonian frequency list joins them again, but only when the
  second half is not a word on its own, so that two-word phrases stay apart.
- No punctuation model: the ASR emits punctuation and casing natively.

**Speaker diarization**

- **pyannote-segmentation-3.0** runs rolling over the capture ([diart](#prior-work)
  recipe: 5 s window stepped every 0.5 s, each window committing only its fresh strip),
  producing local speaker spans.
- Each span is embedded with **WeSpeaker ECAPA-TDNN(512)** on ONNX Runtime Web, with an
  80-dim Kaldi-compatible fbank computed in-worker. Embeddings select **fbank frames**,
  never spliced waveform, so no splice artefacts enter the vector.
- At Stop the whole pool is grouped by **HDBSCAN** over cosine distance. It replaced
  agglomerative (average-linkage) clustering, whose result depended on merge order: across
  four captures HDBSCAN scored 6.1–6.4% DER where average linkage ranged 4.0–13.8%.
- **Up to 25 000 segments** are clustered this way. The cost is O(n²·d), so the wait after
  Stop grows quadratically: about 1.5 min for 2 hours of audio, 3 min for 3 hours and
  5 min for 25 000 segments (about 3 h 40 min).
- **Beyond that, a registry.** Larger pools are walked in time order against a set of
  speaker profiles. A segment above a similarity threshold joins that speaker; the rest
  collect in a three-minute buffer that HDBSCAN clusters on its own, so the cost is linear
  in the recording's length. On eleven pools it scored a median 3.8% DER against 4.7% for
  the full pass, and 6.4% against 6.6% at worst.
- **Optional voice memory across recordings.** With "Mäleta hääli" (remember voices) on,
  speakers you name are recognised in later recordings, and merges are remembered too. A
  stored name can appear during capture, about three seconds into that speaker's first
  clean run, and is checked again at Stop: on 30 recordings, each judged against a store
  built from the other 29, 143 of 146 names shown during capture were correct. It is off
  by default, and "Unusta" (forget) clears the store. A named voice print identifies a
  person, so read [PRIVACY.md](PRIVACY.md) before turning it on.
- **During capture, labels are provisional.** Each new run joins the nearest known speaker
  or opens a new one (a diart-style registry), and recent lines are regrouped by average
  linkage. Lines older than 30 s keep their label until Stop regroups the whole pool.
- **The speaker count** is automatic, or can be pinned to a known number, which uses
  k-means.
- Simultaneous speech within a window becomes a **cannot-link** constraint, which keeps two
  people who talk at once apart.

The measurements behind these choices, including the alternatives that were dropped, are in
[docs/TUNING.md](docs/TUNING.md).

**Panel and output**

- In-page right-side panel: source selection, Start / Stop / Clear, live partial text,
  collapsed edge mode and an adjustable width.
- Colour-coded speaker chips with per-line confidence. Click a chip to rename a speaker
  or reassign the line to another (or a new) one.
- Timestamps on the media's own timeline, taken from the recognizer's word timings rather
  than from when a line arrived. The audio clock and the page's media clock are bridged by
  a round-trip measurement (pair uncertainty 1–3 ms) and re-anchored on seek. At playback
  rates other than 1× the timestamps fall back to time since the start. The
  "aeg: meedia | algusest" (time: media | from start) indicator shows which one is in use.
  Microphone-only recordings always count from the start.
- **Lossless Stop**: the in-flight ASR hypothesis and buffered text are flushed into the
  transcript before teardown, so the last words are kept.
- Bookmark moments during capture, optionally add notes, and export as **TXT**, **SRT**
  or **JSON** once stopped.
- **Subtitle timing.** A streaming recognizer stamps a word slightly after it is said: a
  median 424 ms late against the reference over 30 episodes. The SRT export therefore
  starts every cue 400 ms earlier, which puts 80% of cue starts within 250 ms of the speech
  onset. The transcript's own timestamps are not shifted. Speaker labels appear on a change
  of speaker, text wraps at 42 characters, and cues never overlap.

## How it works

The extension runs in five contexts:

| Context                                                                               | Responsibility                                                                  |
| ------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------- |
| `background.ts` (service worker)                                                      | capture and offscreen lifecycle, seq-ordered message routing                    |
| `offscreen/` (offscreen document)                                                     | capture sessions and channels, audio fan-out, rolling diarization, Stop relabel |
| `content/overlay.ts`                                                                  | the in-page panel: lines, timestamps, speaker chips, export                     |
| `workers/speaker.worker.ts`                                                           | pyannote segmentation, ECAPA embedding, Stop-time clustering and identification |
| `workers/segmenter.worker.ts`, `vad.worker.ts`, `public/workers/sherpa-asr.worker.js` | sentence cutting and split-word repair, VAD, ASR                                |

One worklet feeds the audio to ASR, VAD and diarization, each on its own worker thread, so
clustering at Stop does not block the panel.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the message protocol and internals,
[docs/TUNING.md](docs/TUNING.md) for the thresholds and the measurements behind them, and
[docs/TESTING.md](docs/TESTING.md) for what the test suites cover.

## Requirements

**To run the built extension**

- Chrome (or Chromium/Edge) **116+** — `minimum_chrome_version` in the manifest.
- ~230 MB free disk for the unpacked extension.
- A machine that can run four ONNX/WASM models at once, in real time. Checked by hand, not
  benchmarked: a 2015 desktop Core i5-6600 kept up, with the speaker pass at Stop visibly
  slower (a full-length episode was not tried there); an Apple M2 Pro kept up; a Ryzen Z1
  Extreme handheld kept up in its Balanced power profile and fell behind in Quiet. On a
  laptop the power profile can decide it, so use a balanced or performance plan.
- The interface is in Estonian. Labels quoted below are given with a translation.

**To build it**

- **Node.js 20.19+** (or 22.13+) and npm. ESLint needs that; the build itself also ran on
  20.13.
- No native toolchain. The ASR package comes prebuilt from the
  [releases](https://github.com/RihoWorks/TranskribEST/releases/tag/asr-wasm-et-en).

**To rebuild the ASR WASM package (optional, one-time)**

- **Emscripten** and CMake, per [docs/BUILD_WASM.md](docs/BUILD_WASM.md). Only needed if
  you want to rebuild sherpa-onnx yourself, for example with another model.

**To run the evaluation harness (optional)**

- **Python 3.10+** for the scripts under `experiments/`. Not needed to use the extension.

## Setup

```bash
npm install
```

Models are fetched separately and are gitignored. They go under `public/models/`, from
where the build copies them into `dist/`.

**Windows** — the PowerShell scripts:

```powershell
# Speaker embedding — WeSpeaker ECAPA-TDNN(512), ~24 MB
powershell -ExecutionPolicy Bypass -File .\scripts\download_wespeaker_ecapa.ps1

# Voice activity detection — Silero VAD, ~3 MB
powershell -ExecutionPolicy Bypass -File .\scripts\download_silero_vad.ps1

# Speaker segmentation — pyannote-segmentation-3.0, ~6 MB
New-Item -ItemType Directory -Force public\models\pyannote\segmentation-3.0\onnx
curl.exe -L --fail --output public\models\pyannote\segmentation-3.0\onnx\model.onnx `
  "https://huggingface.co/onnx-community/pyannote-segmentation-3.0/resolve/733a93b6473d019a773298e08cefa686894b1854/onnx/model.onnx"

# ASR weights — only needed to rebuild the WASM package yourself (see below)
powershell -ExecutionPolicy Bypass -File .\scripts\download_taltech_et_en_model.ps1
```

**macOS / Linux** — the scripts are PowerShell-only; the equivalent `curl` commands:

```bash
mkdir -p public/models/ecapa public/models/silero public/models/pyannote/segmentation-3.0/onnx

curl -L --fail -o public/models/ecapa/voxceleb_ECAPA512_LM.onnx \
  https://huggingface.co/Wespeaker/wespeaker-ecapa-tdnn512-LM/resolve/a2f3dcb1c8702caccc7a55ceb57f5e8d1842112b/voxceleb_ECAPA512_LM.onnx

curl -L --fail -o public/models/silero/silero_vad.onnx \
  https://github.com/snakers4/silero-vad/raw/v6.2.1/src/silero_vad/data/silero_vad.onnx

curl -L --fail -o public/models/pyannote/segmentation-3.0/onnx/model.onnx \
  https://huggingface.co/onnx-community/pyannote-segmentation-3.0/resolve/733a93b6473d019a773298e08cefa686894b1854/onnx/model.onnx
```

Every model URL is pinned to a tag or commit, so the build uses the same files the
extension was tuned with and ships. Silero's master branch has since moved to a different
model.

**Both** — the Estonian wordlist for split-word repair, ~3 MB:

```bash
npm run wordlist
```

That is the OpenSubtitles list alone. The shipped list also folds in Riigikogu plenary
stenograms, which add the formal vocabulary of news and politics (`julgeolekumaksu`,
`kaitsevõimekuse`); [docs/TUNING.md](docs/TUNING.md) has what it measured. The Riigikogu API
allows one request per second, so the fetch takes a few minutes:

```bash
node scripts/fetch-riigikogu.mjs --start 2025-09-01 --end 2026-06-30
npm run wordlist -- --merge experiments/wordlist/riigikogu.txt
```

The extension works with either list; the merge is a small gain in split-word repair.

Then the ASR package: the sherpa-onnx WASM runtime with the TalTech model baked in, ~126 MB.
Download `transkribest-asr-wasm-et-en-0.4.0.zip` from the
[releases](https://github.com/RihoWorks/TranskribEST/releases/tag/asr-wasm-et-en) and unzip
it into `public/sherpa/`, so that these four files land in `public/sherpa/zipformer-et-en/`:

```text
sherpa-onnx-asr.js
sherpa-onnx-wasm-main-asr.js
sherpa-onnx-wasm-main-asr.wasm
sherpa-onnx-wasm-main-asr.data
```

They are the files the 0.4.0 extension ships (SHA-256 of the zip: `f952e8d00c1b732c…`).
Building them yourself is a one-time Emscripten step, documented in
[docs/BUILD_WASM.md](docs/BUILD_WASM.md); it is only needed to change the runtime or the
model.

The build only warns about a missing ONNX model, but fails if the sherpa package is absent:
without ASR there is nothing to transcribe.

### Where the size goes

| Asset                                         | Size        |
| --------------------------------------------- | ----------- |
| sherpa-onnx WASM package (ASR model baked in) | 168 MB      |
| ECAPA-TDNN(512) speaker embedding             | 24 MB       |
| ONNX Runtime Web                              | 21 MB       |
| pyannote-segmentation-3.0                     | 6 MB        |
| Estonian wordlist                             | 3 MB        |
| Silero VAD                                    | 3 MB        |
| **Unpacked extension total**                  | **~228 MB** |

## Build and load

```bash
npm run build
```

`npm run dev` rebuilds on change. `npm run clean` removes `dist/`.

The build does **not** empty `dist/` or re-copy large model assets that are already there,
because Chrome locks the files of a loaded unpacked extension. It compiles the code, copies
the small worker, worklet and model files, removes stale chunks from previous builds and
checks that the sherpa package is present.

Then:

1. Open `chrome://extensions` and enable **Developer mode**.
2. **Load unpacked** → select `dist/`.
3. Open a page with Estonian or English audio.
4. Click the toolbar icon, then **Start** in the panel.

Chrome internal pages (`chrome://…`) cannot be captured.

## Usage

The two switches beside Start choose the sources: **Vahekaart** (the tab, on when the
panel opens), **Mikrofon** (microphone), or both. During a tab capture the Mikrofon switch
brings the microphone in, and after that mutes and unmutes it. Start, let it run, press
Stop. During capture the panel shows live text and a provisional speaker label per line;
on Stop the whole transcript is relabelled from the complete recording.

Click a speaker chip to rename that speaker everywhere, or to move a single line to a
different speaker. Diarization makes mistakes, so expect to correct some labels by hand.

The stopped transcript is selectable text by default. Press **Muuda teksti** (edit text)
to correct it in place, and **Valmis** (done) to finish.

### Web meetings and DRM

- **Teams web**, **Meet**, **Zoom web**: usually work. Meeting audio is WebRTC tab audio,
  not EME-protected media.
- **Desktop apps**: Teams/Zoom desktop audio is outside tab capture. Microphone mode
  captures the microphone, not system audio.
- **DRM/EME streaming**: often captures as silence, which the extension reports.
- **Policy / E2EE**: organisational browser policies or end-to-end-encrypted meeting modes
  may block capture entirely.

> For meetings and lectures, tell participants that you are transcribing them. The audio
> staying on your machine does not settle consent, and local rules still apply.

## Permissions and privacy

The manifest requests `activeTab`, `offscreen`, `scripting`, `storage` and `tabCapture`,
**and no host permissions.** The panel is injected only into the tab where you click the
toolbar icon, so Chrome shows no "read your data on all websites" warning. If you navigate
away, click the icon again to bring the panel back.

The content security policy is `script-src 'self' 'wasm-unsafe-eval'; connect-src 'self'`
— so the extension cannot load code from or send data to a remote origin. There is no
telemetry and no analytics, and the models are read from the extension's own package.

The panel sits in a closed shadow root: the page's ordinary DOM queries see an empty host
element, not the transcript or speaker names, and page styles do not affect the panel.

Audio is held in memory only; no audio recording is written to disk. Transcript and
unnamed voice profiles are held for the session. If voice memory is enabled, named
voice profiles are stored locally across sessions. See [PRIVACY.md](PRIVACY.md).

## Quality and evaluation

Diarization and ASR are measured on a stratified 30-episode sample of **Päevakaja** from the
ERR Arhiiv: 8.4 hours of speech with hand-annotated speakers, from 1986 to 2026.

### Results, all 30 episodes

DER uses a one-to-one speaker mapping (NIST formulation), so every extra cluster costs.
`DER` is with a 0.25 s collar, `DER₀` without.

```text
             min    Q1   med    Q3    max   mean    SD    weighted
DER          1.4   2.3   3.3   4.3   31.3    4.3   5.2        3.6
DER₀                                                          6.4
WER          4.8  10.0  14.5  16.7   20.6   13.8   3.9       14.1
CER          1.4   5.0   7.2   8.4   12.6    6.9   2.7         7.1

DER below 5%: 26/30      below 6.4%: 28/30      below 10%: 29/30
```

These ASR numbers predate the 2026-09-22 removal of the recognizer's 20-second
forced reset. A subsequent raw-ASR replay measured 11.98% WER, but is not the same
post-processed browser export measured in this table; see [docs/TUNING.md](docs/TUNING.md).

The run before the 2026-08 clustering work, on the same episodes: median DER 6.1%,
weighted 7.9%.

WER and CER are against the ERR Arhiiv transcripts, 490k characters. Those are machine
output themselves, so an error in them counts against the extension and a shared error
counts for it. The scorer lowercases and strips punctuation only, so a reference `23`
against a recognized `kakskümmend kolm` counts as several word errors.

What the breakdown shows:

- **The remaining errors are mostly about who spoke.** Across the 30 episodes missed speech
  is 0.1–4.1% and false alarms 0.2–2.0%, while speaker confusion ranges from 0.7% to 13.2%.
- **DER and WER are unrelated** (`r = +0.03`): an episode can do well on one and badly on
  the other.
- **The age of the recording makes little difference.** Median DER is 3.3% up to 2009, 3.1%
  for 2010–2019 and 3.4% for 2020–2026.
- **There is one outlier**, `kultuuriajaloolane-karl-veski` at 31.3%, against 6.6% for
  the next episode. It is a four-minute interview whose two men end up as one speaker at
  Stop, although the live labels told them apart.

### The harness

`experiments/` holds the scoring, replay and measurement scripts, including
`evaluate_der.py`, which produces the DER numbers above. The material they run on is not
redistributed (ERR audio and transcripts, and the speaker annotation), so it has to be
fetched or made locally. [docs/TUNING.md](docs/TUNING.md) records the results, including
the ideas that looked good and measured worse.

### What fixing the clocks did

On the first eight annotated episodes (91 minutes), three timing fixes changed the score
with no change to the clustering:

|        | DER      | MISS     | FA   | CONF     |
| ------ | -------- | -------- | ---- | -------- |
| before | 33.8%    | 11.8%    | 4.9% | 17.1%    |
| after  | **8.9%** | **0.8%** | 3.9% | **4.3%** |

A sample counter lost a third of a sample per frame, line times were read when a line
arrived rather than when it was said, and word times were compared against a limit on a
different clock. Lines therefore did not cover the speech they described, and much of what
had looked like a clustering problem was a timing error. None of it was visible in the
transcript itself.

## Known limitations

- **Diarization quality depends on the audio.** Speakers taking turns in a studio work well;
  telephone audio, crowd noise and overlapping speech are harder. The evaluation covers
  broadcast news only and says nothing about noisy rooms or telephone calls.
- **Two similar voices can be merged at Stop.** In the 31.3% outlier above, two men end up
  as one speaker. The other 29 episodes stay below 10% DER, 26 of them below 5%.
- **Speaker labels are provisional until Stop.** During capture the panel shows the online
  registry's guess; the whole pool is regrouped when the recording ends, and labels can
  change then.
- **Line times run about a quarter second behind the sound**, a median 248 ms (n=30) against
  the speech onset the VAD detects. The recognizer emits a word slightly after hearing it.
- **Fast dialogue can share a line.** When an answer follows the question without a
  detectable pause, both end up in one line under one speaker. In a quiz show episode 40%
  of lines came back under 0.4 confidence; the confidence was lowest where the labels were
  wrong.
- **SRT cannot span two sources.** A second recording starts again from zero, so subtitles are
  exported one section at a time.
- **Playback-position timestamps need reachable media.** They fall back to
  elapsed-since-start for live streams (`duration === Infinity`), cross-origin iframe
  players and Web Audio sources.
- **Tab and microphone audio only.** The extension does not capture desktop/system audio.
  In a capture with both, the microphone is one speaker, "Mikrofon", however many people
  sit behind it.
- **Long subtitle cues are not split.** A cue is one sentence, so a long sentence stays on
  screen as one cue (14.7 s at worst) and wraps over more rows.
- **Subtitles need the media's own clock.** Where it is unavailable, SRT times count from the
  start of the capture and may not line up with the video. The button says so on hover.

## Repository layout

```text
src/background.ts                 service worker: capture/offscreen lifecycle, seq-ordered routing
src/offscreen/offscreen.ts        offscreen document: background commands in, owns the workers
src/offscreen/capture-session.ts  one capture from Start to disposal, with its channels and lines
src/offscreen/capture-channel.ts  one audio source (tab or microphone): its clock, level and mute
src/offscreen/diarization.ts      rolling pass during capture, final pass at Stop, re-cluster
src/content/overlay.ts            in-page transcript panel (timestamps, confidence, speaker colours)
src/content/overlay.css           right-side panel and collapsed edge styles
src/types/messages/               protocol types grouped by owning context
src/workers/speaker.worker.ts     pyannote segmentation, ECAPA embedding, Stop-time clustering
src/workers/segmenter.worker.ts   sentence segmentation + split-word repair
src/workers/vad.worker.ts         Silero speech-offset detection for ASR commit gating
src/workers/speaker/               clustering, fbank-frame maths, constants, types
src/workers/fbank.ts              Kaldi-compatible 80-dim log-mel fbank
src/workers/shared.ts             resampling + ASR text cleanup, shared across contexts

public/workers/sherpa-asr.worker.js       sherpa-onnx streaming Zipformer ASR worker
public/worklets/audio-capture-processor.js AudioWorklet mono downmix + framing

scripts/download_taltech_et_en_model.ps1  ASR model (input to the WASM build)
scripts/download_wespeaker_ecapa.ps1      speaker embedding model
scripts/download_silero_vad.ps1           VAD model
scripts/download_3dspeaker_campplus.ps1   alternative embedder, kept for comparison runs
scripts/build-wordlist.mjs                Estonian frequency list (npm run wordlist)

docs/ARCHITECTURE.md              components, message flow, model internals
docs/BUILD_WASM.md                sherpa-onnx WASM build pipeline
docs/TUNING.md                    diarization thresholds and the measurements behind them

experiments/                      scoring, replay and measurement scripts (not shipped)
```

## Third-party components and licences

TranskribEST is MIT licensed. It **redistributes** the models, runtimes and data below
inside the built extension, so their notices travel with it. Full detail in
[NOTICE.md](NOTICE.md). Licences were checked against each project's own metadata on
2026-07-29, and the word list's on 2026-12-16. None of the bundled models is gated.

**Models**

| Component                          | Source                                                                                                          | Licence       |
| ---------------------------------- | --------------------------------------------------------------------------------------------------------------- | ------------- |
| Estonian/English streaming ASR     | [TalTechNLP/streaming-zipformer-large.et-en](https://huggingface.co/TalTechNLP/streaming-zipformer-large.et-en) | MIT           |
| Speaker embedding (ECAPA-TDNN 512) | [Wespeaker/wespeaker-ecapa-tdnn512-LM](https://huggingface.co/Wespeaker/wespeaker-ecapa-tdnn512-LM)             | **CC-BY-4.0** |
| Speaker segmentation               | [onnx-community/pyannote-segmentation-3.0](https://huggingface.co/onnx-community/pyannote-segmentation-3.0)     | MIT           |
| Voice activity detection           | [snakers4/silero-vad](https://github.com/snakers4/silero-vad)                                                   | MIT           |

**CC-BY-4.0 requires attribution.** The WeSpeaker ECAPA model must be credited wherever
this extension is distributed or described.

**Runtimes**

| Component                     | Source                                                            | Licence    |
| ----------------------------- | ----------------------------------------------------------------- | ---------- |
| sherpa-onnx (ASR WASM engine) | [k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)       | Apache-2.0 |
| ONNX Runtime Web              | [microsoft/onnxruntime](https://github.com/microsoft/onnxruntime) | MIT        |

**Data**

| Component          | Source                                                                                       | Licence                                                            |
| ------------------ | -------------------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| Estonian word list | [hermitdave/FrequencyWords](https://github.com/hermitdave/FrequencyWords), `content/2018/et` | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)    |
| Estonian word list | [Riigikogu open data](https://www.riigikogu.ee/avaandmed/), plenary stenograms               | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/ee/) |

**The word list (`wordlist/et.txt`) is licensed under CC BY-SA 4.0**, separately from the
MIT-licensed code. It combines word frequencies from FrequencyWords by Hermit Dave
(OpenSubtitles 2018) and from Riigikogu plenary stenograms, September 2025 to June 2026.
The lists were filtered, rescaled and merged. It is used only to repair words the ASR
split in two; no subtitle or stenogram text is redistributed.

**Not redistributed.** ERR Arhiiv transcripts are fetched by the validation scripts under
`experiments/` for evaluation only. They are ERR's material and are not part of the
extension.

## Prior work

The live speaker pipeline is built on the design of **diart**
([juanmc2005/diart](https://github.com/juanmc2005/diart); J. M. Coria, H. Bredin,
S. Ghannay, S. Rosset, *Overlap-aware low-latency online speaker diarization based on
end-to-end local segmentation*, ASRU 2021). What comes from it, reimplemented here in
TypeScript for the browser:

- pyannote segmentation over a rolling 5 s window, stepped every 0.5 s, each step
  committing only its fresh strip;
- overlap-aware embeddings, pooled from the frames where a local speaker is alone;
- the rule that two speakers active in the same window may never be merged;
- the online registry's two thresholds: how far from every known speaker a turn must be
  to open a new one, and how clean it must be to move a centroid (`DIART_DELTA_NEW`,
  `DIART_RHO_UPDATE`).

No diart code is included. Re-clustering the whole pool with HDBSCAN at Stop and the voice
memory across recordings are not from diart.

**Kiirkirjutaja** ([alumae/kiirkirjutaja](https://github.com/alumae/kiirkirjutaja)),
TalTech's live Estonian transcriber, gave the ASR worker one idea: before a turn is
finalized, feed a short tail of silence so that the streaming decoder's lookahead can
finish the last word instead of cutting it off. Kiirkirjutaja pads about 0.66 s, the
worker 0.6 s (`TAIL_PADDING_SECONDS`). No Kiirkirjutaja code is included.

## Licence

MIT — see [LICENSE](LICENSE).
