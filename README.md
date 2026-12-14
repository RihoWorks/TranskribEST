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

The obvious question is why ship ~230 MB of models when the browser and the market both
appear to have solved this. Checked 2026-07-31; both answers are narrower than they look.

**Chrome's own on-device speech recognition does not cover Estonian.** The Web Speech API
gained local processing (`SpeechRecognition.available({ processLocally: true })`), but
Chrome's on-device roster is 17 languages:

```text
de-DE  en-US  es-ES  fr-FR  hi-IN  id-ID  it-IT  ja-JP  ko-KR
pl-PL  pt-BR  ru-RU  th-TH  tr-TR  vi-VN  zh-CN  zh-TW
```

No Estonian — and no Baltic, Nordic, Dutch or Czech either. It is a speaker-count list
whose smallest member is two orders of magnitude larger than Estonian. The
[explainer][ondevice] states only that availability is user-agent dependent; there is no
stated process for the list to grow, so this is not a gap to wait out. Without
`processLocally`, the same API sends audio to a server — the thing this extension exists
to avoid. And it is speech recognition only: no diarization, in any language.

Worth re-checking rather than trusting this paragraph:

```js
await SpeechRecognition.available({ langs: ["et-EE"], processLocally: true });
```

**The extensions that do this are cloud services or caption scrapers.** A survey of ten
transcript extensions (Fireflies, Tactiq, Notta, Otter, Scribbl, Transkriptor for
meetings; NoteGPT, Glasp, YT Scribe, Eightify for YouTube) finds none processing audio
on-device. Several never touch audio at all — they read the meeting platform's own live
captions, or download an existing YouTube caption track, and send the text to a model for
summarising. Speaker labels appear in one of them, server-side.

That absence is not only difficulty. On-device work carries no subscription, so there is
no commercial reason to build it; the gap is as much about business model as about WASM.
Which makes it a poor product argument and a sound reason for this to exist anyway: for
this language, in a browser, there is no alternative to bringing your own models.

[ondevice]: https://github.com/WebAudio/web-speech-api/blob/main/explainers/on-device-speech-recognition.md

## What works today

**Capture**

- Chrome MV3 extension: active-tab audio via `chrome.tabCapture`, microphone audio via
  `getUserMedia`, or both at once. With both, each source has its own recognizer, their
  lines are placed on one timeline, and the microphone is one speaker, "Mikrofon" — it is
  not diarized on its own yet. The microphone alone (a memo) is diarized like a tab.
- The tab stays audible: an `AudioWorkletNode` mono-downmixes a copy for the pipeline
  while playback continues untouched. Optional monitor mute.
- Silent/DRM-stream detection — protected media that captures as silence is reported as
  such instead of transcribed into nothing.

**Speech recognition**

- Streaming sherpa-onnx Zipformer in a WASM worker: continuous feed, live partial
  hypotheses, committed segments.
- Estonian and English from one bilingual model (TalTechNLP streaming Zipformer).
- Commits are gated by a **Silero VAD** pass, so a segment is closed at a real pause
  rather than after a fixed word count; the endpoint pads with silence so the last word is
  not clipped, and the pause-driven commit holds back the words the decoder may still
  revise. A word count is a constant quietly fitted to one language and one speaking rate;
  a pause is not.
- **Split-word repair**: the ASR occasionally emits one word as two tokens
  (`peato|imetaja`, `So|ome`) because a streaming model must commit before hearing the
  rest of the word. A bundled Estonian frequency list welds those back together, joining
  only when the second half is not a standalone word so a legitimate two-word phrase is
  never fused.
- No punctuation model: the ASR emits punctuation and casing natively.

**Speaker diarization**

- **pyannote-segmentation-3.0** runs rolling over the capture ([diart](#prior-work)
  recipe: 5 s window stepped every 0.5 s, each window committing only its fresh strip),
  producing local speaker spans.
- Each span is embedded with **WeSpeaker ECAPA-TDNN(512)** on ONNX Runtime Web, with an
  80-dim Kaldi-compatible fbank computed in-worker. Embeddings select **fbank frames**,
  never spliced waveform, so no splice artefacts enter the vector.
- At Stop the whole pool is grouped by **HDBSCAN** over cosine distance. It reads
  density rather than merging the closest pair over and over, which matters because
  the old agglomerative pass was order-dependent: the same episode captured twice,
  differing by four segments, scored 2.6% and 6.0% DER. HDBSCAN scored 2.0% and 2.6%
  on the same two, and 6.1–6.4% across four captures where average linkage ranged
  4.0–13.8%. It costs about a point of median and halves the worst episode; a tool
  whose answer swings by ten points on one recording is not one you can trust. See
  [docs/TUNING.md](docs/TUNING.md) for the three alternatives that measured out worse.
- **Up to 25 000 segments, long recordings stay on the same clusterer**, at full width.
  The cost is O(n²·d), so the wait after Stop grows quadratically: 2 hours of audio
  clusters in ~1.5 min, 3 hours in ~3 min, and 25 000 segments — about 3 h 40 min — in
  ~5 min. This is a routing threshold chosen for an acceptable wait, not a recording
  limit; larger pools use the registry path described next.
  Two ways of making it cheaper were tried and dropped. Subsampling the pool swung
  2.3–6.8 points between draws of the same recording and lost 34 short speakers across ten
  pools. A 24-dimensional PCA projection replaced it and was harmless on all 30 annotated
  episodes — but every one of those sat below the size that switched it on, and on both
  recordings long enough to actually reach it, it split 3 speakers into 42 and 2 into 21.
  Full width costs minutes; being wrong costs the transcript.
- **Beyond the cap, a registry.** Pools too large for HDBSCAN to
  see whole are walked in time order against a set of speaker profiles: above a similarity
  threshold a segment *is* that speaker, and only what nobody recognises accumulates in a
  three-minute buffer that HDBSCAN clusters on its own. The clusterer's input never grows,
  so cost is linear in the recording's length. Measured on eleven pools against the full
  Stop-time pass: median 3.8% DER against 4.7%, worst 6.4% against 6.6%, and the same
  spread across repeat captures of one episode — which is the property the Stop pass exists
  to provide. The sliding buffer is what makes it work: the same registry without one
  produces 193 speakers where there are 21.
- **Optional cross-recording memory.** With "Mäleta hääli" (remember voices) on, those
  profiles outlive the recording, so a voice heard last week is recognised rather than
  renumbered. Two captures of one episode carried all 14 speakers across with none
  created; two different episodes sharing three people carried over 11.8% of the second
  episode's speech, which is exactly what those three account for. **Rename a speaker and
  the name is remembered too**, so the next recording shows that name rather than
  "Kõneleja 2" (speaker 2); merging two speakers is remembered the same way, so the
  correction is not repeated every time. **A provisional name appears on the chip during
  capture**, about three seconds into that speaker's first clean run, and the Stop pass
  settles it: on 30 recordings, judged against a store built from the other 29, 143 of 146
  rolling names were correct and both rolling-only errors were corrected at Stop. Off by
  default, the store is listed on hover and cleared with a separate "Unusta" (forget) — a
  named voice print identifies a specific person, so read [PRIVACY.md](PRIVACY.md) before
  turning it on.
- **During capture, labels are online guesses.** Each new run joins the nearest known
  speaker or opens a new one (a diart-style registry), and recent lines are regrouped by
  average linkage; a line older than 30 s is left alone until Stop. Only Stop regroups the
  whole pool. Chunked "checkpoint" clustering used to run every 1000 segments; it was
  removed once measurement showed the fallback it fed was worse than the one behind it —
  6.9 speakers off the truth against 1.1.
- **A pinned speaker count** goes to k-means, the one clusterer here that can be told a
  count. HDBSCAN reads it from density; the agglomerative routes have to force their merge
  loop down to *k* and make the last merges whether or not they are right.
- Simultaneous speech within a window becomes a **cannot-link** constraint, so two people
  who talk at once can never be merged.
- Speaker count can be left on **auto** or pinned to a known number.

**Panel and output**

- In-page right-side panel: source selection, Start / Stop / Clear, live partial text,
  collapsed edge mode and an adjustable width.
- Colour-coded speaker chips with per-line confidence. Click a chip to rename a speaker
  or reassign the line to another (or a new) one.
- Timestamps on the media's own timeline, taken from the recognizer's word timings rather
  than from when a line arrived. The offscreen audio clock and the page's media clock are
  bridged by a round-trip measurement (pair uncertainty 1–3 ms, median trip 1.1 ms), so
  the gap between when a word was said and when the pipeline finished with it does not
  leak into the number. Re-anchors on seek; at any playback rate other than 1× no single
  offset can bridge the two clocks, so it says so and falls back to elapsed-since-start.
  The "aeg: meedia | algusest" (time: media | from start) indicator reports which of the
  two is actually in use. Microphone recordings have no media to follow and always count
  from the start.
- **Lossless Stop**: the in-flight ASR hypothesis and buffered text are flushed into the
  transcript before teardown, so the last words are never dropped.
- Bookmark moments during capture, optionally add notes, and export as **TXT**, **SRT**
  or **JSON** once stopped.
- **Subtitles that land on the words.** A streaming recognizer stamps a token when it emits
  it, so measured word times are late by construction — median 424 ms against the reference
  over 30 episodes (1553 matched onsets, quartiles 350–509, per-episode medians 366–663).
  The SRT export leads every cue by 400 ms to cancel it, which puts 80% of cue starts within
  250 ms of the real speech onset. The lead is applied to the subtitle only; the transcript's
  own timestamps stay the measured ones. Speaker labels appear on a change of speaker, text
  wraps at 42 characters, and cues never overlap or run backwards.

## How it works

Five contexts, each with a job:

| Context                                                                               | Responsibility                                                                  |
| ------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------- |
| `background.ts` (service worker)                                                      | capture and offscreen lifecycle, seq-ordered message routing                    |
| `offscreen/` (offscreen document)                                                     | capture sessions and channels, audio fan-out, rolling diarization, Stop relabel |
| `content/overlay.ts`                                                                  | the in-page panel: lines, timestamps, speaker chips, export                     |
| `workers/speaker.worker.ts`                                                           | pyannote segmentation, ECAPA embedding, Stop-time clustering and identification |
| `workers/segmenter.worker.ts`, `vad.worker.ts`, `public/workers/sherpa-asr.worker.js` | sentence cutting and split-word repair, VAD, ASR                                |

Audio is fanned out to three consumers — ASR, VAD and diarization — from one worklet, so
the three never contend for the same buffer. Diarization runs on its own worker thread, so
the Stop-time clustering blocks nothing but itself: ASR, VAD and the panel are separate
threads.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the message protocol and the
internals, [docs/TUNING.md](docs/TUNING.md) for how the diarization thresholds were
arrived at, including the measurements that killed several plausible ideas, and
[docs/TESTING.md](docs/TESTING.md) for what the two suites cover — and what they do not.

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

Models are fetched separately and are gitignored, as large binary assets usually are.
They go under `public/models/`, from where the build copies them into `dist/`.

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

**macOS / Linux** — the scripts are PowerShell-only, but they are thin `curl` wrappers,
so the equivalent is three commands:

```bash
mkdir -p public/models/ecapa public/models/silero public/models/pyannote/segmentation-3.0/onnx

curl -L --fail -o public/models/ecapa/voxceleb_ECAPA512_LM.onnx \
  https://huggingface.co/Wespeaker/wespeaker-ecapa-tdnn512-LM/resolve/a2f3dcb1c8702caccc7a55ceb57f5e8d1842112b/voxceleb_ECAPA512_LM.onnx

curl -L --fail -o public/models/silero/silero_vad.onnx \
  https://github.com/snakers4/silero-vad/raw/v6.2.1/src/silero_vad/data/silero_vad.onnx

curl -L --fail -o public/models/pyannote/segmentation-3.0/onnx/model.onnx \
  https://huggingface.co/onnx-community/pyannote-segmentation-3.0/resolve/733a93b6473d019a773298e08cefa686894b1854/onnx/model.onnx
```

Every model URL is pinned to a tag or commit rather than a branch: these are the files the
extension was tuned against and ships. Silero's master branch has already moved to a
different model since, so an unpinned download would build an extension with a VAD that was
never measured.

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

The build warns rather than fails for a missing ONNX model — the workers degrade
gracefully — but it *does* fail if the sherpa package is absent, because without ASR
there is nothing to transcribe.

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

The build deliberately does **not** empty `dist/` or re-copy the large model assets that
are already there: Chrome holds file locks on a loaded unpacked extension, and wiping
`dist/` would delete hundreds of megabytes that then have to be fetched again. Instead it
compiles the code, copies the small worker/worklet/model files, prunes stale hashed
chunks from previous builds, and verifies the sherpa package is present.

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
on Stop the whole transcript is relabelled from the complete evidence, which is more
consistent than anything available mid-recording.

Click a speaker chip to rename that speaker everywhere, or to move a single line to a
different speaker. Manual correction is the intended escape hatch — diarization is never
boundary-perfect, and the panel is built on the assumption that you will occasionally
fix it.

The stopped transcript is selectable text by default. Press **Muuda teksti** (edit text)
to enable inline correction, then **Valmis** (done) to return to reading and copying
without opening an editor on every click.

### Web meetings and DRM

- **Teams web**, **Meet**, **Zoom web**: usually work. Meeting audio is WebRTC tab audio,
  not EME-protected media.
- **Desktop apps**: Teams/Zoom desktop audio is outside tab capture. Microphone mode
  captures the microphone, not system audio.
- **DRM/EME streaming**: often captures as silence. The extension reports a silent stream
  rather than pretending to transcribe.
- **Policy / E2EE**: organisational browser policies or end-to-end-encrypted meeting modes
  may block capture entirely.

> For meetings and lectures, tell participants that you are transcribing them. The audio
> staying on your machine does not settle consent, and local rules still apply.

## Permissions and privacy

The manifest requests `activeTab`, `offscreen`, `scripting`, `storage` and `tabCapture` —
**and no host permissions.** The panel is injected into whichever tab you click the
toolbar icon on, which is exactly what `activeTab` grants, so Chrome shows no "read your
data on all websites" warning. The consequence is that the overlay is bound to the tab
you opened it on: navigate away and click the icon again to bring it back.

The content security policy is `script-src 'self' 'wasm-unsafe-eval'; connect-src 'self'`
— the extension cannot load code or send data to any remote origin, by construction and
not merely by intention. There is no telemetry, no analytics, and no network call after
install. Models are read from the extension's own package.

The in-page panel is contained in a closed shadow root. The host page sees only an empty
host element rather than transcript rows or displayed speaker names; the same boundary
also keeps page styles from changing the panel.

Audio is held in memory only; no audio recording is written to disk. Transcript and
unnamed voice profiles are held for the session. If voice memory is enabled, named
voice profiles are stored locally across sessions. See [PRIVACY.md](PRIVACY.md).

## Quality and evaluation

Diarization and ASR are measured rather than eyeballed, on a stratified 30-episode sample
of **Päevakaja** from the ERR Arhiiv — 8.4 hours of human-annotated reference speech,
1986 to 2026, six episodes per half-decade stratum.

### Results, all 30 episodes

All 30 were captured again after the 2026-08 clustering work and rescored with the same
script against the same annotation. DER uses a one-to-one speaker mapping (NIST
formulation), so every extra cluster costs. `DER` is with the 0.25 s collar, `DER₀`
without.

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

The frozen 2026-08-03 run, for comparison: median DER 6.1%, weighted 7.9%, SD 4.9. **What
the subsequent work bought is the middle of the distribution**: 26 of the 30 now score
under 5%, against 16 under 6.4% before, and with the one outlier set aside the range is
1.4–6.6%. The outlier is a separate matter, described below. ASR did not move between the
two runs - weighted WER 14.5% to 14.1% - and half a point is smaller than the gap two
identical configurations have already shown.

WER and CER are against the ERR Arhiiv transcripts over 490k characters. Those are
machine output themselves rather than a gold reference, so an error in them counts against
the extension and an agreed error counts for it. The scorer lowercases and strips
punctuation and does nothing else, so a reference `23` against a recognized
`kakskümmend kolm` is scored as several word errors. The measured figure therefore
includes writing-system differences alongside recognition errors. The speaker annotation
is separate, and was done by hand.

Four things the breakdown says:

- **MISS stays within 0.1–4.1% and FA within 0.2–2.0% in every one of the 30.** Finding
  speech is uniform across all 8.4 hours. Nearly all the variance is **CONF**, 0.7% to
  13.2% — the remaining problem is *who spoke*, not *whether anyone did*.
- **The collar costs a flat ~2.8 points** (3.6% → 6.4%), about the gap the frozen run had.
  A DER quoted without its collar is not comparable to anything.
- **DER and WER are independent**, measured: `r = +0.03`. An episode can be the best in the
  set on one axis and the worst on the other. Correlations with episode length are weak
  too (DER `-0.31`, WER `+0.24`).
- **Era no longer separates the set.** Median DER by stratum: ≤2009 **3.3%**, 2010–2019
  **3.1%**, 2020–2026 **3.4%**. The frozen run had a 13.6% median in 2020–2023, the
  remote-participation era, and that gap is gone. Every stratum's worst episode is now
  within 5.4–6.2%, apart from the one outlier below.

One genuine outlier: `kultuuriajaloolane-karl-veski` at 31.3%, against 6.6% for the
next episode. It is a four-minute interview whose two men the Stop-time pass labels as one
person. The embeddings are not the problem — twenty other episodes contain a closer pair
of voices and separate it, and the live labels on this one were right — the unsupervised
final clustering is what does not recover the pair reliably. Routing short recordings to a
different clusterer avoided the merge but cost a two-minute recording its correct answer,
so the routing was removed; [docs/TUNING.md](docs/TUNING.md) has the measurements.
`nr-22088`, the outlier of the frozen run at 24.0%, now scores 4.4%.

An earlier partial run of 22 episodes looked bimodal, and that reading was wrong: the
remaining 8 filled the gap completely. It is recorded here because it is the kind of
pattern that is easy to believe and cheap to check.

### The harness

`experiments/` holds the scoring, replay and measurement scripts: `evaluate_der.py`, which
produces the DER numbers above, WER scoring against ERR transcripts, and the offline probes
behind the constants in [docs/TUNING.md](docs/TUNING.md). The material they run on is not
redistributed — ERR audio and transcripts, and the hand-made speaker annotation — so they
need it fetched or made locally.

The harness exists so that a claim about a change can be checked instead of asserted, and
[docs/TUNING.md](docs/TUNING.md) records several ideas that looked obviously good and
measured out negative.

### What fixing the clocks did to it

Earlier, on the first eight annotated episodes (91 minutes), the same scoring gave:

|        | DER      | MISS     | FA   | CONF     |
| ------ | -------- | -------- | ---- | -------- |
| before | 33.8%    | 11.8%    | 4.9% | 17.1%    |
| after  | **8.9%** | **0.8%** | 3.9% | **4.3%** |

Nothing in the clustering changed between those two rows. Three separate defects, in three
files, all of which moved the transcript along the time axis without making it look wrong:
a sample counter that rounded away a third of a sample per frame; line times read from the
media clock when a line *arrived*, which is after the whole pipeline; and word times
compared against a ceiling on a different axis, which silently turned them into the moment
a segment was committed.

MISS collapsing from 11.8% to 0.8% is the tell. Most of what looked like a diarization
problem was lines not covering the speech they described — and CONF fell with it, because
a line landing on the wrong turn takes its speaker label to the wrong place too. What was
read for weeks as the clustering over-splitting was in large part a timing error.

That is also the argument for the harness. None of the three was visible by reading a
transcript; all three were obvious the moment something measured them.

## Known limitations

- **Diarization quality depends on the channel.** Distinct, turn-taking speakers in a
  studio work well; telephone-grade audio, crowd noise and overlapping speech remain
  harder material. The latest 30-episode run no longer shows the old remote-participation
  era gap, but it is still a broadcast-news evaluation rather than evidence for noisy
  rooms or telephone calls.
- **A pair of similar voices can be merged by the Stop-time pass.** The current outlier is
  a four-minute interview at 31.3% DER where two men end up as one speaker, although the
  same recording's live labels keep them apart and other episodes separate closer pairs.
  The other 29 episodes stay below 10%, 26 of them below 5%. Routing short recordings to the
  agglomerative clusterer avoids this particular merge, but it cost a two-minute recording
  its correct answer, so it is not done; see docs/TUNING.md.
- **Speaker labels are provisional until Stop.** During capture the panel shows the online
  registry's guess; the whole pool is regrouped when the recording ends, and labels can
  change then.
- **Line times run about a quarter second behind the sound.** Measured against the VAD's
  own acoustic onset: a median 248 ms (n=30). A transducer emits a token slightly after it
  hears it, and the threshold the VAD crosses is itself a little into the rise. Against the
  Päevakaja reference the gap reads 460 ms, but roughly half of that is the reference's own
  convention — its boundaries come from an RTTM, which marks onset early. That half is
  deliberately **not** subtracted: it would improve the score and make the times wrong.
- **Fast dialogue still shares a line.** In a quiz format the answer follows the question
  inside the VAD's 384 ms hangover, so no pause is detected, and question and answer end up
  in one line and one cluster. A pause detector cannot see a speaker change that has no
  pause; the next step is a dedicated online speaker-change model.

  Measured on a *Kuldvillak* episode, where question, answer and the host's "Õige"
  cycle every few seconds: 40% of lines came back under 0.4 confidence, and the lines
  scoring **0.00** were all the host's one-word confirmations, filed under whichever
  player had just answered. Three separate limits stack there — the segmenter glues
  turns that have no pause between them, the embedder puts two women in one cluster
  while separating the two men, and the ASR struggles with fast studio speech and
  names. Only the first is ours to fix, and no clustering can repair a line that was
  already written with two people on it.

  The confidence score is worth trusting here: it was lowest exactly where the labels
  were wrong.
- **SRT cannot span two sources.** Cues are sorted by time, so a second recording starting
  at zero would be interleaved into the first rather than appended. The button is disabled
  for a whole-transcript export and subtitles are taken one section at a time.
- **Playback-position timestamps need reachable media.** They fall back to
  elapsed-since-start for live streams (`duration === Infinity`), cross-origin iframe
  players and Web Audio sources.
- **Tab and microphone audio only.** The extension does not capture desktop/system audio.
  In a capture with both, the microphone is one speaker, "Mikrofon", however many people
  sit behind it.
- **The JSON export is user-facing**, not a full debug dump. It includes readable
  timestamps, optional millisecond boundaries, speaker labels, confidence and text; it
  deliberately omits internal routing fields.
- **Long subtitle cues are not split.** A cue is one sentence, and the pipeline never
  breaks a line mid-sentence — of 674 cues over 7 s, none contained an internal sentence
  boundary. Splitting them would mean inventing a time inside a sentence we did not
  measure, so they stay long (worst case 14.7 s) and wrap over more rows instead.
- **An SRT is only a subtitle if zero is the start of the media.** Where the clock bridge
  is unavailable the times count from the start of the capture; the button says so on
  hover, but the file itself cannot.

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

TranskribEST is MIT licensed. It **redistributes** the models and runtimes below inside
the built extension, so their notices travel with it. Full detail in
[NOTICE.md](NOTICE.md); licences were verified against each project's own metadata on
2026-07-29, and none of the bundled models is gated.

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

| Component               | Source                                                                                        | Licence |
| ----------------------- | --------------------------------------------------------------------------------------------- | ------- |
| Estonian frequency list | [hermitdave/FrequencyWords](https://github.com/hermitdave/FrequencyWords) (`content/2018/et`) | MIT     |

The word list is derived from OpenSubtitles data and used only as a membership test —
"is this string an Estonian word" — to repair split words. No subtitle text is
redistributed.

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

No diart code is included, so this is credit rather than a licence obligation. What is not
from diart: re-clustering the whole pool with HDBSCAN at Stop, and the
voice gallery that carries names from one recording to the next.

**Kiirkirjutaja** ([alumae/kiirkirjutaja](https://github.com/alumae/kiirkirjutaja)),
TalTech's live Estonian transcriber, gave the ASR worker one idea: before a turn is
finalized, feed a short tail of silence so that the streaming decoder's lookahead can
finish the last word instead of cutting it off. Kiirkirjutaja pads about 0.66 s, the
worker 0.6 s (`TAIL_PADDING_SECONDS`). Again the idea, not the code.

## Licence

MIT — see [LICENSE](LICENSE).
