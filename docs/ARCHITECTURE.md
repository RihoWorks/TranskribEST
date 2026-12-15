# Architecture

TranskribEST turns tab or microphone audio into a live, speaker-labeled,
punctuated transcript in the browser. The sources are separate modes. This document
describes the moving parts, how a spoken sentence travels through them, and the choices behind
the ASR, text segmentation, and speaker stages. Threshold rationale lives in
[TUNING.md](TUNING.md).

## Contexts

A Chrome MV3 extension runs code in several isolated contexts. This one uses
four extension contexts plus four Web Workers:

| Context            | File                                       | Responsibility                                                                                                                                                           |
| ------------------ | ------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Service worker     | `src/background.ts`                        | Capture/offscreen lifecycle, message routing, seq ordering, session persistence.                                                                                         |
| Offscreen document | `src/offscreen/offscreen.ts`               | Owns the audio graph and orchestrates workers.                                                                                                                           |
| Content script     | `src/content/overlay.ts` (+ `overlay.css`) | The in-page transcript panel; reads media playback time.                                                                                                                 |
| Info page          | `src/info/info.html`                       | The extension's own explanation of what it does, what it stores, and how long the Stop pass takes.                                                                       |
| ASR worker         | `public/workers/sherpa-asr.worker.js`      | sherpa-onnx streaming Zipformer (classic worker, WASM via `importScripts`).                                                                                              |
| Segmenter worker   | `src/workers/segmenter.worker.ts`          | Sentence segmentation over ASR punctuation + frequency-based split-word repair.                                                                                          |
| Speaker worker     | `src/workers/speaker.worker.ts`            | ECAPA speaker embeddings, pyannote segmentation, clustering (ORT Web). Features come from `src/workers/fbank.ts`; clusterers and thresholds from `src/workers/speaker/`. |
| VAD worker         | `src/workers/vad.worker.ts`                | Silero speech offset detection for ASR soft commits.                                                                                                                     |

`src/offscreen/offscreen.ts` owns capture lifecycle and cross-worker orchestration.
The deterministic mechanics around it live beside it: serial worker requests,
bounded and rolling audio buffers, segmented-line timing, speaker-boundary routing,
turn-to-line mapping, and runtime delivery/status tracking. These helpers do not own
the browser capture lifecycle and are tested without browser media APIs.

The message shapes are owned by protocol-specific modules under `src/types/messages/` -
`control` (panel to background to offscreen), `overlay` (what reaches the panel, and the
snapshot parked for it), `asr`, `segmenter`, `speaker`, `vad`, and `common` for what several
of them share. There is no barrel re-exporting them: every import names the protocol it
depends on, so what a file talks to is visible at its first line, and there is only one
path to each type. A context that spans several protocols - the offscreen document talks to
all four workers - imports from several modules, which is the honest picture of it.
`src/voice/` is shared rather than a context: the stored voice prints, the gallery that
groups them per person, and the cosine helpers, used from both the worker and the panel.

## End-to-end flow

```text
       chrome.tabCapture / getUserMedia
                     |
                     v
  +---------------------------------------------------+
  |              offscreen document                   |
  |                                                   |
  |  AudioWorklet (mono, framed)                      |
  |     |          |             |                    |
  |     |          |             +--> rolling diar     |
  |     |          |                  5 s windows      |
  |     |          |                  / 0.5 s commits  |
  |     |          +--> VAD worker --VAD_OFFSET--+     |
  |     |                                       v     |
  |     +-----------------------------> ASR SOFT_COMMIT|
  |                                                   |
  |  ASR worker --ASR_SEGMENT--> speaker worker       |
  |     |  \                         |                |
  |     |   `--ASR_PARTIAL           +-- attribution -+
  |     |                                             v
  |     |                                segmenter worker
  |     |                         sentence cut + word repair
  |     +---------------------------------------------+
  |                         |
  |                         v
  |          TRANSCRIBE_TEXT (seq, atMs, speaker)
  +-------------------------|-------------------------+
                            v
                    background (seq order)
                            v
                 TRANSCRIBE_OVERLAY_TEXT
                            v
                      content overlay
```

1. **Start.** The overlay asks the background to start. The background opens (or
   reuses) the offscreen document. Tab mode passes a `tabCapture` stream id;
   microphone mode opens `getUserMedia` after permission. The offscreen document
   builds the audio graph and warms the workers.
2. **Capture.** An `AudioWorkletNode` downmixes to mono and emits fixed frames.
   Tab playback continues through a separate monitor gain path that can be muted
   for the listener without stopping capture; a muted sink keeps the graph pulling
   audio. Microphone audio is never played back.
3. **ASR.** Each frame is streamed to the ASR worker. It publishes a rolling
   **partial** hypothesis (the live line) and commits **segments** on VAD soft
   commit, word-count safety commit, or acoustic endpoint.
4. **Speaker.** Audio is buffered briefly - contiguously, silence included - for live speaker probes and
   per-segment attribution. In parallel, the offscreen document sends rolling
   DIART-style 5 s diarization windows every 0.5 s to the speaker worker. The
   worker keeps embeddings and time spans, not the original audio chunks.
5. **Text segmentation / repair.** Segment text is buffered, cut into finalized
   sentence-like lines using the ASR's own punctuation, and passed through a
   frequency-scored split-word repair.
6. **Display.** Finalized lines carry a `seq`, a timestamp, and speaker info to
   the background, which forwards strictly-newer lines to the overlay.
7. **Stop.** The pipeline is drained first so nothing in flight is lost: the ASR
   worker finalizes its current hypothesis (`FLUSH`), that tail runs through
   speaker attribution and text segmentation, and the segmenter buffer is
   force-flushed (`FLUSH`). Then the offscreen document waits for any rolling
   diarization pass, flushes the final partial chunk, asks the speaker worker to
   cluster the whole retained diarization pool, relabels the transcript in place,
   runs the final cross-line boundary repair, and tears the audio graph down.

## ASR (streaming Zipformer)

`public/workers/sherpa-asr.worker.js` runs the TalTech Estonian+English streaming
Zipformer inside a sherpa-onnx WASM package (see [BUILD_WASM.md](BUILD_WASM.md)).
It is a classic worker because the sherpa glue loads its WASM via `importScripts`.
The project currently uses this bilingual et+en package directly; there is no
language picker.

- A single persistent stream is fed every frame; no pause-cutting upstream, so the
  recognizer's own endpointer sees the silence it needs.
- **Partial**: a rolling window of the last words, throttled (~250 ms), shown as
  the dim live line.
- **Segment (VAD offset)**: the Silero VAD worker tracks speech with hysteresis.
  When it detects a speech->silence offset, the ASR worker commits only the
  stable part of the current hypothesis with `final: false`, using the same
  volatile-tail rule as the word-count path. Audio silence is not proof that the
  decoder has finished its lookahead, so the last few words stay live instead of
  being cut too early.
- **Segment (word count)**: as insurance for pauseless monologue, a mid-utterance
  segment is also committed once enough stable words pile up past what was sent
  (`SOFT_SEGMENT_WORDS`, keeping a volatile tail).
- **Segment (idle flush)**: if a VAD offset has left that volatile tail hanging
  and no new hypothesis arrives for `IDLE_ASR_FLUSH_AFTER_SILENCE_MS`, the ASR
  worker finalizes the current stream with the normal tail padding and emits the
  remainder. The offscreen routes this idle tail straight to the segmenter with
  the last known speaker, because the original speech audio was already consumed
  by the stable commit; the Stop-time diarization pass can still relabel it.
- **Segment (endpoint)**: on an acoustic endpoint the remainder is committed with
  `final: true` and the stream resets. Before reading the result the stream is
  padded with `TAIL_PADDING_SECONDS` (0.6 s) of silence so the decoder's lookahead
  finishes the last word instead of biting it off.
- Decoding is `greedy_search`; endpoint trailing silence is `2.2 s`. Beam search
  was tried twice and reverted both times. The second time its word endings
  held, but where it is unsure of a word it puts the model's `---` in its place, deleting
  it; greedy writes something a reader can still repair. See TUNING.md, "Beam search
  again, without the cut".

## Text Segmentation And Split-Word Repair

`src/workers/segmenter.worker.ts` loads no model. The ASR
emits casing and punctuation natively, so this worker is now a stream buffer,
sentence cutter, and conservative ASR split-word repair stage:

- It buffers raw ASR words across segments and cuts on sentence-final punctuation,
  but only when a sentence reaches `MIN_SENTENCE_WORDS` (stray fragments merge
  forward).
- It fuses acoustics and punctuation: an endpoint only ends a line if the ASR's
  own punctuation says the buffer ends a sentence; otherwise the last sentence is
  held back.
- It holds even a confirmed last sentence for `LAST_SENTENCE_HOLD_MS` (~800 ms):
  the final boundary in a live stream is the least stable, so it waits for the
  next segment to confirm or revise it, then flushes on a timer. The offscreen
  tracks this as a delayed result so the held line still lands with the right
  speaker.
- It has a `MAX_BUFFER_WORDS` safety flush at the last clause boundary so text
  never sits buffered too long.
- On Stop, a `FLUSH` command force-emits everything still buffered (held sentence
  plus any trailing clause), so the last words spoken always reach the transcript.
- After the final speaker pass, the same worker gets a `REPAIR_LINE_BOUNDARIES`
  request with neighbouring transcript rows and their final speaker ids. This
  catches conservative split-word repairs that were not safe inside one streaming
  batch, while still refusing joins across a speaker change.

The same worker also repairs obvious split words produced by streaming ASR, such
as `is tungi -> istungi` or `peato imetaja -> peatoimetaja`.

The repair uses `public/wordlist/et.txt`, generated by
`npm run wordlist` (`scripts/build-wordlist.mjs`). The current format is
`word count`; old
one-word-per-line lists still load with count `1`. Rather than only checking
membership, the worker runs a small Viterbi-style dynamic program over adjacent
tokens:

- "keep this token" is scored with the token's log frequency;
- "join this token with the next one" is considered only when the shape is safe
  (no punctuation boundary, lowercase tail, merged form exists) and there is
  lexical/frequency evidence;
- the best local path wins, so strong cases like `is tungi` can merge while
  ordinary two-word phrases like `ta on` or `kaks maja` stay apart.

This is not a separate ML model; it is a lightweight local language-model-style
score over the bundled frequency list.

## Speaker Diarization

Three layers work together: a low-latency **online attribution** path for routing
fresh ASR segments, a **rolling offline diarization** pass that corrects recent
lines while capture continues, and a final **global re-cluster** on Stop for a
cleaner finished transcript. A fourth is optional and separate:
**cross-recording voice memory**, which is the only layer that carries a name past
the end of a recording.

The first two layers follow the design of [diart](https://github.com/juanmc2005/diart)
(Coria et al., ASRU 2021): rolling pyannote segmentation, overlap-aware embeddings,
never merging two speakers active in the same window, and an online registry with a
new-speaker and an update threshold - hence the `DIART_*` names below. It is credited in
the README under Prior work. The whole-pool HDBSCAN re-cluster and the voice memory are
not from it.

The online attribution path is intentionally provisional. The rolling pass keeps
adding speaker embeddings and turns to the retained pool during capture, then
relabels only recent rows; old rows are locked for UI stability and the whole pool
is reconsidered only on Stop.

### Embedding (ECAPA On ORT Web)

`src/workers/speaker.worker.ts` runs the WeSpeaker **ECAPA-TDNN(512)** ONNX
directly on `onnxruntime-web` (single-thread WASM, assets from `/vendor/`). The
model takes 80-dim kaldi-style log-mel fbank and returns a 192-dim embedding, so
the worker computes features itself:

- 25 ms frames / 10 ms shift, per-frame DC removal, 0.97 pre-emphasis, povey
  window, 512-point FFT, power spectrum, 80 triangular mel filters, natural-log.
- Per-utterance CMN (subtract each mel dimension's mean). A global amplitude scale
  cancels under CMN, so waveform level need not match kaldi's int16 range.
- This matches `torchaudio.compliance.kaldi.fbank` defaults that WeSpeaker uses.

Before features are computed, a **Silero VAD (v5)** pass over the segment keeps
only its speech windows (512 samples at 16 kHz, padded a little around each), so
silence and non-speech gaps do not pull the embedding around. If VAD is
unavailable or finds almost nothing, the full segment is embedded instead.

This is the *only* place silence is removed from the speaker path. The offscreen
buffers every frame, so the segment reaching the worker is contiguous audio, not a
splice of the loud parts: each splice point was a step in the waveform that the
fbank read as a broad-spectrum transient, and it compressed the segment's timeline
so a change-scan split no longer pointed at the moment it was found. One VAD pass
per segment now serves the length gate, the change scan and the embedding, so
"long enough to embed" (`MIN_AUDIO_SECONDS`) measures speech rather than elapsed
time, and `MAX_AUDIO_SECONDS` caps the speech that reaches ECAPA rather than the
raw buffer.

ECAPA replaced an earlier Transformers.js WavLM embedder: it separates similar
voices better, and dropping Transformers.js from this worker cut its bundle and
runtime memory sharply. ECAPA's cosine scale is lower than WavLM's, so the
thresholds below and the displayed confidence are rescaled to it.

### Online Clustering

- Two triggers: a rolling **probe** (a ~2.4 s window, at most once per second) to
  catch turn changes early, and a **segment attribution** per committed ASR
  segment (which is what actually labels a line).
- Clusters are centroids updated by a weighted running mean. A new speaker is
  created only when the best match is below `NEW_SPEAKER_THRESHOLD` and the same
  decision repeats for `SEGMENT_CONFIRM_HITS`/`PROBE_CONFIRM_HITS` in a row,
  which suppresses spurious clusters on ECAPA's tighter scale.
- The active speaker is sticky (`ACTIVE_STICKY_THRESHOLD`, `SWITCH_MARGIN`) so
  brief dips do not flip the label.
- The overlay percentage is `displayConfidence(cosine)`, a remap of ECAPA cosine
  into a readable 0-99 % range. It is an absolute scale rather than a comparison
  against the other candidates, and it never reaches 1.0 - see "The two 0-1 numbers
  the panel shows about voices" below.

### Rolling Offline Diarization

The offscreen document no longer stores the whole session audio. Instead it keeps
only the current 16 kHz mono rolling context, including silence so the chunk's
timeline stays aligned with transcript elapsed time. The timing follows the
DIART streaming recipe: a 5 s context updated every 0.5 s.

- A rolling pass is scheduled once a 5 s context is available and at least
  `ROLLING_DIARIZATION_STEP_SECONDS` (`0.5 s`) of new audio has arrived.
- Each submitted buffer keeps a 4.5 s tail as overlap for the next submit. If the
  worker falls behind, the next submitted buffer can be longer than 5 s; the
  worker catches up by sliding 5 s windows through it at the same 0.5 s step
  instead of dropping speaker audio.
- The overlap is context only. Each 5 s window commits only the fresh strip after
  `commitStartMs` (normally the newest 0.5 s) to the retained speaker pool, so the
  same turn is not stored ten times just because it was visible in ten rolling
  contexts.
- The speaker worker runs pyannote segmentation over each full 5 s window, pools
  each local speaker run into ECAPA embeddings, and appends those embeddings and
  time spans to a retained diarization pool. Turn spans keep the whole local
  speaker activity, but embeddings prefer frames where pyannote sees that local
  speaker alone; overlapped frames are used only when there is not enough clean
  speech for a stable vector. Clean spans are converted to raw fbank frames
  separately, concatenated at feature level, and cepstral mean normalization is
  applied once over the combined feature sequence before ECAPA sees it. This
  avoids waveform-level splicing artefacts while keeping one ECAPA call per run.
  The embedding path tracks two durations: `embedSec` is the amount of fbank
  context that actually reached ECAPA and gates whether a vector is reliable
  enough to update an online centroid, while `committedSec` is the actual fresh
  timeline duration used as the centroid weight, speaker-duration thresholds, and
  phantom cleanup. Simultaneously active local speakers create cannot-link
  constraints for clustering. The original audio buffer is transferred and then
  discarded.
- A run whose clean-frame share falls below `BLEND_MIN_CLEAN_RATIO` is marked
  `blended`: too much of it is two people talking at once for the vector to
  describe either. Blends are demoted before the noise fold and excluded from any
  print the store learns. Without this, overlapped speech produced whole phantom
  speakers made of nobody - found on a lecture recording.
- Rolling diarization has backpressure: only one pass runs at a time, intermediate
  requests are coalesced, but committed audio coverage stays contiguous. If the
  worker falls behind, the next submitted buffer may be longer and the worker
  slides through that backlog; it must not advance `commitStartMs` past
  unprocessed audio.
- After each chunk, the offscreen asks the worker to cluster the retained pool and
  relabel only recent, unlocked transcript rows. Rows older than
  `ROLLING_DIARIZATION_LOCK_DELAY_MS` (`30 s`) are left stable during live
  capture so the UI does not churn forever.
- On Stop, the offscreen waits for any in-flight rolling pass, flushes the final
  partial chunk if at least `MIN_DIARIZATION_CHUNK_SECONDS` (`1 s`) of new audio
  arrived after the previous submit, and then relabels the whole transcript
  (`minLineAtMs = 0`). `FINAL_OFFLINE_RELABEL_ON_STOP` keeps this final pass
  explicit so experiments can isolate rolling behavior when needed.

The result is that memory grows with embeddings/turn metadata, not with hours of
raw audio, while Stop no longer has to run segmentation over the entire recording.

### Global Re-Cluster

Both rolling diarization and Stop use the same retained diarization pool. The
current live path uses a DIART-style online speaker registry (`assignDiartSpeaker`).
Nothing is clustered during capture; it is nearest-centroid assignment with a
threshold, run incrementally:

1. The run's embedding is compared by cosine against every existing speaker centroid.
2. If the best is far enough away - `1 - bestSim > DIART_DELTA_NEW`, i.e. a similarity
   below 0.45 - a new speaker is opened.
3. Otherwise it joins the nearest. It is folded into that speaker's speech-weighted
   centroid only if the run is clean enough (`DIART_RHO_UPDATE`) and long enough
   (`DIART_MIN_UPDATE_SECONDS`); a dirty or brief run takes the label without
   reshaping the voice.

**This is greedy and one-way.** A decision made at second 12 is never revisited while
the capture runs, because the pass only ever sees one run at a time against the
centroids as they stand. That is the whole reason the Stop pass exists: HDBSCAN sees
every segment at once and can say that two live speakers were one person, which no
incremental rule can discover after the fact.

The registry serves the rolling passes. **The Stop pass regroups everything with
HDBSCAN**, at full width since the PCA projection came out, and with the rolling registry above `HDBSCAN_MAX_SEGMENTS` where HDBSCAN
can no longer see the pool whole.

**Excess-of-mass may not swallow a second speaker.** EOM selects a parent over its
children when the parent is more stable than the children together, and a small child
beside a large one usually loses - which is how a host who talks less disappeared into one
who talks more. `SplitGuard` keeps the children when two of them each carry 30 s of speech
and a pair of them sounds like two people (centroids below the same-voice bar). On the
thirty-episode corpus it fired once, on the one interview where it should, and it undid
the same merge on a podcast and an Algorütm episode; without the similarity condition it
split one person in two, six times. See [TUNING.md](TUNING.md).

Both of its quadratic phases hold no matrix: core distances keep one k-nearest list per
point, and Prim's computes distances as it goes. The core phase walks the triangle rather
than the square, since a distance serves both of its endpoints - measured at about 1.6x on
the whole pass over all 14 stored pools, with identical labels on every one of them. The
summation order is deliberately left alone there; see [TUNING.md](TUNING.md) for the
unrolling that was 1.7x faster again and turned 17 clusters into 18.

**A pinned speaker count goes to k-means instead** (`USE_KMEANS_WHEN_PINNED`).
HDBSCAN reads the count from density and has nowhere to be told one, and
the agglomerative routes that used to take this case have to squeeze their merge loop
to reach k, which is exactly where a pinned k and the cannot-link constraints work
against each other. See docs/TUNING.md.

HDBSCAN labels segments it will not place as noise; `foldNoiseIntoClusters` assigns
each to the nearest cluster centroid, but only above a floor - a segment close to
nothing stays unplaced rather than being forced somewhere. Two gates sit around the
result. If more than `HDBSCAN_MAX_NOISE_FRACTION` of the pool comes back as noise,
the shape is not believable: that is what ONE speaker looks like to a density
clusterer, so the whole pool's coherence is tested, and if it reads as a single voice
everything becomes one speaker (`hdbscan-solo-rescue`). If HDBSCAN finds no clusters
at all, the pass declines and the online labels stand.

Average linkage was the Stop path before that, and was measured better than the
registry on broadcast news as well as on quiz material (97.4% vs 97.3% purity, 94.8%
vs 90.7% coverage, one glitch against eight) - but it is unstable across repeat
captures of the same audio in a way HDBSCAN is not. What survives of it is the rolling
grouping path for unlocked recent rows; once a row is older than
`ROLLING_DIARIZATION_LOCK_DELAY_MS`, live capture leaves it alone until Stop. The
checkpoint seal it also drove has been removed. `USE_AVERAGE_LINKAGE`
switches it off. See docs/TUNING.md.

- Average-linkage agglomerative clustering merges the most-similar allowed pair
  until it drops below `CLUSTER_MERGE_SIM`; that stopping point sets the speaker
  count. It still accepts a target count, but no final pass gives it one any more -
  a pinned count goes to k-means. pyannote-derived cannot-link constraints forbid
  merging local speakers that were active at the same time.
- In auto mode, a second absorption pass folds too-brief clusters into their
  nearest neighbour above `SMALL_CLUSTER_MERGE_SIM`, cleaning up stragglers
  without erasing a real short speaker just because it has one segment.
- `foldOpeningOutlier` handles the opening-line phantom: a short greeting yields an
  unreliable embedding that survives as its own speaker-1 while the real voice
  becomes speaker-2. A lone opener is folded into an established dominant voice
  when it plausibly matches (`OPENING_FOLD_MIN_SIM`), so a genuinely different
  opener still stays separate.
- A conservative outlier cleanup runs on the paths that reach the bottom of
  `finalizeOfflineDiarization` - k-means for a pinned count, and the online-label
  last resort. **It does not run on the HDBSCAN or registry passes**, which return
  before it; those have the noise fold instead. That narrowing is history rather
  than design: the cleanup was written when average linkage was the Stop path.
  Whether HDBSCAN's answer would also gain from it is unmeasured. It recomputes
  group centroids and moves only a segment clearly closer to an established target
  than to its own group, honouring cannot-link, and never creates speakers, splits
  clusters, or touches marginal cases.
- Speakers are numbered by first appearance; the result (`seq -> speaker`) is sent
  to the overlay, which rewrites the labels, preserving any names the user set.
  Lines claimed by the rolling/global pass are marked `speakerSource: "offline"`
  in the panel's internal state; uncovered lines keep their live guess and remain
  `speakerSource: "live"`. User JSON export leaves this routing field out.

Toggle the rolling/global path with `OFFLINE_RELABEL_ENABLED` in the offscreen
document.

**Known edge:** when a speaker change lands mid-segment and the sentence is split
across the boundary, the segment's embedding is stored under a `seq` that the
split assigned to the previous speaker, so the re-cluster can mislabel that one
boundary line. Narrow, but present while relabel is on.

### Cross-Recording Voice Memory

Everything above labels one recording: speaker 1, speaker 2, gone when the tab
closes. Voice memory is the separate layer that carries a NAME from one recording
to the next, and it is the only part of the system that writes anything durable
about a person. **Off by default**; see [PRIVACY.md](../PRIVACY.md).

`identifyClusters` in `src/workers/speaker/identity.ts` runs after every final
clustering pass - not inside the HDBSCAN branch, which is where it used to live and
which silently meant any pool taking another route remembered nothing at all.

**A name can also appear before Stop.** `nameRollingSpeaker` applies the same naming and
coherence bars to one online id, once it holds `ROLLING_NAME_MIN_SECONDS` of clean speech,
and the rolling chip carries that name instead of "Kõneleja N". It stores nothing, offers
nothing and decides once; the Stop pass owns the final label and overwrites all of it.
Measured leave-one-show-out on 30 recordings: 143 of 146 names correct, never the same name
on two chips at once, and every rolling-only error corrected at Stop. See
[TUNING.md](TUNING.md), "A stored name on a rolling chip".

**A person is a gallery of prints, never one averaged centroid.** `src/voice/gallery.ts`
keeps one print per recording the person was heard in, grouped by an `identity` key
(profiles the user merged share one; an unmerged profile is its own identity). The
reasoning is the same one that put HDBSCAN at Stop: averaging each new recording into
a running centroid is greedy online centroid linkage, an irreversible merge decided
without the data still to come. A print is 768 bytes while in working memory; persistent
storage quantizes each vector to int8 with a per-vector scale and base64 encoding, which on
the validation corpus takes the whole store from 1833 KB to 203 KB for 454 prints. The
decode restores unit length, because `cosineSimilarity` is a bare dot product and every bar
that reads these vectors is calibrated against unit ones. Over all 102 831 pairs of that
corpus the round trip moves a score by 5.3e-4 on average, and not one pair changes which
side of the naming, gallery or coherence bar it is on; see [TUNING.md](TUNING.md), "Storing
a voice print as int8". The storage codec still reads the original float-array format and
migrates it on startup. Prints buy three things a centroid cannot - a bad one can be dropped, the gallery can be
re-clustered later, and prints that stop agreeing reveal that an "identity" has become two
people. They do not
buy a better score: an averaged centroid and a mean of per-print scores separate
identically, so prints are combined into one vector whenever a comparison needs one.

**Four bars, and each one leans the same way** - toward saying nothing rather than
saying the wrong name. Full rationale and measurements in [TUNING.md](TUNING.md).

| Bar                                 | Job                                                                                 |
| ----------------------------------- | ----------------------------------------------------------------------------------- |
| `IDENTIFY_COSINE_THRESHOLD` (0.75)  | Apply a stored name to a cluster.                                                   |
| `IDENTIFY_SUGGEST_THRESHOLD` (0.65) | Close, but not applied - the panel offers it and a click decides.                   |
| `PROFILE_MIN_COHERENCE` (0.75)      | A cluster too internally mixed to be one voice is not stored under a name.          |
| `GALLERY_ADD_THRESHOLD` (0.85)      | How sure a match must be before this recording's print joins that person's gallery. |

The coherence gate exists for a specific failure: naming a cluster that actually
holds two people freezes a blended print into the store forever. Segments marked
`blended` by the overlap check are excluded from the print for the same reason.
A print the pass builds, recognises, and then refuses to write is not discarded -
`offerRefusedPrints()` hands it to the panel, where the user can overrule.

**The panel side** is a single "Mäleta hääli" button that opens the voice list; the
on/off switch lives inside it, so stored voices can still be inspected and deleted
while memory is off. Each voice lists its prints with a date, a size, and an
`agreement` figure (see below), a delete button per print, and one for the whole
voice. Deletions are disabled during the Stop pass, since the pass is mid-flight in
the worker's copy of the store.

**The worker's copy is refreshed at three points**, because a speaker worker outlives a
capture and the rolling pass now reads the store too: at every Start, before the final
pass, and whenever the memory switch moves while a capture is running. Switching memory off
mid-capture clears the names already on the chips without discarding the speaker evidence
behind them - the ids keep their centroids and their accumulated speech, they just go back
to being numbers.

### The two 0-1 numbers the panel shows about voices

They look alike, they are both cosine-derived, and they mean opposite things. Worth
keeping straight before reading either one as a verdict.

**The speaker chip's percentage** is `displayConfidence(cosine)` in
`src/voice/math.ts`:

```
confidence = clamp((cosine - 0.2) / 0.65, 0, 0.99)
```

A linear remap, not a probability. 0.2 maps to 0 and 0.85 to 1.0, chosen to spread
ECAPA's useful band across the visible range. A displayed 83 % is a raw cosine of
0.74.

**It never reads 1.0, and should not.** That would require bit-identical embeddings.
Two recordings of the same person land around 0.7-0.85 on this model and different
people around 0.3-0.5, so 0.74 is a solid same-speaker match rather than a weak one -
the function is explicitly clamped at 0.99 so it cannot claim otherwise.

**And it is an absolute scale, not a comparison against the alternatives.** Two
different people can both show 83 %; that means each matched its own stored print at
about 0.74, not that the two are being confused. The quantity that would actually
answer "is this the right person" is the MARGIN between the best and second-best
match, and the panel does not show it anywhere. If the chip is ever made to mean
"right person" rather than "close to this print", the margin is the number to
surface.

**The voice list's per-print `agreement`** is a comparison, and its direction is
inverted: it is how close that print sits to the nearest OTHER print of the same
person. **Low is good** - the print covers something the others do not. A high value
marks a near-duplicate that can be deleted, which is what its tooltip says. Reading
it as "how sure are we about this voice" gets it exactly backwards.

## Timestamps

The authoritative timestamp is chosen in the overlay from the playing media
element's `currentTime`, so a mid-video start shows its true position and a
Stop/Start keeps counting instead of restarting at `00:00`. It falls back to the
offscreen's elapsed-since-start when the position is not meaningful or reachable.
Finite-duration media is labelled `timeBase: "media"` and can be used for
click-to-seek after Stop. Live streams often expose a `currentTime`, but in
practice that value may be only a buffer clock starting from capture/playback, not
the stream's visible elapsed time. Those streams, cross-origin iframe players, and
Web Audio pages that expose no reliable finite media clock remain
`timeBase: "elapsed"`.

Crucially the position is captured when a line's **first live partial appears**
(near when the words were spoken), not when it finalizes seconds later after ASR +
segmentation. The overlay also records `endMs` when the final line lands. Joined
same-speaker continuation lines keep their original `atMs` and only update
`endMs`, so JSON export preserves the span of the whole joined line.

### Two clocks, and which one answers which question

There are two clocks in the system and they do not share an origin. Mixing them
inside one interval is the single largest timestamp error this project has hit, so
the split is deliberate:

|                       | clock                                             | why                                                                                          |
| --------------------- | ------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| **Where** a line sits | media `currentTime`, sampled at the first partial | The only clock on the media's own timeline, which is what an exported timestamp has to mean. |
| **How long** it ran   | offscreen audio clock, elapsed partial → final    | Origin-free, so a duration is correct even though the absolute value is not.                 |

The audio clock counts captured samples since Start, so its origin sits wherever
playback happened to be at that moment. Anchoring a line on it therefore shifts
the **whole transcript** by the capture-start offset - measured at a constant
5.5 s on `nr-15938`, which pushed that run's DER to 45.0% while the labels
themselves were fine (96.9% cluster purity once the shift was removed).

Media time is equally wrong in the other direction if it is read when the final
lands: by then segmentation and diarization have run and playback is past the
words. Hence sampling it at the partial and adding elapsed audio-clock time,
rather than reading either clock twice.

Because the media position is re-read at every partial rather than accumulated,
the anchor cannot drift. This matters for the failure the audio clock has and
media time does not: the two diverge by every second the tab delivers no audio
(ad break, buffering, paused player), and on an audio-clock anchor each such stall
would displace the entire remaining transcript permanently.

A final safeguard runs when each line is appended: the previous line's `endMs` is
trimmed to the new line's `atMs` if they would otherwise overlap. A final is
posted only after segmentation and attribution, so its own end estimate runs a
little long, while the next partial's anchor is measured closer to when speech
actually resumed. Overlapping lines claim the same speech twice, which scores as
false alarm and lets one speaker's label bleed over the next one's turn.

Both the batch width and that trim are floored at `wordCount / MAX_WORDS_PER_SECOND`
- the shortest time the line's own words could have taken. A batch measures zero
whenever the final lands in the same audio frame as the partial that opened it, and
without the floor every line in it is stamped `atMs == endMs`: a span no diarization
turn can overlap, so the line silently keeps its live guess. The floor is only ever
applied to a measurement, never in place of one.

ASR token timestamps are already used when they are complete enough: the worker
groups token times into words, the segmenter preserves per-line spans, and the
overlay converts those audio-clock spans onto the media timeline. What remains is
a residual lateness of a few hundred milliseconds, because the first usable ASR
evidence itself trails the true onset of speech and some batches still arrive
without trustworthy word timing.

## Overlay UI

`src/content/overlay.ts` renders a fixed right-side panel (collapsible to an edge
tab). Each finalized line shows a timestamp, a **color-coded speaker chip**
(`SPEAKER_COLORS` by speaker number), a confidence percentage once the transcript
is stopped, and the text. The in-progress ASR hypothesis sits in its own panel
below the transcript rather than trailing it as a line. Short
same-speaker continuation lines are joined so hesitant speech does not fragment.

**Rows are appended, not rebuilt.** An arriving line adds its own row; a relabel replaces
only the rows whose label changed. The whole transcript is rebuilt only where it has to be -
after the Stop-time boundary repair, on clear, and as the fallback when a row the relabel
wants is not in `transcriptRows`. Previously every arriving line rebuilt every row,
with its listeners, which made a capture quadratic in its own length - and it ran in the
page whose audio is being captured, competing with that page for the main thread.

The page DOM contains only an empty host for the panel. Markup and CSS live in a
closed shadow root, which prevents ordinary page scripts and styles from reading or
altering transcript rows. A reinjection replaces the host because a new script
instance cannot reopen the previous closed root; transcript state is then restored
from the background snapshot.

Clicking a speaker chip opens a **popover**: rename the speaker inline via the
pencil (applies everywhere and survives the final re-cluster), or reassign the
line to any speaker in the list (the active one is disabled). The list offers one
fresh speaker beyond those present, so a line can be split off to a new person.

When voice memory has something to say about a speaker, the popover carries it as a
choice rather than a fact: a name that scored between `IDENTIFY_SUGGEST_THRESHOLD`
and `IDENTIFY_COSINE_THRESHOLD` appears as a suggestion with confirm and dismiss
buttons, and a print the identification pass refused to store is offered for the
user to accept. Nothing from the store is applied silently below its bar.

The toolbar is stateful: while capture is idle it shows Start, speaker-count
selection, and the stopped-transcript actions; while capture runs the primary
control becomes Stop and export/clear actions are hidden. The monitor mute chip is
separate from tab muting: it only controls the audio played back to the user, while
capture and transcription continue. The "Mäleta hääli" voice list and the info
page remain panel-level controls.

While a capture runs the panel also shows how far behind the transcript is running
and, as a passive count, how much speech has entered the retained diarization pool
since the last final-quality clustering pass. Rolling passes may still relabel
recent rows, but the whole pool is not globally settled until Stop. During the Stop
pass itself a progress bar reports the clusterer's own progress; the offscreen
watchdog watches for that going silent rather than for the pass taking too long,
so a slow machine finishes instead of failing.

**Export** (TXT / SRT / JSON) is gated to a stopped transcript (`Idle`/`Error`),
since the final re-cluster has run by then and the labels are final. TXT is one
`[time] Speaker: text` line per entry beneath a header containing the full source URL;
SRT is numbered cues with `hh:mm:ss,mmm`
timings; JSON is a user-facing export: it keeps display time, raw `startMs`/`endMs`,
`timingSource`, speaker label, confidence, text, section metadata, and the full source
URL, but leaves out internal routing fields such as `seq`, raw speaker ids, and
`speakerSource`. Validation builds can additionally include diagnostics and embedding
dumps; release builds disable both flags.

One transcript can hold **more than one source** - the panel is not cleared between
recordings unless the user clears it - so when that happens an export scope selector
appears and the choice has to be asked rather than assumed. JSON describes what it
contains either way: a `sections` list with each part's own start when exporting
everything, or a single `section` marker when exporting one part.

**SRT is the exception and is blocked for a multi-source export.** Cues are sorted by
time so a player never sees an inverted file, which means a second recording starting
at zero would be *interleaved* into the first rather than appended - a shuffled file,
not merely duplicated timestamps. No arrangement fixes it, because two different
things genuinely happened at 00:00:05. Subtitles are therefore per section, and the
disabled button says so.

## Ordering, Sessions, And Persistence

- **`seq`** is a monotonic caption counter. The background keeps `lastLiveSeq` /
  `lastFinalSeq` and forwards only strictly-newer lines, so out-of-order or stale
  results (for example, a late attribution) are dropped.
- **`sessionId`** advances on every Start/Stop. Workers tag results with it and
  the pipeline ignores anything from a previous run, so a restart never mixes
  streams.
- **A chunk carries its session all the way down.** Checking it once, when the message
  arrives, is not enough: `diarizeChunk` awaits the segmentation model, the ONNX run and two
  embedding passes, and `CLEAR_CONTEXT` replaces the pool synchronously while any of those
  are in flight. Work resuming afterwards would append a previous recording's embeddings and
  times to the new pool, and the worst of that is not a wrong chip but a stored voice print
  built from two recordings at once. So the session is re-checked after every await and
  immediately before anything is written, and `CLEAR_CONTEXT` also resets
  `diarizationChain` - the queue belongs to a pool that no longer exists, and a new capture
  must not wait behind tens of seconds of it.
- Chrome evicts the MV3 service worker when idle. The background mirrors its small
  state into `storage.session` and rehydrates before handling any message, so a
  long pause does not lose the active tab, monitor-mute state, speaker count, or
  seq counters.

## Future Nice-To-Haves

- **Microphone input alongside tab audio.** The local microphone could provide a
  known `Mina` channel while the tab channel keeps its normal diarization. This is
  not just a second `MediaStream`: speaker audio leaking from the speakers into the
  microphone must be aligned and removed before embeddings are computed, or echoes
  and overlapping speech can contaminate persistent voice prints.

  A design; nothing here is measured.

  **Microphone alone first.** Dictation - a memo, an idea, a draft - on any page, with
  or without tab audio, is the simplest mode and useful by itself. It has one channel,
  as today, with a different source: no echo against a tab, no two clocks, no merging of
  lines, time base "algusest". So it is also the right first step: it takes the
  microphone permission, the audio graph and the recognizer through their paces without
  the hard parts, and the meeting mode is then that plus a second channel. (A memo taken
  while a tab plays through speakers will hear the tab; that is the user's call.)

  **Modes, not a microphone switch.** The user thinks in two jobs - transcribe what is
  playing, or talk - so the panel offers them as a choice beside "Alusta": **Vahekaart |
  Mikrofon**. (A third, **Mõlemad**, was planned for meetings; stage 2 replaced it with
  "Lisa mikrofon" during a running tab capture - see stage 2, step 3.) Locked while a
  capture runs, remembered like the paragraph view. A mode brings more than its audio source:

  | Setting        | Vahekaart              | Mikrofon                                             |
  | -------------- | ---------------------- | ---------------------------------------------------- |
  | Audio          | tabCapture             | getUserMedia                                         |
  | Time base      | media time / algusest  | always "algusest"                                    |
  | Speaker count  | auto                   | auto, changeable                                     |
  | File name      | the page title         | "memo" and the date - the page says nothing about it |
  | Voice memory   | as now                 | the same logic, usually the user's own voice         |

  The microphone starts on auto, like the tab, because it may capture one memo speaker
  or several people around a laptop. Users who know the count can pin it. The count is
  remembered per mode. An earlier one-speaker default was dropped.

  The microphone mode does not need a tab at all. Where the toolbar icon now shows the
  red "!" (chrome:// pages, the Web Store), a dictation window of the extension's own
  could open instead, tied to no site. Not for the first version, but separating the
  modes is what makes it easy later.

  - **Two recognizer streams, not one mixed signal.** Mixed into one, every
    interruption would collapse the encoder the way crosstalk already does. The
    microphone stream is fed only while its VAD hears speech, so in a turn-taking call
    the load stays near 1x and doubles only during crosstalk. How the two streams are
    held is a separate choice - see the worker note below.
  - **The channel says which side, not who.** A room of colleagues around one laptop
    makes the microphone "the room", not "me". So the microphone gets its own
    diarization, started with its own labels ("Ruum N"). **Each channel is diarized on
    its own, and no identity is linked across channels.** A hard cannot-link between the
    sides was the first idea and is too strong: echo, or the meeting
    app's own audio, can put one voice into both channels, and the constraint would
    assert something false. Keeping the channels apart gives the same practical
    protection without a universal claim about people. The voice store needs the same
    care, since it could name one stored person in both channels: at first it names
    speakers in one channel only (the tab), until it is known how echo affects prints.
  - **Echo, in layers, and asymmetric.** First Chrome's own AEC (`echoCancellation:
    true`): newer Chrome takes everything Chrome plays out as the reference, which
    includes the tab, so it may work for free - unverified with tabCapture and the
    offscreen monitor. Then our own check, since we hold the exact reference signal -
    but it must not delete local speech: while someone in the room talks over a remote
    voice from the speakers, the microphone still correlates with the tab. So the two consumers get different rules. **The recognizer is lenient**:
    it gets all microphone audio, and a mic line that nearly repeats a tab line within
    1-2 s is marked as a possible echo, not dropped - a duplicate line can be fixed, a
    lost sentence cannot, the same lean toward over-splitting as everywhere else here.
    (The first version of this plan dropped them. Two people can say the same short thing
    within a second, and deleting is the choice beam search was rejected for.)
    **Voice prints are
    strict**: microphone audio that correlates with the tab at a speaker-to-mic delay
    never reaches them, because a print is where a mistake stays. Headphones remain the
    sure answer, and the panel should say so. Writing our own full AEC is not worth it.
  - **Far-field microphones.** Most PC laptop mics are poor at a distance - noise
    suppression shreds a far voice into crackle, AGC pumps. If a person cannot follow
    it, the recognizer cannot either; a laptop-mic lecture recording is the
    reference case, and ECAPA prints from such audio are weaker.

  The two expensive parts are existing assumptions, not the microphone itself: the
  ASR worker keeps one stream's state at module level (`stream`, `streamOriginMs`,
  stuck recovery), and the panel assumes lines arrive in time order (append-only rows,
  joining with the previous line, the grouped tail, bookmarks). Two ways to hold the
  second stream, and they are different implementations: a **second worker instance**
  loads the model a second time but leaves the subtlest code alone; a **multi-stream
  worker** shares one set of weights (a sherpa-onnx recognizer can hold several
  streams) but means rewriting that code. Start with the second worker. Its cost -
  guessed at +150-250 MB - is a hypothesis: measure it on a real machine, the 2015 i5
  included, before weighing the rewrite.

  **Time.** The microphone has no media time, but both channels would run through the
  same offscreen AudioContext, so they share its audio clock to within tens of
  milliseconds - the clock `atMs` already is before ClockBridge maps it to media time.
  So ordering is always by the audio clock: monotonic, shared, indifferent to what the
  media does, and what makes inserting a mic line mid-transcript well defined. Display
  is a separate question. A mic line maps to media time (`audioToMediaMs`) only while
  the media was playing; a pause would give every line spoken over it the same media
  time, a seek back would put a later remark at an earlier one, and a Teams call often
  has no media element at all. With the microphone on, the time base therefore
  defaults to "algusest", a meeting's natural timeline; media time stays selectable, and
  then a mic line spoken while the media was not playing shows elapsed time with a note
  that it is off the media. Live streams, whose end is infinity, keep a usable media
  time, since they are rarely paused or seeked.

  **How the microphone is offered.** The user always switches it on; nothing turns a
  microphone on by itself. It is available on every page - the memo case needs that -
  and what guards against a microphone left on while transcribing a YouTube video or a
  recorded lecture (where it only adds harm: every cough, remark or voice in the next
  room lands in the transcript, and worse, in the voice store) is not a locked button
  but two plain rules: it is off by default and switched on per capture, and while it
  is on the panel shows it unmistakably, with a red mark and a level meter.

  An earlier version of this plan disabled the button outside a hardcoded list of
  meeting sites. Dropped the same day: it solved the wrong problem and ruled out the
  memo. Signals that a page is a meeting now only decide how prominently the
  microphone is offered - "Koosolek? Lisa ka oma mikrofon." there, a quiet button
  elsewhere. In a Teams meeting the microphone is essential - one party is always behind
  it, and without it the transcript is half a dialogue - so the prompt earns its place.
  Two signals:

  - A list of meeting hosts - meet.google.com, teams.microsoft.com and teams.live.com,
    the zoom.us web client, Jitsi, Whereby, Discord on the web. Simple and certain.
  - The page already holds microphone permission: `navigator.permissions.query({ name:
    "microphone" })` from the content script returning `granted`. A page that uses a
    microphone is nearly always a communication app, including ones no list names (a
    university's own video system); YouTube, ERR and lecture recordings practically never
    have it. Unverified: that the query from a content script reports the page origin's
    permission.

  Neither reads page content or intercepts anything, so the activeTab-only design holds.
  Since the signals only change emphasis, a gap in the list costs nothing but a quieter
  button.

  **Following the meeting's own mute.** A user muted in the meeting is, by definition,
  talking to someone else - the room, a remark, a cough - and that is not the meeting's
  transcript. The meeting app's state is not available from one place:

  - The page's own track (`track.enabled`) would be exact, but reaching it means
    intercepting the page's `getUserMedia`. Too invasive; not doing it.
  - Media Session (`navigator.mediaSession.setMicrophoneActive`) is how Meet and Teams
    report it to Chrome, but it has no getter.
  - The mute button in the page: Meet, Teams and Zoom expose it through `aria-pressed`
    or `aria-label`, which the content script can read. Per app, localized, and brittle -
    Teams changes its UI often.

  So in layers. First the panel's own microphone mute: one click, always visible, works
  on every page, and muted audio reaches neither the recognizer nor the voice prints.
  Later, read-only tracking of the known apps' mute buttons, which the panel's mute then
  follows - with the rule that **an unreadable state is never guessed**: if the selector
  stops matching, the panel says it cannot see the meeting's mute and its own button
  governs, so a silent breakage cannot pass unnoticed. A recognized state is shown ("Koosolekul
  vaigistatud - sinu mikrofoni ei transkribeerita"). A small extra for both layers: the
  microphone's VAD hearing speech while the meeting is muted can prompt "Räägid, aga oled
  koosolekul vaigistatud", as the meeting apps themselves do. The meeting page and the
  extension also use the same microphone at once; Chrome allows it, but their echo
  cancellation settings may interact - part of the stage 2 echo test.

  | Stage | Scope                                                                    | Size         |
  | ----- | ------------------------------------------------------------------------ | ------------ |
  | 1     | Mic permission, microphone-only mode (memo), level meter, own mute       | 1-2 sessions |
  | 1.5   | Capture id, offscreen split into session and channels, status by part    | done         |
  | 2     | Echo test, second ASR worker, lines in time order, mic as one speaker    | 2-3 sessions |
  | 3     | Mic diarization per channel, echo gating before voice prints             | 2-3 sessions |
  | 4     | Meeting prompt, headphone hint, export, privacy and listing, meetings    | 1-2 sessions |
  | 5     | Following the known apps' mute buttons, read-only                        | 1 session    |

  **Stage 1, first cut.** The panel has the Vahekaart | Mikrofon choice; the
  background keeps a speaker count per source (both auto; the microphone started at 1
  until the next day) and remembers the source in local storage. The offscreen document
  opens the microphone with Chrome's echo cancellation, noise suppression and gain
  control on, never plays it back, and skips the silent-stream warning, since a quiet
  microphone is the normal case. A refused permission comes back as `mic-permission`, and
  the background opens `permission/microphone.html` in a small popup window centred on
  the browser, which asks and closes itself. It was a full tab at first, and a tab
  opening for one question was confusing; the toolbar popup would be neater
  still, but Chrome shows no permission prompt there. The overlay keeps the media clock
  off (lines are timed from the start), names the export "memo", marks a new microphone
  section "Mikrofon", and shows a red "mikrofon" in the status line while it listens.

  The level meter and the panel's own mute followed the same day. The offscreen document
  reports the loudest frame of every 125 ms on a -60..-6 dBFS scale; the background passes
  it straight to the panel and never buffers it, since a level is stale a moment later.
  The bar sits under the latency in the ASR box. The mute is a "vaigista" pill in the
  place and shape of the tab's own "vaigista" (it had first been hard to find on the
  red mark): one place to silence whatever the capture listens to. A
  click disables the track, which then delivers silence - the capture and its clock run
  on, nothing said reaches the recognizer, the VAD or a voice print, and the red
  "mikrofon" goes grey. The state lives in `offscreen/mic-mute.ts`, apart from the track,
  because the mute can be pressed while Start is still loading: the first version stored it
  and never applied it to the microphone that opened afterwards, so the panel said
  "vaigistatud" while speech reached the recognizer (now under test).

  Two more from the same review. The background keeps the last capture's source apart
  from the one chosen for the next: a re-cluster after Stop uses the finished recording's
  speaker count, and with the other source chosen a count change only sets up the next
  recording - otherwise picking Mikrofon after a six-speaker show would re-cluster that
  show into one voice. The panel hides confidence chips on the same terms. And a memo's
  export says `source: "microphone"`: it carried the address of whatever page was open,
  which a shared memo must not give away. For the same reason a memo's parked origin has
  no host: the page's host joins it only when that page's own audio does, so a
  memo never says "oled nüüd mujal". With one speaker pinned by the user, the panel
  shows no confidence percentages at all - they only measured how well a short line
  embedded.

  **Boundaries before the combined mode.** The debt two modes bring is not the amount of
  code but one place assuming "the audio comes from the tab" while another no longer
  knows it - the memo's page address in its export was the first sign. Three rules keep
  it in check, to be in place before "Mõlemad":

  1. **A capture's source is fixed at Start** and everything during and after it asks
     that, never the source chosen for the next recording. The background and the
     offscreen document already do; the panel used the chosen one, which only agreed
     because the choice is locked while recording.
  2. **Source-specific decisions live in one table** (`src/shared/capture-source.ts`):
     media clock, playback, silence warning, default speaker count, export source, file
     title, section label. Code asks for a trait, not for a source's name, so a third
     source is one more row and the compiler lists what it has not decided.
  3. **Transitions are tested**: tab, then microphone, then tab again, through Stop,
     restore and export - in a panel test that loads the built overlay against the same
     Chrome stub as the harness. The first automated test of the panel at all.

  All three were done the same day. The panel now keeps `captureSource` (the next
  recording) apart from `recordingSource` (fixed where the panel starts a capture), and
  the table is `src/shared/capture-source.ts`; no code outside it compares a source by
  name. The transition test (`content/capture-source.dom.test.ts`, jsdom) found a bug on
  its first run: a panel injected mid-recording synced the running capture's source and
  then overwrote it with the chosen one on its idle-to-running edge. Writing it also
  turned up a second place that assumed one source per transcript - an export of only
  the memo part of a mixed transcript still named the page - so each line now carries
  its source, and an export names the source and file after the lines it contains.

  A later review found the same assumption one layer down, older than the
  microphone: a new recording's first line could join the last recording's last one. The
  join check only refused a gap of over 3 s forward, and a new recording's clock starts at
  zero; the same speaker id comes back in every recording, and a line ending mid-sentence
  was all it took. The divider was lost and the line kept the old source - and worse, the
  new line was timed from the old recording's end, so its time was not even backwards.
  Now a pending divider (a new capture, or the page swapping its media, decided before the
  previous line is read) means the previous line lends nothing: no join, no timing, no
  hold, no capitalisation rule. `shouldJoinFinalLine` also refuses a clock that went
  backwards, as a second guard. The panel test showed which one matters: with only the
  guard it still failed, because the borrowed timing made the new line look later. Every Start begins unmuted. Chrome's own
  microphone-in-use indicator stays on while muted, since the device is still open.

  **Stage 1.5: several channels in one capture, in the code first.**
  The rules above keep the panel honest about sources. The offscreen document is the
  next place: `CapturePipeline` assumes one stream, one ASR worker, one session counter
  and one status, and "Mõlemad" would add a per-channel exception to each of them. A
  review named the same three weaknesses - no end-to-end capture id, one class doing
  everything, a status with many writers - and they were fixed before stage 2 rather than build it on top. Nothing here changes what the user
  sees; each step is its own commit.

  The safety net went in first: `background/capture-lifecycle.test.ts` loads the real
  service worker over stand-in Chrome APIs (Start and Stop in turn, routing by tab and
  sequence, who may stop what, unexpected ends, closed tabs, reloads), and
  `offscreen/capture-flow.dom.test.ts` and `capture-lifecycle.dom.test.ts` load the real
  offscreen document over fake workers and a fake stream (segment to line and speaker,
  audio held while the model loads, audio-clock times, the Stop drain and final pass,
  re-cluster, microphone level and mute, a device that goes away). They test what goes
  in and out of each document, not how it is built inside, so they should survive the
  split unchanged - where one has to change, that is worth a look before moving on.

  1. **A capture id.** The background creates one per Start (`crypto.randomUUID()`) and it
     travels on every capture-scoped message across a process boundary: the offscreen
     Start, and back from it text, relabels, joins, voice links, progress, levels,
     diagnostics and the capture's end. Today that job is done by tab ids, sequence
     numbers and a session counter that exists only inside the offscreen document. Each
     boundary checks the id **by message type**, not once for all:
     - from the running capture, everything. The Stop drain's last lines are no
       exception: they arrive while that capture is still stopping, so still running;
     - from the last finished capture, only what still describes it after Stop: what the
       final pass and a re-cluster produce - relabels, joins, voice links, diarization
       progress and diagnostics - and the diagnostics tail the VAD and ASR are still
       draining when Stop returns, which belongs in that capture's export. Never text,
       levels, status or the capture's end: an old capture must not change the panel of
       a new one;
     - a finished capture stays "last" only until the next Start. A relabel names lines
       by sequence number, and those numbers are not unique for ever: they are one series
       per offscreen document (see below), and a new document starts again at 1. Today
       the offscreen document's `supersededByNewCapture` check keeps an old relabel off a
       new capture; this makes it a rule at every boundary. (The plan first said numbers
       restart with every capture. They do not - the split showed it.)

     The id stops at the offscreen document and does not enter the worker protocols
     (settled in review): the numeric `sessionId` and the request id are enough, as long
     as every answer is checked against the right channel and generation - see the
     worker pool below. Stage 2 adds `channel: "tab" | "mic"` beside the id. Line
     sequence numbers stay one series, so two channels still produce one ordered
     transcript.
  2. **The offscreen document split by responsibility.**
     - `CaptureCoordinator` - takes the commands and holds the one running session and
       the last finished one (for re-cluster, and only until the next Start). Nothing else.
     - `WorkerPool` - the only thing that creates and terminates workers, and the only
       listener on them. They live as long as the document, so a second capture starts
       warm; closing idle ones later (another review point) belongs here too. A session or
       channel does not hold a worker, it holds a **lease**: at Start it is given a fresh
       generation (today's `sessionId`), sends with it, and the pool routes an answer only
       to the lease whose generation and request id it carries. An answer for an ended
       lease is dropped in one place, instead of in every handler as now - which is where
       separating sessions would otherwise bring the stale-answer bugs back.
       In stage 2 a channel asks the pool for its own ASR worker.
     - `CaptureSession` - one capture from Start to disposal: opens everything or nothing,
       drains, releases the devices, runs the final pass. Owns its channels, its speaker
       part, its capture id, the line sequence and **the session clock**.
     - `CaptureChannel` - one source: stream, audio graph, resampler, level and mute, the
       ASR, VAD and segmenter queues and their leases, the audio held while the model
       loads, and its own sample count. Stage 2 is a session with two of these.
     - `SpeakerPipeline` - the speaker lease, the rolling diarization buffer, the final
       pass and the voice store's traffic; one per session.

     Sessions and channels hold only this capture's state: queues, buffers, requests in
     flight. **One timeline per capture**: a channel counts its own
     samples and knows its offset from the session's start - channels may open at
     different moments - and converts to session time before anything leaves it. Lines
     carry session time, and a channel's diarization turns are shifted by the same
     offset, so two channels can never become two transcript timelines. With one channel
     the offset is 0 and nothing changes.

     The order is outside in, one extraction per commit: the channel's audio side first
     (graph, sample count, resampler, level), then the worker pool and leases, then the
     channel's ASR side, then the speaker part, and only then the coordinator and session
     around them.
  3. **Status by part.** Today one status, a detail string and detail parts are written
     by the background, the ASR, the silence watch, the speaker work and the rolling pass,
     and some of them restore a "previous" status that may have gone stale meanwhile. It
     becomes a structure the session owns - lifecycle, per channel its audio and ASR
     state, the speaker work, a list of warnings - and a finished job removes its own
     entry instead of restoring a guess. **It is the only source of truth** (settled in
     review): the old `TRANSCRIBE_OFFSCREEN_STATUS` is derived from it for as long as the
     panel still reads that, never kept beside it, so two state machines cannot drift
     apart. A test pins the derived message to the old one's content. Moving the panel to
     the parts is its own later step.

  After each step: `npm test`, the regression suite, lint, a build, and a short real
  capture of a tab and of the microphone with one page reload in the middle. Not in this
  stage: splitting the panel, runtime validation of messages, translations. They are
  worth doing when that code is next touched, and none of them stands in the way of two
  channels.

  **How it came out.** A commit per step, each checked live; every existing test passed unchanged at every step, which is what the
  safety net was for. `offscreen.ts` went from about 2130 lines to the coordinator and
  the message listener (144); the rest is:

  | File                    | Class                | What it holds                                                   |
  | ----------------------- | -------------------- | --------------------------------------------------------------- |
  | `offscreen.ts`          | `CaptureCoordinator` | commands, the worker pool, session numbers, the latest capture  |
  | `worker-pool.ts`        | `WorkerPool`         | the workers and the one lease that hears them                   |
  | `capture-session.ts`    | `CaptureSession`     | one capture: live attribution, segmenter, lines, drain, publish |
  | `capture-channel.ts`    | `CaptureChannel`     | stream, audio graph, sample count, 16 kHz copy, level, mute     |
  | `channel-recognizer.ts` | `ChannelRecognizer`  | ASR and VAD: held audio, commits, idle flush, the Stop flush    |
  | `diarization.ts`        | `Diarization`        | rolling pass, final pass, re-cluster, fallback, boundary repair |
  | `capture-status.ts`     | `CaptureStatus`      | status by part; the status line is derived from it              |

  Where it differs from the plan above:
  - **The lease is not an exact generation.** A capture's own work after Stop - its final
    pass, a re-cluster - carries later session numbers than its Start, because Stop moves
    the number on. The pool drops what is *older* than the lease's first number and
    keeps the rest, so a lease holds from one Start to the next, the same span the
    background gives a finished capture.
  - **The channel's ASR side is its own class**, `ChannelRecognizer`, not part of
    `CaptureChannel`: the audio side and the recognizer have nothing in common but the
    frame one hands the other. The **segmenter and the live attribution of each new line
    stayed with the session**. They sit behind the speaker queue and make the lines;
    whether segmentation becomes per channel - each channel's text has its own context -
    is stage 2's question. For the same reason the speaker part is `Diarization`, not
    `SpeakerPipeline`, and the voice store's traffic stayed with the session.
  - **The coordinator holds only the latest session.** Running, or finished and open to a
    re-cluster until the next Start - the same object either way. A new Start retires it,
    which tells its diarization that a newer capture runs: the one-class pipeline used to
    know that implicitly.
  - **Line and request numbers are one series for the document**, kept by the
    coordinator. They had never been reset between captures, and nothing said so; as
    per-session fields they would have restarted at 1, and the panel, which keeps every
    capture's lines and relabels them by number, could have relabelled the first
    capture's line 3 with the second's. A test holds it now.
  - **Status parts are per capture, not yet per channel.** `CaptureStatus` has the phase,
    the silent stream, the backlog, running rolling passes (counted, so two cannot take
    each other's note down), the models and the error. Per-channel audio and ASR entries
    arrive with the second channel. Deriving the line fixed two things on the way: a
    stream that went silent during a rolling pass kept its warning instead of the pass
    restoring the status it saw before it, and a tab silent while the models load no
    longer flips the line between loading and waiting.

  Two bugs surfaced in the live checks, neither from the split itself: a Start set the
  capture's source only after injecting the panel again, so a microphone capture after a
  tab one could be told it was the tab (no meter, the wrong "vaigista"); and a reload's
  last lines reached the new panel on the capture's elapsed time rather than the video's,
  and read as a new show. Both are fixed and under test.

  **Stage 1.5b: the boundaries the first pass missed.** "Every
  boundary checks the id" had stopped at the background, and two messages still carried
  none:
  - **The panel.** It relabelled, joined and linked voices by line number alone. Lines
    now carry their capture id, and a relabel or a join touches only its own capture's
    lines; voice links and relabels are taken only for the capture of the newest line,
    whose speaker maps the panel holds. A second offscreen document numbering from 1
    again can no longer relabel the first document's line 3.
  - **The panel's text.** The background took a line in time, but a send that had to
    inject the panel again could finish after the next Start, so an old live line could
    replace the new one, or an old final line land under the new capture. The background
    now tells the panel the capture id at Start (`TRANSCRIBE_OVERLAY_CAPTURE_STARTED`,
    before the offscreen starts), a reinjected panel reads it from the status answer
    before it handles anything held, and the panel takes live and final text only for
    that id. Stop does not clear it, so the drain's last lines still arrive.
  - **The status.** `TRANSCRIBE_OFFSCREEN_STATUS` carried no id, so a "Listening" posted
    during a Stop's drain could land after the background went Idle. It is taken from the
    running capture only now.
  - **Two speaker worker messages** - the pool backlog and the updated voice profiles -
    carried no session, so the pool let them through to whichever capture held the
    lease. A final pass that timed out could save its voices into the next capture's
    time. Both are stamped with their session now, and the type makes the worker do it.

  **Stage 2: two channels in one capture.** Stage 1.5 left one
  session with one channel, and a coordinator, pool and status built to take more. Stage 2
  is the tab and the microphone at once, with the microphone as one speaker and no
  diarization of its own (that is stage 3). How the two come together changed during step
  3's planning - see there: the microphone is added to a running capture, not chosen
  beforehand as a third mode. Each step is a commit, checked
  live, tests first where the step changes behaviour; the steps that only move code must
  pass the existing tests unchanged, as in stage 1.5.

  0. **Echo test, first half - no code.** Microphone mode on a page playing a video through
     the speakers, the room silent: how much of the video lands in the memo? Then the same
     with someone talking over it, and once with headphones as the control. Chrome's AEC
     takes what Chrome plays as its reference, so this answers whether it removes a tab it
     plays normally. What it cannot answer is the tab playing through the offscreen
     monitor while it is captured - the tab and the microphone together - which waits
     for step 3.

     **Done the same day: no echo.** A lecture video through the speakers did not reach
     the memo. And one thing nobody had asked: opening the microphone took a Teams
     meeting (desktop app) off mute, and the room reached a hundred-odd listeners for a
     moment. Most likely the headset, not the extension - a Bluetooth headset reconnects
     in its call profile when an app opens the microphone and may lose its mute, and a
     Teams-certified one takes Teams' mute with it. Unconfirmed: opening the microphone
     in another app with the headset muted would settle it. Either way it reaches the
     user as the extension's doing, so stage 4's headphone hint grows a line: switching
     the microphone on during a meeting says that some headsets drop the meeting's mute
     when another app opens the microphone, and to check it.
  1. **One audio context and one clock per session.** Today each channel opens its own
     `AudioContext` and counts its own samples from 0. The session opens the context and a
     channel attaches to it, knowing its offset from the session's start - the rule stage
     1.5 wrote down but never needed. One channel: offset 0, nothing changes. *Done:*
     `SessionAudio` holds the context, loads the worklet and the keep-alive once, and
     hands each attaching channel its offset; a channel only adds and removes its nodes.
  2. **The per-channel half of the session.** The ASR and VAD (`ChannelRecognizer`), the
     segmenter queue and its held sentence, the last segmenter speaker, the line timing
     (`lastLineAtMs`) - everything that assumes one stream of text - move into a part the
     session holds per channel. The pool's roles become per channel for the ASR, the VAD
     and the segmenter: a second instance of each, not multi-stream workers, because the
     ASR and the segmenter both keep one stream's state at module level and the subtle code
     stays untouched (the decision above). The speaker worker and `Diarization` stay per
     session and hear only the tab. Lines, the Stop drain and the ASR flush acknowledgement
     carry the channel. Still one channel at the end of this step. *Done:* the pool keeps
     workers by slot (slot 0 keeps the old names, so either source starts warm on it), and
     `ChannelPipeline` holds a channel's audio, recognizer, segmenter queue, held sentence
     and last line end. No message carries a channel yet - each channel hears only its own
     slot's workers, so nothing needs to; the panel will, in step 4.
  3. **"Lisa mikrofon" - the microphone added to a running capture.** The first draft had a
     third choice before Start, "Mõlemad". Dropped in review: in
     a meeting nobody knows beforehand whether they will speak, and "I am listening, and if
     I need to, I switch myself in" is how the decision is really made. So Start stays
     "Vahekaart | Mikrofon", with its stored values unchanged, and during a tab capture the
     panel offers "Lisa mikrofon". Two channels are a state of the running session, not a
     saved mode, and there is no `CaptureMode` type. It is also one mechanism instead of
     two: steps 1 and 2 already give a later channel its offset on the shared clock and its
     own worker slot, and "both from the start", should it ever be wanted, is a Start with
     an add straight after it, on the same path.

     What the microphone channel does once it is in: its lines skip the speaker worker and
     the rolling and final passes - one fixed speaker, **"Mikrofon"**, never relabelled,
     never joined into a voice print - and its audio never reaches the diarization buffer,
     whose timeline is the tab's. The tab keeps everything it has, and the speaker count
     means the tab's speakers; "Mikrofon" comes on top of it, not out of it. "vaigista"
     mutes the microphone channel only, the monitor mute the tab only. Status parts become
     per channel where a channel has its own: the ASR models, the silent-stream watch (tab
     only, as now), the level meter (microphone only). Lines are ordered by the one session
     clock internally, always; how times are shown is step 4's.

     Conditions:
     - **Tied to the session, and undone whole on failure.** A refused permission, a
       missing device or a second ASR that will not load releases the microphone channel
       and its worker slot and nothing else: the tab capture goes on without a gap. The
       background serializes the add with Stop in its command queue, and the offscreen
       document checks again for itself, because an add can wait seconds on
       `getUserMedia` (a permission window, a device waking): when the stream arrives, it
       attaches only if the same session is still running and has not begun its drain,
       and otherwise closes the stream it got. The permission comes as in stage 1 - the
       first time, the small window opens, and the user presses "Lisa mikrofon" again.
     - **The button says when speech counts.** "käivitan mikrofoni…" until the device is
       open: speech before that is not recorded. From then on it is kept - the recognizer
       holds a channel's audio while its model loads, up to 120 s - so the button says the
       microphone hears and the text follows, until the second ASR is ready and the level
       meter takes over. The first boundary tells the user when to start talking, the
       second why no text has come yet.
     - **The cold start is measured first.** The second ASR loads its model - seconds of
       CPU and roughly 150-250 MB - while the tab's recognizer must keep real time. If the
       tab falls behind on the 2015 i5 while it happens, adding is not usable as built, and
       that decides the next move before anything else is.

     Built in three commits: the offscreen add and its rollback, tests first (both
     channels' lines arrive, microphone lines never reach attribution or a relabel, each
     segmenter keeps its own sentences, Stop drains both, a failed or late add leaves the
     tab untouched); the background command, permission and the mutes' routing; the
     panel's button, its states and the per-channel status. Removing the microphone again
     mid-capture is later - "vaigista" covers it in practice, and removal would only add
     freeing the worker and Chrome's microphone indicator. **Not released before step 4**:
     until lines are placed in time order, a microphone line can land out of place.

     **Done, and changed on the way.** Building it turned "Lisa mikrofon" into
     two switches beside Start, **Vahekaart** and **Mikrofon**, instead of a choice of one.
     A complaint from use decided it: after a memo, the next lecture started on the
     microphone, because the choice was remembered. Now a panel always opens with the tab
     on and the microphone off, whatever came last; the tab switched off is a memo, the tab
     switched back on turns the microphone off with it, and both are never off. A
     microphone chosen before Start joins right after the tab capture has started.

     Running, the Mikrofon switch brings the microphone into a tab capture the first time,
     and after that **mutes and unmutes it; it never closes the device mid-capture**
     (option B, chosen over switching the device off and on). Opening a microphone again
     can make a headset drop a meeting's own mute - the Teams incident of step 0 - and in a
     meeting the switch is flipped often. The price: Chrome shows the microphone in use
     until Stop, which the switch's title says, and the second recognizer keeps decoding
     silence. The status line has one "vaigista" again, the tab's, and no microphone mark:
     the Mikrofon switch itself is red, with a glowing dot, while the microphone listens,
     and grey with a grey dot and a struck-through label while it is muted (the dot in both
     states keeps the switch's width). A memo's mute is the same switch. The offscreen and background switch-off stay: a microphone that goes
     away by itself is taken out that way, and the capture goes on without it (it used to
     end the whole capture, as the tab's own stream ending does - found while building).

     In the first live test (a YouTube video, someone talking over it) both channels'
     lines came with the right times, on the one clock and in media time; only their order
     on screen was arrival order - a tab line waits for speaker attribution, a microphone
     line does not - which is step 4.

     **The UI is open.** What the first use showed:
     - the header row is full: "Heli:", two switches, the speaker count and Start; the
       switches crowd it further, and a longer label ("Mikrofon (vaigistatud)") broke the
       layout, so the muted state is a struck-through label now;
     - the switches still look like the segmented choice they replaced; something that
       reads as two independent toggles would say both can be on;
     - the microphone's state showed in three places - the switch, a red mark on the
       status line, the level meter. The mark is gone: the switch turns red itself and
       carries the mark's dot, so two remain, the switch and the meter;
     - a state between "switched on" and "text arrives" ("mikrofon kuuleb, tekst tuleb
       peagi") is not built; the offscreen document's model-loading note shows instead.
     To be designed after step 4, when a two-channel transcript is readable at all.

     *Done after step 4:* the "Heli:" label is gone - the switches name
     themselves; they are two buttons apart, each with a dot (grey off, the accent on,
     red and glowing while the microphone listens), so they read as two switches; and
     the microphone's live line says what it does before its first words - "käivitan
     mikrofoni…" while it is added, "laen mudelit…" while its recognizer's model loads
     (a `mic-loading` status part, shown there and not on the status line), then
     "kuulan…". The level meter then moved out of the ASR box into the Mikrofon switch,
     a 2 px bar along its bottom edge (chosen over a dot that grows with the level, which
     shows that something comes through but not how much), so all of the microphone's
     state is on its switch.
  4. **The panel in time order.** Two channels mean a line can belong before one already
     shown. Lines are placed by their audio-clock time, not appended; a line joins only a
     neighbour of the same channel and capture; the paragraph view, the grouped tail,
     bookmarks and both exports follow the placed order. The time base is decided here: a
     microphone added mid-capture cannot switch the tab's media time to "algusest" half way,
     so the likely answer is that the tab's base stays and a microphone line takes media
     time while the media plays, and elapsed time with a note when it does not (see "Time"
     above). The panel reads the per-channel status parts instead of the one derived line.

     **Planned in detail.** Reading the panel for it
     found more that assumes one channel than the outline above names:
     - *The live line is shared.* Both channels' partials go to the one live line, and the
       message says nothing of the channel, so the text jumps between them. Worse, the
       line's anchor (`pendingLineStart`, what a final's times are measured from) and the
       owed tail (`owedFromMs`) are shared too: a microphone partial can anchor a tab line.
     - *"The previous line" is the last one.* `acceptFinal` joins to it, trims its hold
       against it and decides from it whether a new sentence starts.
     - *Media time cannot order lines.* A seek back of 30 s is below the 60 s that marks a
       new show; ordered by media time, the new lines would be put in among the old ones.
     - `lastMediaMs` and `pendingMarker`, which notice a seek or a new show, read both
       channels' times in turn; the latency readout and the clock bridge read the last line.
     - The view appends only at the end.
     Bookmarks (by object), both exports (the array's order), `captureBlock` (a capture's
     lines stay together), relabels and boundary repair (one `seq` series over the
     channels) need nothing.

     So:
     - `TRANSCRIBE_TEXT` carries `channel: "tab" | "mic"`, partials too, and a line keeps
       it. A line's `source` comes from its channel: a microphone line in a tab capture is
       "mic".
     - The store keeps the live text, the anchor and the owed tail per channel; the panel
       shows a second live line for the microphone while it is in the capture.
     - Every line has `clockMs`: its start on the capture's shared audio clock, from its
       word times when it has them and from the same estimate as its `atMs` when not -
       never its arrival or its segment's end. Lines are placed by it, within their
       capture's block and never before a divider; `ts` and `atMs` stay in the chosen time
       base. No fallback for snapshots without it: they were only ever on a development
       machine, and a parked transcript does not outlive a capture's day.
     - The previous line for timing and for "does a sentence start" is the channel's own
       last line. A line joins only the line right before it in placed order, and only
       when that is its own channel's: another channel's line in between ends the join, so
       a tab row never grows across a microphone answer. A microphone line that arrives
       after a tab row it falls inside was already joined goes after that row, a few
       seconds out of place, rather than cutting it. Rare - a tab line waits for speaker
       attribution, so it usually arrives last - and nothing is lost. (Forbidding
       joins in a two-channel capture outright would split the tab's text into a row per
       sentence; it stays a one-line change if the rare case turns out not to be.)
     - A seek and a new show are noticed from the tab's lines only; the latency readout and
       the clock bridge read the tab's last line.
     - The view inserts a row before the next one, and redraws the grouped and paragraph
       views from the insertion on.
     - The time base: first a test - a microphone line spoken while the video is paused -
       and only then any logic of its own.
     Tests first, then two commits: the channel in the message and the live line per
     channel; then placement and the view.

     **Done as one commit**: the two halves turned out to share the store's
     every change, and split they would not have been honest. Two things were added that
     the plan did not have, both found by tests that already existed:
     - *A line is never placed above its own channel's previous one.* One channel's lines
       arrive in the order they were said, but an estimate can come out a hair early: after
       a reload mid-capture, the Stop's last line landed a millisecond before the parked
       one it continues, and did not join it.
     - *A line with neither word times nor a partial is placed by its segment's end*, less
       the time its words take to say. Its shown start is still the previous line's end, as
       before; but after a long silence that start is far too early, and placed by it, the
       line would have gone above every microphone line said in between.
     Live, a tab capture with the microphone talked over it: the microphone's lines landed
     between the tab's in time order, the microphone's partials on their own live line.
     Still to do: the paused-video test for the time base - see below; it found its
     answer on its own.

     One live capture of 50 minutes showed an empty live line and no "taga" for a while -
     finished lines kept coming - and nobody saw when it started. Not reproduced since, in
     a capture of the same video with the microphone, tab switches and talking over it,
     run to the end; nothing in the code explains it. Both symptoms are what the panel
     shows when no partial reaches it. If it comes back: the minute, whether "taga" went
     at the same moment, and both consoles.
  5. **Echo test, second half.** A real call - or a video - through the offscreen monitor
     with someone talking in the room: does the local speech stay, does the remote voice
     come back as microphone lines? If it does, such a line stays and is marked - a
     microphone line that nearly repeats a tab line within 1-2 s says "võimalik kaja", and
     the reader decides. Nothing is removed: measure the echo first, and a rule that
     deletes needs examples of its own in which local speech is sure to survive.
     Also checked here: whether the content script's microphone permission query
     sees the page's permission, which stage 4's meeting prompt relies on.

     **First result: no echo.** A video through the machine's speakers and a
     headset's boom microphone: laid beside the speakers in the first capture, nothing
     leaked; at the speaker's mouth in the second, the speaker silent for about 65 s, not
     one microphone line, and the level meter did not move. The speaker's own sentences
     came through, the one said over the video placed between its lines. With the
     microphone against the speaker, distance did not do it: Chrome's echo canceller did
     (`echoCancellation: true`; the tab's sound is Chrome's own, so it knows what to take
     out). So nothing is marked, and "võimalik kaja" is not built. Still open: a meeting
     whose sound comes from another application (Teams as an app), which Chrome's
     canceller may not hear. Measurements in TUNING.md.

  4b. **A line said while the media stands still.** Found in the echo test: two
     microphone lines said after the video had ended were shown at 02:02 and 02:01 - in
     the right order, which comes from the audio clock, but with times going backwards.
     The clock bridge maps audio to media by the offset between them; while the media is
     paused or ended its clock stands and the audio clock runs on, every probe sees a new
     offset and opens a new segment at a guessed midpoint, so lines said in a pause all
     land near the pause point, jittering both ways.

     Considered and turned down: counting on from the pause point (a 30 s pause makes
     02:00-02:30, then the video resumes at 02:01 - times go backwards, and a click seeks
     to a part of the video where nothing of it was said); shifting everything after the
     pause by its length (smooth, but the times are no longer the video's: seeking and SRT
     drift); elapsed time from the capture's start with a note (two time scales in one
     transcript). Chosen, from the idea of counting on: **the pause point, and
     the time since the pause began written beside it** - `02:00 +12 s`. The main time is
     where the video stood, so a click lands where the remark was made; "+12 s" keeps the
     lines in a readable order and apart; the video's own timeline is untouched, tab lines
     after the resume start from 02:00 again, and SRT is unchanged.

     How:
     - A clock probe records whether the media was playing (not paused, not ended).
     - Audio after the last playing probe and before the next playing one is a standstill:
       its media time is the frozen one the paused probes read, exactly, and its pause
       began at the last playing probe's audio time plus the media that probe had left to
       play up to the frozen point.
     - `toMediaMs` and `bridgedSpan` give a line in a standstill the frozen time and how
       far into the pause it was said; the line keeps it as `pausedMs`, and `ts` reads
       `02:00 +12 s`. A line that starts while playing and ends in the pause keeps its
       playing start.
     - Exports: JSON gets `pausedMs` on such a line, TXT shows the time as the panel does,
       SRT puts the line at the pause point (subtitles cannot show anything while the
       video stands).
     - Tests first: the clock bridge on probes through a pause and an end, and the panel
       showing two lines said in a pause in order with their "+N s".

     **Done.** The first live run found two things the tests had not:
     - *A partial's anchor.* Lines said in a pause came out at 00:38 and 00:37 instead of
       one pause point: a line anchored on its partial is timed as the anchor's media time
       plus the distance from it to its words, and in a standstill that distance moves the
       line off a point the media never left. Words or anchor in a standstill now take the
       bridge's time, which is the point.
     - *The tab's own line.* "Mulle kindlasti" got "+0 s": the standstill's start is an
       estimate, here 178 ms early. The tab's audio is the media itself, so a tab line is
       never marked as said in a standstill.
     The second run: a pause mid-video placed its microphone line exactly where the video
     had stopped, between the halves of the sentence the pause cut, and a line after the
     end read `01:56 +3 s`. Several lines in one pause sharing the one point is held by the
     tests; live, each pause had one line so far.

     **A review of steps 3 and 4** found one real fault: a Stop pressed
     while a microphone was still opening waited in the lifecycle queue behind the add, so
     a device slow to open - a headset switching profiles - kept the capture running after
     Stop. Every Stop now first cancels an add in flight, past the queue; the add answers
     at once, and a device that opens later is closed as it opens. Its second point, a late
     "microphone ended" from an earlier capture switching the next one's microphone off,
     was already guarded by `wantsCaptureEvent`, which passes the running capture's events
     alone; a test now holds that.

  Settled in review: the microphone speaker is **"Mikrofon"**, not
  "Mina" - several people can sit behind one microphone, and the label names the channel
  until stage 3 can name people. **Stage 2 may ship on its own** once the echo test passes
  in real meetings and the performance test on the older machine; the store listing, the
  help and the privacy text are then brought in line with that release, not left for
  stage 4.

  **Stage 2.5: the panel split before step 3.** After steps 1 and 2 the
  offscreen side is ready for a second channel; the panel is not. `content/overlay.ts` is
  3229 lines and about 150 functions over shared module state, and it assumes lines arrive
  in time order and are appended: a line joins the previous one, the grouped tail and the
  paragraph view grow at the end, bookmarks point at line objects, the clock bridge and
  the "owed" tail read the last line, the exports walk the array. Stage 1.5 left the panel
  out on purpose; step 4 is where that is paid for, and each of those assumptions would
  have to be found in one file. So the panel is split first, the way the offscreen
  document was: tests first, a commit per step, each checked live, nothing the user sees
  changes, and every existing test passes unchanged. Several parts are out already
  (`clock`, `export`, `relabel`, `lines`, `paragraphs`, `speaker-menu`, `voice-panel`);
  what is left is the state they all share.

  From the inside out:
  1. **`transcript-store.ts`, no DOM.** `TranscriptLine` and the lines; taking a final line
     in (joining the previous one, timing without word times, the owed tail, dividers and
     markers); relabel, boundary repair and capture blocks; the speaker names the user
     gave and the ones the store gave; the snapshot that parks and restores the
     transcript. It says what changed, and does not draw. This is where step 4's change -
     lines placed by time instead of appended - lives. The aim is that most of it lands
     here; a line placed between two others will touch the view and the bookmarks too, so
     it is a target, not a rule to bend the code around. *Done:*
     `TranscriptStore` (506 lines, no DOM) takes a final line in (`acceptFinal`, which
     says whether it was joined or added), holds the live line's state, relabels and
     joins within a capture, and parks and restores; the panel hands it the media clock,
     the VAD's speech ends, the source and the page. `overlay.ts` went from 3229 lines to
     2853. The speaker menu's actions still change the store's maps directly; they move
     with the view.
  2. **`transcript-view.ts`.** Rows, the grouped tail, the paragraph view, timestamps,
     scrolling and editing a line in place, drawn from what the store says changed.
     *Done:* `TranscriptView` keeps only the rows it drew and asks the panel for the rest;
     the panel's wrappers do what a change means for the live line, parking and the
     controls. Moving it showed two older faults in the line editor, which the test had
     missed by sending keys that neither bubbled nor blurred: Enter reopened the editor,
     and Chrome's blur during removal saved the text Escape had cancelled. Both fixed, and
     the test now sends keys as a browser does.
  3. **`marks.ts`.** Bookmarks. They point at lines by object; once lines can be placed
     between others, that is the place that must know. *Done:* `Marks`, with the
     scrolling helpers.
  4. **`status-view.ts`.** The status line and its indicators, the diarization progress,
     the latency readout, the microphone level. The per-channel status parts of step 3 land
     here. *Done:* `statusHints` decides what the line says from what the panel knows, and
     drawing keeps its nodes; the latency readout stayed with the panel, a dozen lines
     reading the clock, the VAD and the store. `overlay.ts` is 2139 lines after the four
     steps, from 3229.
  5. **What stays in `overlay.ts`:** building the DOM, handing each message to its module,
     the buttons and the commands to the background, and the instance's life (retire,
     initialize, reinjection).

  The safety net first: an audit of what the nine panel DOM test files already hold -
  capture boundaries, sources through reload, bookmarks, the paragraph view, relabels by
  capture, the speaker menu, voice memory, status and clock - and tests for what they do
  not, through the panel's inputs and outputs only (messages in, DOM and exports and
  parked snapshots out), so they survive the split.

  **How it came out.** A commit per step, each checked
  live; every existing test passed unchanged at every step. `overlay.ts` went from 3229
  lines to 2139:

  | File                  | What it holds                                                            |
  | --------------------- | ------------------------------------------------------------------------ |
  | `transcript-store.ts` | the lines, taking one in, the live line, relabels, joins, names, parking |
  | `transcript-view.ts`  | rows, paragraphs, timestamps, chips, dividers, editing in place          |
  | `marks.ts`            | bookmarks and their list, the scrolling helpers                          |
  | `status-view.ts`      | what the status line says and drawing it, the two bars                   |

  What the split turned up: two faults in the line editor older than it (Enter reopened
  the editor; Chrome's blur during removal saved the text Escape had cancelled), and,
  found in a live check meanwhile, a regression from stage 1.5b - after a reload
  mid-capture the new panel was not told the finished capture's id and dropped the
  Stop's last lines. All three are fixed and under test.

  A fifth step followed: the speaker menu's
  actions - rename, moving lines, merge and its undo, taking a stored name back,
  accepting an offered print, forgetting a voice, the reset a new capture makes - moved
  into the store, which hands back what the voice store must link or forget instead of
  sending it. A test went in first for the one path nothing covered, a merge of two
  linked speakers and its undo. Step 3's rules for the "Mikrofon" speaker land in one
  place now. `overlay.ts` is 1927 lines: the voice memory's wiring and messages, the
  controls and the commands, and the instance's life.

  The offscreen document cannot show a permission prompt, so a one-off extension page
  asks for the microphone. Stage 1 ships something on its own. Stage 2 opens with the
  echo test, and the useful one is the hard case, not silence: a
  remote call playing through speakers **while** someone in the room talks. It passes
  if the local speech stays in the transcript, the remote voice makes no duplicate lines
  in the microphone channel, and none of the remote voice reaches a microphone-channel
  voice print. If it passes, the hardest part is as good as proven. Stage 2 also checks
  whether the content script's permission query sees the page's microphone permission,
  which the meeting prompt relies on, and measures the second worker's memory. About two
  weeks at the usual pace, the mute tracking included. The echo test decides stage 3's
  size: if Chrome's AEC holds, the correlation gate for prints may be simple. A
  microphone is a new capability, so expect a stricter store review. The first real test should be a meeting with
  colleagues around one laptop.

  **When stage 3 is worth building.** Stage 2 serves the end of a meeting where one person
  sits at the microphone and everyone else is in the tab. It does not serve the other end
  of a hybrid meeting: several people around one laptop, with the remote side in the tab.
  That user has two poor choices today. Tab and microphone together keep the remote side
  apart but make the whole room one "Mikrofon". The microphone alone diarizes the room but
  drops the remote side, whose voice reaches the microphone only as the sound the echo
  canceller is there to remove. This is the concrete case for stage 3. Before building it,
  check whether diarization holds on such room audio at all. The same room heard through
  the tab from the remote end is a fair stand-in: the meeting app's codec changes it far
  less than the room microphone, the speakers' distances and the reverberation do, and
  both ends pass through the same kind of echo cancellation, noise suppression and gain
  control. If the room's speakers cannot be told apart there, a diarized microphone
  channel would not tell them apart either.

  **Stage 3's shape: one diarization per channel, not one for the mix.** The channel is
  free and exact knowledge - a line from the tab was not said by anyone in the room, and
  the other way round - and mixing the two into one stream would throw it away and leave
  the clusterer to guess it back. The two channels also sound different: the tab has
  been through a meeting codec, the microphone hears a room with its reverberation, and
  one HDBSCAN pool over both risks grouping by acoustics instead of by person; separate
  pools each get their own density and thresholds. And speech from the two sides at the
  same moment would be overlap in a mix, while two channels keep both clean.

  Shared between the channels: the ECAPA worker (one copy of the model in memory), the
  voice memory, so a named person is recognised on either side, and the speaker list and
  naming in the panel. Per channel: segmentation, the online registry and the clustering
  at Stop.

  Turn-taking works in its favour. In a conversation the room is mostly quiet while the
  remote side talks and the other way round, and the VAD skips silence, so the two
  speaker pipelines should rarely run at full load together; the extra cost is expected
  to be well under double, but has to be measured on the slower machines. The same
  rhythm makes echo easier to see: near-identical voices in both channels at the same
  moment are far more likely the loudspeaker leaking into the microphone than a new
  person, which gives stage 3's echo gating a cheap first test. What overlap remains is
  mostly interjections and backchannels, too short to give a usable voice print on
  either side - the same problem as a short interjection inside one channel, which today
  tends to stay welded into the surrounding speaker's line.

  Open: the common case must not get worse. Today, with one person at the microphone,
  "Mikrofon" is always right; diarization could split that person in two, since every
  threshold leans towards splitting. The speaker count is already kept per source (stage
  1), so the microphone channel could default to 1 and diarize only on "auto" or a
  higher count; or it could default to auto and rely on HDBSCAN's single-speaker rescue,
  which would need measuring on one-person microphone audio first.
- **Transcript highlighting.** Add lightweight highlighting or bookmarks for useful
  passages. The exact interaction is still open: manual highlights, playback-following
  emphasis, and exported highlights solve different problems and should not be bundled
  into one ambiguous control. The use most wanted is the narrowest of them:
  a mark dropped **during** a capture on a line that looked wrong - a name the store
  assigned, a merge that came out half-done - to be revisited after Stop, when the final
  clustering has moved those very labels. That wants a list to jump from, not styling in
  the text, and every line already carries the timestamp and speaker it would need.
  That narrow use went in as **marks**, shown as "järjehoidjad" (bookmarks;
  "märgid" said nothing about what they are for): "Lisa järjehoidja" during a capture flags
  the last line on screen (not the moment being heard, which the recognizer has not
  written yet), a flag at the end of every row does the same at any time, and a list
  above the transcript holds each mark with an optional note and jumps to its line. The
  mark rides on the line object, not on a time: times restart at every source divider,
  and a shown line is never split, so the line cannot be mistaken for another. The one
  place a line disappears - a Stop-time boundary join emptying it - hands the mark to
  the line its word went to. TXT writes `[⚑ 12:34] note` under the line (under the
  whole paragraph in that view), JSON adds a `marks` list; SRT is left alone. In the
  paragraph view a row's flag belongs to its last sentence, a marked sentence opens its
  own note, and the list scrolls to the sentence rather than the paragraph; marking a
  sentence mid-paragraph is left to the line view, since a flag per sentence would make
  the paragraph jump under the pointer.
  Highlighting passages for their content remains open.
- **Stop when the captured media ends.** A real media `ended` event can run the same
  lossless finalization as the Stop button. A pause must not stop capture, and silence
  alone is not a reliable end signal: muted or throttled tab audio has already shown why.
- **Choose or restore the speaker layout after Stop.** Keep both the live speaker ids and
  the final clustering available so the user can retain the live layout or restore it for
  one merged final speaker. This gives the user a reversible correction when similar voices
  collapse without adding another recording-specific automatic clustering rule.
- **Session library.** Named/tagged recovered sessions and bulk export would make
  repeated use easier. Search or transcript embeddings belong here only if the product
  grows from live transcription into a local archive.
- **Spoken-number normalization.** A conservative Estonian normalizer could turn number
  words into digits in exported text. It should remain separate from recognition and be
  measured before becoming a default, because readable words are preferable to a wrong
  numeric value.
- **Non-speech event captions.** A small browser-side audio event classifier
  could add subtitle-style markers such as `[muusika]`, `[aplaus]`, `[naer]`, or
  `[taustamüra]` when VAD says there is no speech but the audio still contains a
  recognizable event. The best first candidate is **YAMNet** (AudioSet, 521
  classes, ~0.96 s windows, available as ONNX variants). MVP scope should be only
  `[muusika]`: run the classifier on rolling 1-2 s windows, emit the marker only
  when speech probability is low and music probability is high for multiple
  consecutive windows, and suppress repeated markers until the event changes or
  speech resumes. Silero VAD remains the speech/non-speech gate; YAMNet only
  labels the non-speech region.
- **User-chosen ASR models.** sherpa-onnx runs any streaming transducer (encoder,
  decoder, joiner, tokens), so other languages are mostly a packaging question.
  Diarization is language-independent. What is Estonian-specific is small and can be
  switched off per model: the split-word wordlist and `INFLECTIONAL_TAILS`, the
  punctuation model and a few heuristics; the join logic itself would serve other
  compounding languages (Finnish, German) given their wordlist. Two things stand in the
  way. The model is baked into sherpa's `.data` payload, so the WASM build must learn to
  load model files separately (see BUILD_WASM.md). And downloading models would break
  the no-network promise, the `connect-src 'self'` CSP and the privacy disclosures: the
  user should instead pick a model folder or ZIP from disk, kept in IndexedDB, with the
  Estonian model still shipped as the default.
- **Subtitle-shaped SRT.** A line is one sentence: measured over the thirty captures and
  two long ones, median 10 words, 71 characters and 4.3 s. The timing is already right
  (median 16 characters per second against the ~17 that subtitle guidelines allow), but 82%
  of lines are over 42 characters and would have to be wrapped to two lines to be a real
  subtitle. Paragraphs, the other half of this entry, went in as the panel's
  "Koonda read" / "Näita ridadena" toggle (`src/content/paragraphs.ts`): display and TXT only, lines stay the unit
  of everything else. A paragraph ends on a speaker change, after the first line that
  finishes a sentence once it is 45 s long, and at 120 s regardless. The first version
  broke at a 0.8 s pause instead, and in a lecture that landed mid-sentence ("ja see ei
  mahu…"); requiring pause and sentence end together almost never coincided (3 of 296
  sentence ends in a 90-minute lecture), so it was dropped - a line boundary already is
  a pause. Sentence end alone on that lecture: median 55 s, maximum 107 s, no break
  inside a sentence.
- **A learned word-boundary tagger.** Measured on the thirty captures, 5.6 words per
  thousand are still printed in two pieces, and 73% of those cannot be fixed by the
  wordlist joiner because the joined form is not in the list. The problem is narrow - the
  letters are right, only the spaces are wrong - so the model should not generate text: a
  small character-level tagger (BiLSTM or tiny transformer, a few MB, run with the
  ONNX Runtime already shipped) decides per space whether it stays. It cannot rewrite
  content, needs no wordlist, and a joined word's timing is its two pieces' span. The
  recognizer stays greedy; this is text in, text out, so the beam search that destroyed
  word endings is not involved. Training data is synthetic: clean Estonian text (the LM-v2
  corpus) split at BPE piece boundaries the way the recognizer splits it.
  `experiments/paevakaja_30_validation/scripts/split_words.py` is the measurement, both
  for splits removed and for wrong joins. A seq2seq corrector would only earn its size and
  hallucination risk if errors other than boundaries became the target.
- **Say when the text is late, not lost.** On a machine driven to 100% CPU the pipeline
  stalls without losing audio: the AudioWorklet runs on the real-time audio thread and
  keeps capturing, frames pile up in the two browser message queues we cannot see
  (worklet -> offscreen, offscreen -> ASR worker), and once the machine frees they drain in
  a burst and the ASR, faster than real time, catches up. Meanwhile the panel shows nothing
  and it looks exactly like a stuck recognizer. One measure covers both invisible queues:
  the offscreen stamps each frame with an absolute wall time at capture
  (`performance.timeOrigin + performance.now()`, comparable across threads) and the ASR
  worker takes its age on accepting it - tens of ms normally, tens of seconds in that
  state. Carried on, the same stamp gives every line its age on reaching the panel. Shown
  red while it is over a threshold ("jään maha: 25 s") and gone once caught up: here the
  text really is late, unlike the speaker labels below. Measure the normal range first;
  nothing is known about it yet.
- **Transcribe a file, faster than real time.** Drop an audio file, get the diarized
  transcript, nothing leaves the machine - which almost nobody offers without a cloud.
  Most of the pipeline is already shaped for it: the ASR runs at RTF 0.057 natively on one
  thread, so even WASM should take an hour in minutes; every clock that decides anything
  counts samples, not wall time (`acceptedAudioMs`, `capturedSamples16k`, the stuck
  recovery, the pause reset), so timestamps stay right at any feed rate; and Stop's
  diarization is already an offline pass over the whole pool. What needs work: a file
  picker in the panel and `decodeAudioData` (mp3, m4a, wav); **backpressure**, because
  posting a decoded hour at once queues ~230 MB of 16 kHz float frames in the worker's
  message queue - feed in chunks and wait for each to be taken; and the parts that assume
  real time on the wall clock - the 250 ms partial throttle, the speaker probe's 1 s
  cooldown, the segmenter's hold and the idle-flush timers, the silent-stream watch. Timestamps
  would be `elapsed` from the file's start, the same time base as a capture without media.
  **Lowest priority, by decision:** file transcription is a server's job, and
  for Estonian TalTech's own tekstiks.ee already does it with larger models than a browser
  can hold. What this project has that nobody else does is live and on-device. Worth a try
  only once everything else is done - it may just work well.
- **The split guard on the long-recording path.** Past `HDBSCAN_MAX_SEGMENTS` (about
  3 h 40 min) Stop clusters through `assignByRegistry`, which runs `hdbscan()` on a sliding
  3-minute buffer - and calls it without the EOM split guard (`minSeconds` /
  `maxSimilarity`) that keeps a second speaker from being swallowed on the normal path.
  The coherence gate is on both paths; this guard is not (`registry.ts`, the `hdbscan()`
  call in the flush). Passing the same options through, with each segment's
  `committedSec` as its weight, is the easy part. What is not known is whether it behaves on a 3-minute buffer
  the way it does on a whole pool - a 30 s minimum is a much larger share of three minutes
  than of an hour - so it needs replaying on the saved long pools before it ships, the way
  `eom_guard.mjs` did for the normal path. Rare enough that it has waited.
- **Speaker-review lag, if it ever shows.** "tuvastan kõnelejaid" says a pool review is
  running, not how far behind it is, and the review loop coalesces - new audio during a
  pass only asks for one more pass - so there is no queue to watch. The honest measure is
  the audio not yet submitted to the speaker worker, in seconds (`unsubmittedSamples`), and
  a hint that stays lit pass after pass. Amber rather than red if it is ever shown: the
  text is intact and Stop's final pass relabels everything anyway. Needs a long capture on
  slow hardware to find the threshold, or a one-hour show will light it permanently.

## Models And Assets

| Model / asset                                    | Where                                                     | How it loads                                                 |
| ------------------------------------------------ | --------------------------------------------------------- | ------------------------------------------------------------ |
| ASR (TalTech Zipformer, et+en)                   | `public/sherpa/zipformer-et-en/` (WASM package)           | Built once via Emscripten; bundled into the extension.       |
| Speaker (WeSpeaker ECAPA512)                     | `public/models/ecapa/voxceleb_ECAPA512_LM.onnx`           | Downloaded by script, copied into `dist/` at build.          |
| Speaker segmentation (pyannote segmentation 3.0) | `public/models/pyannote/segmentation-3.0/onnx/model.onnx` | Downloaded by script, copied into `dist/` at build.          |
| VAD (Silero v5)                                  | `public/models/silero/silero_vad.onnx`                    | Downloaded by script, copied into `dist/` at build.          |
| Estonian frequency wordlist                      | `public/wordlist/et.txt`                                  | Downloaded by script, copied into `dist/wordlist/` at build. |
| ORT WASM runtime                                 | `dist/vendor/`                                            | Copied from installed runtime assets at build.               |

Large model assets are gitignored and fetched by the PowerShell scripts in
`scripts/`. `npm run build` (Vite) compiles the TS, copies the worker/worklet
files, the ECAPA/pyannote/Silero models, the wordlist, and the ORT WASM into
`dist/`, and refuses to build if the sherpa package is missing. It does not empty
`dist/` or the large asset folders. It only prunes stale hashed files under
`dist/assets`, so Chrome file locks and accidental model deletions are avoided
while the unpacked extension is loaded.
