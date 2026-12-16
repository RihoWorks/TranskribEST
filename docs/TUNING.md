# Tuning Log

Why the diarization thresholds hold their current values, and what evidence moved
them. The constants themselves live in `src/workers/speaker/constants.ts` (the VAD
gate below is the exception - it belongs to `src/workers/vad.worker.ts`); this file
carries the measurements behind them, which would rot if kept inline.

Measurements come from the Paevakaja 30 validation set: 30 ERR Paevakaja episodes
(8.7 h) captured through the extension and scored against a manual per-block
speaker annotation. The harness is not part of this repo.

## Contents

**[Part 1: Before reading the numbers](#part-1-before-reading-the-numbers)**

- [Read this before trusting a number](#read-this-before-trusting-a-number)
- [Every number below 2026-08-03 was measured on a capture that was losing audio](#every-number-below-2026-08-03-was-measured-on-a-capture-that-was-losing-audio)
- [The direction every threshold leans (2026-08-24)](#the-direction-every-threshold-leans-2026-08-24)
- [Offline pools are not a substitute for a capture (2026-08-30)](#offline-pools-are-not-a-substitute-for-a-capture-2026-08-30)

**[Part 2: Results over time](#part-2-results-over-time)**

- [Where the numbers stand](#where-the-numbers-stand)
- [`nr-22088`, the worst episode, remeasured (2026-08-28)](#nr-22088-the-worst-episode-remeasured-2026-08-28)
- [The re-run, twenty-four episodes in (2026-08-30)](#the-re-run-twenty-four-episodes-in-2026-08-30)

**[Part 3: Clocks and timestamps](#part-3-clocks-and-timestamps)**

- [The clock bridge](#the-clock-bridge)
- [Note: clock bridge measurement](#note-clock-bridge-measurement)
- [`SRT_LEAD_MS` 400 (2026-08-09)](#srt_lead_ms-400-2026-08-09)
- [A late line belongs to the clock of its own audio (2026-09-17)](#a-late-line-belongs-to-the-clock-of-its-own-audio-2026-09-17)
- [The diarization audio fell behind the line times (2026-09-29)](#the-diarization-audio-fell-behind-the-line-times-2026-09-29)
- [The clock bridge bent while the media stood still (2026-10-05)](#the-clock-bridge-bent-while-the-media-stood-still-2026-10-05)

**[Part 4: Lines and words](#part-4-lines-and-words)**

- [VAD commit gate](#vad-commit-gate)
- [`LONG_PAUSE_CUT_MS` 3000](#long_pause_cut_ms-3000)
- [Soft-commit boundaries follow word time (2026-09-21)](#soft-commit-boundaries-follow-word-time-2026-09-21)
- [Torn words: fix them in the decoder, not after it (2026-08-11)](#torn-words-fix-them-in-the-decoder-not-after-it-2026-08-11)
- [Note: ASR token timing guard](#note-asr-token-timing-guard)
- [`word-count-mismatch`: diagnosed 2026-08-22, fixed 2026-08-23](#word-count-mismatch-diagnosed-2026-08-22-fixed-2026-08-23)
- [Beam search buys word boundaries by destroying word endings (2026-08-28)](#beam-search-buys-word-boundaries-by-destroying-word-endings-2026-08-28)
- [Merging a second corpus into the wordlist (2026-08-28, corrected 2026-08-30)](#merging-a-second-corpus-into-the-wordlist-2026-08-28-corrected-2026-08-30)
- [The line boundary the repair pass could never see (2026-08-28)](#the-line-boundary-the-repair-pass-could-never-see-2026-08-28)
- [The LM measured against a reference, and closed (2026-08-30)](#the-lm-measured-against-a-reference-and-closed-2026-08-30)
- [The recognizer was cut every twenty seconds (2026-09-22)](#the-recognizer-was-cut-every-twenty-seconds-2026-09-22)
- [Beam search again, without the cut (2026-09-29)](#beam-search-again-without-the-cut-2026-09-29)
- [Crosstalk collapses the encoder, and a reset does not clear it (2026-09-23)](#crosstalk-collapses-the-encoder-and-a-reset-does-not-clear-it-2026-09-23)
- [Replaying the stuck window (2026-12-14)](#replaying-the-stuck-window-2026-12-14)

**[Part 5: Telling voices apart](#part-5-telling-voices-apart)**

- [`CHANGE_DIST_PENALTY` 0.03](#change_dist_penalty-003)
- [`CHANGE_MIN_SIDE_WINDOWS` 2](#change_min_side_windows-2)
- [Fast dialogue: what has been ruled out](#fast-dialogue-what-has-been-ruled-out)
- [How the reference pipeline actually uses this model](#how-the-reference-pipeline-actually-uses-this-model)
- [Note: embedder selection](#note-embedder-selection)
- [Overlapping speech: decoded by the segmenter, unused](#overlapping-speech-decoded-by-the-segmenter-unused)

**[Part 6: The final clustering at Stop](#part-6-the-final-clustering-at-stop)**

- [`CLUSTER_MERGE_SIM` 0.5 -> 0.6](#cluster_merge_sim-05---06)
- [Note: cannot-link trade-off](#note-cannot-link-trade-off)
- [Note: stop path](#note-stop-path)
- [Note: checkpoint clustering](#note-checkpoint-clustering)
- [HDBSCAN replaces average linkage at Stop (2026-08-08)](#hdbscan-replaces-average-linkage-at-stop-2026-08-08)
- [A pinned count goes to k-means (2026-08-25)](#a-pinned-count-goes-to-k-means-2026-08-25)
- [Note: final outlier cleanup](#note-final-outlier-cleanup)
- [Checkpoint clustering, removed (2026-08-25)](#checkpoint-clustering-removed-2026-08-25)
- [The segment ceiling: project, do not subsample (2026-08-09)](#the-segment-ceiling-project-do-not-subsample-2026-08-09)
- [The projection was never measured where it is used (2026-08-24)](#the-projection-was-never-measured-where-it-is-used-2026-08-24)
- [Half the distances in the core phase were being computed twice (2026-09-20)](#half-the-distances-in-the-core-phase-were-being-computed-twice-2026-09-20)
- [`HDBSCAN_MAX_NOISE_FRACTION` 0.2: one speaker is HDBSCAN's blind spot (2026-08-20)](#hdbscan_max_noise_fraction-02-one-speaker-is-hdbscans-blind-spot-2026-08-20)
- [The fallback above the gate made it worse (2026-08-24)](#the-fallback-above-the-gate-made-it-worse-2026-08-24)
- [The solo rescue, at ten times the size it was tuned on (2026-08-31)](#the-solo-rescue-at-ten-times-the-size-it-was-tuned-on-2026-08-31)
- [A density clusterer needs points, and a four-minute interview has none (2026-08-31)](#a-density-clusterer-needs-points-and-a-four-minute-interview-has-none-2026-08-31)
- [The short-pool bar, and why it is off again (2026-09-20)](#the-short-pool-bar-and-why-it-is-off-again-2026-09-20)
- [Excess-of-mass may not swallow a second speaker (2026-09-21)](#excess-of-mass-may-not-swallow-a-second-speaker-2026-09-21)

**[Part 7: Live speaker labels](#part-7-live-speaker-labels)**

- [The rolling pass relabels rows nobody is looking at (2026-08-22)](#the-rolling-pass-relabels-rows-nobody-is-looking-at-2026-08-22)
- [Live speaker labels: hidden because the ONLINE guess was noise (2026-08-22), shown since 2026-08-23](#live-speaker-labels-hidden-because-the-online-guess-was-noise-2026-08-22-shown-since-2026-08-23)
- [Overlap makes speakers who do not exist, and only the rolling pass shows them (2026-08-23)](#overlap-makes-speakers-who-do-not-exist-and-only-the-rolling-pass-shows-them-2026-08-23)
- [Low-quality embeddings cannot create live speakers (2026-09-18)](#low-quality-embeddings-cannot-create-live-speakers-2026-09-18)
- [A stored name on a rolling chip (2026-09-20)](#a-stored-name-on-a-rolling-chip-2026-09-20)

**[Part 8: Voice memory](#part-8-voice-memory)**

- [`PROFILE_MIN_COHERENCE` 0.75: a named cluster is a permanent claim (2026-08-09)](#profile_min_coherence-075-a-named-cluster-is-a-permanent-claim-2026-08-09)
- [`PROFILE_MIN_RUN_SECONDS` 3: build the print from uninterrupted speech (2026-08-10)](#profile_min_run_seconds-3-build-the-print-from-uninterrupted-speech-2026-08-10)
- [What cross-recording voice memory still needs (2026-08-10)](#what-cross-recording-voice-memory-still-needs-2026-08-10)
- [A raw-cosine floor beside the AS-norm bar: measured, rejected (2026-08-12)](#a-raw-cosine-floor-beside-the-as-norm-bar-measured-rejected-2026-08-12)
- [A corpus-scale AS-norm cohort: built, measured, and most of the win was leakage (2026-08-20)](#a-corpus-scale-as-norm-cohort-built-measured-and-most-of-the-win-was-leakage-2026-08-20)
- [AS-norm, removed (2026-08-22)](#as-norm-removed-2026-08-22)
- [Cross-recording pairs, measured against the identity annotation (2026-08-22)](#cross-recording-pairs-measured-against-the-identity-annotation-2026-08-22)
- [Storing a voice print as int8 (2026-09-20)](#storing-a-voice-print-as-int8-2026-09-20)

**[Part 9: Microphone, hardware and models](#part-9-microphone-hardware-and-models)**

- [The same handheld passes in Balanced and falls behind in Quiet (2026-09-20)](#the-same-handheld-passes-in-balanced-and-falls-behind-in-quiet-2026-09-20)
- [No echo from Chrome's own sound, with echo cancellation on (2026-10-05)](#no-echo-from-chromes-own-sound-with-echo-cancellation-on-2026-10-05)
- [Model downloads pinned to the shipped files (2026-12-14)](#model-downloads-pinned-to-the-shipped-files-2026-12-14)

**[Open](#open)**

# Part 1: Before reading the numbers

## Read this before trusting a number

**Capture is not reproducible.** Everything here is measured by playing audio into
a live browser capture, so two runs of the same episode on the same build do not
produce the same transcript - measured at ~0.83 text similarity between repeats.
Line boundaries move, and with them the spans that DER scores.

*(2026-08-03: much of that ~0.83 was probably the silent-sink bug in the next
chapter - two runs losing different amounts of audio. Re-measure the noise floor before
quoting it.)*

So a single-episode A/B on the order of a couple of DER points says nothing. The
VAD gate change was believable because it was **37 points** on one episode, far
above any plausible noise. The RMS-splice change was not: it moved DER 22.0% ->
24.0% on `nr-15938`, entirely through MISS, on a metric it has no mechanism to
affect. Across all five runs of that episode MISS reads 14.0, 12.7, 13.6, 9.1,
11.7 - the 9.1 is the outlier, not the 11.7. That change was kept on the mechanism
(splice steps are transients to the fbank; the compressed timeline skewed
`startFraction`), with the measurement showing only that nothing broke.

To resolve a small difference, either repeat the same episode on one build a few
times to get a noise estimate first, or move to 5+ episodes so per-run variance
averages out. Do not read a 2-point single-run delta as a result.

### Check the timeline before reading DER

DER cannot tell "the labels are wrong" apart from "the labels are in the wrong
place". A defect in the exported line spans - which has nothing to do with
clustering - will move DER further than any threshold ever has. This happened
twice in one day on 2026-07-30/31, in opposite directions:

| build                     | predicted speech | overlapping line pairs | DER   | what was actually wrong     |
| ------------------------- | ---------------- | ---------------------- | ----- | --------------------------- |
| pre-DIART                 | 935 s            | 0 / 203                | 24.0% | -                           |
| DIART, mixed clocks       | 1434 s           | 217 / 233              | 25.2% | spans ~1.4x too wide        |
| DIART, audio-clock anchor | 887 s            | 0 / 236                | 45.0% | whole transcript 5.5 s late |

Reference is 986 s of speech in a ~1070 s episode. The middle row looks like a
mild regression and is not one: the wide spans dropped MISS to 1.7% and lifted FA
to 14.2% by geometry alone. The bottom row looks like a collapse and is not one
either - at the correct shift that same export scores **96.9% cluster purity, and
100% across the middle third of the episode.**

So run three cheap checks on an export before believing its DER:

1. **Total predicted speech** against reference speech. More than the episode
   length means the spans overlap each other.
2. **Overlapping consecutive line pairs.** Should be zero. Anything else means one
   line is claiming the next one's speech.
3. **Purity as a function of a global time shift**, swept over roughly -12..+1 s.
   A correctly aligned run peaks at 0 and falls off monotonically either side. A
   peak somewhere else is a clock offset, and its position is the offset. Sweeping
   per third of the episode separates a constant offset from a drift.

Check 3 is the useful one, because it separates *where* from *what*: it answers
"are the labels right, just misplaced?" without any re-recording. See the two
clocks section in `ARCHITECTURE.md` for what caused this one and why the current
anchor cannot drift.

## Every number below 2026-08-03 was measured on a capture that was losing audio

Fixed on 2026-08-03. Until then, **whenever the monitor was muted the extension was
handed roughly two thirds of the tab's audio**, and no output said so.

With the monitor muted the audio graph renders nothing but zeros - the capture path
runs through a gain of 0, and the monitor path is what carries sound. Chrome parks a
context that renders only zeros on a **silent sink**, and a silent sink in a hidden
document (an offscreen document is always hidden) is driven by a throttled timer rather
than the audio device. Measured on `nr-18127`, 14.4 minutes:

|                               | audio clock vs wall                       | DER   |
| ----------------------------- | ----------------------------------------- | ----- |
| monitor muted, before the fix | 1.000x, then **0.65x** from ~80 s, locked | 19.8% |
| monitor audible               | 1.0000x throughout                        | 6.4%  |
| monitor muted, after the fix  | 0.9998x throughout                        | -     |

The fix is one node: a `ConstantSourceNode` at 1e-4 into `destination`. A DC offset makes
the rendered buffer non-zero, which is the whole requirement, and no speaker reproduces
it. See `KEEP_ALIVE_DC_OFFSET` in `offscreen.ts`.

**Why nothing caught it for months.** The clock bridge re-measures the audio-to-media
offset every second and never accumulates, so it absorbed a clock running 35% slow,
continuously and silently. Line times stayed correct - a per-third shift sweep on a
broken run reads +0.0 / +1.0 / +0.5 s - and the transcript stayed complete, within 1.4%
on word count across four runs. The pipeline was simply handed less audio, and every
downstream metric wore that as its own failure: the VAD saw 616-712 s of an 864 s
episode and looked deaf, and its regions scored MISS 24-31% against a reference it had
never been shown.

It surfaced only because `vadRegions` was the first thing in the project to convert an
audio-clock value with a **single** offset taken at export time. Everything else
converted continuously. A diagnostic added for an unrelated question was the one thing
positioned to see it.

**And the chain starts further back than that, at a feature.** Click-to-seek - click a
timestamp after Stop and the media jumps there - is what first made timing wrongness
perceptible: you click, and what plays is not what the line says. That is where the
whole clock effort began, and the constant **5.5 s** recorded for the audio-clock anchor
on `nr-15938` is what it sounded like.

Worth generalising, because the next layer of this will be invisible too. A timestamp in
a transcript is a claim - *this was said at this moment* - and a claim nobody can act on
is a claim nobody can refute. DER and WER both scored those runs and neither said
anything: they compare the transcript against a reference, not against the audio a human
can hear. **The most useful diagnostic this project has had was the one that turned an
internal assertion into something an ear could falsify in one second.** Build the next
one the same way.

**What this means for the numbers below.** They are not wrong, but they were measured
against a capture whose completeness depended on whether the monitor happened to be
muted. Treat every DER, WER and threshold below as provisional until re-measured on a
build carrying the fix. The `nr-18127` series above is the only clean pair.

## The direction every threshold leans (2026-08-24)

**Over-split rather than over-merge.** This is deliberate, it is the reason for the shape of
several constants that would otherwise look badly chosen, and it should survive anyone
re-tuning them.

The two failures are not equal, because one is recoverable and the other is not.

**A person split into several clusters can be put back together.** Every one of those
clusters is that person, so each matches their stored voice, and they collapse onto one name
by themselves. A rename does it too, and so does the user, in one click. Measured live on
2026-08-24: a lecture came out of HDBSCAN as 42 clusters, 39 of them were linked to stored
voices, and 866 of 1007 lines carried the right name.

**Two people merged into one cluster cannot be separated afterwards.** The transcript already
attributes one person's words to the other. The coherence gate then refuses to store the
result, which is right and does not help - the lines are wrong on screen either way. Nothing
downstream can undo it, because the information that they were two people is gone.

So every threshold that could go either way is set on the splitting side of neutral:

- `CLUSTER_MERGE_SIM`, and the cannot-link constraints that block merges the bar would take
- the blend demotion: a vector holding two voices may join a cluster but may not be one
- `NOISE_FOLD_MIN_SIMILARITY`, which leaves a segment unplaced rather than guessing
- `PROFILE_MIN_COHERENCE` and `IDENTIFY_COSINE_THRESHOLD`, which withhold a name rather than
  risk the wrong one
- the noise fallback having to come back with FEWER clusters before it is taken

**The cluster count is not the product.** One label per line is. A speaker split into thirty
clusters that all resolve to the same stored name gives an export indistinguishable from one
clean cluster - the count vanishes in the naming. It only becomes visible when the store does
NOT know the voice, and then it is thirty "Kõneleja N" entries, in the export as well as the
panel.

So the real asymmetry is finer than "recoverable or not":

|                           |                                              |
| ------------------------- | -------------------------------------------- |
| over-merged               | not recoverable at all                       |
| over-split, voice stored  | recovers itself, costs nothing               |
| over-split, voice unknown | recoverable, and the cost is the user's time |

**The way out of over-splitting is evidence, not a looser bar.** A stored voice says "these
are the same person" from outside the recording, so clusters can be joined without lowering
a threshold and taking on the risk of mixing two people. The cannot-link constraints and the
long-run filter are the same kind of move: more information rather than a more permissive
line. Anything that reduces the cluster count by relaxing a bar is buying the wrong failure.

**What it costs, and where to look for the cost.** Very short speakers. A cluster below
`min_cluster_size` is noise, and a twenty-second contributor has about forty segments, so
splitting finely enough can lose them entirely. That is why `noise` is the first number worth
reading in any export: it is where the crumbs go.

## Offline pools are not a substitute for a capture (2026-08-30)

The 30-episode re-run is blocked on cost: six of the thirty have pools, and each of the
other twenty-four is its own real-time listen. `make_pool.mjs` looks like the way out. It
does not re-implement the pipeline - it bundles `speaker.worker.ts` as it ships and drives
it through the real protocol, INIT then `DIARIZE_CHUNK` per rolling window then
`FINALIZE_OFFLINE_DIARIZATION` - so what comes out should be what a capture would have
produced.

**It is fast enough.** nr-22088, 25.2 minutes, took about ten minutes end to end, with
HDBSCAN over 2,866 segments accounting for 4.6 seconds of that. At roughly 0.4x real time
the whole sample is about five hours of unattended CPU, against thirty hours of listening.

**And it was unscoreable, for a mechanical reason.** `make_pool.mjs` read
`OFFLINE_DIARIZATION_TURNS` only to print a count, so the pool it wrote held the embeddings
and the turn times but not which speaker each turn was assigned to. `evaluate_der.py` reads
`startMs`, `endMs` and `speakerId` per line, found no lines, and reported no episodes. The
turns now go into the file as `lines`.

**With that fixed, the path does not reproduce a capture.** Same episode, same reference,
same scorer, 0.25s collar:

| Run                | DER      | MISS     | FA   | CONF |
| ------------------ | -------: | -------: | ---: | ---: |
| offline pool       | **8.6%** | **3.0%** | 0.7% | 4.9% |
| live capture       |     4.0% |     0.7% | 0.3% | 2.9% |

**The gap is not the empty voice store**, which was the expected objection: the offline run
knows nobody, while the live one had a store of over a hundred prints across 46 identities.
That difference would land in CONF. What moved most is MISS, 0.7% to 3.0% - the offline run
loses speech the capture kept, and no amount of stored voices affects detection. CONF is
higher too, and some of that probably is the store, but it cannot be read on its own while
detection differs.

The first place to look is the chunking. `make_pool.mjs` restates `SAMPLE_RATE`,
`WINDOW_SECONDS`, `STEP_SECONDS` and `FINAL_MIN_SECONDS` as constants because they live in
`offscreen.ts`, which is not bundlable on its own - so they are the one part of the path
that is a copy rather than the shipped code, and a copy is exactly where a drift like this
hides.

Until that is chased down, an offline pool is a clustering experiment rather than a
validation run, and quoting one as a DER for the extension would understate it by more than
four points. The 30-episode figures still need captures.

**The four live runs of nr-22088 are not four samples.** Their file names are clock times
across a few hours - 17:58, 19:05, 20:07, 20:37 - and they score 13.8%, 11.9%, 9.3%, 4.0%.
That is a tuning session working, not a spread to average, so the comparison above is
against the last one.

# Part 2: Results over time

## Where the numbers stand

Full 30-episode set, current configuration:

|                   | 1-13 (pre-tuning) | 14-30 (current) | all 30        |
| ----------------- | ----------------- | --------------- | ------------- |
| DER               | 30.9%             | 22.6%           | 25.5%         |
| speaker confusion | 14.7              | 8.0             | 10.3          |
| coverage / purity | 88.3% / 83.7%     | 90.2% / 91.5%   | 89.5% / 88.8% |
| ASR WER / CER     | 14.1% / 6.0%      | 15.7% / 7.9%    | 15.1% / 7.2%  |

Episodes 1-13 were deliberately left on the pre-tuning configuration as a
before/after cohort. They are also older recordings, so the cohort gap mixes a
configuration change with a material change. `nr-15938` is the confound-free
comparison, captured under five successive configurations:

| run                     | DER   | MISS | FA  | CONF    | clusters (ref 16) |
| ----------------------- | ----- | ---- | --- | ------- | ----------------- |
| original                | 62.6% | 14.0 | 6.2 | 42.3    | 7                 |
| `CLUSTER_MERGE_SIM` 0.6 | 47.7% | 12.7 | 5.7 | 29.4    | 15                |
| + VAD gate tuned        | 25.4% | 13.6 | 6.2 | 5.7     | 15                |
| + rolling diarization   | 22.0% | 9.1  | 5.9 | 6.9     | 17                |
| + no RMS splice         | 24.0% | 11.7 | 6.1 | **6.2** | **16**            |

Only the first three steps are larger than the noise floor. See "Read this
before trusting a number" before drawing conclusions from the last two.

## `nr-22088`, the worst episode, remeasured (2026-08-28)

This recording is the cautionary example elsewhere in this document: four captures gave
4.0%, 9.3%, 11.9% and 13.8% DER under average linkage, and the spread between draws of the
same audio was the reason several thresholds exist. Those numbers are old. One capture on
the current build, scored against the identity annotation:

| Variant | Collar 0.00 s | Collar 0.25 s |
| ------------------ | ---: | ---: |
| Old, 2026-08-03    | 26.8% | 24.0% |
| Current            | **7.0%** | **4.4%** |

| Component | Collar 0.00 s | Collar 0.25 s |
| --------- | ---: | ---: |
| MISS      | 1.6% | 0.8% |
| FA        | 1.4% | 0.3% |
| CONF      | 4.0% | 3.2% |

**What is left is confusion, not detection.** With the collar, MISS and FA together come to
1.1 points of the 4.4, so speech detection and boundary placement are effectively solved on
this episode and 73% of the remaining error is telling voices apart. That is the hard half,
and it is now the only half.

ASR on the same run: WER 14.92% to 14.65%, CER 7.22%. **Do not carry that improvement.** Two
identical configurations measured 0.32 points apart earlier the same day, so 0.27 points is
inside the noise; the DER result stands on its own and does not need it. Timing was clean at
414/414 batches, 0 rejected, with 7 in-line joins and 1 across a line boundary - no sign of
aggressive rewriting.

**And this makes the frozen 30-episode figures stale.** They were measured before all of
this, on a system whose worst case was 26.8%. Every distribution quoted from them now
understates what the extension does, and the tail - which is what those chapters worried
about - is the part that moved most. A re-run would not be cosmetic.

## The re-run, twenty-four episodes in (2026-08-30)

Twenty-four of the thirty are recaptured, 7.4 hours of reference speech. Scored against the
same hand annotation with the same script as the frozen 2026-08-03 run, and the frozen
exports for those same twenty-four were rescored beside them, so the comparison is one
system against itself rather than against a remembered number.

|                    |  08-03 |    08-30 |
| ------------------ | -----: | -------: |
| DER, 0.25s collar  |   8.1% | **3.3%** |
| DER, no collar     |  11.0% | **6.3%** |
| MISS               |   0.8% |     0.7% |
| FA                 |   1.0% |     0.9% |
| CONF               |   6.2% | **1.8%** |
| Worst episode      |  24.0% | **6.2%** |
| WER (mean)         | 14.96% |   14.43% |
| CER (mean)         |  7.41% |    7.38% |

**Twenty-three of twenty-four improved and none got worse**; `nr-22143` held at 1.7%. The
largest movers were the episodes that had been the problem:

| Episode        |  08-03 |  08-30 |     Delta |
| -------------- | -----: | -----: | --------: |
| `nr-22088`     |  24.0% |   4.4% | **-19.6** |
| `nr-21825`     |  16.7% |   3.9% |     -12.8 |
| `nr-22269`     |  12.6% |   2.6% |     -10.0 |
| `nr-18267`     |  13.1% |   4.2% |      -8.9 |
| `nr-22546`     |  14.6% |   6.2% |      -8.4 |
| `nr-19324`     |  13.3% |   5.4% |      -7.9 |
| `nr-23645`     |  10.8% |   4.6% |      -6.2 |
| `nr-23095`     |   8.1% |   2.1% |      -6.0 |

**The range closing is the result, not the mean halving.** It was 1.7% to 24.0% and is now
1.7% to 6.2%. A system whose worst episode is fourteen times its best is unreliable at any
average, because a user meets episodes one at a time. `nr-22088` was picked as a stress test
precisely because it was the worst; it is now unremarkable.

**The total did not move as the sample grew.** Ten episodes gave 3.3%, and twenty-four give
3.3% - and the fourteen added in between included every hard episode the first ten had
avoided. The first ten covered only the 2010-2019 strata; `nr-22088`, `nr-23095`, `nr-22269`
and `nr-21825` all arrived afterwards.

**And only confusion moved.** MISS 0.8% to 0.7% and FA 1.0% to 0.9% are noise; CONF fell
6.2% to 1.8%, a 71% cut. Detection and boundary placement were already solved and still are.
The whole gain is in telling voices apart, which is what the year's clustering work was
aimed at.

**ASR is flat, as it should be.** WER 14.96% to 14.43%, CER 7.41% to 7.38%. The decoder is
greedy in both runs and stays that way after the 2026-08-30 A/B, so what changed is the
Stop-time repair pass and the wordlist. Two identical configurations measured 0.32 points
apart earlier this month, so half a point is not a result.

**Six remain, all from the `through_2009` stratum** - the oldest archive material, a
different recording chain. If anything pulls the number up it is those. Even at twice the
current worst episode they would leave the total under 4%.

### The voice store does not explain this

The obvious objection is that these captures ran against a store holding over a hundred
prints across 46 identities and the August ones did not. It does not hold, for three
reasons checked rather than assumed.

`identifyClusters` is handed `groupOf` - the finished partition - and returns a match per
group. It does not move a segment between clusters, and `clustering.ts` takes `cannotLink`
but no profiles, so stored voices are not an input to the partition.

DER maps predicted speakers to reference speakers optimally and one-to-one, so a correct
name earns nothing: a cluster called "Kõneleja 7" that covers the right seconds scores
exactly as well as the same cluster called by a person's name.

The one route left is two clusters sharing a name and collapsing into one predicted speaker,
because the exports carry the visible label rather than `speakerId` and the scorer falls back
to it. That does happen, barely: across the twenty-four, twenty-two have label and cluster
counts within one of each other, and two - `nr-23095` and `nr-23587` - are two apart. Two
collapsed clusters on two episodes cannot carry a 4.4 point change over 7.4 hours, and the
direction is not even fixed: collapsing two clusters that are one person helps, collapsing
two people hurts.

What that argument does NOT cover is whether stored profiles touch the ONLINE path during a
capture, and so what reaches the pool in the first place. Pools cannot answer that after the
fact. One capture with an empty store would.

# Part 3: Clocks and timestamps

## The clock bridge

Moved out of `overlay.ts` 2026-08-04. The code keeps the invariants; the reasoning
and the two failures that shaped it are here.

Transcript times arrive on the offscreen **audio clock** (elapsed since capture
started). Users want **media positions** (where in the recording this was said).
The bridge is one number, `audio - media`, estimated by round-trip probes once a
second.

### Why a median of a window, and why it is re-measured

Each probe brackets a `TRANSCRIBE_CLOCK_PING` between two reads of the media
element's `currentTime` and takes the **midpoint** of the bracket, not
`before + rtt/2`: the midpoint assumes only that the media clock advances
monotonically, not that the two legs of the round trip are equal.

The offset is the **median of the last 15 samples**. One sample is already usable
(±43 ms, half a capture frame); the window only sharpens it. The median smooths
capture-frame quantization.

The important property is that the offset is **re-measured, never accumulated**.
A single bad probe cannot displace everything that follows it. This is what makes
the anchor unable to drift.

### When the bridge reports itself unavailable

Undefined is not a failure to hide. Callers fall back to elapsed-since-Start and
the status line says `aeg: algusest`, which is exactly what the timestamps then
mean. It happens when:

- **there is no readable media element** - paused at the very start, a live stream
  with no position, or a player in a foreign iframe the content script cannot see;
- **a seek has not been re-anchored yet**;
- **playback is not 1x.** This one is different in kind. At 1.25x the media clock
  runs 1.25 s per second of audio, so the two clocks are no longer a fixed offset
  apart *at all* and no single number can bridge them. Rather than emit times that
  drift a quarter-second per second, the bridge stands down.

A seek moves the media clock and not the audio clock, so every stored sample is
void the instant it happens. Re-sample immediately rather than at the next tick,
or any line finalised in that gap is stamped by the length of the seek. Media
events do not bubble, hence the capture-phase listeners.

### Two failures this section exists because of

**The line in progress kept a stale anchor across a seek.** `pendingLineStart`
holds `{ mediaMs, atMs }`, where `mediaMs` is the bridged position of `atMs` -
bridged with the offset that a re-anchor has just thrown away. Clearing the bridge
without clearing that pair dated the next final line on the timeline the media was
on *before* the seek. Fixed by clearing it in `reanchorClockBridge()`.

**The media clock vanished when playback ended.** `mediaClockElement()`
disqualifies an element whose `currentTime` is 0, and a player that has finished
rewinds to 0 - so the timestamp base fell back to `elapsed` and the seek link
disappeared together, because both go through that one function. It surfaced on a
90-minute podcast left running unattended: exported `timeBase: elapsed`, every row
unclickable, at exactly the moment the transcript was there to be read. The element
the bridge anchored to is now remembered for as long as it is still in the page.

Related: seekability is `seekable`, not `duration`. `duration` asks how long the
thing is; `seekable` asks where you may jump. MSE players answer the first with
`Infinity` and the second with a perfectly good range, so gating the seek link on
duration withheld it from most streaming players.

## Note: clock bridge measurement

**Clock bridge measurement.** The overlay samples `(media before, audio, media
after)` round trips and stores `audio - media`. A median over recent samples
smooths capture-frame quantization. Reading `currentTime` when a final line arrives
is wrong: the line arrives after buffering, ASR, segmentation and diarization, so
playback has already advanced. In one 17-minute run, the bridge round trip was
1-3 ms with a 1.1 ms median; after fixing sample-counter rounding, measured drift
was -0.022% and attributable to rounding rather than clock drift.

## `SRT_LEAD_MS` 400 (2026-08-09)

The SRT export leads every cue by 400 ms. Not a taste call - a measured, systematic lag.

A streaming recognizer emits a token only once it has heard enough of what follows, so
the word time it reports is the emission time, later than the acoustic onset. Measured
against `reference/blind_validation_30_raw_rttm_segments.csv` over the 30 exports in
`out/transcriber_exports_30_2026_08_03/`, matching each line start to a reference speech
onset within 1.5 s (n = 1553):

|                                | p10  | p25 | median  | p75  | p90  |
| ------------------------------ | ---- | --- | ------- | ---- | ---- |
| line start vs speech onset     | -73  | 350 | **424** | 509  | 647  |
| word-timed lines only (n=1529) | -37  | 354 | 426     | 509  | 644  |
| line end vs speech offset      | -921 | 56  | 827     | 1042 | 1222 |

Per-episode medians run 366-663 ms, a 298 ms spread over 30 episodes. A quantity that
tight across three decades of source material is an offset, not noise.

Restricting to `timingSource: "word"` moves the median by 2 ms, which says the lag is the
recognizer's, not an artefact of the lines that fell back to an estimate.

Choosing the size of the lead:

| shift   | \|err\| <= 250 ms | \|err\| <= 500 ms | starts before speech |
| ------- | ----------------- | ----------------- | -------------------- |
| 0       | 5.5%              | 67.3%             | 10.9%                |
| 200     | 50.1%             | 85.6%             | 12.0%                |
| 300     | 70.1%             | 87.1%             | 15.3%                |
| **400** | **78.8%**         | **86.3%**         | **41.3%**            |
| 500     | 81.3%             | 86.3%             | 73.2%                |

400 rather than the exact 424: past that the gain flattens while the share of cues that
open before the speech does keeps climbing. And early is the right side to err on - a
subtitle is meant to be on screen when the word is said, not to arrive after it.

**The lead is applied to the subtitle and nothing else.** The transcript's own timestamps
stay the measured ones. They are what the click-to-seek uses and what every DER number
above was scored on; moving them to flatter a subtitle would invalidate all of it.

### Verified on the shipped code, not on a model of it

`srtCues`, `wrapSubtitle` and `srtTime` were lifted out of `overlay.ts`, transpiled and
run over all 30 exports in Node. 7212 cues, compared against an independent Python
implementation of the same rules: **0 differences**. The numbers below therefore describe
what the button emits.

After the lead, cue start vs reference onset: p10 -121, median **+33 ms**, p90 315;
79.8% within 250 ms. Format: 0 out-of-order, 0 overlapping, 0 zero-width, 0 unparseable
timestamps, 0 empty cues.

Durations: median 4.32 s, p90 6.92 s, max 14.69 s. 687 cues over 7 s, 48 under 1 s,
6 under 400 ms. Reading speed: median 16.8 chars/s, p90 21.3, p99 28.9.

### What was deliberately not fixed

**Long cues are not split.** Of 674 cues over 7 s, **0** contained an internal sentence
boundary - the pipeline already splits on sentence ends, so a long cue is one long
sentence. Splitting it means inventing a time inside a sentence nothing measured, which
is the one thing this timing chain does not do. They wrap over more rows instead.

**Cues shorter than `SRT_MIN_CUE_MS`.** The minimum extends a cue only into free space; a
line whose neighbour starts sooner keeps the shorter span, because the alternative is a
cue covering speech it does not transcribe. That leaves 6 cues under 400 ms in 7212, and
3 of those are followed by a *different* speaker, so folding them forward would
misattribute half the cases it fixed. Not worth the machinery.

## A late line belongs to the clock of its own audio (2026-09-17)

Not a tuning result - a timing defect - but it is recorded here because it corrupts what the
tuning is measured against. At the end of a Päevakaja capture the panel showed:

```text
09:33  Kõneleja 2  nende selgituste eest ja edu ja jõudu ...
       ──── Uus saade · 12:41 ────
00:00  Kõneleja 2  olge tähelepanelikud
00:00  Kõneleja 3  Tänan ja kena päeva kõigile.
```

The last two sentences belong to the programme that just ended. They were still in the ASR
when the player rolled into the next item and its media clock went back to zero.

### Mechanism

`ClockBridge` put an audio position on the media timeline with ONE offset: the median of the
last fifteen probes, one per second. That offset was applied to whatever audio arrived,
however long ago it had been captured.

1. The programme ended at media 12:41. A source change fires no `seeked`, so nothing marked a
   break, and the probes simply continued on the new timeline.
2. After about eight probes the median belonged to the new programme.
3. The buffered sentences arrived about twenty seconds after their audio. Converted with the
   new offset they came out negative - the regression test reproduces -6000 ms - and displayed
   as 00:00.
4. `noteSourceContinuity` saw 12:41 followed by 0:00, more than 60 seconds backwards, and put
   "Uus saade" in front of them.

The marker was the visible symptom. The damage was the times: the Stop-time relabel maps
diarization turns onto lines by media time, so those lines were also matched against the wrong
stretch of speech.

### Change

`OffsetTimeline` keeps ten minutes of probes, a history long enough to outlast an ASR backlog.
When consecutive probes differ in offset by more than three seconds, it starts a new segment,
with the boundary at the midpoint between those two probes. `audioToMediaMs` takes the median
of the fifteen probes nearest its own audio time within its own segment, and never averages
across a jump. Result on the capture's numbers:

| Query                           | Old rule    | New rule         |
| ------------------------------- | ----------: | ---------------: |
| "Tänan...", audio 758 s         | -6000 ms    | 756 000 (12:36)  |
| next programme, audio 780 s     | 16 000      | 16 000           |
| current offset                  | new         | new              |

Three thresholds are judgement calls rather than measurements:

- **3 seconds for a jump.** A probe brackets its ping between two media readings, so ordinary
  error is well under a second. The case the rule exists for is minutes.
- **10 minutes of history.** It only needs to exceed the longest ASR delay, and holding 600
  probes costs nothing.
- **A single stray probe is absorbed.** If a probe disagrees and the next agrees with what came
  before, the stray is dropped rather than kept as a one-probe timeline. Otherwise one slow ping
  would displace a second of audio and flicker the latency readout.

### The probe that straddles the jump

A probe reads the media clock, waits for its ping to the offscreen, reads the clock again and
takes the midpoint. That is a time only if the clock ran normally in between. When the jump
happens during the ping, the midpoint of 12:41 and 0:00 is 6:20, which belongs to neither
programme - and the timeline cannot recognise it, because the stray-probe rule only asks
whether a probe agrees with what came BEFORE it. This one agrees with neither side, so it
would survive as a segment of its own and hand about a second of speech a nonsense time.

Two checks, because they catch different things. A counter of reported breaks, compared before
and after the wait, so a probe that started before a seek cannot be the one that consumes the
break - otherwise the break is spent on a bad sample, and a forced segment is never treated as
a stray. And a comparison of the clock against wall time: at 1x the media advances by the time
that passed, a paused player advances by nothing, and only a jump moves the two apart by more
than a second. The second check is the only way to see a source change, which fires no event
at all.

Either way the probe is discarded rather than corrected, and the next clean probe starts the
new segment by itself.

### Same defect, two further places

**Seeking.** `seeked` used to clear every probe, so a line still in the ASR from before the seek
was converted onto the timeline after it. It now marks a forced break instead. There is still no
current offset until the next probe, so `currentLatency` behaves exactly as before. What
changed: earlier audio still converts, and audio newer than the last probe returns no answer
rather than a guess.

**Drift.** The offset grows as the audio clock falls behind the media. That drift once moved VAD
regions by 150 s when minute-old audio was converted with the latest offset. Old audio now gets
the offset of its own minute. `bridgedSpan` converts both ends of a span with the offset of the
START, so a span keeps its duration even if it straddles a jump, and VAD regions now go
through it.

### Verification, and what is not verified

Twelve unit tests. The main one uses the capture's numbers. With the old single-offset rule put
back, four of the six timeline tests fail, and the main one returns exactly the -6000 ms from
the panel.

Not observed on a live programme change. That can only be seen at the next rollover. The
correct result is that the final lines keep the old programme's times ABOVE the marker, and
"Uus saade" appears in front of the first line that is actually new.

Not re-checked: any capture before 2026-09-17 whose final lines straddled a rollover or a seek.
Their times are wrong in the way described above. The thirty validation exports were checked
for it: none has a line more than 60 seconds behind the latest line before it, so the DER
figures above are unaffected.

## The diarization audio fell behind the line times (2026-09-29)

Found by an outside code review, which suspected 44.1 kHz and cleared 48 kHz; measured, it
is the other way round. The offscreen document resampled each 4096-sample capture frame on
its own and rounded the length. At 48 kHz a frame is 1365.33 samples at 16 kHz and came out
as 1365, so the audio fed to pyannote and the Stop pass lost a third of a sample per frame.
The line times run on the exact clock (fixed earlier for the same reason), so the two drifted
apart:

| Context rate | Samples per frame | Lost per hour |
| ------------ | ----------------: | ------------: |
| 48 kHz       |           1365.33 |        0.88 s |
| 44.1 kHz     |           1486.08 |        0.19 s |

Every diarization turn was therefore mapped onto lines that far early: about 0.3 s at the
end of a 20-minute episode, 1.3 s at the end of a 90-minute lecture. **The 30-episode
numbers were measured with this in.** They are short enough that it cost little, and a long
recording is where it would show; not re-measured. `StreamingResampler` carries the read
position and the previous frame's last sample across frames. The VAD worker still resamples
per frame, but it re-anchors every window on the frame's own start time, so its error does
not accumulate.

## The clock bridge bent while the media stood still (2026-10-05)

Found by the echo test's last two lines: said after the video had ended, in that order,
they were shown at 02:02 and 02:01 - right order (it comes from the audio clock since
stage 2, step 4), times going backwards.

The bridge pairs the audio clock with the media clock once a second
(`CLOCK_PROBE_INTERVAL_MS`) and maps a line by the median offset of up to 15 probes around
its audio (`CLOCK_BRIDGE_WINDOW`). A new segment opens when one probe's offset differs from
the last by more than `TIMELINE_BREAK_MS`, 3 s - meant to tell a seek or a new programme
from probe jitter. While the media is paused or ended its clock stands and the audio clock
runs on, so the offset grows by one second per probe: **always under the 3 s that would
open a segment**. The standing probes joined the playing segment, the median slid with
them, and lines said in the standstill landed near the pause point, jittering both ways.

The fix keeps standing probes out of the offsets: a probe records whether the media was
playing, and audio between the last playing probe and the next is a standstill whose
media time is the frozen one, exactly. A line said then reads `02:30 +11 s`
(ARCHITECTURE.md, step 4b). Live, over two runs of the same two-minute video:

| Run | Pause | Lines said in it          | Shown            | Wrong                                     |
| --- | ----- | ------------------------- | ---------------- | ----------------------------------------- |
| 1   | 00:39 | 2 microphone, 1 tab       | 00:38, 00:37     | anchor path; a tab line marked `+0 s`     |
| 1   | end   | 2 microphone              | 01:56, 01:54     | anchor path                               |
| 2   | 00:27 | 1 microphone              | `00:27 +5 s`     | -                                         |
| 2   | end   | 1 microphone              | `01:56 +3 s`     | -                                         |

The first run's two faults:
- *The partial's anchor.* A line anchored on its first partial is timed as the anchor's
  media time plus the audio distance from the anchor to its words. In a standstill the
  anchor's media time is the frozen point and the distance is negative - words begin
  before the partial reports them - so the line moved before a point the media never
  left. Words or anchor in a standstill now take the bridge's time.
- *The pause's start is an estimate.* It is placed where the last playing probe would
  have reached the frozen point; here it came out **178 ms early**, and the tab's last
  words before the pause fell inside it. The tab's audio is the media itself - heard, it
  was playing - so a tab line is never marked.

Chosen, not measured: `STANDSTILL_MOVE_MS = 500`, the most a standing media clock may
appear to move between two probes before it counts as a seek made while paused. A paused
element reads the same `currentTime` before and after a ping, so the real jitter is near
zero; 500 ms only keeps a seek apart from that. Untested live: a seek while paused, a
pause shorter than two probes, several lines in one pause (held by tests only).

# Part 4: Lines and words

## VAD commit gate

The largest single improvement measured so far. Adding hysteresis
(`VAD_EXIT_THRESHOLD` below `VAD_THRESHOLD`) and lengthening the hangover from 8
to 12 windows in `src/workers/vad.worker.ts` moved `nr-15938` from DER 62.6% to
25.4%, with speaker confusion falling 42.3 -> 5.7 while missed speech and false
alarm held constant - isolating the gain to speaker assignment rather than speech
detection.

## `LONG_PAUSE_CUT_MS` 3000

A held segmenter buffer used to be glued to whatever came next, however long the
room had been quiet. The recognizer endpoints after 2.2 s of trailing silence, so
`final` arrives while the wait is still going on; the lexical veto then holds the
buffer because the text does not end on a sentence mark, and the silence that
follows is invisible to a rule that only reads the words it already has.

Found on a Riigikogu session: the chair's "Aitäh, Kadri Raud, palun" waited out
the walk to the podium and came back welded to "Tere, austatud eesistuja" - one
line, two people, and the diarizer reporting 19% confidence on the mixture it had
been handed. The confidence was right; nothing was listening to it.

Measured 2026-08-04 over 597 line boundaries in 14 exports. The silence at each
boundary is taken from the VAD's own regions, not from line `endMs`, so the line
hold and the VAD clip could not colour the answer:

```
                    n    median    p75    p90    p95     max
same speaker      325    619 ms    826   1275   2500    6446
speaker changes   272    782 ms   2080   4194   4722    8550
```

**There is no valley to sit in.** The medians are 619 ms and 782 ms - the two
distributions are the same shape at the low end and only separate in the tail. So
any threshold is a price. Fraction of boundaries cut, and the trade per step:

```
  threshold   same speaker   changes   ratio
       1000          16.0%     34.9%    2.2x
       1500           7.1%     26.8%    3.8x
       2000           6.2%     25.0%    4.0x
       2500           5.2%     22.4%    4.3x
       3000           4.0%     19.1%    4.8x
       3500           3.7%     15.4%    4.2x
       4000           3.7%     10.7%    2.9x

  3500 -> 3000   +10 correct cuts, +1 wrong    10 : 1
  3000 -> 2500    +9 correct,      +4 wrong  2.25 : 1
  2500 -> 2000    +7 correct,      +3 wrong   2.3 : 1
```

3000 because the first step is nearly free and the ratio peaks there. Below it the
trade drops to about 2:1 - still positive, and 1500 is the value intuition asks
for, but a cosmetic split has no measured cost to weigh against, so only the
obvious step was taken. Note also that 1500 sits below the 2.2 s endpoint, so it
would cut at gaps that never produced an endpoint at all.

Costs are not symmetric, which is why cutting is favoured at the margin: splitting
one sentence in two is cosmetic, while not splitting puts two people on one line
with a speaker label that is wrong for half of it. Three quarters of speaker
changes are untouched by this rule at any threshold - those have short silences and
are resolved by punctuation or the endpoint.

## Soft-commit boundaries follow word time (2026-09-21)

The streaming hypothesis is mutable. `committedWordCount` used to be both a progress
counter and the boundary for the next slice; if the recognizer inserted or removed an
earlier word after a soft commit, that index no longer denoted the same place. The visible
signature is an exact phrase repeated across a line boundary. Recent exports contain
several plausible examples, but conversational speech also repeats phrases naturally, so
text-level deduplication would destroy valid speech.

When complete word timings are available, the worker remembers the **last word it
committed** - its text and its start time - and finds the boundary again as the word after
that one. Genuine later repetitions are preserved because they have later timestamps.

The first version of this remembered the start time of the first word *held back* and took
whichever word now started nearest to it. Two things were wrong with that, and both are
pinned by `src/workers/asr-commit-boundary.test.ts`, which runs the worker's own code:

- **The held word is the least stable thing in the hypothesis.** It sits in the volatile
  tail precisely because the decoder may still rewrite it, and the newest tokens have the
  least lookahead, so their times move. In the test case the held word slides 400 ms later;
  the old boundary is then nearer the committed word than the held one, and time alone emits
  the committed word a second time - the repetition this was written to stop. The committed
  word has already been judged stable and does not move.
- **A time bound is not a position bound.** 750 ms of Estonian is three or four words. A
  match that lands late skips every word in between, silently. The realignment is now capped
  at `COMMIT_BOUNDARY_MAX_WORDS` = 2, because an inserted or removed word is the error being
  fixed and a larger answer is more likely a wrong match than a real revision. Removing the
  cap in the test turns "ja ja ja täna" into four dropped words.

Matching needs both text and time: text alone cannot tell "et, et" apart, time alone lands
on whatever starts nearest. **And sometimes both together cannot either.** `timedWordsFor`
gives every word inside one token that token's time, so "et et" decoded as one token is two
words at the same instant. Taking the first of two equal matches put the boundary between
them and re-emitted the second "et" on a hypothesis that had not changed at all - a
duplicate created by the fix, in the case it was meant to leave alone. Equal best matches
now count as no match. Found in review; the test for it failed before the change and passes
after. The text comparison ignores case and edge punctuation, since a
revision may recase a word or move a comma onto it. Anything short of a confident match -
no timings, the anchor word itself rewritten, a shift past 750 ms or past two words - falls
back to the count, which is the old behaviour and wrong by at most the words the recognizer
actually changed.

Still needs a repeated capture to confirm that the observed duplicates came from hypothesis
revision rather than from the audio itself.

## Torn words: fix them in the decoder, not after it (2026-08-11)

> **Superseded on 2026-08-28.** The plan below was carried out and the decoder lever works,
> but a clean three-way ablation showed it costs more than it buys: beam search fixes 13
> splits on one episode and destroys 9 word endings doing it. The title's claim is now the
> wrong way round - see "Beam search buys word boundaries by destroying word endings".
> The diagnosis in this chapter still holds; only the conclusion moved.

Live captures produce words split in half across two lines - `õnnetu` | `lt`, `sekundi` |
`s satumata`. There is post-processing for this already, but the right place is the decision
itself, and there is a real lever for that.

**Where the split comes from.** It can only be one of two places, and they need different
fixes:

1. **The ASR emitted the word boundary.** This model marks a word start with a LEADING SPACE
   on the token (`" kuus"`, `" ohtul"`) rather than with the sentencepiece glyph - see the
   comment on `timedWordsFor` in `sherpa-asr.worker.js`. When the decoder is unsure it can
   emit `" lt"` mid-word, and then the text genuinely contains a space and everything
   downstream splits correctly on it. The fault is upstream of every consumer.
2. **The line splitter cut mid-word.** The step between ASR segments and displayed lines has
   not been looked at. If it breaks on character count or duration rather than on a word
   boundary, the answer is there and the fix is trivial.

**These are distinguishable from data already on disk.** The exports carry `timingSource:
"word"`, so the word-level array says whether `lt` exists as its own word (case 1) or is part
of `õnnetult` that the splitter cut (case 2). Do this before anything else - case 2 is a
half-hour and case 1 is the project below.

**The in-model fix, for case 1: shallow-fusion language model.** sherpa-onnx supports an
external `OnlineLM` for transducers (`lm_config`, `lm_config.shallow_fusion`), which weights
every token's score with a language model *while the decision is being made*. A language
model knows `õnnetult` is a word and `lt` alone is not, so the spurious boundary loses on
score before it is ever emitted. That is categorically different from repairing the text
afterwards: post-processing can only guess which splits were wrong, and it cannot recover a
word the decoder mis-segmented into something else entirely.

Two conditions attached:

- **It only works under `modified_beam_search`.** The greedy branch never reads `lm_config`,
  exactly as it never reads `hotwords_file`
  (`online-recognizer-transducer-impl.h:109`). Beam search on its own was measured as a
  wash - no better, no worse, ~3% slower - so it is not worth switching for its own sake.
  But it is the only door, and there are now **two** things behind it: an LM for torn words,
  and hotword biasing for proper names. Two reasons change the arithmetic that one did not.
- **The LM does not exist yet.** It has to be trained on the same 1117-piece BPE inventory as
  `models/streaming-zipformer-et-en/tokens.txt` and exported to ONNX. A small RNN-LM over
  Estonian text - vastly less work than fine-tuning the acoustic model, but training, not a
  download.

Measurement tooling for any of this is built and lives in `experiments/asr_decoder_ab/`
(gitignored): it runs the shipped model offline over a WAV, mirrors `buildRecognizerConfig()`
including the tail padding, and diffs two configurations word by word. It needs no capture
and no live listening.

**One trap recorded so that it is not fallen into twice.** The first version of that harness
did not pad before reading at an endpoint, the way `finalizeStream` does. It therefore
invented a beam-search recall loss that does not exist, and produced a count of 26 torn words
per fourteen minutes for the shipped greedy config that was equally imaginary. With the
padding in place, seven known split forms all came out whole. A systematic count on the
padded run has still not been done, so "the offline path is clean" is not established - only
that those seven were.

### Shallow-fusion LM history (2026-08-26..27)

This moved fast and the history matters, because the current setting is not "the LM is good"
or "the LM is bad". It is a trade between three observed failure classes: torn words, suffix
loss and ordinary substitutions.

**Tokenizer first, and then not first.** The missing original SentencePiece model looked like
the blocker, because the LM has to score the same target pieces the acoustic model emits. The
approximate tokenizer in `experiments/asr_lm/scripts/piece_tokenizer.py` was measured against
the recognizer's own emitted pieces: **3526 / 3573 pieces agreed in place (98.68%)** over ten
minutes of news. The disagreements were boundary ties such as `i su` vs `is u`, not missing
symbols. That moved the work from "find the exact tokenizer" to "build a better corpus".

**The corpus had two bugs before it had a model.** ERR synopses carried punctuation the
acoustic vocabulary cannot emit; semicolon alone was 97% of the unknown characters in the
sample that exposed it. `prepare_corpus.py` now rewrites representable marks, folds foreign
diacritics to learned base letters, and counts the rest instead of hiding it. Written digits
were the second bug: the recognizer emits number words, and even the digit `7` is absent from
the output space. The inverted `kiirkirjutaja` FST path was wired behind
`--verbalize-numbers`; on the synopsis corpus it reduced rows with digits **2546 -> 416**.
This is corpus hygiene, not a runtime normalizer.

**Smoke LM: integration only.** The first tiny RNN-LM proved the sherpa contract: stateful
ONNX, three-input/three-output recurrent state, `lm_config.shallow_fusion`, and
`modified_beam_search`. It was not a quality model. On a 60 s clip, output shortened as scale
rose, which was an early warning that too much LM weight could buy readability by deleting
material.

**First real material, no A/B.** A 24.5 minute database lecture with the first browser-wired
LM showed why the idea was worth keeping: word timings survived beam search (`timingSource:
"word"` for every line), and the obvious old fragments (`algorit mide`, `proo vile`) were
close to gone. What remained were mostly domain compounds and case-suffix spelling (`UML i`,
`PostgreSQL il`). That was not enough to ship, because the audio was not saved and there was
no greedy counterpart. It was enough to justify a proper v2 corpus.

**LM-v2 source setup.** `download_lm_sources.py` now makes the intended training source
repeatable: the sibling `annotation-project` Paevakaja 1000 manifest, frozen 30 validation
episodes excluded, ERR silver transcripts fetched into `experiments/asr_lm/out/lm_v2_sources`,
and a generated `lm_v2_config.json` for `build_lm_corpus_v2.py`. The config records source
kind and licence status because a local research model and a redistributable model are not
the same legal object.

**The browser candidate is now a 20-epoch v2 LSTM, not the 5-epoch pilot.** The five-epoch
number-normalized model was useful because it proved the pipeline and moved most written
digits into the spoken output space, but it was not trained to a plateau. A later 20-epoch
run still improved validation perplexity through the high teens, flattening rather than
turning upward:

```
epoch 11: train nll 2.8444, valid nll 2.8810, valid ppl 17.83
epoch 12: train nll 2.8310, valid nll 2.8716, valid ppl 17.67
epoch 13: train nll 2.8184, valid nll 2.8669, valid ppl 17.58
epoch 14: train nll 2.8080, valid nll 2.8570, valid ppl 17.41
epoch 15: train nll 2.7983, valid nll 2.8547, valid ppl 17.37
epoch 16: train nll 2.7898, valid nll 2.8472, valid ppl 17.24
epoch 17: train nll 2.7824, valid nll 2.8437, valid ppl 17.18
epoch 18: train nll 2.7747, valid nll 2.8405, valid ppl 17.12
```

That checkpoint was exported as
`experiments/asr_lm/out/lm_v2/model/with-state.onnx` and copied to both
`public/sherpa/zipformer-et-en/lm.onnx` and `dist/sherpa/zipformer-et-en/lm.onnx`.
The verified SHA256 for all three copies was
`C57D699C35E7F0A1D1D8D5CDDA4923B140014608DCD2F3F798CB255277DCEBE0`. This does not prove
the 20-epoch LM is better in ASR; it only makes it the current candidate worth testing.

**Scale sweep on `paevakaja-nr-23095`.** Against ERR's silver transcript, WER alone did not
choose a winner, but the boundary metric did show the reason to keep the LM:

```
run        WER     words   false splits   false joins   textRepair joins
baseline   15.91%  2986        40             24             -
0.02       17.21%  2888        28             28             -
0.01       16.12%  2920        31             23             -
0.005      15.84%  2924        29             23             -
0.005      16.79%  2928        27             25             0
0.005      16.12%  2932        27             25             0
LM-v2      16.16%  2920        25             24             0
```

Do not over-read the labels above: several runs share `0.005`, and not every export recorded
which model file was active. The stable facts are the shape: scale 0.02 is too strong, 0.005
is in the useful range, and every LM run materially reduces false splits while not clearly
increasing false joins. The old post-ASR word joiner going to **0 applied joins** is also a
real signal: the decoder is doing the job before text repair sees it.

**Known non-regression: `trahvmeid`.** This looked like an LM error until checked. The same
form appears in the old baseline, and ERR silver has `trahv meid` at that point. So this is
not evidence against LM-v2; it is a persistent ASR/normalization oddity the LM did not fix.

**The new failure mode is suffix loss, not word splitting.** The 1 h 8 min database lecture
with LM-v2 is visibly release-candidate quality, but exposed forms such as `välti`, `ülesan`
and `tehnilisi võla`; similar tail losses were noticed in news. That points at the
shallow-fusion tradeoff rather than the old splitter: too much LM weight can prefer a shorter
Estonian word form when the acoustic evidence for the suffix is weak.

The current test setting therefore moved the LM lower and the beam wider:

```
SHALLOW_FUSION_LM_SCALE = 0.003
SHALLOW_FUSION_BLANK_PENALTY = 0.3
SHALLOW_FUSION_MAX_ACTIVE_PATHS = 8
```

The hypothesis is specific: a wider beam keeps longer suffix candidates alive, while a lower
LM scale stops the language model from over-rewarding the shorter form. `blankPenalty` is the
new counterweight: shallow fusion adds a negative LM score to emitted tokens, while blank does
not get the same cost, so a positive blank penalty should make suffix deletion less attractive.
`blankPenalty = 0.5` was accidentally placed under `lmConfig` first, where sherpa's JS binding
ignored it. Once moved to the recognizer config, it clearly changed the output on
`paevakaja-nr-23095`: `Milrem Robotics`, `rahvasaadikut`, `Pulti`, `Anu Lind` and
`Saaremaa ooperipäevad` improved, but WER worsened to about 16.7% and new insertions/warps
appeared (`Kaitseväe kaitseväe`, `Milrem Robotiks`, `Jaagu Kalda`, `Mihhail Petrovle`).
It also still left suffix loss in places such as `meeskonna` for `meeskonnaga` and `olümpi`
for `olümpial`. The next LM candidate is therefore `0.3`: enough pressure against blank to
keep suffixes alive, but hopefully less insertion pressure than `0.5`.

**2026-08-28 correction: isolate beam search before blaming the LM.** The LM flag changed two
things at once: it loaded a language model and switched decoding from `greedy_search` to
`modified_beam_search`. The old worker comment already said beam search could drop odd
phrases. The missing cell is therefore:

```
decodingMethod = modified_beam_search
lmConfig.model = ""
lmConfig.scale = 0
blankPenalty = 0
```

The beam-only ablation was run on `paevakaja-nr-23095` as
`transkript-20260828-0744.json`. It still showed the same class of loss (`Milrem Robotics
mees`, `Milrem Robotiks`, broken Petrov/Michal lines) and scored roughly **WER 16.69% /
CER 9.65%**, close to the LM+blank run and worse than the safer greedy baseline. This
changes the release decision: the current browser default is back to greedy search with
the conservative post-ASR Viterbi/textRepair path. Beam search and the LM remain useful
experiments, but they are not the default while they can delete suffixes or phrase tails.

`paevakaja-nr-23095` has now been inspected so many times that it should be treated as an
anchor/sanity case rather than an independent decision point. The next non-release LM check
should use a less-tuned episode such as `paevakaja-nr-18127-kl-20`, with the same questions:
WER/CER against ERR silver, visible suffix loss, split-word rate, and whether
`blankPenalty = 0.3` introduces repeated or extra tokens.

## Note: ASR token timing guard

**ASR token timing guard.** The sherpa worker rejects word-timing batches whose
token times would require interior clamping against the accepted-audio ceiling.
Repairing those by substitution produced spans that looked internally consistent
but were shifted to segment commit time. Rejecting the batch lets downstream code
fall back to segment-level timing, which is less precise but does not mix measured
and invented word positions.

## `word-count-mismatch`: diagnosed 2026-08-22, fixed 2026-08-23

> **Fixed on 2026-08-23** with the second option below. Both captured samples differ from the
> text only in whitespace, so the worker now strips it, checks that the characters agree, and
> walks the text's own words: the token that holds a word's first character gives its start
> time. The counts can no longer disagree. A genuine character mismatch is still rejected,
> under its own reason. `DEBUG_TIMING_TOKEN_SAMPLES` is back to `false`.

The last unexplained ASR timing rejection. `timedWordsFor()` groups the recognizer's tokens
into words and refuses the whole batch when its count disagrees with the text, because the
two are indexed together downstream and a slipped array dates every later word wrongly.
The disagreement was real and its cause was invisible until `describeDivergence()` printed
the tokens AT the divergence rather than the first twelve of the batch.

Caught on a 36-minute ERR capture, 5 batches of 676 (0.74%), and both samples are the same
shape:

```
tokens : [" aastat", " ---", " re", "s", "on"]
grouped: [..., "aastat", "---",  "resonantsi"]
text   : [..., "aastat---",      "resonantsi"]

tokens : [" te", "-", " ", ",", " teine"]
grouped: ["te-", ",",  "teine"]
text   : ["te-,",      "teine"]
```

**A punctuation token carries a leading space, so the grouper opens a new word - and
sherpa's own `result.text` glues that punctuation to the previous word with no space.** The
second sample is the clearer one: there is a whitespace-ONLY token before the comma, which
sets `startsWord` on its own.

So the tokens and the text do not merely differ in formatting; they disagree about where a
word ends. Two possible fixes, and they are not the same size:

1. **Attach pure punctuation backwards.** A piece with no letter or digit in it joins the
   previous word instead of starting one. Reproduces the text's answer on both samples
   above, and is a few lines. Inferred from two samples, so it can be wrong about
   punctuation that legitimately OPENS a word (an opening quote).
2. **Take the boundaries from the text.** The text is already in hand and is what
   everything downstream counts by; map tokens onto its words rather than re-deriving
   them. Larger, and it cannot disagree by construction.

The cost of leaving it is bounded and small - 0.74% of batches fall back to estimated
line times, which the export marks as `timingSource: "estimated"` (5 of 464 rows on that
capture). It is worth fixing because it is the last known reason for a rejection, not
because it is expensive.

`DEBUG_TIMING_TOKEN_SAMPLES` in `public/workers/sherpa-asr.worker.js` was turned on to
catch exactly this and has now done it. It puts recognised words in the console and should
go back to `false`.

## Beam search buys word boundaries by destroying word endings (2026-08-28)

> **The endings were not beam search's doing.** They sat on the twenty-second cut found on
> 2026-09-22; with the cut gone, a beam-search lecture kept them. Greedy stays for another
> reason - see "Beam search again, without the cut".

The 2026-08-11 chapter above said torn words should be fixed in the decoder rather than
after it, and named shallow fusion as the lever. The decoder route was built and it works.
It is also the wrong trade, and this is the measurement that says so.

**One episode, one day, three decoders.** Paevakaja nr 23095, 23.4 minutes, decoded three
times with the same build. Differences classified by aligning the outputs word by word:
where the concatenation matches but the spacing differs it is a split, where one side is a
strict prefix of the other it is an ending. No reference transcript is involved - these two
runs decoded the same audio, so every disagreement is one decoder changing a word.

| Comparison | Split fixed | Split introduced | Ending eaten | Ending restored |
| ------------------------------ | ----------: | ---------------: | -----------: | --------------: |
| greedy -> beam only            |          13 |                2 |            9 |               3 |
| beam only -> beam + LM         |           3 |                3 |            8 |              10 |

**Beam search does the work, and the damage.** Both. Its fixes are exactly the class a word
list cannot reach - productive Estonian compounds:

```
ministri postile      -> ministripostile
julgeoleku maksu      -> julgeolekumaksu
turba kaevandamiseks  -> turbakaevandamiseks
kogupindal aga        -> kogupindalaga
```

`kogupindal aga` is the instructive one: the stranded tail is itself a common word, so no
lexicon check would ever have suspected it.

Its damage is worse than what it repairs:

```
Opositsioon    -> Oposi
heitmest       -> he
müügiperioodid -> müü
loataotlused   -> loa taotlused
```

`Oposi`, `he` and `müü` are not words. A split word is a formatting error and a reader
repairs it silently; a truncated word is gone. And the last line shows beam splitting a
compound of its own, so it is not even reliably on the right side of the problem.

**The LM was innocent.** This was the surprise. `ENABLE_SHALLOW_FUSION_LM` switched two
things at once - it selected `modified_beam_search` AND loaded the LM - so months of
symptoms were attributed to the language model. Separating them shows the LM is neutral on
splits (3 against 3) and slightly POSITIVE on endings: it restored 10 and ate 8, putting
back the very tails beam search had bitten off (`mees` -> `meeskonna`, `he` -> `heitmest`,
`lii` -> `liikme`). At scale 0.003 it contributes about 0.0085 per token against acoustic
logits orders of magnitude larger; it never had the weight to truncate anything. The scale
had been lowered to 0.003 to control damage it was not causing.

**The prize is thirteen words.** Greedy's own repair pass reports `joinsApplied: 13` on this
episode; both beam runs report 0, because beam had already joined what the lexicon could
reach. So beam finds 13 *more* than the existing path - and charges 9 destroyed words for
them.

A Stop-time pass buys the same 13 for nothing. The decoder is untouched, no tail is bitten
off, and no latency is spent. Greedy stays the shipped decoder; the LM stays off, now for
the correct reason - not because it hurts, but because it only runs when beam search does.

### Why the word list cannot be the answer

`public/wordlist/et.txt` holds 224,323 entries with frequencies. It has the parts and never
the compound:

| Word                 | Count   |
| -------------------- | ------: |
| `julgeoleku`         |     494 |
| `maksu`              |     146 |
| `julgeolekumaksu`    | absent  |
| `nõukogudeaegse`     | absent  |
| `üraskikahjustusega` | absent  |

This is not a gap to be closed with a bigger list. Estonian compounding is productive:
`üraskikahjustusega` is perfectly well formed and no finite list contains it. The join gate
asks "is the merged form in my list" and rejects when it is not - which is why
`rejected.missingJoined` is the dominant rejection at 2,155. The question has to change from
lookup to scoring, and a subword LM scores pieces rather than whole words, so productive
compounds cost it nothing.

### The line boundary the repair pass never sees

`textRepairDiagnostics.sentences` was 302 and `rejected.missingSecond` was 302. Exactly one
per line, every line: the pass runs per sentence, so at the last word `second` is undefined
and there is nothing to join to.

Those boundaries are not ordinary. A line ends where a batch was committed, and the same cut
that ends the line can cut a word. Two things were checked:

- **Timing does not identify them.** 290 of 301 boundaries have a gap of 120 ms or less, 233
  of them exactly 0. Lines are cut by batch commit, not by silence - 302 lines against 80 VAD
  regions - so contiguity is the norm and says nothing.
- **Punctuation does.** Only **39** boundaries have a tail with no closing punctuation, and
  38 of those 39 have the same speaker on both sides. The candidate set is 39 sites against
  the 2,935 join attempts already made - about 1.3% more work for a pass that runs at Stop.

Most of the 39 are ordinary continuations. A few are real: `...Š | Euroopaga` has a tail
that is not a word at all.

These are rarer than in-line splits but they are the ones that get noticed, and the reason is
structural: an in-line split gets a chance at repair, a cross-line split gets none. Survival
is 100%, so what remains in a finished transcript is disproportionately cross-line.

**A speaker mismatch across such a boundary is a signal, not just a veto.** One word is one
person's. If the two halves carry different labels, one label is wrong - and that is only
knowable at Stop time, when speakers are final.

## Merging a second corpus into the wordlist (2026-08-28, corrected 2026-08-30)

The split-word repair refuses a join whenever the merged form is absent from
`public/wordlist/et.txt`, and that refusal - `missingJoined` - ran at 2,213 against 15
applied joins on one episode. The list is built from OpenSubtitles, so it knows "aga" and
"edu" and had never seen "rahvasaadikut" or "julgeolekumaksu".

`scripts/fetch-riigikogu.mjs` pulls plenary stenograms through the Riigikogu open-data API -
public, proofread, and the same formal register as the news this extension is pointed at -
and `build-wordlist.mjs --merge` folds them in. Counts are scaled to a common total before
adding and the sum is scaled back afterwards, so the absolute thresholds in the gate
(`STRONG_JOIN_MIN_COUNT = 20`) keep the meaning they were tuned with. The words that had
been failing are now present: `rahvasaadikut` 33, `julgeolekumaksu` 147,
`kaitsevõimekuse` 65, `arupärimine` 4,957.

**The first attempt applied `--min-count` only to the base corpus.** The merged side was
read unfiltered, so a form seen ONCE in 3.9M tokens of stenogram landed with a count near 8
after scaling - indistinguishable from a base word genuinely seen eight times. That is not a
cosmetic difference: this file's own comment records that the long tail is fragments rather
than vocabulary, and a fragment that counts as a word makes the stranded-tail branch refuse
a correct repair. Applying the cutoff to both sides removed 89% of what the merge had added
(86,883 new forms down to 9,920) while costing 4.4% of its tokens - many types, little mass,
which is what a long tail is.

Three runs of Paevakaja nr 23095, one wordlist each:

| Wordlist | joinsApplied | strandedTail | brokenHead | missingJoined | weakEvidence |
| ------------------------- | ---: | ---: | ---: | ---: | ---: |
| OpenSubtitles only        |   15 |    6 |    0 |  2213 |   87 |
| + Riigikogu, unfiltered   |   13 |    1 |    7 |  2212 |   89 |
| + Riigikogu, cutoff 5     |   15 |    2 |    4 |  2201 |   87 |

**`missingJoined` is not a backlog.** It counts every adjacent pair whose concatenation is
not a word - "on ka" against "onka" - which is nearly all of them, and no corpus will ever
contain those. 87,000 new forms moved it by one; the filtered merge moved it by twelve. Read
this counter as "pairs correctly refused", not as work waiting to be done. Chasing it was
the wrong instinct and cost a day.

**The two absence-based branches do not move together.** The earlier version of this chapter
claimed both `strandedTail` and `brokenHead` are inferences from gaps in the list, so both go
quiet as coverage improves. Half of that is right. `strandedTail` fires only when the tail is
NOT a word and duly fell from 6 to 2. `brokenHead` fires only when the head is not a word and
should have fallen too - it rose, from 0 to 4.

The reason is that `missingJoined` is a PRE-gate in front of all three branches. Better
coverage lets more candidates reach the head/tail tests at all, and that opens `brokenHead`
at the same time as it closes `strandedTail`. Coverage pushes in both directions at once, and
which one wins is not predictable from the mechanism alone.

**Net effect of the corrected merge: no cost.** Applied joins are back where they were
(15 = 15), `weakEvidence` is unchanged (87 = 87), the cross-line pass went 2 to 3, and
`missingJoined` finally moved. So the merge is worth keeping - but it is a small gain, not
the unlock the `missingJoined` figure had suggested.

**What this does NOT settle.** The earlier version concluded from these numbers that the
limit is the gate rather than the corpus, and that only scoring - a morphological FST or a
subword LM - can move it. That conclusion may well be right, and the productive-compound
argument for it stands on its own: `üraskikahjustusega` is well-formed Estonian that no
finite list contains, and the merged list still lacks it along with `metsasäästlikult`,
`turbakaevandamiseks` and `nõukogudeaegse`, because parliament does not discuss bark beetles
or opera. But it is not supported by the table above, which shows the merge costing nothing
rather than hurting. Do not cite this measurement for it.

The merged list is kept. `public/wordlist/` is gitignored, so it is rebuilt with the two
commands in `fetch-riigikogu.mjs` rather than restored from history.

## The line boundary the repair pass could never see (2026-08-28)

Split-word repair runs in the segmenter, per sentence, as lines are committed. At the last
word of a line there is no successor, so the join is refused as `missingSecond` - and the
counter proves it is not occasional: `sentences` 302 and `missingSecond` 302 on one
episode. Exactly one per line, every line, on every capture ever made.

Those positions are not ordinary. A line ends where a batch was committed, and the same cut
that ends the line can cut a word in half, so line boundaries are enriched in splits rather
than merely uncovered - and being invisible to the repair, they survive at 100%. That is why
they dominate what is still visibly broken in a finished transcript even though they are
rarer than in-line splits.

**Which boundaries are candidates.** Timing does not separate them: 290 of 301 boundaries
have a gap of 120 ms or less and 233 are exactly 0, because lines are cut by batch commit
rather than by silence (302 lines against 80 VAD regions). Punctuation does: only **39** of
301 boundaries end without it, and 38 of those 39 have the same speaker on both sides.

**Where it runs.** At Stop, from `relabelFromOfflinePool`, after speakers are final -
`lineTimes` already carries each line's text, so the finished transcript and the wordlist
meet without a round trip through the overlay. Once per session: `recluster()` reaches the
same `final` path, and by then editing is open to the user, so a second run would overwrite
hand corrections.

**Why a join travels as two words rather than as replacement line text.** `appendFinal`
merges consecutive lines from one speaker into the previous row and keeps only the LATER
seq. A per-line text keyed on seq would find the second half's row, fail to find the first,
and overwrite a merged row holding both with the fragment belonging to one - destroying real
text. So each join carries `{firstSeq, secondSeq, first, second, joined}` and is applied
whole or refused whole; half a join is worse than none, because the second row would lose a
word with nowhere for it to land. In the merged case both words already sit in one row and
the join is an ordinary substitution.

The gate is unchanged - this adds sight, not permissiveness. Measured yield on one episode:
41 boundaries examined, 2 joined, against 15 in-line joins. One of the two was a person's
name that the run without the pass had lost entirely.

**Its counts are in the export, not the console.** `vite.config.ts` lists `console.debug`
under esbuild `pure`, so a debug log is stripped from every shipped build - the diagnostic
written first was invisible by construction and took a while to notice. `lineBoundaries:
{examined, joined, examples}` is posted even when nothing was joined, because "0 of 39" is
the informative answer and `examined: 0` is the only way to tell the pass never ran.

## The LM measured against a reference, and closed (2026-08-30)

"Beam search buys word boundaries by destroying word endings" compared decoders against each
other. This one compares them against a transcript, which is the comparison BUILD_WASM.md
recorded as missing when the shallow fusion flag was first turned on.

**Four full decodes.** Paevakaja nr 23095 (23.8 min) and nr 22088 (25.2 min), each decoded
with greedy, `modified_beam_search`, and beam plus LM at scales 0.05, 0.1 and 0.2, once for
LM v2 and once for LM v3. Offline through `experiments/asr_lm/scripts/decode_ab.py`, scored
by `score_ab.py` against the ERR silver transcripts. `split` and `join` are boundary
placement errors against that reference; the greedy and beam rows came out identical in both
runs of each episode, so decoding is deterministic and the v2/v3 differences below are real.

nr 23095:

| Variant   | v2 WER | v2 CER | split | join | v3 WER | v3 CER | split | join |
| --------- | -----: | -----: | ----: | ---: | -----: | -----: | ----: | ---: |
| greedy    |  0.163 |  0.090 |    39 |   28 |  0.163 |  0.090 |    39 |   28 |
| beam      |  0.158 |  0.090 |    24 |   29 |  0.158 |  0.090 |    24 |   29 |
| lm 0.05   |  0.166 |  0.099 |    26 |   28 |  0.167 |  0.100 |    25 |   28 |
| lm 0.1    |  0.173 |  0.104 |    25 |   30 |  0.174 |  0.105 |    26 |   30 |
| lm 0.2    |  0.198 |  0.135 |    24 |   19 |  0.202 |  0.140 |    21 |   21 |

nr 22088:

| Variant   | v2 WER | v2 CER | split | join | v3 WER | v3 CER | split | join |
| --------- | -----: | -----: | ----: | ---: | -----: | -----: | ----: | ---: |
| greedy    |  0.146 |  0.070 |    46 |   23 |  0.146 |  0.070 |    46 |   23 |
| beam      |  0.137 |  0.070 |    30 |   22 |  0.137 |  0.070 |    30 |   22 |
| lm 0.05   |  0.139 |  0.077 |    31 |   21 |  0.141 |  0.080 |    31 |   21 |
| lm 0.1    |  0.141 |  0.083 |    32 |   20 |  0.150 |  0.092 |    29 |   20 |
| lm 0.2    |  0.181 |  0.128 |    30 |   21 |  0.202 |  0.151 |    27 |   21 |

**v3 is not an improvement on v2.** It is slightly worse, on both episodes, at every scale,
and the gap widens with the scale: 0.181 to 0.202 on nr 22088 at 0.2. v3 was trained on
proofread parliamentary stenograms and v2 on Paevakaja synopses, so this is the domain
question answered in the plainest available form - the register that produced the better
corpus is not the register being decoded, and the better corpus lost.

**Every LM at every scale is worse than beam search alone**, in WER and CER at once, and
scale 0.05 already costs CER. The earlier chapter found the LM innocent: at 0.003 it was too
light to truncate anything. That still holds, and this adds the other half - it is also too
light to help. What looked like the LM restoring endings was the LM putting back tails that
beam search had just bitten off, which is not work that exists when beam search does not run.

**CER is the measurement that reconciles the two chapters.** Under beam search WER falls and
CER does not move at all - 0.090 to 0.090, 0.070 to 0.070, on both episodes. Word-level
accuracy improves while character-level accuracy stays flat, which is what trading characters
for boundaries looks like. WER counts a repaired split and a destroyed ending as one error
each, so it reports beam's 13 fixes against 9 truncations as a net win of four words. That
arithmetic is the disagreement, not the data: `julgeoleku maksu` is read correctly by a human
and `Oposi` is gone, and WER has no column for that difference. Beam search stays off.

**The greedy rows understate what ships.** These decodes are raw ASR, without the Stop-time
repair pass, which the previous chapter measured applying 13 joins on nr 23095. The shipped
pipeline is therefore better than the greedy row here, and beam's remaining margin is smaller
than 0.005.

**Conclusion: greedy, no LM.** Not as a deferral - the decoder-side LM is closed on the
training data available. Reopening it needs a corpus in the decoded register, and the two
domains reachable today, ERR and Riigikogu, are the two that produced v2 and v3.

### What was actually packaged

The LM baked into the shipped WASM package was not the model the repository suggested. The
worker asks for `./lm.onnx`, which resolves inside the WASM filesystem, not to a served file;
the build packs whatever sits in `.build/sherpa-onnx/wasm/asr/assets/` into
`sherpa-onnx-wasm-main-asr.data`. Extracting those bytes from the manifest range gives md5
`86f13421`, the three-epoch synopsis pilot - while `public/sherpa/zipformer-et-en/lm.onnx`
and `dist/sherpa/zipformer-et-en/lm.onnx` held v2 (`d8867132`) and were read by nothing.

With `ENABLE_SHALLOW_FUSION_LM` off none of this reached a user, and the A/B above loads ONNX
files directly and is unaffected. The consequence that outlived it is that
`scripts/train-lm.mjs --install` was copying into `public/`, so installing a model would have
changed no decoder at all. Its target is now the assets directory, it refuses when the sherpa
checkout is absent rather than creating a dead path, and it prints the WASM rebuild that has
to follow.

## The recognizer was cut every twenty seconds (2026-09-22)

Words printed in two pieces have been the most visible ASR fault for as long as there has
been a transcript, and everything tried against them worked after the fact: a wordlist
joiner, a line-boundary join, an LM, beam search. On 2026-09-21 `split_words.py` put the
residue at 5.6 splits per thousand words on the thirty captures and concluded that no
reasonable rule would take much more. It was measuring the wrong end of the pipeline.

### Where the idea came from

TalTech's own live system (Podziubanchuk, Olev, Kong and Alumäe, EACL 2026 demo) runs the
same recognizer we ship - the ~150M-parameter streaming Zipformer, sherpa-onnx, greedy
search with no LM - and in their demos it reads clean even off a ceiling microphone. Their
paper names one configuration difference in passing: endpointing is disabled, "so long
segments are decoded continuously". Ours was not.

### What an endpoint does here

`finalizeStream` in `sherpa-asr.worker.js` runs at every endpoint. It feeds 0.6 s of
silence (`TAIL_PADDING_SECONDS`) so the lookahead can finish the last word, reads the
result, and calls `recognizer.reset(stream)`. At a real pause that is harmless. Inside a
word it is not: the padding tells the model the word is over, the model closes it early,
and after the reset the rest of the word comes out as a new one - with letters lost at the
seam.

Three rules can end an utterance. Rules 1 and 2 need 2.4 s and 2.2 s of trailing silence
and so only fire in real pauses; `RULE2_MIN_TRAILING_SILENCE` had already been raised from
1.2 s on 2026-07-19 for exactly this symptom ("algorit | mide"). Rule 3 was never looked at.
It ends an utterance at `rule3MinUtteranceLength` seconds **whatever the audio is doing**,
and ours was sherpa's default of 20. Every twenty seconds of continuous speech, the stream
was cut wherever the clock happened to be.

The VAD, which was the first suspect, is not involved: the ASR gets every frame, and the
VAD only sends SOFT_COMMIT (which never cuts the stream) and IDLE_FLUSH (cancelled by any
audible frame).

### Measured

`scripts/endpoint_splits.py` replays the thirty episodes through native sherpa-onnx with
the shipped model files, greedy search, ~100 ms frames and the worker's endpoint handling,
and writes one export line per stream segment - so `split_words.py` counts a split that
sits exactly on a reset as "across lines". Scored against ERR's transcripts
(`evaluate_asr_against_err.py`, weighted by reference characters):

| Endpointing              |    WER |   CER | Splits per 1000 words | On a reset | Segments, 25-min episode |
| ------------------------ | -----: | ----: | --------------------: | ---------: | -----------------------: |
| shipped: rules 1, 2, 3   | 14.81% | 7.23% |                   8.3 |        282 |                       77 |
| rule 3 off               | 11.98% | 5.50% |                   4.3 |          3 |                       11 |
| all off (as TalTech)     | 11.83% | 5.42% |                   4.2 |          - |                        1 |

**Rule 3 cost 2.8 points of WER and 1.7 of CER - about a fifth of every error the
recognizer made.** Half of the raw splits (282 of 558) sat on a reset, and three are left
without it. The CER drop is the part the joiner could never have fixed: those are letters
the reset swallowed, not spaces in the wrong place. Resets at real pauses cost almost
nothing - 0.15 points between "rule 3 off" and "all off" - so only rule 3 goes.

Two things to keep in mind when reading the table. It is raw recognizer output: the
browser adds the wordlist joiner, which repaired some of these splits, so the gain in the
extension is smaller on the split count and the same on the lost letters. And every ASR
figure published before this date, including the 14.1% in the thirty-episode table, was
measured with rule 3 on; they are conservative from here on and were left as they are.

It also reframes the LM and beam-search work. Those were measured on streams cut every
twenty seconds, and part of what beam search "repaired" at word boundaries was damage this
setting was doing. The conclusion that greedy without an LM is the configuration stands;
the size of the boundary problem it was weighed against does not.

### The change, and what it leaves open

`RULE3_MIN_UTTERANCE_LENGTH = 1e9` in `sherpa-asr.worker.js`. The line must stay: the
sherpa JavaScript binding fills an absent `rule3MinUtteranceLength` with 20, so deleting it
would quietly restore the cut.

A first live capture of a Päevakaja bulletin had no word split mid-word in its first four
minutes; line breaks now fall between words.

Open: without rule 3 a stream is only reset in a 2.2 s pause, and a lively conversation
may go minutes without one. The hypothesis then grows, and the worker reads all of it about
ten times a second. Memory is not the concern - an hour is ~25 000 tokens, and the feature
buffer is not freed by `reset` in either configuration - but the per-read copy is.

### Resetting at a pause instead

So a stream older than `PAUSE_RESET_AFTER_MS` (60 s) is reset at a pause. The first
version waited after the VAD's pause message until the decoder had produced no new word for
600 ms, and did not pad. Review caught what was wrong with that: the reset lands at the end
of whatever audio the ASR has taken in, and a new word's first token lags its audio, so "no
new word yet" is also what the first syllable of the next speaker looks like - a reset
there, unpadded, is rule 3's cut again. The VAD cannot settle it either: its message
arrives after the ASR has already taken in more audio.

So the test is on the audio the worker itself has accepted (`trackQuiet`). Every 10 ms
slice of a frame must sit `PAUSE_RESET_QUIET_DB` below the recent speech level (the
loudest slice, halving every 3 s), or the frame breaks the quiet run; a VAD pause arms the
reset only while the run is already going, and it fires after `PAUSE_RESET_QUIET_MS`
(600 ms) of quiet, before the next frame. Sound before that disarms it until the next pause.

The threshold and the padding were measured with `endpoint_splits.py` as a stress test -
armed after 10 s instead of 60 and without waiting for the VAD, so it resets far more often
than the worker does - on the same thirty episodes:

| Pause reset          | Resets |    WER |   CER | Splits per 1000 words | On a reset |
| -------------------- | -----: | -----: | ----: | --------------------: | ---------: |
| none (rule 3 off)    |      0 | 11.98% | 5.50% |                   4.3 |          3 |
| 14 dB, unpadded      |   1187 | 13.47% | 5.61% |                  11.5 |        500 |
| 20 dB, unpadded      |    792 | 12.85% | 5.56% |                   8.6 |        300 |
| 26 dB, unpadded      |    516 | 12.52% | 5.54% |                   6.9 |        185 |
| 32 dB, unpadded      |    336 | 12.31% | 5.52% |                   6.0 |        122 |
| 20 dB, padded        |    791 | 12.19% | 5.66% |                   4.4 |         11 |
| 26 dB, padded        |    516 | 12.12% | 5.57% |                   4.4 |          6 |
| **32 dB, padded**    |    338 | 12.00% | 5.50% |                   4.3 |          6 |

**Unpadded, a third of resets split a word at every threshold** - "näita | ma", "mõel |
da". The letters are not lost (CER barely moves); the decoder emits in blocks, and after
600 ms of real silence the last token of the word before the pause is often still waiting
on frames, so it opens the next segment. Padding silence onto verified silence cuts
nothing and pushes it through, which is why the reset is padded like any endpoint. Rule 3's
damage came from padding in the middle of a word, not from padding.

32 dB is shipped: the most conservative of the three, and at the stress rate it matches
no reset at all. The worker resets far less often than this.

Live, on a 64-minute Algorütm episode (a lively three-person conversation, the case with
the fewest long pauses) on an i7-13700K: 50-60% of one core and 1.13 GB for the extension
at the start, under 50% and 1.34 GB some 50 minutes in. The CPU did not climb, so the
hypothesis is not growing; the memory is the speaker pool, which grows by design. The
export has 9050 words, no gap over 8 s between lines, every line word-timed, and no word
split into pieces. A quiet speaker, noise underneath and short turn gaps are still covered
only as far as thirty broadcast bulletins and this episode contain them.

## Beam search again, without the cut (2026-09-29)

The 2026-08-28 chapter rejected beam search because it ate word endings. Those endings were
eaten where sherpa's rule 3 cut the stream every twenty seconds (2026-09-22): the cut closed
a word early, and beam search's hypothesis lost the tail where greedy's kept it. With the cut
gone the reason was gone, so beam search was switched on for one live 91-minute university
lecture on databases, and compared with four lectures of the same course, lecturer and room
captured with greedy the days before. No reference transcript, and different content, so
these are rates, not a word-by-word diff.

| Lecture  | Decoder | Words  | `---` in place of a word |
| -------- | ------- | -----: | -----------------------: |
| 1        | greedy  | 11,095 |                        4 |
| 2        | greedy  |  9,696 |                        6 |
| 3        | greedy  |  9,579 |                        5 |
| 4        | greedy  |  9,980 |                        2 |
| 5        | beam    | 11,007 |                       14 |

**The endings held.** Every word of lecture 5 missing from the wordlist was read by hand:
nearly all are course vocabulary (`materjaliseeritud`, `primaarvõtmeveerg`, `alampäring`),
and the few fragments (`alternati`, `ype`, `wif`) are the same kind greedy leaves (`forg`,
`ruti`, `ajak`). No split word survived in either decoder's output after the repair pass.

**What it did instead is delete.** The model has a `---` token, and beam search reaches for
it where it is unsure of a word - here, the English terms that are the substance of a SQL
course: "võimalikud väärtused on--- ja false" (true), "ehk siis--- ja Oracle" (PostgreSQL),
"Nii et--- operatsioon" (upsert). Greedy writes those words out badly (`varkaar`,
`notnall`), and a reader can still see what was meant and fix it; `---` is the word gone,
with nothing left to fix. That is the rule everywhere else in this project - never delete,
over-split rather than over-merge - applied to the decoder. Beam search makes the choice
greedy would not, three times as often.

What it would have bought is word boundaries: 0.5-0.9 WER points on the two reference
episodes of 2026-08-30 with CER unchanged, and part of that was the twenty-second cut. The
repair pass already takes the boundaries a wordlist can reach. **Greedy stays.** One lecture
is a direction, not a measurement, but the direction is the wrong kind of error.

Open: greedy emits `---` too, two to six times a lecture. It marks exactly where the
recognizer lost a word, and the panel could show it as such, so the reader knows where to
listen again.

## Crosstalk collapses the encoder, and a reset does not clear it (2026-09-23)

Panel goes blank mid-conversation, twenty seconds, then text again as if nothing happened.
No load on the machine, a clean console, and the recording audibly continues.

Three false trails first, because each one cost a measurement round.

**A gap between line start times is not a hole.** Half the "holes" found by differencing
`startMs` were simply long lines - `endMs` of the line before sat exactly where the next one
started. Only `end -> next start` is silence. The same mistake made the holes look
deterministic across three replays of one episode: identical audio gives identical text,
which gives identical line lengths.

**The output-gap counter was blind by construction.** `finalizeStream` credited itself as
output even when it emitted the empty segment an endpoint on silence produces, so the gap
clock restarted every endpoint and never reached its 4 s threshold. Five visible holes, zero
reported. It now counts only real text.

**Keeping the first forty stage gaps records the wrong forty.** On a chatty stage the list
filled inside ten minutes and the rest of an hour went unrecorded. The offscreen keeps the
longest gaps now.

With those fixed, one export said it plainly. Across 21 reported gaps: audio quiet for
0.2-1.2 s of each 4 s, every frame delivered, nothing dropped, and `hypothesisWords` **0**
in all 21 - the decoder's hypothesis was empty, not stale. Per stage, at the two worst:

| Stage          | 37:21  | 39:31  |
| -------------- | -----: | -----: |
| `asrPartial`   | 25.4 s | 20.2 s |
| `asrSegment`   |  6.5 s |  5.5 s |
| `speakerOut`   |  6.8 s |  6.0 s |
| `lineOut`      | 29.8 s | 23.7 s |

`asrSegment` kept going because endpoints kept emitting empty segments. No new text for
25 s. The pipeline was never the problem.

Replaying the same file through native sherpa-onnx - no browser, no WASM, no offscreen -
reproduces the holes at the same positions, so the browser is not it. Quantisation is not
ruled out: the native run used the same INT8 encoder, byte for byte (see the correction at
the end of this chapter). What makes it stick is the stream: sherpa's own C-API says
`SherpaOnnxOnlineStreamReset` "clears the decoder state", and only that. The encoder's
streaming cache, the feature buffer and the frame counter live on. So an endpoint inside a
hole resets the hypothesis and leaves the state that is producing nothing.

`scripts/asr_holes.py` replays one file through native sherpa-onnx with the shipped model,
greedy decoding and the worker's own endpoint, pause-reset and padding handling, and reports
every stretch where no new text appeared together with how much of it was quiet. Whole
64-minute episode, time spent in holes (a gap over 4 s that is under half quiet):

| Variant                          | Holes | Longest | In holes |  Words |
| -------------------------------- | ----: | ------: | -------: | -----: |
| shipped                          |     7 |  28.7 s |   78.8 s | 10 272 |
| reset the stream when stuck      |    11 |  13.8 s |   76.3 s | 10 319 |
| **a new stream when stuck**      |     4 |   7.5 s |   22.3 s | 10 414 |

Resetting more often buys nothing - it only chops one hole into several. A replacement
stream cuts the time in holes by 72%, and the 142 words recovered are what 56 s of hole at
that speaking rate holds, so the long holes account for essentially all of it.

The control is news reading, where almost no one talks over anyone, four Päevakaja episodes
against the ERR reference:

| Variant   | Holes | In holes | Words | Mean WER |
| --------- | ----: | -------: | ----: | -------: |
| shipped   |     5 |   45.2 s |  8453 |   10.71% |
| fresh     |     5 |   29.7 s |  8457 |   10.84% |

It fires 3-5 times an episode there, changes the word count by 4 and moves WER by 0.13
points - inside the spread between episodes (+0.61, +0.16, +0.06, -0.32).

Shipped: loud audio that has produced no new text for `STUCK_RECOVERY_MS` (3 s) replaces the
stream. Loud is the pause reset's own measure - under half the stalled time below the speech
level - so a long silence cannot trigger it. The recovery is not credited as output, so one
that failed still reads as a single long hole rather than several short ones.

Two things in the first version made the browser decide differently from the script that
measured it, and both were found in review. "No new text" was read off posted partials,
which are throttled on the wall clock - so a burst of frames (the backlog released once the
runtime has loaded, or a queue built up while the machine was busy) could carry more than
3 s of audio through one throttle window and make a working decoder look stuck. It now reads
the hypothesis itself, frame by frame, as the script does. And the output-gap diagnostic
restarted the very clock the recovery decides on, until its sixtieth report, after which it
stopped - so the recovery's timing depended on how many holes the session had already had.
The diagnostic has its own clock now and only observes.

One thing had to be fixed for a stream to be replaceable mid-capture at all. `start_time` is
read off the stream's own frame counter, which a replacement starts at zero while
`acceptedAudioMs` and `paddedMs` keep counting; without `streamOriginMs` and
`streamPadOriginMs` every word after a recovery would be timed back near the start of the
recording. A reset does not move them, because there the counter keeps running.

Unmeasured, both worth knowing. **Stalls under 4 s are invisible** to this instrument, and a
2 s one eats five words without appearing anywhere. And **hole length varies 4.6-28.7 s**,
which does not fit the tidy story that the poisoned context simply ages out of a fixed
streaming window; what ends a hole on its own is not established. The cure works without
that answer.

**Corrected 2026-11-04**, from a reading of sherpa's source and the model; nothing
was re-measured. This chapter said more than its measurement did:
- *"Blanks" is not shown.* Sherpa's greedy search drops `<unk>` exactly as it drops the
  blank (`online-transducer-greedy-search-decoder.cc`: "it treats unk as blank",
  `if (y != 0 && y != unk_id_)`), and this model has an `<unk>` (id 2). Both count as a
  trailing blank, neither adds text, neither moves the decoder's two-token context. An empty
  hypothesis says that nothing won but those two, not which.
- *"The encoder" is not shown either.* A new stream starts the feature extractor and the
  frame counter afresh as well as the encoder's cache, so the cure working does not place
  the fault in the encoder alone. The decoder's context is out: it cannot change while
  nothing is emitted.
- *Quantisation is not ruled out*, as the paragraph above now says; that wants the same
  stretch through an FP32 encoder.

Not chased: blank or `<unk>`, the transcript gets no text, and the stuck recovery handles
both. It would matter only to a fix aimed at one of them - `blank_penalty`, for one, lowers
the blank's score alone and would do nothing against an `<unk>` - and none is planned.

## Replaying the stuck window (2026-12-14)

The stuck recovery ("Crosstalk collapses the encoder") still left holes of 4.5-7.5 s on the
Algorutm episode. A new stream only starts hearing at the moment it is built, and the 3 s
that made the old one count as stuck are gone - often clean single-speaker speech, said
after the overlap had ended. So the new stream is fed those 3 s again.

`scripts/asr_holes.py`, the whole 64-minute Algorutm episode and Päevakaja nr 23587
(26 min). "Repeats" counts 3-grams repeated close by, the shape a phrase heard twice would
leave. Holes are split into those inside the file and one that runs to its end:

| Algorutm                             | Stuck | Holes > 4 s | In them | Hole at the end |  Words | Repeats |
| ------------------------------------ | ----: | ----------: | ------: | --------------: | -----: | ------: |
| fresh (as shipped since 0.3.2)       |    19 |           4 |  22.3 s |          12.6 s | 10 414 |      37 |
| fresh, replay always *               |    18 |           - |       - |               - | 10 497 |      39 |
| **fresh, replay if it gave nothing** |    17 |           1 |   5.4 s |          12.7 s | 10 447 |      36 |

| Päevakaja nr 23587                   | Stuck | Holes > 4 s | In them |  Words | Repeats |
| ------------------------------------ | ----: | ----------: | ------: | -----: | ------: |
| fresh                                |    15 |           7 |  50.0 s |   3081 |       3 |
| fresh, replay always *               |    17 |           - |       - |   3095 |       3 |
| fresh, replay if it gave nothing     |    17 |           7 |  51.3 s |   3096 |       3 |

\* Measured with the first version of the script, before the review below; its word and
repeat counts stand, its holes do not. Both other rows were run again with the corrected one.

In Algorutm the replay leaves one hole, at 00:43, the very first switch: there the replayed
3 s produced nothing either. In Päevakaja, where almost no one talks over anyone, it changes
nothing - the holes sit at mostly the same places, including the first 14 s and the last 8 s
of the file. What is in them, and in Algorutm's last 12.6 s, was not listened to.

The first version of the script differed from the worker and was corrected after review
and checked with synthetic input (`test_asr_holes.py`). Words finalized at a switch were
not credited as output, so the next stall was counted from before them; the worker credits
them (`markOutput`). A gap closed by text that only came out when a stream was finalized - at
an endpoint, a pause reset or a switch - was never reported, only one closed by a new partial.
And a hole running to the end of the file was never reported at all. The first table said "0
holes" for the replay: the hole at 00:43 is one closed by a finalized text, and the 12.6 s at
the end is in both variants.

**Replay always doubles words.** "Stuck" means no *new* text for 3 s, not an empty
hypothesis: a stream that stopped mid-sentence still emits its words when it is finalized,
some of them said inside the window, and the replay hears them again - "jah kolme aasta
olgem ausad jah kolme aasta", and in Päevakaja "see see on viga". Replaying only when the
stuck stream gave nothing removes both; in Algorutm 16 of 17 switches qualify, and 10 of
those replays produce text.

**The word count understates it, and the diff overstates the loss.** Algorutm gains only 33
words net, because the two transcripts part ways after the first replay: endpoints go from
48 to 60, and every later reset falls somewhere else. Word by word against fresh, runs of 3+
words present in one and missing from the other:

| Direction                                |  Runs | Words |
| ---------------------------------------- | ----: | ----: |
| in fresh, missing with replay-if-empty   |    23 |   177 |
| with replay-if-empty, missing in fresh   |    34 |   229 |

Both sides are mostly real speech, not rewordings - a 3-gram search finds 0-2 of each run's
3-grams anywhere in the other transcript. They differ in where they come from. 6 of the 10
replays that produced text show up in the gained list word for word ("huvi oleks väga
kadunud et õppekavad on täis", "ja ja mis ka kuskil rääkisin ühe mingi sellel
konverentsil"): the replay recovers what it is meant to. Only 3 of the 23 lost runs sit
within 20 s of a switch - and the segment time used for that is the segment's end, so it is
a pointer, not proof. The rest look like the same fault landing at different moments in two
diverged streams, below what this instrument sees: a stall under 4 s, or an endpoint firing
inside one, where a plain reset follows and cures nothing.

Shipped: `finalizeStream` with `fresh` replays the last `STUCK_RECOVERY_MS` of accepted audio
into the new stream when the finalized hypothesis was empty, and moves `streamOriginMs` back
by the window so its words keep their capture times (`asr-stuck-replay.test.ts`).
`stuckReplays` beside `stuckRecoveries` in the diagnostics counts them.

The switch before a replay sends no empty segment, but an earlier endpoint or speaker probe
can already have consumed the replay window. The offscreen now keeps its bounded speaker
buffer independently of the live read cursor. With word times, each chunk reads its own
audio range. Without them, the first chunk uses the replay window and stops at its end so
later audio cannot change its attribution. Later untimed chunks use the ordinary path
instead of reusing that window.

Not done, the next candidate: an endpoint that finalizes to nothing while the audio is loud
is the same stuck decoder, and today it only gets a reset.

# Part 5: Telling voices apart

## `CHANGE_DIST_PENALTY` 0.03

The in-segment split score is a max over every candidate boundary, so it drifts
upward with candidate count even when one person talks throughout - a fixed
threshold is therefore effectively stricter on short segments than on long ones.
The penalty raises the bar per natural-log unit of candidates (0 for a single
candidate), the same shape as a BIC complexity penalty. Starting estimate, not a
measured optimum.

## `CHANGE_MIN_SIDE_WINDOWS` 2

A one-window side is a single noisy embedding, which is exactly where spurious
"speaker changes" come from - and those land at segment edges, where a split helps
least. With 1.5 s windows on a 0.75 s hop this makes ~4 s the shortest splittable
segment.

## Fast dialogue: what has been ruled out

A Kuldvillak (quiz show) capture on 2026-07-29 exposed the diarization completely:
turns of 0.5-2 s, several speakers inside one transcript line. Chasing it produced
seven hypotheses, five of which were wrong. They are recorded here because each was
plausible enough to cost a re-recording, and the evidence that killed them is
cheaper to read than to re-derive.

**Ruled out.**

- *Short turns fall back to inheritance.* `MIN_AUDIO_SECONDS` denies an embedding to
  anything under 1.5 s, so those lines were assumed to inherit the active speaker.
  Refuted by the export: 209 of 217 lines carried `speakerSource: "offline"`. Only 8
  were live guesses.
- *The forced-count re-cluster timed out.* No `TIMED OUT` in the console, and the
  pass ran in 0.2 s. The earlier 2-5 s passes were slow because a fresh 50 s chunk's
  segmentation was queued ahead of them, not because clustering is expensive.
- *Stop wipes the diarization pool.* `stopCapture` calls `clearContexts(false)`,
  which deliberately skips the speaker worker. The pool survives by design.
- *Pooling blends voices because more than `SEG_LOCAL_SPEAKERS` speak per window.*
  The most convincing of the lot: a man and a woman averaged into one vector would
  explain everything, since blends converge on each other and form a cluster denser
  than any real voice. Refuted directly by instrumenting it - **not one window** used
  all three local speaker slots.
- *`SEG_POOL_MAX_GAP_SECONDS` bridges the handovers.* Refuted by logging the raw
  spans before any pooling: already only 10 spans averaging 2.42 s over 50 s. There
  was nothing being glued together that had been apart.
- *The posterior is noisy because each frame gets one pass; sliding windows will
  sharpen it.* This is what pyannote's own pipeline does, so it looked like the
  obvious gap. Refuted: a 2 s step over the 10 s window gives every frame five
  predictions to average, and the result was 13 spans averaging 2.40 s against 14
  averaging 2.19 s. Identical output for 4x the segmentation cost. **The posterior
  was not noisy - it was confidently under-segmenting.**

### Four clustering levers, four null results (2026-07-31)

Everything below was tried against the same Kuldvillak capture, measured the same
way: what fraction of the players' Jeopardy-form answers ends up in the same
cluster as the host. Four people; the host talks about three times as much as
anyone else.

| configuration                              | clusters | answers in the host's cluster |
| ------------------------------------------ | -------- | ----------------------------- |
| auto, run a                                | 9        | 54%                           |
| auto, run b                                | 7        | 65%                           |
| auto, 10 s segmentation window             | 11       | 64%                           |
| speaker count 4, enforced at registry open | 4        | 69%                           |
| speaker count 4, enforced by merging down  | 3        | 70%                           |

**The cluster count moves by more than 3x and the error does not move at all.**
That is the result, not any individual row: the error is not a function of how the
pooled embeddings are clustered, so no clustering policy can fix it. Thresholds,
the count as an open-time cap, the count as a merge target, and the segmentation
window are all downstream or sideways of the actual problem.

Two of these are worth stating separately because they were plausible:

- *A speaker count picks the right speakers.* It does the opposite when enforced at
  registry-open time. The first K slots all fill during the host's opening
  monologue, and `assignDiartSpeaker` has no "too far to be anyone" case, so every
  later voice is forced onto whichever host slot is nearest. Enforcing it by merging
  down instead - open freely, merge to K at the end over centroids - removes that
  failure and still does not help, because the last merges are between the least
  similar pairs, which is exactly where a player gets folded into the host.
- *The 10 s window the model is specified for gives cleaner runs.* It does not,
  measurably. Reverted to diart's 5 s: same result, half the segmentation cost.

What is left is the embedding itself. A 1-1.5 s answer does not produce a
repeatable ECAPA vector - not because the voices are similar (a man and a woman are
not), but because there is not enough audio for the point to land in the same place
twice. That is a model-capacity limit, and the only change that can move it is a
better speaker embedder. There is headroom for one: the whole pipeline runs at 2-3%
CPU on a 13700K, single-threaded WASM, no GPU.

### ECAPA -> CAM++: the first thing that moved it (2026-07-31)

3D-Speaker CAM++ (VoxCeleb, Apache-2.0, 28 MB) replaces WeSpeaker ECAPA-TDNN(512).
The two are interchangeable at the interface - both take the 80-dim kaldi fbank
this repo already computes, both expect it mean-normalised - so the swap is one
URL. CAM++ returns 512 dims rather than 192, which cosine does not care about.

**A model swap invalidates every cosine constant in the worker, and that is not
obvious from the outcome.** The first CAM++ run showed nearest-centroid
similarities of 0.75-0.93 where `DIART_DELTA_NEW` expects below 0.45 before it will
open a second speaker. Left alone it would have put the entire recording in one
cluster - and "one cluster" reads exactly like "the model is bad". What separates
those two readings is a histogram of similarities between random pairs of pooled
segments, printed once per finalize and deliberately independent of the registry
(`logPairwiseSimilarities`). On this material CAM++ gives:

    bin  -1.0 -0.8 -0.6 -0.4 -0.2  0.0  0.2  0.4  0.6  0.8
      %     0    0    0    0    2   17   31   13   13   24

Two humps: different-speaker pairs mass at 0.0-0.4, same-speaker pairs at 0.6-1.0,
a valley between them holding ~13% of pairs. **The model separates these voices.**
That is the reading that was never available for ECAPA in either direction.

It also says which clustering path to use. The registry compares against centroids,
whose similarities run systematically higher than pairwise ones, so its threshold
would have to be re-derived by experiment. Average linkage compares pairs directly,
where the histogram reads off: `CLUSTER_MERGE_SIM = 0.6` already sits on the
boundary between the two humps. So `USE_DIART_ONLINE_ASSIGNMENTS` went false and
the constants were left alone.

| configuration                      | clusters | answers in the host's cluster |
| ---------------------------------- | -------- | ----------------------------- |
| ECAPA, five configurations (above) | 3-11     | 54-70%                        |
| CAM++ + average linkage            | 12       | **42%**                       |
| CAM++ + absorption bars re-read    | 6        | **41%**                       |

Two runs one point apart, twelve points below the best of five ECAPA
configurations whose own spread was sixteen. The absorption bars
(`SMALL_CLUSTER_MERGE_SIM` 0.36 -> 0.55, `MICRO_CLUSTER_MERGE_SIM` 0.24 -> 0.45)
were re-read off the same histogram, since the old values sat inside the
different-speaker hump outright - they absorbed a brief cluster into its neighbour
at a similarity that says the two are different people. Fixing that dropped
absorptions from 6 to 2 and moved the outcome by one point: correct now, but not
where the gain came from.

One number jumped hard: cannot-link went from blocking 10 merges to 324. Average
linkage over CAM++ vectors wants to merge far more than it should, and the
simultaneity evidence is what holds it back. That constraint had been in the worker
for a day without ever running.

**Both of those figures are inflated, and every "blocked N merges" quoted in this
document with them.** The counter incremented for each forbidden pair that beat the
running maximum *during* the scan rather than the winner *after* it, and since the
scan order is arbitrary the early pairs almost always did. Fixed to at most one per
merge iteration, which is what the number always claimed to mean - so figures logged
before that fix are not comparable with figures logged after, and only the direction
of the change above survives. No conclusion in this document rests on the counter:
cannot-link was judged by the outcome it produced (splits, coverage, glitches), not
by how often it said it had intervened.

This is not a solved problem - 41% is merely the first number outside the band, the
largest cluster still holds two thirds of the lines, and one cluster is genuinely
mixed (11 host lines against 10 player lines). But it is the first lever of five
that moved anything, and it moved the one the other four could not.

### The same swap, checked against Päevakaja: it regresses (2026-07-31)

`nr-15938` on CAM++/en_voxceleb, against the same reference annotation:

| run                              | cluster purity | clusters | shape                                     |
| -------------------------------- | -------------- | -------- | ----------------------------------------- |
| ECAPA (`_veel_uuem`)             | **98.5%**      | 15       | eight clusters holding exactly one person |
| ECAPA (`_kleepimine_eemaldatud`) | 97.5%          | 16       | —                                         |
| CAM++/en, run 1                  | 46.0%          | 10       | —                                         |
| CAM++/en, run 2                  | **46.5%**      | 15       | 210 of 226 lines in two clusters          |

    speaker-5   n=164  Peeter Kask:76, Tõnis Saar:25, Martin Lepp:19, Andres Mägi:14, ...
    speaker-11  n= 46  Mari Mets:14, Rein Kuusk:12, Tiit Oja:11, Urmas Vaher:4

against ECAPA's `speaker-2 n=65 Peeter Kask:65`, `speaker-16 n=20 Tõnis Saar:20`.
Both runs agree, the second one finished comfortably (`offline pass: 1976 turns in
7.7s`, 226/228 lines assigned), and a ±12 s shift sweep is flat at 41-48%. So it is
neither a `FINALIZE_TIMEOUT_MS` artefact nor a timestamp artefact. The cluster
*count* is the same as ECAPA's - what changed is that the big clusters are wrong.

**The wrong diagnosis was "CAM++ needs a different `CLUSTER_MERGE_SIM`."** It is
worth writing down because it survived a day and it is the obvious reading. The
Päevakaja histogram is dramatic:

    bin  -1.0 -0.8 -0.6 -0.4 -0.2  0.0  0.2  0.4  0.6  0.8
      %     0    0    0    0    0    5   11    7    7   69      (mean 0.76)

69% of pairs above 0.8, against Kuldvillak's 24%. Read as "the distribution shifted
up, so the threshold must shift up too," that is a one-line fix.

The replacement diagnosis was also wrong, and it is the more useful mistake.

It went: 14 people share 985.8 s of annotated speech, Peeter Kask 37.2% of it, so the
sum of squared duration shares says only **18.4%** of random segment pairs are the
same person - yet CAM++ puts 69% above 0.8. Fifty points of *different*-speaker pairs
inside the same-speaker hump: no valley to cut at, and no threshold recovers a
separation the embedding never made. Clean, arithmetical, and it predicted that a
third embedder with an even higher hump would be even worse.

The third embedder had 91% above 0.8 and scored **94.9%**.

**What was actually wrong was the sampler, not the model.** `logPairwiseSimilarities`
walked pairs by increasing stride starting at step = 1, and its 4000-sample budget is
exhausted before step reaches 4 on a pool of ~2000 segments. Every pair it ever drew
was within about 1.4 s of its partner. Its effective same-speaker prior is near 1,
not 0.184, so comparing its hump mass against a global prior compares two unrelated
quantities.

That invalidates the reading of every histogram above, including the one in the
previous section. What they measured is how self-consistent an embedder is on
*adjacent* audio - and the "two humps" on Kuldvillak were speaker **changes between
neighbouring segments**, which is what a quiz show is made of, against Päevakaja's
long monologues. The difference between the materials was turn length, attributed to
the model. Fixed by drawing pairs uniformly from a seeded PRNG; the neighbour mean is
still printed alongside, now labelled as what it is, and the gap between the two is
the part that carries information.

What stands after all that is only the outcome, which is enough:
**CAM++/en_voxceleb collapses on Päevakaja (46%) where ECAPA is near-perfect (98%),
and wins on Kuldvillak (41%) where ECAPA is worst (54-70%).** Two models, two
materials, opposite failures - and no instrument in the worker that predicted it.

### What the first two embedders had in common (2026-07-31)

WeSpeaker `voxceleb_ECAPA512_LM` and 3D-Speaker `campplus_sv_en_voxceleb_16k` train
on the same data: **VoxCeleb2 dev, 5994 speakers, ~2240 h**, MUSAN + RIR, speed
perturb, large-margin fine-tune. English YouTube interviews, wideband.

The swap therefore varied architecture and held training material fixed - and the
result was two models failing on opposite material. Päevakaja from 2003 is archive
tape, studio, and narrowband telephone inserts from reporters; none of that is in
VoxCeleb. So the one axis neither experiment touched is the obvious one to touch
next: `campplus_sv_zh-cn_16k-common`, same CAM++ architecture, ~200k speakers of
telephone, call-centre, read and broadcast audio. The language label is irrelevant to
speaker identity; the channel diversity is the point. 192-dim rather than 512, which
cosine does not care about and nothing in the worker assumes.

If it moves, the axis was channel. If it does not, the channel hypothesis is wrong
and the fallback is ECAPA back plus Kuldvillak's 54%, because 98% -> 46% on
broadcast news costs several times what 54% -> 41% on a quiz show buys.

### It moved (2026-07-31)

`campplus_sv_zh-cn_16k-common` on Päevakaja `nr-15938`:

| embedder                | training data           | purity @ 0 | best shift        | clusters |
| ----------------------- | ----------------------- | ---------- | ----------------- | -------- |
| WeSpeaker ECAPA-TDNN512 | VoxCeleb2 dev, 5994 spk | 98.5%      | 98.5% @ 0.0s      | 15       |
| CAM++ en_voxceleb       | VoxCeleb2 dev, 5994 spk | 46.5%      | 47.8% @ -2.0s     | 15       |
| **CAM++ zh-cn common**  | ~200k spk, wide channel | **94.9%**  | **97.4% @ -1.0s** | 23       |

    speaker-4   n=82  Peeter Kask:81, Mari Mets:1
    speaker-25  n=26  Tõnis Saar:26
    speaker-15  n=15  Rein Kuusk:15
    speaker-30  n=13  Andres Mägi:13

Same architecture as the checkpoint that scored 46%, same interface, same thresholds,
same recording. The only variable was what the model had been trained on, and it
recovered fifty points.

**But purity is the wrong number to stop at, and a human eye caught it first** - the
reaction to the transcript was that ECAPA still looked better, which purity denies
and a second metric confirms. Purity punishes *mixing*: two people in one cluster.
Coverage punishes *splitting*: one person across several clusters. Only the second
is visible on screen, because that is where a speaker changes label mid-programme.

| run               | purity | coverage  | clusters | one person split across N clusters |
| ----------------- | ------ | --------- | -------- | ---------------------------------- |
| ECAPA             | 98.5%  | **97.9%** | 15       | **4**                              |
| CAM++ en_voxceleb | 46.5%  | 87.6%     | 15       | 21                                 |
| CAM++ zh-cn       | 94.9%  | 89.7%     | 23       | **21**                             |

zh-cn fragments *exactly as badly as the checkpoint that scored 46%* - 21 splits
either way, Peeter Kask across five clusters, Martin Lepp across five. What it
fixed was mixing, and only mixing. ECAPA has four splits in total. So ECAPA is better
on this material on both metrics, not narrowly ahead on one.

The likely mechanism is in the same log line: `20 cannot-link pairs blocked 4686
merge(s)`. When every similarity sits above the merge bar, the bar stops deciding
anything and cannot-link becomes the only source of structure. Cannot-link is real
evidence (simultaneity), so the clusters it carves come out pure - and a person who
speaks at two separate points splits every time a constraint chain falls between
them. Pure and fragmented at once, which is the observed picture.

If that holds it is a threshold defect, not a model defect: `CLUSTER_MERGE_SIM = 0.6`
is ECAPA's number and is far below where this model's populations sit. Three
embedders have now been judged on one embedder's constants. The uniform histogram is
what makes re-deriving them possible; it did not exist until after this run.

### Back to ECAPA, and the merge bar stops being a constant (2026-07-31)

zh-cn did not keep the Kuldvillak win. Same episode, same span, same metric across
three runs:

| run   | embedder          | largest cluster | answers in the host's cluster |
| ----- | ----------------- | --------------- | ----------------------------- |
| 01:03 | CAM++ en_voxceleb | 64%             | **40%**                       |
| 01:35 | CAM++ en_voxceleb | 68%             | 57%                           |
| 12:36 | CAM++ zh-cn       | **78%**         | 67%                           |

ECAPA is therefore back: it dominates zh-cn (better on both Päevakaja metrics,
same band on Kuldvillak), and CAM++/en remains the only thing that ever moved the
quiz - at a price nothing else came close to. **The absorption bars went back with
it** (0.55/0.45 -> 0.36/0.24): those had been re-read off CAM++'s histogram, and
leaving them would have shipped a configuration that had never been measured.

What the swaps did leave behind is the instrument. On Kuldvillak, ECAPA-era numbers
finally have a companion the earlier ones did not:

    uniform mean 0.56 | neighbours (<=3 apart) mean 0.75, gap 0.19
      0.0  0.2  0.4  0.6  0.8
       16   12   15   43   14

Two modes and a real gap: the model separates these voices, the cut sits roughly
where a dominant host predicts, and 78% of lines still land in one cluster. That
sends the diagnosis back where four levers and three embedders left it - **short
turns**, not the cut and not the model.

**But the validation set had already shown the cut cannot be a constant.** Päevakaja
comes out over-split at the same `CLUSTER_MERGE_SIM = 0.6` that leaves Kuldvillak
over-merged. Two materials pulling opposite ways is not a badly chosen value, it is
a value that does not exist. So the Stop pass now derives the bar from the pairwise
sample it already draws, by Otsu's method - the bin boundary maximising between-class
variance, which is the textbook way to split a two-population histogram.

**The obvious guard for "is this actually bimodal" does not work, and it was measured
rather than assumed.** Eta - the fraction of total variance the split explains - looks
like the natural gate until you notice that splitting a *single* Gaussian at its mean
already explains 2/pi of its variance. Synthetic unimodal samples scored eta 0.65
against 0.77-0.88 for genuinely bimodal ones; any gate there is a coin flip. The
working guard is the valley itself: tallest bin either side of the split, and the
lowest bin between them must sit below 0.75x the shorter of the two. Unimodal samples
at .80/.10, .50/.25 and .30/.15 all fall back correctly, as do two-mode cases whose
modes are closer than their own spread - where falling back is also right, because
there is nothing there to cut.

The derived bar is clamped to 0.35-0.85. Otsu pulls toward the larger class when the
two are unbalanced, and one dominant speaker is the normal case here; the clamp lets
a measured distribution move the cut, not invent one.

**Bin over the range the numbers actually live in.** The first version binned 0..1 and
clamped negative similarities into bin 0, reasoning that a merge threshold can only be
positive. That is true of the *output* and irrelevant to the *method*: Otsu works on
class means, so collapsing the negative tail onto zero drags the different-speaker
mean up and takes the split with it. Measured rather than argued - on the Päevakaja
distribution it changes nothing (0.450 either way, only 6% of pairs sit below zero),
on a distribution with a real negative tail the two versions disagree by 0.13. Now 80
bins over -1..1, the same geometry the log histogram prints, at the same 0.025
resolution the 40-bin version had where the threshold can land.

Worth predicting before the next run rather than after: on the one distribution that
can be reconstructed (Kuldvillak's, from its 10-bin log) Otsu lands near **0.48**,
*below* today's 0.6 - which merges more, not less, on the material that is already
over-merged. If that holds, the adaptive bar is a correctness fix for scale, not a
fix for the quiz, and the quiz still needs the short-turn problem solved.

### The prediction was wrong, and the reason is the interesting part (2026-07-31)

Kuldvillak on ECAPA with the derived bar, against the runs above on the same episode
and the same metric:

| run   | embedder          | bar              | clusters | largest cluster | answers in the host's cluster |
| ----- | ----------------- | ---------------- | -------- | --------------- | ----------------------------- |
| 01:03 | CAM++ en_voxceleb | 0.6 const        | 10       | 64%             | **40%**                       |
| 01:35 | CAM++ en_voxceleb | 0.6 const        | 9        | 68%             | 57%                           |
| 12:36 | CAM++ zh-cn       | 0.6 const        | 10       | 78%             | 67%                           |
| 13:19 | ECAPA             | **0.40 derived** | **7**    | 66%             | **55%**                       |

Predicted 65-75% or a fallback; got 55%, the good end of ECAPA's 54-70% band, with
seven clusters for what is roughly five speakers - the first sensible count on this
material.

**The causal model behind the prediction was backwards.** The reasoning was: lower bar
-> more merging -> the host cluster, already too big, gets bigger. The histogram says
otherwise:

    0.0  0.2  0.4  0.6  0.8
     22    8   19   42    4

The valley is at 0.2-0.4 and the same-speaker mode runs 0.4-0.8. `CLUSTER_MERGE_SIM =
0.6` was sitting *inside the same-speaker mode* - refusing merges that belonged, and
scattering each speaker into fragments. Otsu's 0.40 sits on the valley's upper edge,
where the cut belongs. So the quiz was never purely over-merged: the constant was
splitting speakers apart **and** letting the host absorb the pieces, at the same time.

### Three isolation runs, and what each one convicted (2026-07-31)

Päevakaja `nr-15938` came out ~3 points below a baseline recorded on much older code,
with several suspects moving at once. One flag each, one run each:

| run (shift -0.5s)        | purity    | coverage  | clusters | splits | glitches | excess switches |
| ------------------------ | --------- | --------- | -------- | ------ | -------- | --------------- |
| baseline (old code)      | 97.4%     | **96.4%** | 15       | **6**  | 2        | +4              |
| derived bar 0.45         | 97.4%     | 94.8%     | 19       | 11     | **1**    | +4              |
| bar pinned to 0.6        | **98.3%** | 93.9%     | 22       | 12     | 5        | +11             |
| derived, cannot-link off | 94.8%     | 93.9%     | 16       | 11     | **0**    | **-1**          |

**Scored at -0.5s, and that is not a detail.** At shift 0 the same four runs read 98.5
/ 95.7 / 97.0 / 93.0 on purity and 97.9 / 92.6 / 92.6 / 92.2 on coverage - a
five-point coverage collapse and a clear win for the pinned bar. Both are artefacts.
Today's runs carry a ~0.5 s lag the old baseline does not, from the timestamp rework,
and every metric here is sensitive to it. Corrected, the regression is about half what
it looked like (coverage 96.4 -> 94.8, splits 6 -> 11) and the pinned bar's advantage
inverts: the derived bar matches the baseline's purity exactly and beats the constant
on coverage, glitches and churn.

This is the same failure as *Check the timeline before reading DER*, one level down:
**never compare shift-sensitive metrics at different shifts.** Sweep each run, or fix
one shift for all of them, before attributing a difference to a code change. The
half-second itself is a finding worth chasing separately - a systematic lag that
appeared with the timestamp work and was invisible until four runs were laid side by
side.

**A readability metric, because purity and coverage both miss what a reader sees.**
Purity punishes mixing, coverage punishes splitting, and neither counts *churn*: how
often the displayed label changes against how often the speaker really changes, and
how many single lines flip to another speaker and straight back while the real speaker
never moves. A person notices exactly those. It needs nothing beyond the same
reference, and it is what caught the difference the other two numbers called a tie.

**The merge bar was acquitted, then preferred.** Pinning it does not recover the
coverage, so it is not what cost it. And once both are scored at the same shift the
derived bar is the better of the two on this material as well - equal purity to the
baseline, better coverage than the constant, a fifth of the glitches. It stays
derived, which Kuldvillak already wanted by twelve points.

**Cannot-link was acquitted too, and revealed a trade running the other way.** The
prediction, written down first, was that dropping it would collapse splits back toward
the baseline if it was the cause. Splits and coverage both stayed where the other
linkage runs sit, so it is not the cause. What it does do is buy purity with
readability: without it the transcript reads
better than *any* run measured - zero one-line glitches, and fewer label changes than
there are real speaker changes - while mixing 2.7 points more speech into the wrong
cluster. It stays on, because a mixed cluster cannot be undone and a split can, but
that is now a stated trade rather than a free constraint.

**The Stop pass was the last suspect, and it was acquitted by being better.** The old
baseline clustered at Stop through the DIART registry; every run since goes through
average linkage, adopted on Kuldvillak evidence and never measured against broadcast
news. Measured now, at -0.5s on the same recording:

| Stop path       | purity | coverage  | clusters | splits | glitches | churn  | time      |
| --------------- | ------ | --------- | -------- | ------ | -------- | ------ | --------- |
| average linkage | 97.4%  | **94.8%** | 19       | **11** | **1**    | **+4** | 7-9 s     |
| DIART registry  | 97.3%  | 90.7%     | 23       | 15     | 8        | +16    | **0.0 s** |

Four points of coverage, four extra splits and seven extra glitches - the linkage path
is the better one here as well, not a quiz-show compromise imposed on news. What the
registry path does have is cost: instant, against seven to nine seconds of cubic
merging. `USE_LINKAGE_AT_STOP` therefore stays as a switch rather than being deleted,
so a recording that cannot afford the Stop pass has a fallback whose price is now
measured instead of assumed.

> **Superseded 2026-08-08.** HDBSCAN took the Stop pass; the flag was renamed
> `USE_AVERAGE_LINKAGE` on 2026-08-09 because "at stop" had stopped being true. The
> comparison above still holds between these two paths - it is why the registry was
> not simply promoted - but neither is the Stop path any more. The stability
> measurement further down is what moved it.

**So all three suspects are eliminated and the residue is small.** Merge bar, no;
cannot-link, no; Stop path, no - and what is left against the old baseline is about
1.6 points of coverage and five splits. The remaining thread is the one that turned up
by accident while laying the runs side by side: today's exports lag the reference by
roughly half a second and the baseline's did not. That is a timestamp defect, not a
clustering one, and it is worth more than another clustering lever.

The scoring used throughout is `scripts/score_transcript_clusters.py`, kept in the repo
precisely so these numbers can be reproduced - every table above came out of it, and
the shift correction was found by rerunning it rather than by rereading the runs.

### Cutting a row at the turn boundary: right place, wrong words (2026-08-01)

A transcript row can hold the end of one turn and the start of the next, because the
ASR segments on speech and not on speakers. Majority overlap then labels the whole row
for one of them, which is the mechanism behind two long-standing symptoms: a speaker
switch that lands a row early, and single-line clusters that match nobody because the
embedding is a blend. The Stop pass knows where the boundaries are, so it cut the rows
there.

Measured on `nr-15938`, 30 splits, scored at a common shift against the same episode
without them:

|              | purity    | coverage  | one person across N clusters | glitches | excess switches |
| ------------ | --------- | --------- | ---------------------------- | -------- | --------------- |
| no splitting | **97.4%** | **94.8%** | **11**                       | **1**    | **+4**          |
| splitting    | 95.6%     | 91.9%     | 16                           | 2        | +8              |

Every axis worse, at both shifts. Off.

**But the cuts were mostly in the right place**, which is the part worth keeping. Of
the 23 cuts the reference covers on both sides, **16 fell on a real speaker change**
and 7 cut through one person's speech. The boundary times are good; what fails is
turning a time into a word index. That assumes an even speaking rate across the row,
so a correctly placed boundary still lands mid-phrase:

    "Kuidas te oma | raskema perioodi üle elasite"
    "mis tal | parasjagu hetkel Eesti ees on."

**Both attempts at this have now failed for the same missing thing.** The first guessed
the cut from punctuation (five splits, two good, three bad); this one had the right
moment and could not spend it. What neither had is **word-level timestamps**, which the
streaming ASR does not emit. Turn-boundary times were the substitute and they are not
sufficient on their own. The flag stays in the file rather than being deleted, because
70% correct placement says the idea survives its implementation - it needs word
timings, not a cleverer heuristic.

**Held up.**

- *Embedding per contiguous run instead of per pooled local speaker.* Cluster count
  on the same recording went 19 -> 2. The single largest effect found.
- *Marginals instead of a per-frame argmax.* Local speakers used per window went
  from `[2,1,1,1,1]` to `[1,1,3,2,2]`, recovering ~70 frames (2.4%) the argmax threw
  away. Real, but small.
- *Line times on the audio clock.* Not the dominant cause - the median lag was
  0.29 s, not the 1.5-2 s predicted, because the VAD hangover sits in both clocks and
  cancels - but the tail was worth fixing (p90 1.07 s, max 3.08 s). It also exposed a
  worse bug it had introduced: the lock window was still on the wall clock, and the
  two clocks diverge by every second the tab delivers no audio, so the rolling
  relabel had been silently doing nothing (`0/0 recent lines assigned`) for most of a
  capture.

**Still unverified.** `SEG_POWERSET` is assumed from the model card and has never
been checked against the ONNX conversion. A wrong class ordering would produce
exactly this symptom - plausible but systematically under-segmented output - so it
is the last candidate that is a bug rather than a model limit.

**The part no amount of segmentation fixes.** `"Talis, mis on Oskar? Õige. Palun
paanika kakskümmend."` is one line holding three turns. Lines are cut at ASR pauses
and never revisited, and `mapTurnsToLines` only picks a majority label per line, so
every boundary inside a line is discarded. Worth knowing: the ASR's own punctuation
already falls exactly on the speaker changes, because a handover *is* a sentence
end. Splitting a line therefore needs no word timestamps - only a rule that cuts at
the sentence boundary nearest a turn boundary, plus somewhere for the overlay to
apply it after the line has been displayed. `MIN_SENTENCE_WORDS` merging short
sentences forward is what glued `"Õige."` to the next speaker's phrase in the first
place; correct for broadcast, wrong here.

### The speaker change detector: right signal, wrong consumers (2026-08-02)

The entry above ends by saying both attempts failed for the same missing thing, word
level timestamps, and that the idea needs timings rather than a cleverer heuristic.
The timings arrived with the clock work. This is what happened when they were spent.

TalTech's **online speaker change detector** (`alumae/online_speaker_change_detector`,
MIT: conv + LSTM, 100 ms step, trained on Estonian broadcast) was exported to a
streaming ONNX graph and run in `vad.worker`, on the same contiguous 16 kHz frames
Silero sees. Verified before being wired to anything: torch against onnxruntime over
25 streaming steps agreed to 5.7e-07, and end to end on the upstream test file it
scored **F1 0.947** at threshold 0.5 against the `.trs` annotation, median offset
-24 ms. The detector is good. Everything below is about what was done with it.

**The paper, read after all of this.** Kalda & Alumäe, *Collar-aware Training for
Streaming Speaker Change Detection in Broadcast Speech*, Odyssey 2022
([arXiv:2205.07086](https://arxiv.org/abs/2205.07086)) is the work this checkpoint
comes from. It settles four things that were derived or guessed above.

*The model choice is vindicated on our own language and domain.* Estonian test set,
streaming, 0.25 s forgiveness collar:

| model                                   | P    | R    | F1       |
| --------------------------------------- | ---- | ---- | -------- |
| Resnet + LSTM, collar-aware (ours)      | 0.89 | 0.83 | **0.86** |
| Resnet + LSTM, conventional training    | 0.73 | 0.73 | 0.73     |
| pyannote.audio, latency 1.0 s           | 0.34 | 0.67 | 0.45     |
| pyannote.audio, finetuned on their data | 0.42 | 0.68 | 0.51     |

At finding change points on Estonian broadcast this model is close to twice
`pyannote.audio` in streaming mode - and `pyannote.audio` is the segmenter we
already run. So the measurement above was not luck: the signal really is the best
thing in the pipeline for this one job. It is the consumers that lost.

*We picked the cut point the authors had already tested and rejected.* Section 4.4,
converting diarization output into change points: the change is predicted at the
**beginning of the second segment**, and this "was found to give better results than
other choices in the gap like the midpoint or the end of the first segment". The
deleted `turnBoundaryInside` used `(firstEnd + secondStart) / 2` - the midpoint.
That is one reason the 08-01 attempt cut where it did.

*The 1.27 s latency is the architecture, not our export.* The streaming model is
trained with a **1 second label delay**; the rest is the encoder's own field of view.
Nothing in the ONNX conversion made it retrospective - it always was.

*Plain thresholding is correct, and no peak-picking is wanted.* The collar-aware
objective concentrates activation on a single frame, and the paper states outright
that local-maximum post-processing is therefore unnecessary. `SCD_THRESHOLD = 0.5`
with `SCD_MIN_GAP_MS = 250` is what the model was designed for.

*And it supports leaving the ~460 ms alone.* Training collar is 250 ms, evaluation
collar is 250 ms, and F1 moves very little across 80-500 ms (their Figure 6). The
model's own notion of "the right place" is a quarter-second wide by construction, so
a residual few-hundred-ms offset sits inside the tolerance it was trained under. Not
subtracting it is consistent with the model, not just with the reference convention.

One absence worth recording. The introduction lists what SCD is for: the first step
of diarization, resetting speaker-adaptation state in streaming ASR, realtime closed
captioning. **Nowhere do the authors propose re-cutting an ASR segment at a detected
change.** Resetting an adaptation state is a soft use - the boundary informs a
downstream speaker model without moving any text. That is the conclusion this log
reached the expensive way. If this work ever comes back off the branch, the paper
points at it as a clustering input, not as a text cutter.

**Two numbers measured on the way, both contradicting an assumption this log has been
carrying.**

*ECAPA is not unusable below `MIN_AUDIO_SECONDS`.* Four speakers pooled across two
annotated recordings, centroids and test crops from disjoint turns. Measured with a script
that is no longer anywhere - not in this repo and not in the annotation project - so the table
below is the only surviving record of it:

| crop      | right speaker of four | cosine to own centroid | best other |
| --------- | --------------------- | ---------------------- | ---------- |
| 0.2 s     | 67.2%                 | 0.183                  | 0.102      |
| 0.4 s     | 90.5%                 | 0.360                  | 0.136      |
| **0.6 s** | **95.5%**             | 0.471                  | 0.172      |
| 1.0 s     | 99.6%                 | 0.601                  | 0.203      |
| 1.5 s     | 100%                  | 0.686                  | 0.222      |
| 3.0 s     | 100%                  | 0.792                  | 0.241      |

The ranking survives far below 1.5 s; the **absolute** similarity does not. A correct
0.6 s crop scores 0.47, under `CLUSTER_MERGE_SIM` and barely over
`ACTIVE_STICKY_THRESHOLD`. So a short segment does not fail because the embedding is
meaningless - it fails a bar calibrated on long ones. 1.5 s is where the model is
flawless, not where it starts working.

*The detector describes the past.* A decision about time *t* needs audio to *t* +
**1.27 s** (570 ms window + 700 ms label delay, both from the checkpoint's own
hyperparameters). It cannot cut the ASR promptly - by the time it speaks, the VAD's
384 ms hangover is long gone. Attribution has to wait for it, which is what makes the
quiz-show case reachable at all: for an answer of duration *d* after a gap *g*, the
change arrives before the segment is dispatched only if *d + g* >= 0.89 s. "Jah." at
0.3 s never qualifies.

**What it was wired to, and what each part did.**

- *Segment splitting.* The change time replaces the ECAPA sweep, which needs ~1.9 s on
  each side and structurally cannot see a one-word answer. The text is cut at the
  **widest silence within 0.8 s of the change**, not at the nearest word boundary: the
  word timings run ~0.5 s late and the change time does not, so nearest-boundary hands
  the last word of a question to whoever answered it. A gap's *size* survives a
  constant offset; its position does not. Verified on synthetic word times: the gap
  rule is right at lateness 0, 300, 460 and 700 ms, where nearest-boundary already
  fails at 300.
- *`cannot-link`.* A change within 0.4 s of a segment edge cannot be split - one side
  is too short to embed - but it says the segment *opens* with somebody else. That
  became a handicap against the previous speaker rather than a ban, since the detector
  is precise but not perfect.
- *The segmenter cuts instead of voting.* Speaker ids now travel per word, and a
  committed sentence ends at a speaker change with no minimum length. Before this, a
  sentence built from two people's words went to whoever said more and the other
  vanished - which is how a segment that had just been split correctly came back as one
  line.

**The result, and the reason this is on a branch.**

On the quiz show the target class was fixed: the host's "Talis." stopped being glued
to the contestant's answer, five times in a row with correct labels. That show has no
reference annotation, so that is an eyeball judgement. Päevakaja has one:

| episode                | before | after     | speakers |
| ---------------------- | ------ | --------- | -------- |
| `paevakaja-19-03-1994` | 1.4%   | 1.8%      | 2 -> 3   |
| `karl-veski`      | 2.3%   | **24.1%** | 3 -> 7   |

Two defects, both introduced the same day, both instructive:

1. **A ranking handicap decided identity.** `findBestCluster` returned the *penalized*
   similarity, which then met `NEW_SPEAKER_THRESHOLD`. A correct speaker at 0.50 became
   0.35, fell under the bar and spawned a phantom - once per detected change, which in
   a multi-speaker studio is constantly. A handicap is an opinion about which known
   voice this is. It is not evidence that the voice is new.
2. **`SPLIT_LINES_AT_TURN_BOUNDARY` was re-enabled on the strength of the word timings**
   and cut six news lines mid-sentence, once through a name and once through a word the
   ASR had split in two. `MIN_SPLIT_FRACTION` had been dropped for measured cuts on the
   reasoning that it "only ever protected against a proportional guess". False: it also
   protects against a *wrong boundary time*, and a precise snap onto a wrong pyannote
   boundary is still a wrong cut.

Fixing both recovered two thirds: `karl-veski` 24.1% -> **8.1%**, no split tails,
4 speakers. Still 3.5x the baseline, and the residual is now diffuse (MISS 0.0 ->
2.9%, CONF 1.0 -> 3.9%) rather than one defect. The decision rule had been agreed
before the run - under 4% keep, over it park - so it is parked on
`scd-speaker-change` rather than chased further.

**The asymmetry is the finding.** Two speakers taking long turns absorb all of this
without moving (1.4 -> 1.8%, inside the noise band); more speakers with frequent
changes collapse. Every mechanism here fires proportionally to how often the detector
speaks, so the same change is neutral on news and destructive in a studio. A guard
tuned on one is untested on the other, and this log now has an episode for each:
**`karl-veski` is the sensitive one and any diarization change should be run
against it.**

**Kept on master regardless of the branch:** nothing. **Worth taking from the branch
when it returns:** word times surviving the segmenter (`wordTimes` per emitted line)
is useful on its own and has no speaker logic in it; the phase-continuous resampler
fixes a -0.022% drift that the old per-frame version had; and `export_scd_onnx.py` is
the only way to rebuild the model.

**A methodological note, because it cost an hour.** The first comparison was made
against `out/transcriber_exports/`, which holds pre-DIART exports, and read 44.2% ->
24.1% as an improvement. The actual baseline was `out/exports_2_2026_08_02/` at 2.3%,
recorded the same morning. This is the failure mode the top of this file warns about,
arrived at from a new direction: not an unreliable number, but a reliable number
compared against the wrong one. **Check the timestamp of the file you are calling a
baseline.**

**Epilogue: the machinery is gone from master (2026-08-02).** Both entries above end
with the same switch turned off rather than removed - the 08-01 one says "Off.", and
the code comment beside `SPLIT_LINES_AT_TURN_BOUNDARY` said it was kept because the
idea survived and only wanted word timings. Those timings arrived with the clock work
and were spent here, on exactly the cut point the comment asked for
(`splitIndexFromWordTimes`, snapped to the largest word gap). It still lost. That is an
answer, not an open question, so the flag, `MIN_SPLIT_FRACTION`, `turnBoundaryInside`,
the `SpeakerAssignment.split` field and the overlay's `cutAtFraction`/`expandLines`
were deleted - about 200 lines. Nothing measurable moved: `split` was never serialized into
an export, so no score depends on it.

Note the shape of it. The same idea - cut a finished ASR row in two - has now been
reverted twice, on two independent signals (pyannote turn boundaries, then TalTech's
change detector). When two different signals fail the same way, the signal is not what
is wrong. What works, when anything does, is ending the row at the change *before it
is emitted*, which is the segmenter's job, not diarization's.

The history is in `git log` (`ea4ea55` added it, `22a2a0f` switched it off) and the
word-time version is on `scd-speaker-change`. The live ECAPA change-scan split
(`speaker.worker.ts` -> `attribution.secondPart`) is a different mechanism and is
untouched.

## How the reference pipeline actually uses this model

Read on 2026-07-30, after the guesswork above ran out. Two things were verified and
one was learned; the learned one is the reason our segmentation is coarse.

**`SEG_POWERSET` is correct.** From `pyannote/audio/utils/powerset.py`: for
`num_classes=3, max_set_size=2` the classes are `{}, {0}, {1}, {2}, {0,1}, {0,2},
{1,2}` - exactly our constant. This was the last remaining candidate that would have
been a bug rather than a limit, so it is now closed.

**Marginals are pyannote's own path, not a deviation.** `Powerset.to_multilabel`:

```python
if soft:
    powerset_probs = torch.exp(powerset)                       # marginals
else:
    powerset_probs = one_hot(argmax(powerset), num_classes)    # what we used to do
return torch.matmul(powerset_probs, self.mapping)
```

The model ends in LogSoftmax, so its output is log probabilities; `softmax` over them
recovers the probabilities exactly (`softmax(log p) == p`), which is what the worker
computes.

**The difference that matters: 90% overlap, and no aggregation.**

```python
self._segmentation = Inference(
    model,
    duration=segmentation_duration,
    step=self.segmentation_step * segmentation_duration,   # 0.1 -> 1 s step on a 10 s window
    skip_aggregation=True,
)
```

The reference runs the model with a **1 s step over a 10 s window** and explicitly
**does not average** the overlapping predictions. Instead each chunk keeps its own
arbitrary local speakers, one embedding is computed per (chunk, local speaker), those
are clustered **globally**, and only then are the labels mapped back onto frames -
where the overlapping chunks vote in the *global* label space. There is no
permutation problem at that point because clustering has already settled identity.
The pipeline confirms this by having no permutation-alignment step at all: it relies
on the clustering.

So the fineness does not come from a sharper posterior. It comes from every frame
having ~10 independent coarse views that get reconciled after identity is known. We
give every frame **one** view, which is why our spans average 2.4 s where the true
turn structure is nearer 1.2 s.

This also explains why the sliding-window-with-averaging experiment failed: averaging
is not what the reference does, and it is explicitly disabled there.

**What a real fix looks like**: overlapping chunks, one embedding per (chunk, local
speaker), global clustering, then per-frame voting in global label space. Overlap
multiplies both segmentation and embedding cost, so in a browser this wants a modest
step (50%, i.e. 5 s, as a starting point) and a measurement, not the reference's 10x.

**Ideas from `diart`** (streaming pyannote: rolling buffer every 500 ms,
incremental clustering, latency tunable 500 ms - 5 s) now copied into the browser
baseline:

- **Rolling 5 s / 0.5 s windows**: offscreen submits DIART-style rolling context
  while capture is running. If the worker falls behind, it receives a longer
  buffer and slides through it at 0.5 s, so speaker audio is not dropped.
- **Cannot-link constraints** taken from the segmentation: if the model says two
  local speakers are simultaneously active in a window, clustering must never
  merge them.
- **Overlap-aware pooling**: embeddings prefer frames where the segmentation sees
  the local speaker alone. Overlapped frames are kept as fallback only when there
  is not enough clean speech for a stable ECAPA vector. Clean and fallback
  embeddings now use the same fbank-level concat + one-CMN path, so they differ
  only by frame selection. `embedSec` gates centroid updates, but the centroid
  weight is `committedSec` so rolling-window context does not square-weight long
  turns.

The remaining difference from stock `diart` is clustering: the worker reclusters
the retained speaker pool on each rolling/final pass instead of using DIART's
incremental online clustering object.

2026-07-30 update: the rolling path now uses a small DIART-style online speaker
registry before relabeling transcript lines. `DIART_DELTA_NEW = 0.55` opens a new
speaker only when the nearest centroid is far enough away, while
`DIART_RHO_UPDATE = 0.35` and `DIART_MIN_UPDATE_SECONDS = 0.7` stop short or
overlapped runs from dragging a stable centroid around. This is meant to address
Kuldvillak-style short answers where forced speaker count otherwise collapses most
uncertain turns into the host.

Sources: [powerset.py](https://github.com/pyannote/pyannote-audio/blob/develop/src/pyannote/audio/utils/powerset.py),
[speaker_diarization.py](https://github.com/pyannote/pyannote-audio/blob/develop/src/pyannote/audio/pipelines/speaker_diarization.py),
[segmentation-3.0 model card](https://huggingface.co/pyannote/segmentation-3.0),
[diart](https://github.com/juanmc2005/diart).

## Note: embedder selection

**Embedder selection.** Three embedders have been measured through the same
interface (80-dim fbank in, cosine out):

| embedder                | Päevakaja purity / coverage | Kuldvillak line-level error band |
| ----------------------- | --------------------------: | -------------------------------: |
| WeSpeaker ECAPA-TDNN512 |               98.5% / 97.9% |                           54-70% |
| CAM++ en_voxceleb       |               46.5% / 87.6% |                           40-57% |
| CAM++ zh-cn common      |               94.9% / 89.7% |                              67% |

CAM++/en was the only one that materially improved the quiz-show case, but it
collapsed broadcast-news quality. ECAPA is therefore the default. The alternative
download script remains for comparison runs, but thresholds must be treated as
embedder-specific unless they are derived from the recording itself.

## Overlapping speech: decoded by the segmenter, unused

> **Partly done on 2026-08-23.** Option 2 was answered by demotion, not by skipping the
> embedding. A run with too few clean frames, less than half of it clean
> (`BLEND_MIN_CLEAN_RATIO` 0.5), is marked as a blend. At Stop a blend may join a cluster it is
> near but cannot form one, and it is kept out of stored voice prints. Overlap is still not
> shown to the user, and its share of speech across the 30 episodes has not been counted.

pyannote's powerset has seven classes and three of them ARE overlap (`[0,1]`, `[0,2]`,
`[1,2]`). We decode marginals rather than argmax, so `active[speaker][frame]` is already
true for two speakers at once, and `simultaneousPairs()` already reads it - to build the
`cannotLink` constraints. The information exists, is decoded, and is load-bearing. It is
simply never called overlap.

Three separate things could be done with it, and they are not the same size:

1. **Show it.** Carry "two local speakers were active here" through to the turn and mark
   the line. Plumbing and one field.
2. **Stop embedding it.** `collectLocalSpans` runs per local speaker, so an overlapped
   region produces a span for BOTH of them - from the same mixed audio. Two embeddings,
   each of two voices. That is not only a missed second speaker, it is a contaminated
   vector on both sides, and it reaches stored prints when it lands inside a long run.
   Suspected to be the best value here, ahead of showing anything.
3. **Two texts for one moment.** This is the wall. The ASR is one stream; overlapping
   speech in one channel comes out as one line. Attributing words to two speakers at once
   needs target-speaker ASR or source separation - another model in a package that already
   carries 160 MB. Not the next step for this extension.

**Size the prize before building any of it.** The reference annotation is RTTM-derived, so
overlapping segments should be in it. Counting what share of speech across the 30 episodes
is overlapped decides whether (1) and (2) are worth a day: at 1% they are cosmetic, at 6%
(2) is real. Nothing here has counted it.

# Part 6: The final clustering at Stop

## `CLUSTER_MERGE_SIM` 0.5 -> 0.6

Raised 2026-07-28 on the 13-episode diagnostic. At 0.5 the run produced 149
clusters against 171 annotated speakers - under-clustering - and the error split
confirmed why: 16.3% of scored speech was lost to **merging distinct people into
one cluster** against only 5.6% lost to splitting one person across clusters.

The brief-cluster absorption path was ruled out as the cause: only 3 of 171
reference speakers fall under `OFFLINE_MIN_SPEAKER_SECONDS` (7.4 s out of
10 780 s), and the median speaker gets 44 s.

After switching rolling diarization to DIART-style 5 s / 0.5 s commit strips,
Kuldvillak-style short dialogue exposed the opposite failure mode: many 1-4 s
phantom speakers. The cleanup pass is therefore stricter for auto mode:
`OFFLINE_MIN_SPEAKER_SECONDS = 1.2`, `SMALL_CLUSTER_MERGE_SIM = 0.36`, and
micro-clusters under `MICRO_CLUSTER_SECONDS = 0.4` can fold at
`MICRO_CLUSTER_MERGE_SIM = 0.24`. The online DIART phantom merge uses the same
real-second scale: `ONLINE_PHANTOM_MAX_SECONDS = 1.2` and
`ONLINE_PHANTOM_TARGET_MIN_SECONDS = 4`.

2026-07-30 correction: these thresholds used to be much larger because cluster
weight was accidentally the sum of repeated embedding-context lengths rather than
fresh speech time. Once weights moved to `committedSec` - real, non-overlapping
speech seconds - `6` seconds started meaning six actual seconds instead of roughly
well under one. The current values deliberately restore the original intent:
absorb only tiny phantom clusters, not real short speakers. Absorption still
prefers established/largest clusters, so it is a phantom cleanup pass rather than
a generic forced speaker count.

Confirmed by a paired re-run on `nr-15938` - same audio, threshold the only
change - which moved overlap accuracy 51.2% -> 69.8% and cluster count 6 -> 15
against 14 annotated speakers. Note that overlap accuracy equals purity and so
makes over-clustering free; the balanced figure moved less, 0.651 -> 0.688.

## Note: cannot-link trade-off

**Cannot-link trade-off.** Cannot-link pairs come from simultaneous local speakers
inside a pyannote window. They prevent impossible merges, but they can make the
transcript look more fragmented:

| cannot-link | purity | coverage | clusters | one-line glitches | excess switches |
| ----------- | -----: | -------: | -------: | ----------------: | --------------: |
| on          |  95.7% |    92.6% |       20 |                 4 |              +9 |
| off         |  93.0% |    92.2% |       16 |                 0 |              -1 |

The constraint stays enabled because mixed clusters are harder for a user to fix
than split clusters, even when the split version looks noisier.

## Note: stop path

**Stop path.** The DIART registry remains useful for rolling assignment, but Stop
uses average linkage when the pool is below `MAX_LINKAGE_SEGMENTS`. On the
Päevakaja comparison run:

> **Superseded 2026-08-08/09.** Stop is HDBSCAN now, and `MAX_LINKAGE_SEGMENTS` is
> gone - once every final pass sealed a checkpoint, that cap guarded a branch that
> could not be reached. The numbers below are still the linkage-vs-registry
> comparison; they are no longer a description of what runs.

| Stop path | purity | coverage | clusters | splits | glitches | churn |  time |
| --------- | -----: | -------: | -------: | -----: | -------: | ----: | ----: |
| linkage   |  97.4% |    94.8% |       19 |     11 |        1 |    +4 | 7-9 s |
| registry  |  97.3% |    90.7% |       23 |     15 |        8 |   +16 | 0.0 s |

The registry fallback exists for long recordings where the cubic pass would hit
the offline timeout and return no relabels.

## Note: checkpoint clustering

> **Removed on 2026-08-25**, see "Checkpoint clustering, removed".

**Checkpoint clustering.** Average-linkage Stop clustering is cubic in the pooled
segment count. Measured on the same machine:

| pooled segments | Stop pass |
| --------------: | --------: |
|             731 |     0.4 s |
|            1192 |     1.8 s |
|            1975 |     9.0 s |
|            2455 |    14.0 s |

Checkpointing seals bounded chunks during capture and leaves only centroid
identity matching for Stop. It changes the failure mode: what a checkpoint merges
cannot be split later, so the chunk-level pass stays in auto mode and user-pinned
speaker count is applied only in the final identity pass.

`CHECKPOINT_SEGMENTS = 1000` is a cost-quality compromise. The 600-segment version
scored 95.2/93.1 on the single episode with a usable whole-pool comparison, while
whole-pool clustering scored 95.7/93.9; that difference is inside the run-to-run
spread measured on repeated captures. Larger chunks give the chunk pass more
pairwise evidence, but fewer centroids for the identity pass.

## HDBSCAN replaces average linkage at Stop (2026-08-08)

> **The `nr-22088` figures below are superseded.** They were the reason this chapter
> exists, and on 2026-08-28 the same recording measured 7.0% DER without a collar and 4.4%
> with one - against 26.8% and 24.0% for the 2026-08-03 build. The comparison here between
> average linkage and HDBSCAN still holds; the absolute numbers no longer describe the
> system. See "`nr-22088`, the worst episode, remeasured".

Average linkage decides one merge at a time and never reconsiders. Whichever pair is
closest goes first, and every later decision inherits that choice - so an input that
differs by a handful of segments takes a different path through the tree.

Measured, not argued. The same episode captured twice, identical audio, 2702 against
2706 segments:

|                 | run 1 | run 2 |
| --------------- | ----- | ----- |
| average linkage | 2.6%  | 6.0%  |
| HDBSCAN         | 2.0%  | 2.6%  |

Four captures of `nr-22088` gave 4.0%, 9.3%, 11.9% and 13.8% under average linkage
and 6.1-6.4% under HDBSCAN. The spread is the point: a user gets one run, and under
the old clusterer which run they got mattered more than anything about the audio.

Across ten pools HDBSCAN costs about a point of median (4.9% against 4.0%) and halves
the worst episode (6.6% against 13.8%). That trade was taken deliberately: a tool
whose answer swings by ten points on the same recording cannot be trusted, and a
median is not what anyone experiences.

### Three alternatives that measured out worse

**Clustering the whole pool with average linkage instead of chunks.** The final pass
seals a checkpoint and then asks whether any checkpoints exist, so the answer is
always yes and the whole-pool path never runs. That reads like a bug and was "fixed"
as one. Replayed on a fixed pool: 19.2% turn-level DER whole-pool against 15.7%
chunked. Reverted. Chunking appears to act as a brake on chaining.

**Changing the checkpoint size.** Flat from 400 to 2000 segments - median 12.4% to
17.2%, spread ~3 points at every size. `CHECKPOINT_SEGMENTS` is not a lever.

**Spectral clustering with an eigengap speaker count.** Stable - 1.3 points across
four pools - and wrong at every count tried: 16-17% with the eigengap's k=10, and
worse the higher k was forced (29% at 20, 44% at 30). k-means partitions space into
comparable pieces, and this material has one voice speaking five times as much as
any other, so forcing more clusters splits real speakers rather than shedding
fragments. Leaf extraction fails the same way for the same reason: 48% median
against excess-of-mass's 4.7%.

Note what this refutes. "Over-clustering is nearly free" holds for average linkage,
where the extra clusters are fragments too small to win a transcript line - one run
produced 31 clusters of which only 19 reached the transcript. It does not transfer to
methods that cut genuine speakers into parts.

### The parameters, and what they mean in seconds

`min_samples` decides the outcome; `min_cluster_size` barely moves anything once it is
fixed (6, 10 and 15 gave identical results on `nr-21013`). Across ten pools:

```
            ms8    ms10   ms12   ms15   ms18   ms22
median      8.8    5.0    4.9    4.9    4.9    5.2
worst      15.9    8.5    6.6   10.1   10.4   10.1
```

8 is a catastrophe, 10 to 18 a flat plateau, and 12 sits in its middle with the best
worst-episode. At ~0.49 s of committed speech per segment, 12 is about six seconds -
roughly the shortest stretch a voice can be judged from, which is a better reason to
believe it than the plateau alone.

### The bug that thirty episodes could not find

The first non-Päevakaja recording tried - a YouTube interview, two women, one speaking
about six times as much as the other - came back with every segment marked noise and
the entire transcript on one speaker.

Excess-of-mass selects a cluster when its stability exceeds its children's combined.
The root contains everything, and with one dominant voice its stability can win. The
implementation let the root compete, and then removed it afterwards as the reference
does - so when the root won it first deselected every real cluster and was then
deleted itself, leaving nothing. In the reference implementation the root never
competes; it is excluded before the comparison, not after.

Nine pools from thirty Päevakaja episodes never triggered it, because no Päevakaja
episode has a voice dominant enough for the root to win. Thirty recordings of one
format found less than one recording of another. That is worth more than the fix:
the DER figures in the README describe one radio format, and the difference between
formats here was not a few points, it was "works" against "everything in one
cluster".

### How this was measured without re-recording anything

`EXPORT_DIARIZATION_EMBEDDINGS` in `speaker/constants.ts` writes the embedding pool
into the export. With it on, one capture yields a file that every clustering variant
can be replayed against offline, deterministically, in seconds - four ideas tested and
three refuted within hours, where each would otherwise have cost an hour of
real-time listening. The scripts live in `experiments/paevakaja_30_validation/` - `scripts/`
for the ones still run, `probes/` for the ones whose answer is now a constant - and the
recorded pools in `out/pools/`. Both directories carry a README indexing what is in them. The implementation is verified against
scikit-learn's HDBSCAN on those pools; six match to the decimal, four differ by at
most 1.3 points of DER, and that residual is still unexplained.

## A pinned count goes to k-means (2026-08-25)

Raising the cap left the two agglomerative routes serving one case: the user has told the
panel how many speakers there are. Neither had ever been measured at that job. Both fail it,
and they fail it the same way, which is the finding.

`probes/kmeans_pinned.mjs`, thirty annotated pools, k taken from the annotation so every arm
is handed the true answer and the only question is what it does with it. Purity punishes
putting two people in one cluster; coverage punishes spreading one person over several. They
are never summarised into one score, because either can be bought with the other and this
project has a stated preference between them.

| arm                       | purity    | coverage | s/pool  | cannot-link broken |
| ------------------------- | --------- | -------- | ------- | ------------------ |
| checkpoint path           | 80.4%     | 95.8%    | 2.1     | 162 of 610         |
| whole-pool linkage        | 71.0%     | 95.7%    | 15.4    | 0 of 610           |
| k-means                   | 96.2%     | 93.6%    | 0.9     | 421 of 610         |
| **k-means + cannot-link** | **95.6%** | 92.6%    | **0.9** | **0 of 610**       |

### The two are fighting each other

Giving the checkpoint path its constraints made it WORSE - 85.9% purity without them, 80.4%
with. Linkage lost eleven points the same way, 81.9% to 71.0%. That is not a tuning miss.
A pinned k and cannot-link pull in opposite directions inside a merge loop: the constraints
force extra clusters, the pinned count forces the loop to keep merging until exactly k
remain, and the last merges get made whether or not they are right. The better the
constraints work, the more bad merges they cause at the end.

k-means has no merge loop to squeeze. A segment takes the best centroid it is allowed to
take, so the constraint costs 0.6 points of purity instead of eleven - and it is the first
implementation that actually holds every pair. The checkpoint path breaks 162 of 610 even
with its constraints in hand, because segments split across chunks rejoin at the centroid
level where the constraint has no pair to attach to.

### Small k is where it matters, and where it is worst

A pinned count is a manual choice. People make it when they know the studio holds two or
three. The corpus runs k = 10-28, so the small-k pools were built the way the solo pools
were: real embeddings, restricted to the two or three most-talkative annotated people.

| arm                   | k=2 purity | k=3 purity |
| --------------------- | ---------- | ---------- |
| whole-pool linkage    | 73.2%      | 73.4%      |
| k-means + cannot-link | 99.1%      | 98.8%      |

Asked for two speakers, linkage returns two clusters with a quarter of the speech in the
wrong one. The checkpoint path scores 99.8% on the same pools and it is not a win: those
pools are 565-918 segments, so they are ONE checkpoint, and `groupByCheckpoints()` never
applies a pinned count to a single checkpoint. It answered 4.6 clusters to a request for 2.
Pure, and not what was asked - the number measures that bug, which is why linkage stands in
for a bug-free checkpoint path here. With one chunk they are the same computation.

### What shipped

`USE_KMEANS_WHEN_PINNED`, `src/workers/speaker/kmeans.ts`. Spherical k-means weighted by
speech, k-means++ seeding, best of five restarts, fixed seed so re-diarizing the same pool
with the same count returns the same grouping - the panel offers exactly that. Constraints
are COP-k-means: assign in order, skip a centroid holding a forbidden partner, and take the
best one anyway if all are forbidden, because a pinned count has to return an answer.

It is linear in the pool, so `HDBSCAN_MAX_SEGMENTS` does not apply to this path. The
checkpoint path stays for what has no k: an unpinned pool over the cap, and the zero-cluster
fallback. Rolling passes are untouched - the count only reaches a grouping the user can see
at Stop.

### What this does not say

The small-k pools are built by deleting every other speaker, so they have no jingles, no
phone-ins, no music. And neither arm has a noise class - `clusterSegmentsToGroups` assigns
every segment and so does k-means, so junk lands on somebody either way. Only 1.6% of speech
in this corpus has no annotated owner and none at all in the small-k pools, so where the junk
goes is measured on almost nothing: contamination of real clusters came out at 0.8% against
0.9%, a difference too small to read. Material with real non-speech would settle it, and this
corpus is thirty studio-quality broadcast news episodes.

## Note: final outlier cleanup

**Final outlier cleanup.** After the Stop clustering has produced final groups,
`cleanupFinalAssignments` makes one conservative repair pass over obvious
one-segment mistakes. A segment can move only when the target group is established
(`FINAL_CLEANUP_MIN_TARGET_SECONDS`), the target similarity is high
(`FINAL_CLEANUP_MIN_BEST_SIM`), the margin over the segment's own group is large
(`FINAL_CLEANUP_MIN_MARGIN`), and the own-group similarity is weak
(`FINAL_CLEANUP_MAX_OWN_SIM`). Cannot-link constraints still apply. This is not a
low-confidence smoothing pass; it deliberately leaves ambiguous speaker changes
alone.

Two corrections on 2026-08-25. It does **not** run after every Stop clustering: HDBSCAN and
the registry both return before it, so it reaches only k-means for a pinned count and the
online-label last resort. That is history rather than design - it was written when average
linkage was the Stop path - and whether HDBSCAN's answer would gain from it is unmeasured.
And it could **empty a cluster**: the per-pass group snapshot does not shrink as segments
move, so both members of a two-member cluster could leave inside one pass, the second still
reading the pass-start count of two. A live count now prevents it, which is what makes a
pinned speaker count a promise rather than an upper bound. It lives in
`src/workers/speaker/final-cleanup.ts` with its own tests.

## Checkpoint clustering, removed (2026-08-25)

Sealing chunks during capture was the last thing in the pipeline doing work mid-recording.
Moving the pinned count to k-means left it with almost nothing to serve, so it was worth
asking what it still cost and what it still bought.

### Who was still reading a checkpoint

Nobody, on a normal recording. Rolling passes cannot: `globalCluster` means "no rows
locked", true only for the first ~30 seconds, and the first checkpoint seals at 1000
segments - the two conditions cannot both hold. The Stop pass takes HDBSCAN. Over the cap
`USE_REGISTRY_ABOVE_CAP` gives the registry first refusal. A pinned count goes to k-means.
What was left was one corner: unpinned, HDBSCAN gave up, and the registry did not save it
either.

Against that, every capture sealed a chunk every 1000 segments at ~0.2 s each, and on a
normal recording every one of them was thrown away unread. The justification on record -
chunk-then-rejoin beating whole-pool linkage, 15.7% against 19.2% turn-level DER - was
measured when LINKAGE was the Stop path. The other justification, bounding memory, was
already known to be false: `sealCheckpoint()` never freed a segment.

### What the corner falls through to

The online registry's own labels, which is what `groupByCheckpoints() ?? groupDiartAssignments()`
already said. `probes/checkpoint_removal.mjs`, thirty pools, no pinned count. The pools do
not carry the online labels - the dump has no `onlineSpeaker` field - so the registry was
replayed over the pooled segments in time order: the same code, the same segments, the same
order, but blind to the rolling cadence that shapes its state during a real capture. Close,
not identical.

| arm                          | \|found - truth\| | purity | coverage | s/pool |
| ---------------------------- | ----------------- | ------ | -------- | ------ |
| HDBSCAN (what actually runs) | 0.8               | 96.8%  | 98.0%    | 2.3    |
| checkpoint path (removed)    | 6.9               | 97.3%  | 95.6%    | 2.0    |
| registry (the fallback)      | 1.1               | 96.9%  | 96.1%    | 0.4    |

**The fallback is better than the thing it replaces.** The checkpoint path is 6.9 speakers
off the truth where the registry is 1.1; its 0.4-point purity lead is what over-splitting
always buys, more clusters each individually cleaner. It loses on count, loses on coverage,
and is five times slower. Deleting it improves that corner rather than degrading it.

### And it closes the k-selection question

HDBSCAN with no count reads 96.8% purity and 98.0% coverage. k-means handed the TRUE count
from the annotation reads 96.2% and 93.6%. No method of choosing k - elbow, silhouette, gap
- can beat the k the annotation supplies, so none of them can beat what is already running.
The earlier eigengap refutation said the same thing for the same reason: k-means partitions
space into comparable pieces, and this material has one voice speaking five times as much as
any other.

### What went

`sealCheckpoint()`, `groupByCheckpoints()`, `maybeSealCheckpoint()`, `mergeBarFor()`, the
`Checkpoint` type, three module-level variables, `CHECKPOINT_SEGMENTS`,
`USE_CHECKPOINT_CLUSTERING`, and the `sealing` flag on `CHECKPOINT_STATE`. Roughly 200 lines
in the worker and touches in four files.

The panel chip stayed. It reads "tuvastatud, klasterdamata: N" and now only ever climbs,
which is what it should have looked like all along: nothing is clustered until the recording
ends. `CheckpointDiagnostics`, `IdentityPassDiagnostics` and the `checkpoint` path value stay
in the message types so pools dumped before this date still replay the pass that produced
them - losing that once cost a day, see 2026-08-20.

## The segment ceiling: project, do not subsample (2026-08-09)

HDBSCAN capped the pool at 5000 segments, about 45 minutes, and sent anything longer down
the checkpoint path. The cap became 20000 - roughly three hours, and 25000 since
2026-08-25 - and the clustering above
5000 runs in a 24-dimensional projection of the embeddings. Same algorithm, same segments,
one code path.

### What the ceiling actually was

Timed with the shipped `hdbscan()`, lifted out of `hdbscan.ts` and run in Node over
concatenated pools. Concatenation is honest for timing and only for timing - an O(n^2)
kernel does not care what the vectors mean.

| segments | ~duration | time      |
| -------- | --------- | --------- |
| 5 000    | 45 min    | 11.6 s    |
| 10 000   | 90 min    | 46.7 s    |
| 15 000   | 2.2 h     | 105.4 s   |
| 20 000   | 3 h       | 190-234 s |

Clean n^2. Against the 60 s the offscreen then allowed, the honest cap was about 10000,
not 5000 - but not the two hours a film needs either.

That 60 s is no longer a deadline. The pass now reports progress and the offscreen watches
for it going *silent* rather than for it taking too long, so a slower machine finishes
instead of failing; the number below is the interactive target the cap is chosen against,
not a point at which anything is cut off.

### Three things that did not work

**Subsampling the pool.** Cluster a uniform sample, assign the rest by nearest neighbour.
Median cost was tolerable (+0.2 points at half the segments, +3.7 at a quarter) and the
spread was not: **2.3 to 6.8 points between draws of the same recording**. `nr-22088`
ranged 4.2% to 11.1% on one pool at one rate. That is precisely the instability average
linkage was replaced for, arriving through a new door.

Determinism does not rescue it. Systematic sampling - every k-th segment, so the same
recording always yields the same subsample - lands on the *median* of the random draws.
The user then gets one arbitrary point of a 7-point distribution, reproducibly. Repeatable
is not reliable.

The diagnosis is what made the rest of the decision. At a quarter of the segments,
**34 speakers disappeared across ten pools, median 19 s of reference speech each**, against
107 kept with a median of 78 s. Every loss was a short speaker. It is a mass problem:
`min_cluster_size` is 10 and a 20-second speaker has about 40 segments, so a quarter of
them is exactly the threshold. Geometry was never the issue - intrinsic dimension is 3.3,
so subsampling to a quarter inflates k-NN distances by only 1.53x.

Assignment method did not matter either: k-NN voting and nearest-centroid landed within
0.3 points of each other. The loss is in clustering the sample, not in placing the rest.

**A blocked, flat-array rewrite of both quadratic phases.** Identical output, verified on
core distances and MST weight sum. 0.72x to 1.13x - noise. V8 handles the subarray access
fine and the 192-wide inner loop dominates. Layout is not the problem.

**Spatial indices.** The intrinsic dimension of 3.3 suggested a ball tree would prune. It
does not: sklearn's `ball_tree` and `kd_tree` are *slower* than brute force at every size
(23.1 s against 9.2 s at 10000) and still scale as n^2. The tree is built in the ambient
192 dimensions, where the triangle inequality prunes nothing; a 3.3-dimensional manifold
curled up in 192 is invisible to it.

### What worked: fewer dimensions, not fewer points

The cost is O(n^2 * d). Subsampling attacks `n` and destroys mass. Projection attacks `d`
and destroys nothing that was measured to carry information.

Fitted per recording on its own pool - no shipped basis, nothing fitted to a corpus the
user's audio may not resemble, deterministic given the pool. No whitening: scaling quiet
directions up to match loud ones is the opposite of the intent. Re-normalised to unit
length after, because the distance is cosine.

Ten pools, line-level DER at a 0.25 s collar, per-recording basis:

| d      | median    | worst     | speakers lost vs d=192 | 20000 segments |
| ------ | --------- | --------- | ---------------------- | -------------- |
| 16     | +0.0p     | -3.1p     | -                      | -              |
| **24** | **+0.0p** | **+0.6p** | **1** (a 3 s clip)     | **32.6 s**     |
| 32     | +0.0p     | +0.7p     | 2                      | 57.0 s         |
| 48     | +0.1p     | +1.8p     | 2                      | -              |
| 64     | +0.1p     | +1.2p     | 2                      | -              |

Against subsampling's 34 lost speakers. On three pools the projection *found* a speaker
the full-dimensional pass had missed.

A global basis fitted across all pools was measurably worse: seven of nine widths had a
pool moving more than 3 points, all of them `nr-22088_r1758` swinging 4.9% to 8.3%. With a
per-recording basis that failure disappears entirely.

24 rather than 32: quality is indistinguishable (0.1 points, one speaker), the time is not
(32.6 s against 57.0 s at 20000, confirmed on two runs). And on the one non-Päevakaja pool
- a YouTube interview, two women, one speaking about six times as much - d=24 and d=64
both return the correct 2 speakers while **d=32 splits one of them into 3**. That is the
only out-of-genre evidence available and it agrees with 24, which matters because the rest
of this table is ten Päevakaja pools and picking the argmin of it would be fitting.

### The fit is cheap, and the first version of it was silently wrong

There is no LAPACK in a worker. The fit is a 192x192 covariance - the only term that
scales with the pool - then orthogonal iteration for the leading 24 eigenvectors of a
matrix whose size does not depend on n at all.

| n      | covariance | eigenvectors | projection | total  | vs clustering |
| ------ | ---------- | ------------ | ---------- | ------ | ------------- |
| 5 000  | 0.15 s     | 0.09 s       | 0.04 s     | 0.28 s | +13%          |
| 20 000 | 0.55 s     | 0.91 s       | 0.15 s     | 1.61 s | +5%           |

The first attempt used a fixed 50 iterations and produced a subspace **47 degrees** from
the true one, with pairwise distances off by up to 0.163. It clustered 5000 segments into
22 groups - exactly what the correct basis gives. A cluster count is not a check.

The cause is in the data: the eigenvalues either side of the cut are 11.655 and 11.488, a
ratio of 0.9856, and orthogonal iteration converges at exactly that ratio per step. Fifty
steps move almost nothing. About 1100 reach machine precision (subspace distance 9.2e-10,
principal angles 0.00 degrees against numpy).

Oversampling does not help - k=32 and k=48 give bit-identical subspaces to k=24 at the
same iteration count, just slower. The bottleneck is the eigenvalue gap at the cut, which
more components do not change.

So the implementation iterates to a tolerance rather than a count, measuring the chordal
distance between successive subspaces (`sqrt(k - ||A B^T||_F^2)`, invariant to how the
basis is oriented inside the subspace - tracking individual columns would stall exactly
where the eigenvalues are nearly equal). On the ten pools it converges in 220 to 720
iterations against a cap of 3000. **A pool that does not converge is not clustered in the
projection at all** - `projectByPca` returns undefined and the caller falls back.

### Verified on the shipped code

`projectByPca` and `hdbscan` bundled from `src/` and run over the saved pools, labels
scored against the same reference:

- **9 of 10 pools identical** to the offline experiment, one 0.7 points better (the worker
  weights noise-folding centroids by committed seconds; the experiment did not).
- Against the full 192 dimensions: median +0.0 points, **worst degradation +0.4 points**,
  three pools better by 1.1 to 2.7.
- PCA converged on every pool, 220-720 iterations, 0.44-2.02 s.

## The projection was never measured where it is used (2026-08-24)

The previous chapter chose a 24-dimensional projection above 5000 segments and measured it as
neutral. Every pool it was measured on was **under** that threshold - long recordings were
stood in for by concatenating short ones. So the decision "project above 5000" was validated
entirely on material the shipped pass never projects.

The first real pool above the line arrived on 2026-08-24: a 25-minute lecture recorded on a
laptop microphone over a poor connection, 6221 segments, one person holding 86% of the lines.

| space                        | clusters | noise |
| ---------------------------- | -------- | ----- |
| 192 dimensions               | 3        | 6%    |
| 24 dimensions (what shipped) | 42       | 80%   |

Against the thirty annotated pools - all under the threshold, none of them ever projected in
production - the same projection is harmless: mean `|clusters - truth|` moves by **+0.20**
and mean purity from **96.8% to 97.9%**. Noise generally falls when projecting, not rises.

**The projection is harmless on everything it is not used for and ruinous on the only thing
it is used for.**

### What is not explained

One data point does not explain itself, and this one does not. The obvious story - a solo
recording has no speaker-identity direction for PCA to keep, so the top components describe
channel and phonetics instead - fails on its own evidence: `youtube-WKtzSo6K9s4` is the most
solo-like pool in the corpus (whole-pool coherence 0.767, the highest measured) at 3025
segments, and it projects cleanly to the same 2 clusters in both spaces. Neither size alone
nor a single voice alone accounts for it.

What is left is the combination with poor audio, and one recording cannot establish that.

### What was done, twice

First, on 2026-08-24, `PCA_HDBSCAN_MIN_SEGMENTS` moved from 5000 to 15000 - about two and a
quarter hours - on the reasoning that a wait is visible and a wrong answer is not.

Then a second recording above the line arrived, and the projection was switched **off
entirely** (`USE_PCA_PROJECTION = false`, 2026-08-25). A 2 h 48 min podcast, 17245 segments:

| recording               | 192 dims                 | 24 dims                    |
| ----------------------- | ------------------------ | -------------------------- |
| lecture, 6221 segments  | 3 clusters, 6% noise     | 42 clusters, 80% noise     |
| podcast, 17245 segments | **2 clusters, 0% noise** | **21 clusters, 80% noise** |

Two clusters and no noise at all for a two-hour conversation is almost certainly its two
hosts, and it is the cleanest answer any pool in this project has produced. The same
material projected is 21 clusters.

**Both recordings above the threshold are catastrophic, and they are the only two that
exist.** Thirty pools below it are neutral, and the projection is never used there.

### The likely reason, and what would confirm it

PCA keeps the directions of greatest variance. With FEW speakers the between-speaker
difference is a small part of the total, so the top components describe channel, prosody and
phonetics - what varies WITHIN one person. Broadcast news with 10-28 speakers is the opposite
case, and that is the whole corpus, which is why it never showed.

Unproven. `youtube-WKtzSo6K9s4` is near-solo at 3025 segments and projects cleanly to the
same 2 clusters, so size is involved as well and the story is not just speaker count. What
would settle it is a LONG recording with MANY speakers: if the projection is healthy there,
the gate should be on speaker count rather than segment count.

### What it costs to stop

| segments | ~duration | HDBSCAN at 192 dims                                     |
| -------- | --------- | ------------------------------------------------------- |
| 5 000    | 45 min    | 11 s                                                    |
| 15 000   | 2.2 h     | 105 s                                                   |
| 17 245   | 2.8 h     | 140 s (measured on the podcast, against 23 s projected) |
| 20 000   | 3 h       | 190-234 s                                               |

Three minutes on a three-hour recording, with a progress bar moving throughout, was
accepted as reasonable, for this reason: a speaker split into twenty clusters is
invisible when the store knows their name and is twenty rows to sort out when it does not.

That 234 s is now the interactive target `HDBSCAN_MAX_SEGMENTS` is chosen against - the cap
was picked in 2026-08-09 against the projected 33 s, on an assumption that no longer holds.

Two side effects. The regression replay never projected, so it had been claiming to replay
the shipped decision while diverging from it above the threshold; with the projection off
they agree everywhere. And `hdbscan-solo-rescue` reads coherence from the original
embeddings, so it was answering correctly regardless - on the podcast it read 0.715 and
declined, which is right, because that pool really does hold more than one voice.

### Above the old cap (2026-08-25)

The cap had never been measured from above, so it was not known whether 20000 was a wall or
just a line. It is a line. HDBSCAN allocates only `Float64Array(n)`, `Float64Array(k)` and
`Array(n)` - never an n x n matrix, unlike average linkage - so memory grows linearly and
nothing above the cap fails. It only takes longer.

Measured with `probes/time_hdbscan.mjs --sizes 25000,30000` over the 33-pool corpus
(81021 segments concatenated), full 192 dimensions:

| segments | ~duration | time    | predicted by n^2 |
| -------- | --------- | ------- | ---------------- |
| 15 000   | 2.2 h     | 108.8 s |                  |
| 20 000   | 3.0 h     | 189.2 s | baseline         |
| 25 000   | 3.7 h     | 288.0 s | 295.6 s          |
| 30 000   | 4.4 h     | 424.2 s | 425.7 s          |

Within 3% both times, so the curve above this is arithmetic, not an experiment: 40000 is
about 13 minutes, 50000 about 20.

**The cap moved to 25000.** The bar was set at "three minutes is reasonable" when 20000
was the only measured point. 25000 - 4 min 48 s, about 3 h 40 min of recording - was chosen
once the shape above it was known, and 30000 rejected: seven silent minutes after Stop is a
different experience rather than a longer one.

The consequence for the checkpoint path is the point, and it turned out to be the end of it.
The path was documented as the route for "recordings over about three hours"; at 25000 the
material reaching it was mostly gone, and what remained was the pinned speaker count, which
HDBSCAN cannot serve at all. Whether it was even the right answer THERE was unmeasured - the
k-means refutation elsewhere in this file was measured against the unpinned case. "A pinned
count goes to k-means" settles that, and "Checkpoint clustering, removed" takes the path out.

## Half the distances in the core phase were being computed twice (2026-09-20)

`coreDistances()` walked the full n x n square, so every pair was computed once for `i` and
again for `j`. A distance is symmetric; offering it to both endpoints in one triangular pass
halves the arithmetic. The cost is one k-list per point instead of one reused list -
n x `HDBSCAN_MIN_SAMPLES` doubles, 2.4 MB at the 25000 cap, against the n x n matrix this
implementation exists to avoid.

Measured against the committed version on all 14 pools that carry an embedding dump, from
550 to 17 245 segments:

| Pool                   |      n | before   | after    | speedup |
| ---------------------- | -----: | -------: | -------: | ------: |
| paevakaja-19-03-1994   |    550 |   0.16 s |   0.11 s |   1.49x |
| paevakaja-nr-19117     |  1 702 |   1.67 s |   1.10 s |   1.52x |
| nr-22088_r2037         |  2 794 |   4.80 s |   2.80 s |   1.71x |
| youtube-WKtzSo6K9s4    |  3 025 |   5.45 s |   3.31 s |   1.65x |
| lecture-solo-laptop    |  6 221 |  29.26 s |  14.91 s |   1.96x |
| eesti_eso_222          | 17 245 | 181.07 s | 120.35 s |   1.50x |

**Every pool returns identical labels, segment for segment.** That is the whole point of the
change: it is arithmetic, not a different algorithm, so there was nothing to re-validate
against the DER corpus.

### The unrolling that was measured and rejected

A dot product accumulated into four partial sums measured another 1.7x on top, for 3.4x on
the phase and 1.9x on the pass. It is not shipped. Floating-point addition is not
associative, so `s0+s1+s2+s3` is not the same float as one running sum; the core distances
move by about 1e-15, and the MST picks the smallest edge. On `nr-22088_r1758` that was
enough to swap two near-equal edges and return **18 clusters where the square returns 17**.

The way that was found is worth keeping: the probe's own label check, run at sizes built by
repeating the corpus, said "identical" at 2000 and 5000 and was wrong about the shipped
question. Only running both versions over whole real pools showed it. A synthetic size sweep
tests the kernel; it does not test the decision.

Half a second of Stop time is not worth a cluster count that moves. The triangle keeps the
summation order exactly as the square had it.

### What it means for the ceiling

`HDBSCAN_MAX_SEGMENTS` = 25000 was chosen at a measured 288 s - the "three minutes is
reasonable" bar stretched to 4 min 48 s once the shape above it was known. At 1.6x that point is
now about **180 s**, which is inside the original bar rather than over it. The constant is
not changed here: the cap is a decision about how long a person will sit in front of a
progress bar, and moving it is a product decision rather than a measured one.

Probe: `probes/core_distance_symmetry.mjs`.

## `HDBSCAN_MAX_NOISE_FRACTION` 0.2: one speaker is HDBSCAN's blind spot (2026-08-20)

An 85-second Facebook clip of ONE person, outdoors, one room, no cuts, came back as **four
speakers**. Reproduced on a second recording of the same clip as three. Forcing the count to
1 fixed it, which is the workaround, not the answer.

### What it was not

Three explanations were built and knocked down in order, and the order matters because two
of them were guesses, and both were wrong:

- **Not multiple takes.** The first reading was that a "reel" means cut shots with differing
  acoustics. There were none. That was a guess dressed as a diagnosis.
- **Not history-dependence in the clusterer.** The live sequence (auto → forced 1 → auto)
  was replayed offline on the exported pool: identical every time, in any order, with any
  forced count in between. `clusterSegmentsToGroups` is deterministic and carries nothing
  between passes.
- **Not the derived merge bar.** A whole afternoon went into this one. The pool was replayed
  across the legal bar range and the count moves 3 → 5 → 8 between 0.82 and 0.85, which
  looked like the answer. It was not: the Stop-time pass never reaches that code. Line
  `if (final && targetSpeakerCount <= 0 && segments.length <= HDBSCAN_MAX_SEGMENTS)` sends
  the whole pool through `hdbscan()` and returns. The merge bar belongs to the pinned-count
  and rolling paths.

### What it was

Replaying the SHIPPED `hdbscan()` on the exported pools reproduced both exports exactly - 3
clusters and 4 clusters, deterministic. The number that explains it is the one the export
was throwing away:

```
                      segments  clusters  noise
solo clip, run 1           163         4    59   36.2%
solo clip, run 2           159         3    56   35.2%

eleven validation pools    550-3025  2-18        0.0% - 8.5%  (median 5.1%)
```

**A third of the pool went unplaced.** HDBSCAN separates by density and needs a gap between
speakers to find one. Given a single speaker there is no gap, so it carves the one blob into
pieces and declines the rest. And no parameter rescues it - the sweep bottoms out at 2 and
then collapses straight to zero clusters:

```
minSamples       6→3   8→5   10→5   12→3   15→2   20→0 (everything noise)
minClusterSize   5→5   8→3   10→3   15→2   20→2   30→2   40→2
```

This is a property of the method, not a mis-tuning. It went unnoticed because HDBSCAN was
chosen on 2026-08-08 against a validation corpus that is entirely multi-speaker news.

### The gate

> **Superseded on 2026-08-24.** The bar itself still stands and is still 0.2 - the
> calibration argument below is unchanged and still load-bearing, which is why this section
> is kept as written. What happens ABOVE the bar is what changed.
>
> The linkage fallback is gone, and with it the `hdbscan-noise-fallback` path value and
> `HDBSCAN_NOISE_FALLBACK_MAX`. Above the gate the pass now re-clusters nothing: it asks
> whether the WHOLE pool reads as one voice (`buildProfile` coherence against
> `PROFILE_MIN_COHERENCE`) and makes everything one speaker if it does, otherwise HDBSCAN's
> answer stands. See **"The fallback above the gate made it worse (2026-08-24)"** below for
> the measurements and what forced the change.

`HDBSCAN_MAX_NOISE_FRACTION = 0.2`, placed in the measured gap: more than double the worst
normal pool (8.5%), well under the failing case (35%). Above it, HDBSCAN's answer is
discarded and the pool is re-clustered with **average linkage over the whole pool at the
constant bar**, which returns 1 speaker on both solo recordings. Verified end to end: the
next live run reported `"method": "hdbscan-noise-fallback"`, `"noise": 52`,
`"noiseFallbackFrom": 3`, `"clusters": 1`.

Two deliberate choices inside that:

- **The fallback is not "decline and let the next path try."** Returning false sends the
  pass to the checkpoint path, which clusters the same pool with a bar *derived* from it -
  and on this material that bar lands near its 0.85 ceiling and splits the speaker again.
  The fallback has to be the whole pool at the constant bar specifically.
- **Average linkage is not promoted to default.** On the same eleven pools it finds 23-42
  speakers where HDBSCAN finds 14-18. It is behind a gate because it is better only in the
  case the gate detects.

### What the export was leaving out

`noise`, `minClusterSize`, `minSamples`, `checkpoints`, `identityPass` and `mergeSim` were
all computed by the worker and silently dropped by the panel's JSON export, which wrote
`"clusters": 4, "method": "hdbscan"` and nothing else. **A cluster count without the noise
fraction that produced it is not a diagnosis**, and its absence is what made two wrong
theories survive as long as they did. They are all exported now.

### Still unexplained

After forcing 1 and switching back to auto, the count stayed at 1 - but auto goes back
through HDBSCAN, which is deterministic and gave 4 the first time. The gate above makes auto
return 1 anyway, so nothing is visibly broken, but that is a cover, not an explanation.
Whatever carried that state is still there.

### "One speaker" is too broad a name for it (2026-08-23)

Four captures in two days, and two of them are one dominant speaker with opposite results:

```
  material                     segments   noise    path
  YouTube talk, 8 min               956    38 %    fallback fired
  panel discussion, 24 min         3274   7.3 %    hdbscan
  ERR broadcast, 36 min            4138   4.7 %    hdbscan
  hall presentation, 24 min        3061   0.26 %   hdbscan
```

The 8-minute talk and the hall presentation are both one person talking almost throughout.
One tripped the gate at 38%; the other produced the lowest noise fraction ever recorded
here. So the blind spot is not "one speaker" as the heading above says. What separates them
is the POOL: 956 segments against 3061, and the hall recording also carries a handful of
other voices (15 rows of 398) for the density to read a contrast against.

Read as "one speaker, a small pool, and nothing to contrast against, all three at once."
The gate is unchanged - it fires on the symptom and does not care about the cause - but the
name was inviting the wrong generalisation.

## The fallback above the gate made it worse (2026-08-24)

The gate stayed. What ran above it was replaced, and this chapter is the one the sections
above point at when they say "superseded".

### What broke

A 25-minute lecture recorded on a laptop microphone came back **85% noise**. The gate was
calibrated between normal material (8.5% or less) and the solo case (35-36%), so anything
above 20% was assumed to BE the solo case and handed to average linkage over the whole pool.
It was not one gapless voice. It was a pool with no density structure at all, and linkage
turned HDBSCAN's 14 clusters into **122**.

It was also ruinous to *run* there, which is the part that had never been priced. Average
linkage builds two n x n boxed arrays and scores every pair: 32.5 million cosines over 192
dimensions at that pool's 5704 segments, before the merge loop starts, and the merge loop
then rescans every pair per merge. It ran past the offscreen's stall watchdog, the whole Stop
pass was abandoned, the transcript kept its live labels, and **no diagnostics were written at
all** - so the first symptom was silence.

The first repair made it worse rather than better: requiring the fallback to come back with
FEWER clusters than HDBSCAN before its answer was taken. That fixed the 122, but it computed
the linkage in order to throw it away, on exactly the material where the computation is
unaffordable. A gate that only decides after paying the cost is not a gate.

### What replaced it

Nothing is re-clustered above the gate. The pass asks the pool a different question - does
the WHOLE thing read as one voice? - by building a profile over every segment and comparing
its coherence against `PROFILE_MIN_COHERENCE`. If it does, everything becomes one speaker
(`hdbscan-solo-rescue`). If it does not, HDBSCAN's answer stands untouched.

The separation is wide enough to read:

| pool                            | whole-pool coherence |
| ------------------------------- | -------------------- |
| solo, YouTube talk              | 0.767                |
| solo, 124-speaker enrolment set | 0.757                |
| two speakers                    | 0.739                |
| three speakers                  | 0.667                |
| Päevakaja news                  | 0.41-0.53            |

`PROFILE_MIN_COHERENCE` is 0.75, which sits above the two-speaker case and below both solo
pools. It is not a new constant tuned for this - it is the same bar that already decides
whether a cluster is coherent enough to be stored under a name, reused for a question of the
same shape.

Cost: **0.0 s against 290 s**. The coherence pass is linear in the pool where linkage is
quadratic, so the case that used to abandon the Stop pass now answers instantly.

### What went with it

`HDBSCAN_NOISE_FALLBACK_MAX` - the 0.5 ceiling that existed only to stop the expensive
fallback being attempted on hopeless material. With nothing expensive above the gate there is
nothing to protect, and the constant was removed on 2026-08-25 once it was noticed that
nothing had read it since. The `hdbscan-noise-fallback` path value stays in the message types
so older exports still parse.

### What this does not claim

The rescue reads coherence from the ORIGINAL embeddings, so it was answering correctly even
while the PCA projection was still in play - on the 2h48m podcast it read 0.715 and declined,
which is right, because that pool really does hold more than one voice. But the whole
separation table above rests on a handful of pools, and only one of them is genuinely
degraded audio. The band between 0.667 and 0.75 has three-speaker material in it and nothing
else measured; a four-speaker pool with poor microphones has never been tested against this
bar.

## The solo rescue, at ten times the size it was tuned on (2026-08-31)

A 90-minute university lecture, recorded in a hall with audible movement and noise, one
speaker throughout:

```text
method: hdbscan-solo-rescue
segments: 9916
noise: 4780        (48.2%, against a 20% gate)
clusters: 1
voicesKnown: 177   -> named from the store
```

This is the failure the gate exists for, seen at full size. A density clusterer needs a gap
between voices and one voice offers none, so HDBSCAN carved the block up and called nearly
half the pool noise. The whole-pool coherence test then answered the question the gate was
actually asking - is this one person - and the answer was yes, at 90 minutes and 994 lines,
with the right name attached out of a 177-print store.

Two things make it worth recording. **The scale**: `PROFILE_MIN_COHERENCE` was set from ten
pools, none of them a 90-minute lecture, and this pool is several times larger than any of
them. **And the margin**: 48.2% noise against a 20% gate is not a close call, so this says the
gate fires reliably in the regime it was built for rather than that it was tuned to the edge.

It is also the third out-of-corpus recording of the day, after a 2.5-minute three-speaker clip
that clustered correctly at 217 segments and the interview that did not. Three points outside
28 broadcast bulletins, and all three said something the bulletins could not.

The limit of the result is the mechanism: the solo rescue is all or nothing. Had one student
asked one question, it would now be under the lecturer's name rather than mislabelled - the
same class of error as the merge in that interview (the next chapter), on a different path.
Confirmed by the person who was in the room that nobody else spoke, which is the only way
this can be confirmed at all.

## A density clusterer needs points, and a four-minute interview has none (2026-08-31)

Completing the thirty found one episode that had got WORSE, and it is the only one:
`kultuuriajaloolane-karl-veski`, 8.6% DER in the frozen run and 31.3% now. The failure
is the one this project refuses. Three reference speakers, two predicted clusters, and a
200-second "Kõneleja 1" holding a 128-second man and a 72-second man together.

At 225 seconds of reference speech it moves the total by a fifth of a point, which is exactly
why it is worth the day it took: the sample is 28 broadcast bulletins and 2 short recordings,
and both of the short ones are where every fault of the day came from.

### It is not the embedder

Labelling the pool's embeddings by the annotation and measuring centroid distances puts the
merged pair at **0.594**, while each man's own segments sit at 0.851 and 0.763 around their
own centroids. Well separated.

The calibration is what settles it. Across all thirty episodes, the CLOSEST pair of speakers
per episode has a median of **0.682**:

| Closest pair | People | Episode          | DER  |
| -----------: | -----: | ---------------- | ---: |
|        0.943 |     16 | `nr-18267-kl-18` | 4.2% |
|        0.930 |     12 | `nr-18127-kl-20` | 3.8% |
|        0.911 |     22 | `nr-21962`       | 2.5% |
|        0.886 |     19 | `nr-23095`       | 2.1% |
|        0.815 |     21 | `nr-22088`       | 4.4% |

Veski and Luik at 0.594 are an EASIER pair than the median episode's hardest, and more
than twenty episodes contain a closer one and handle it. ECAPA sees the difference. The
clusterer did not use it.

### Loosening HDBSCAN is the wrong fix, and purity says otherwise

`sweep_hdbscan.mjs` replays every pool through the shipped clusterer at any parameters. The
shipped `(10, 12)` under-clusters widely: on fourteen of the thirty it returns fewer clusters
than there are annotated people, `nr-22088` by five.

| mcs | ms | Mean purity | Clusters < people | DER (replay) |
| --: | -: | ----------: | ----------------: | -----------: |
|  10 | 12 |      92.81% |                14 |    **15.1%** |
|   8 | 10 |      92.87% |                 6 |        15.9% |
|   6 |  8 |      93.89% |                 0 |        19.6% |
|   5 |  6 |      94.19% |                 0 |        43.4% |
|   4 |  4 |      94.49% |                 0 |        61.4% |
|   3 |  3 |  **94.71%** |                 0 |    **70.2%** |

**The two metrics point in opposite directions across the entire grid.** Purity calls `(3, 3)`
the best setting on the sheet; DER calls it four and a half times worse than what ships.
Purity maps each cluster to its best-matching person and so charges nothing for splitting one
speaker into thirty; DER's one-to-one mapping charges for every cluster it cannot match. This
is the same objection that applies to any purity/coverage comparison, measured here on our own
data, and it is worth remembering the next time a frontend is compared on purity alone.

Even on the failing episode alone, `(6, 8)` takes purity from 69.5% to 95.4% and DER only from
35.9% to 28.9%. The merged pair does come apart; eight clusters for three people give most of
it back.

### Sending short pools to average linkage

The agglomerative path the worker already falls back to is quadratic, which is what rules it
out on a full recording - and irrelevant on a pool of a few hundred. Gating it on pool size
leaves everything else untouched: with the cutoff at 600, twenty-eight of the thirty replayed
episodes score identically line for line, because only two pools are under it.

Measured on real captures, not replays:

| Episode           | Before |    After | Clusters   |
| ----------------- | -----: | -------: | ---------- |
| `karl-veski` |  31.3% | **14.6%** | 2 -> 8    |
| `19-03-1994`      |   1.3% |     1.4% | 2 -> 2    |

The interview's three speakers come back as Veski alone at 130.3s (reference 128.2), Laas at
39.9s (36.3), and Luik divided into 43.4 + 29.2 (72.2). **The merge is gone and a split
is left**, which is the trade taken everywhere else here.

`19-03-1994` is the case that could only lose - a genuine two-speaker recording where two
clusters is already right - and it did not lose. The replay had predicted three clusters and
2.7%; the capture returned two clusters and 1.4%. The real path demotes blends and runs a
final cleanup that the replay skips. **Where the harness and a capture disagree, the capture
is right and the harness is pessimistic.**

Thirty-episode total: 3.6% to roughly 3.5%, and the worst episode from 31.3% to 14.6%.

### Three things this leaves open

**It does not restore the episode to its best.** The frozen 2026-08-03 run scored it 8.6%
with all three speakers whole - and that run predates 2026-08-08, when HDBSCAN took the Stop
pass, so it was clustered by the same agglomerative family this gate now routes back to.
Something in that path has changed since, and Luik survived it then and does not now.

**The failure is capture-dependent, so one run proves little.** The same episode with the same
old code returned 2 clusters on one capture and 5 on another - 31.3% and 21.9%. A short
episode that passes today can fail tomorrow, which also means the other short one in the
sample is not proven safe.

**The corpus barely covers this regime.** Two of thirty pools are under 600 segments, and both
of the day's findings came from them. A user recording a meeting, an interview or a lecture
excerpt is in this regime constantly; 15-25 minute broadcast news is what they will do least.
A 2.5-minute three-speaker clip outside the sample clusters correctly at 217 segments and gets
all three right, so short does not mean broken - it means unmeasured.

### And the live labels were clean

The observation that started the last thread: on the failing episode the labels shown DURING
capture separated the speakers, and the Stop pass then merged them. The offline pass discards
evidence the online pass had.

Cannot-link is not the lever - this pool carries four pairs, and four constraints will not
restructure 479 segments. The richer signal is the online per-segment assignment itself, which
`groupDiartAssignments` already exists to start from. That could not be tested from the
exports we had, because the dump stored embeddings, weights, clean ratios, blends, turns and
cannot-link, but not the online label per segment. `onlineSpeakers` was added to the dump the
same day, so captures from 2026-08-31 onward can answer it; the thirty already recorded
cannot.

## The short-pool bar, and why it is off again (2026-09-20)

`HDBSCAN_MIN_POOL_SEGMENTS` was set to 600 on 2026-08-31 after one four-minute interview,
`karl-veski`, came back with two clusters for three people. It is now 0: every pool
goes to HDBSCAN again, and the agglomerative route is kept but unused.

### What the bar broke

A two-minute TalTech promo clip is the most frequently run smoke test, and it has 218
segments, so the bar sent it to linkage. The symptom was the closing line:

| Capture              | Path                | Clusters | Last two lines                  |
| -------------------- | ------------------- | -------: | ------------------------------- |
| 2026-08-31           | hdbscan             |        3 | one speaker, correct            |
| 2026-09-20 11:49     | short-pool-linkage  |        - | split across two speakers       |
| 2026-09-20 11:54     | short-pool-linkage  |        6 | together, by luck               |
| 2026-09-20 12:16     | hdbscan             |        3 | one speaker, correct            |

Three speakers, six clusters, and a closing sentence cut in half. Linkage leans to
splitting by design, which is right on a long recording and wrong on a clip this short.

### What the bar was buying

The same episode, five captures, both paths. DER is against the hand annotation, 0.25 s
collar, 225 s of reference speech:

| Capture          | Path    | Segments | Clusters |   DER |
| ---------------- | ------- | -------: | -------: | ----: |
| 2026-08-31       | linkage |      479 |        8 | 14.6% |
| 2026-09-20 12:01 | linkage |      485 |        9 |  3.5% |
| 2026-09-20 12:13 | hdbscan |      485 |        4 | 13.3% |
| 2026-09-20 12:21 | hdbscan |      478 |        2 | 31.4% |
| 2026-09-20 12:27 | hdbscan |      481 |        2 | 31.3% |

HDBSCAN merges two of three times; linkage over-splits in both of its captures and merged in
neither of them. Note also that two captures of the same episode on the same path differ by
11 points. **The clusterer
is deterministic; the capture is not.** Nothing here can be read from a single run.

### Three explanations, tested

**Blends bridging the two voices.** The failing captures demoted eight blends each, the
passing one demoted one, and density clustering is vulnerable to bridge points. Refuted by
re-fitting each pool with the blended vectors removed from the fit and assigned afterwards:
4 clusters stayed 4, and both 2s stayed 2.

**Pool size.** Refuted as a mechanism, though it correlates. The pool that works best on
HDBSCAN (218 segments) is the smallest one here.

**The voices.** Measured by mapping every segment onto its annotated speaker:

| Capture | Luik-Veski centroid cos | Luik within-speaker cos | Result    |
| ------- | -----------------------------: | ----------------------------: | --------- |
| 12:13   |                      **0.721** |                         0.711 | 4 clusters |
| 12:21   |                          0.605 |                         0.763 | merged     |
| 12:27   |                          0.584 |                         0.767 | merged     |

Helve Laas, the one woman, sits at 0.12-0.30 from both men and is never confused with them.
The two men are the whole problem, and **the capture that survived had them closer together,
not further apart**, which rules out the obvious reading that the merge follows the distance
between the voices.

A hypothesis for the rest, not a measurement: HDBSCAN decides by density, and its EOM
selection keeps whichever nodes of the condensed tree are most stable, so a speaker whose own
vectors are scattered can be split into several stable nodes instead of being absorbed by a
neighbour. That would explain why the surviving capture is the one with Luik at 0.711
within-speaker rather than 0.763. Confirming it needs the condensed trees and their
stabilities compared between two captures, which has not been done. What is measured is the
correlation, over three captures.

### Why a cleverer trigger was not shipped either

The weakest cluster's coherence separates the failures cleanly. Merged: 0.7481, 0.7503,
0.7470. Clean short pools: 0.8229, 0.8240, 0.8738, 0.9058. A gate near 0.80 would route
every case here correctly, and it cannot be a general rule: across the thirty validation
pools the weakest cluster of a perfectly good episode routinely sits lower (0.6396 on
`nr-18127`, 0.6674 on `nr-23645`), because long recordings hold more and harder voices.

That leaves a two-parameter rule tuned on one episode, layered on top of a one-parameter
rule that was already tuned on that same episode. An objection settled it: by the
thresholds this system uses elsewhere, these two voices read as one person. The online path
opens a new speaker only below 0.45 similarity, and the linkage bar sits at 0.6 against a
pair measured at 0.58-0.72.

**This is not evidence that the embedder cannot tell them apart**, and the earlier chapter
*It is not the embedder* still stands: twenty episodes contain a closer pair - up to 0.943 -
and separate it correctly. The online labels on these very captures were right, by a manual
reading of the panel, which means the information needed to separate them was present in
the same embeddings the Stop-time pass then merged. What the measurements support is
narrower: **the unsupervised final clustering, as tuned today, does not recover this pair
reliably.** That is a limit of the pass, not of ECAPA.

(The 0.731 figure quoted elsewhere is not comparable here. It is the highest end-of-recording
centroid distance between two ONLINE ids of at least three seconds, over 37 recordings - a
different population from annotated speaker pairs.)

### What this costs

`karl-veski` goes from 14.6% to about 31%. On the thirty-episode set the weighted total
moves **3.5% to 3.6%** and the median does not move at all. In exchange there is one
clusterer at every pool size, one fewer tuned constant, and the smoke test is correct again.

The limitation to state plainly: **two very similar voices of the same sex in a short
recording can be labelled as one person.** It sits beside the telephone-audio limitation,
and like that one it is accepted rather than worked around.

### One more thing this explains

During these captures the live labels were right while the final pass merged the two men.
That is not a coincidence: the rolling pass uses the agglomerative route with its 0.6 bar,
and the Stop-time pass uses HDBSCAN. Two different decision rules over the same audio. The
rolling labels are therefore evidence the final pass currently throws away, and feeding them
in as cannot-link constraints or as seeds is the obvious next idea - unmeasured, and a
larger change than anything above.

## Excess-of-mass may not swallow a second speaker (2026-09-21)

A 79-minute Algorütm episode came out of Stop with two speakers where there are three, on
two captures in a row - and one host was the same man who had been merged away in another
episode the day before, with a different co-host. The labels drawn during capture had kept
all three apart, and one of them had even been named from the store. So it was not the
embedder: re-clustering with the count pinned to three separated the hosts and named one of
them.

### What the dump showed

With `EXPORT_DIARIZATION_EMBEDDINGS` on, the 9079-segment pool was replayed. The Stop pass
put two online ids - 21.0 and 3.8 minutes - into one 25-minute cluster. Three independent
signals said those were two people:

| signal                                   | value                              |
| ---------------------------------------- | ---------------------------------- |
| centroid cosine between the two ids      | 0.589 (same-voice bar is 0.75)     |
| cannot-link pairs between them           | 19 (they talked over each other)   |
| coherence of the merged cluster          | 0.745 (under the 0.75 naming bar)  |

And the condensed tree had found them. Directly under the merged node:

```text
c2   21.3 min  stability 3219   host A 18.2 + host B 3.1
 +- c3  14.2 min  stability  920   host A 14.2
 +- c4   2.3 min  stability  257   host B  2.3
```

Two clean siblings. Excess-of-mass then compared the parent's stability with the children's
together, found the parent larger, and selected it. That is the known tendency of EOM: a
small child beside a large one usually loses. The speaker who talks less disappears into the
one who talks more, and it is the one merge a user cannot undo - the lines have to be moved
back one at a time. Every other threshold here leans towards splitting for that reason.

"leaf" selection, the textbook alternative, took the same pool to 66 clusters.

### The guard

A parent may not be selected over its children when at least two children each carry
`HDBSCAN_KEEP_SPLIT_MIN_SECONDS` of speech **and** at least one such pair has centroids
below `HDBSCAN_KEEP_SPLIT_MAX_SIMILARITY` - the same-voice bar the online registry merges
at. A kept split carries the parent's stability upward, so an ancestor cannot win the
children back by comparing itself against a subtree that now looks weak. Speech is measured
in committed seconds, not in points; the centroids are weighted the way a stored print is.

Measured with `scripts/eom_guard.mjs`, which builds each tree once and applies every rule to
it, then scores with `evaluate_der.py`. Scoring is on diarization turns rather than ASR
lines, so the absolute DER is higher than the published figure; the rows compare to each
other.

| rule                    | corpus clusters | fired | episodes moved | corpus DER |
| ----------------------- | --------------: | ----: | -------------: | ---------: |
| EOM (shipped before)    |             466 |     0 |              0 |      15.2% |
| 1 min, size only        |             466 |     0 |              0 |      15.2% |
| 1 min + similarity      |             466 |     0 |              0 |      15.2% |
| **30 s + similarity**   |             468 |     1 |              1 |  **15.1%** |
| 30 s, size only         |             484 |     9 |              7 |      16.7% |

**The similarity condition is the whole guard.** At 30 s by size alone, six of the seven
episodes that moved got worse - nr-23587 from 8.6% to 17.2%, nr-18127 from 27.9% to 42.8% -
because in each the two large children were one person in two acoustic conditions. The same
rule cut a solo lecture in two. With the similarity condition none of those fire.

**Why 30 s and not a minute.** At a minute the guard never fires on the corpus, including
the one case it should: in the four-minute Veski interview the reporter's branch holds
0.86 min beside the interviewee's 1.99, and EOM merges them. At 30 s with similarity the
guard fires on the corpus exactly there, and Veski's DER goes from 38.0% to 26.8%
(confusion 27.7% to 16.3%). A fixed number of seconds is used rather than a share of the
pool on purpose: a share would take the protection away from the brief speaker in a long
recording, which is precisely the host above.

### Everywhere it was run

| pool                          | clusters before | after | what it was                             |
| ----------------------------- | --------------: | ----: | --------------------------------------- |
| 30 annotated Päevakaja        |             466 |   468 | only Veski changed, and got better     |
| solo lecture (negative control) |             3 |     3 | not split                               |
| YouTube, nr-22088             |       2 and 18 | unchanged |                                     |
| Algorütm, 79 min              |               2 |     3 | the two hosts apart, both clean         |
| podcast, 2.8 h                |               2 |     4 | a 133-min cluster at coherence 0.72 became 70.3 + 9.5 min at 0.85 each, centroids 0.300 apart |

Three real merges undone, no false split anywhere it was measured. The podcast also gains a
6-second cluster whose centroid is 0.779 from its larger neighbour - ordinary EOM inside a
subtree the parent used to absorb whole. It is one extra "Kõneleja" in the panel, and
tolerated for now in the direction every threshold here already leans.

The shipped `hdbscan()` was then run with its guard on the same pools and reproduces the
measurement exactly: Algorütm 2 to 3, the podcast 2 to 4, the lecture and YouTube unchanged,
and on the corpus one firing, on Veski - where the annotation has four people and the
guarded pass now finds four clusters before the fold, not two. The unit tests pin a seeded
pool of the same shape: unguarded EOM merges the two siblings, the guard keeps them, and
each of its two conditions alone is shown to be what stops it.

`splitsKept` in the diagnostics export says how often the guard fired on a recording. When
a speaker who should be one has become two, that is the first number to look at.

### Confirmed on a live capture

The other Algorütm episode, the one where the same host had been merged with a different
co-host, was captured again with the guard in the build. Stop reported `splitsKept: 1`, and
the pool replayed with and without the guard:

| cluster          | without guard                       | with guard       |
| ---------------- | ----------------------------------- | ---------------- |
| host A           | 10.4 min, coherence 0.88            | 10.4 min, 0.88   |
| host B           | merged with guest: 50.1 min, 0.81   | 4.0 min, 0.87    |
| guest            | (same cluster)                      | 39.4 min, 0.86   |
| guest, fragment  | (same cluster)                      | 0.2 min, 0.92    |

Host B and the guest are 0.520 apart, far below the 0.75 bar, so the firing was not a
borderline call. Four minutes against fifty is the shape EOM absorbs. Both host names came
from the store.

The cost is the 12-second fragment: centroid 0.822 from the guest, left over once the parent
no longer swallows the subtree - the same kind as the podcast's 6-second cluster. It showed
as an extra "Kõneleja" with eleven lines.

### A kept split must not trip the one-voice rescue

Putting the guard under the regression test showed a side effect. On the 2.8-hour podcast
pool, HDBSCAN's noise went from 0.2% to 41% with the guard: the points that belonged to the
parent but to neither kept child fall out as noise. The fold places nearly all of them back
(0.6% left unplaced), so the transcript is fine - but 41% is over the 20% noise gate, and
over the gate the Stop pass asks whether the whole pool is one voice and, if coherent enough,
collapses it to one speaker. That pool's whole-pool coherence is 0.715 against a bar of 0.75.
One with a dominant speaker could clear it, and the guard would then cause the merge it was
built to stop.

`asksWhetherOneVoice` skips that question when `splitsKept > 0`. The guard only keeps a split
between two children that each hold 30 s and sound different, which already answers it. The
baseline is unchanged by this; it removes a failure no saved pool has hit yet.

### Cannot-link would add nothing

The Stop pass never reads the cannot-link pairs, and the Algorütm hosts had 19 of them
between their online ids, so the obvious question was whether they should be a second
condition. `scripts/cannot_link_signal.mjs` looks at every node where excess-of-mass would
absorb two children of at least 30 s - eleven across the thirty corpus pools, the solo
lecture and the Algorütm capture - and counts the pairs between the children:

| children really are | similarity    | cannot-link pairs |
| ------------------- | ------------- | ----------------: |
| two people (2)      | 0.508, 0.554  |                 0 |
| one person (9)      | 0.811 - 0.969 |                 0 |

Zero at every decision point, including the two where the online ids carried nineteen. The
overlapped segments are the short, blended ones that never reach a dense core: they fall out
as noise or leave at the parent's level, so none of them sits in the siblings EOM is choosing
between.

Similarity, on the other hand, separates the two groups with room to spare - nothing between
0.554 and 0.811 - and the 0.75 bar sits well inside that gap from both sides. The nine
one-person pairs are exactly the splits a size-only rule makes.

What this does not cover: the registry path above `HDBSCAN_MAX_SEGMENTS` calls `hdbscan()`
on its sliding buffer without the guard. It was not measured there.

# Part 7: Live speaker labels

## The rolling pass relabels rows nobody is looking at (2026-08-22)

> **Settled on 2026-08-23** with option 3: the labels are drawn during capture, see the next
> chapter. The repaint cost went the same day: `relabelSpeakers()` compares first and redraws
> only when a visible label has changed.

`flushRollingDiarization()` does two jobs on one call, and only one of them is load-bearing.

**Submitting the chunk is essential.** Audio has to be segmented and embedded as it
arrives or there is no pool to cluster at Stop. That half is the whole feature.

**Relabelling is not currently visible.** After each submit the pass runs
`relabelFromOfflinePool()`, maps turns onto the last 30 s of rows and ships
`TRANSCRIBE_RELABEL` to the panel - which renders no speaker chip at all while a capture
is running:

```js
const speaker = stopped && line.speakerId ? renderSpeakerButton(line) : undefined;
```

So the labels are computed, sent, applied to the panel's line objects, and never drawn.
At Stop the final pass overwrites every one of them anyway, which this file already says
out loud ("the final pass overwrites every one of them anyway").

**What it costs.** One pass per ~0.5 s of audio: a worker round trip,
`groupDiartAssignments` over the whole growing pool, `mapTurnsToLines` over every turn
against every row, and then `relabelSpeakers()` ends with `renderTranscript()` - a full
rebuild of the transcript DOM. Thousands of full renders across a 36-minute show, for
output that is not on screen. `diarizationPassRunning` stops passes stacking, so on a large
pool the loop simply slows down rather than piling up - it self-limits by spending CPU.
None of this has been measured; the shape is from reading, not from a profile.

**What it still buys.** Two things, both real and both small. If the final pass stalls
(`OFFLINE_DIARIZATION_STALL_MS`) the rolling labels are what the transcript keeps. And
`mapTurnsToLines` only takes rows with `timingSource === "word"`, so rows the recognizer
never timed keep whatever the rolling pass gave them - rare now (171 of 171 timed on the
2026-08-22 YouTube capture) but not impossible.

Three options, not the same size:

1. **Throttle the relabel, keep the submit.** A rolling relabel every 30 s instead of
   every 0.5 s keeps both fallbacks and drops almost all of the cost. Cheapest.
2. **Stop repainting for it.** `relabelSpeakers()` calls `renderTranscript()`
   unconditionally; while nothing is drawn there is nothing to repaint. Smallest change,
   fixes the DOM cost without touching the cadence.
3. **Draw the labels instead.** Make the work visible rather than cheaper - see below.

## Live speaker labels: hidden because the ONLINE guess was noise (2026-08-22), shown since 2026-08-23

Chips are gated on `stopped` because the per-segment online attribution
(`chooseSpeaker()`) churns from row to row and was not worth showing. That reasoning is
about the ONLINE labels. The rolling pass is a different and better estimator - pyannote
segmentation, pooled embeddings, whole-pool assignment - and it has been in place since
the rolling relabel was built, without the display gate ever being revisited against it.

So the question is open and cheap to answer: **are rolling labels stable enough to show
live?** If they are, option 3 above turns dead work into the feature it was written for.
If they still churn, options 1 and 2 stand and the gate was right for a second reason.

Worth knowing before deciding: rolling passes never take the HDBSCAN or registry path
(both are behind `final`), and after the first ~30 s they do not cluster at all - they
group by the online DIART centroids built during embedding. So "better than the online
per-segment guess" is the claim, not "as good as Stop".

### Shown since 2026-08-23

The rolling labels were followed through a full ERR broadcast and held still, so the chip is
drawn during capture. That is one broadcast watched by eye, not a measurement.

- **Dimmed and not clickable.** The menu behind it renames speakers and moves rows, and the
  Stop pass would overwrite both.
- **No confidence percentage until Stop.** It is an overlap with turns that are still being
  redrawn.
- **Always "Kõneleja N" at first.** A rolling pass did not read the voice store. Stored names
  came on 2026-09-20, see "A stored name on a rolling chip".

Numbers can shift early without anyone's identity moving, because speakers are numbered by
first appearance in a set that is still growing.

What the live labels showed next: speakers who do not exist where people talk over each other
(the next chapter), a short interview they kept apart and Stop merged ("And the live labels
were clean" in "A density clusterer needs points, and a four-minute interview has none"), and
72 ids for three people ("Low-quality embeddings cannot create live speakers").

## Overlap makes speakers who do not exist, and only the rolling pass shows them (2026-08-23)

The 24-minute panel discussion (listed in Part 6 under '"One speaker" is too broad a name
for it') is the first material here with real simultaneous speech, and it
produced exactly the failure "Overlapping speech: decoded by the segmenter, unused"
predicts: `collectLocalSpans` runs per local speaker, so an overlapped region yields a span
for BOTH of them from the same mixed audio. `computeEmbeddingFromCleanFrames` guards
against it by selecting frames where that speaker is alone - and falls back to
`computeEmbeddingFromRunFrames`, the whole contaminated run, when too few clean frames
survive. A blend of A and B resembles neither, so it opens a new speaker.

**Watched live, phantom speakers appeared at the overlaps. The final transcript has none.**
Five clusters for five people, and the smallest is the least fragmented of them:

```
  speaker       rows  blocks  mean  one-row blocks
  Kõneleja 4     142       9  15.8    1 (11 %)
  Kõneleja 3     127      13   9.8    5 (38 %)
  Kõneleja 1      66      19   3.5    6 (32 %)
  Kõneleja 2      50      14   3.6    3 (21 %)
  Kõneleja 5      32       7   4.6    0 ( 0 %)
```

A blend cluster would show as scattered single rows at turn boundaries. None of these does.

The reason the two views disagree is the reason this project already chose HDBSCAN at Stop.
The rolling pass is GREEDY - `groupDiartAssignments` scores each embedding against the
centroids that exist so far and the decision freezes - so a blended vector, far from
everything, opens a speaker. The Stop pass is GLOBAL and the same handful of blends
disappear into the density. Same lesson as average linkage losing to HDBSCAN, one level up,
and worth remembering when the question is cross-EPISODE linking rather than
cross-segment: greedy incremental matching invents identities that global clustering does
not.

It also vindicates keeping the live chip non-interactive. A user who could rename mid-
capture would have named a speaker who does not survive to the transcript.

**The counter for how often this happens exists and cannot be read.** `logChunkStats`
reports `N all-frame fallback runs`, which is effectively the overlap counter - a run that
reaches that branch is already long enough to embed, so the only reason its clean frames
fall short is that somebody talked over it. But it is a `console.debug`, and the build
strips `console.debug`, `console.log` and `console.info`. Sizing the prize needs that one
line promoted to `console.warn`, or the count carried into the diagnostics the export
already ships.

**Later the same day:** a blend stopped counting as a speaker at Stop, and the export carries
how many were demoted (`blendsDemoted`); see "Overlapping speech: decoded by the segmenter,
unused". The live side got its own gate on 2026-09-18, in the next chapter.

## Low-quality embeddings cannot create live speakers (2026-09-18)

A 73-minute, three-speaker Algorütm capture accumulated 72 online speaker ids before the
Stop-time HDBSCAN pass reduced them to the correct three. The dump showed that 51 of the 72
ids were opened by embeddings already marked as blends, 55 started below 50% clean speech,
and 41 accumulated no more than 1.2 seconds of committed speech over the whole recording.

The online registry used quality gates only when updating an existing centroid. A distant
embedding could therefore open a new speaker even when it was too short or too overlapped to
be trusted as evidence about that speaker. These one-off identities then remained in the
registry for the rest of the capture.

Opening and updating now share the same evidence gate, and blends cannot do either. Untrusted
embeddings still receive the nearest provisional label, so no speech or timing is discarded.
A real new speaker is opened on their first sufficiently clean run. This changes only rolling
labels; the Stop-time pool and HDBSCAN pass are unchanged.

### Measured by replay

The online registry is deterministic given the pool, so it can be replayed from a dump:
embeddings, committed seconds, clean ratios and the blend bit are all exported. The replay
of the old rule reproduced the recorded `onlineSpeakers` exactly on all three captures that
carry them (25 698 segments). `embedSec` is not exported, so the replay inferred that gate
from `embedRun` accepting only runs of at least `SEG_MIN_EMBED_SECONDS` (0.7 s), the same as
`DIART_MIN_UPDATE_SECONDS`. Fbank framing can make a fallback embedding slightly shorter;
the exact label match shows that this approximation did not change a decision in these
captures. The other live gates are the blend bit, clean ratio and non-zero committed speech.

Purity is the share of committed speech whose online id agrees, by majority, with the final
label of its line.

| Capture                    | Ids before | Ids after | ≤ 1.2 s before | ≤ 1.2 s after | Purity before | Purity after |
|----------------------------|-----------:|----------:|---------------:|--------------:|--------------:|-------------:|
| Algorütm, 73 min, 3 spk    |         72 |        21 |             41 |             2 |         96.3% |        96.1% |
| Algorütm, earlier capture  |         76 |        44 |             44 |            17 |         95.7% |        95.4% |
| Andmebaasid, 1 speaker     |         25 |        16 |             12 |             8 |        100.0% |       100.0% |

On the three-speaker capture every speaker got their own online id as early as before: 3 s,
8 s and 24 s into the recording.

On the 33 Päevakaja exports, replayed under both rules without recorded online labels, the
id count fell in 25, usually by one to four and at most by seven (30 → 23). Purity moved by
0 to 0.3 points in most. Where a speaker's own id opened later, it was one or two seconds
later: the first run was untrusted and the next one opened it.

### The cost

In three episodes (21013, 23587, 18127) a rarely heard speaker no longer gets an online id of
their own and shares one with another speaker. Purity falls from 96.2% to 94.5% and from
93.4% to 91.8% in the first two. Under the old rule their first, untrusted run opened the id
and later clean runs updated it. Now that first run joins the nearest existing speaker, and
the clean runs that follow are not far enough from that speaker to open a new one. "A real
new speaker is opened on their first sufficiently clean run" therefore holds only when that
run is also distant from everyone already in the registry.

This is a small online over-merge, accepted against the policy of leaning to splits because
it touches only provisional labels, and 72 ids for three people was the larger fault. The
Stop-time pool is unchanged.

### The first speaker

The registry used to open speaker 0 from whatever arrived first, gate or no gate. An
untrusted first run now takes label 0 without creating a centroid, and the first trusted run
opens speaker 0. In the replay this removed exactly one one-off id in three Päevakaja
episodes (27 → 26, 18 → 17, 22 → 21) with purity unchanged. In each, a single untrusted
segment came first, and the first trusted one started 1.2 to 2.4 seconds into the recording.

### One voice, two ids: merging online speakers

A 13-minute, single-speaker lecture captured under the gate above still showed "Kõneleja 2"
twice. The id was opened at 697.7 s by one clean, 0.5-second run whose embedding sat at 0.30
from the speaker's centroid - trusted by every quality measure, just an outlier. The next
runs of the same voice were nearer that fresh centroid than the eleven-minute average, so
they fed it, and it grew into a second copy of the speaker: 0.89 from the first by the end,
and back again at 802 s. The gate cannot see this; the run it opened from was fine. What was
missing was any way for two online ids to become one.

End-state centroid cosine for id pairs with at least 3 s each, over 37 recordings (the
Päevakaja exports, the Algorütm and Andmebaasid captures, and this lecture), split by
whether the two ids end up on the same final speaker:

| Cut  | Same speaker above | Different speakers above |
|-----:|-------------------:|-------------------------:|
| 0.60 |            143/306 |                  10/5715 |
| 0.65 |            126/306 |                   7/5715 |
| 0.70 |            114/306 |                   1/5715 |
| 0.75 |             88/306 |                   0/5715 |
| 0.85 |             45/306 |                   0/5715 |

The highest different-speaker pair is 0.731. Replaying the registry with a merge whenever an
updated centroid comes within the cut of another live one:

| Cut    | Ids | Purity | Wrong merges      | Speakers without an own id |
|--------|----:|-------:|------------------:|---------------------------:|
| none   | 771 | 95.09% |                 0 |                         20 |
| 0.85   | 737 | 95.09% |                 0 |                         20 |
| 0.80   | 728 | 95.09% |                 0 |                         20 |
| 0.75   | 713 | 95.10% |                 0 |                         20 |
| 0.70   | 703 | 95.09% |                 0 |                         20 |
| 0.65   | 689 | 94.88% | 10 (110 s speech) |                         24 |

`DIART_MERGE_SIM` is 0.75: clear of the highest cross-speaker pair, the same value as the
coherence and identification bars, and 0.70 gains only ten ids for a thinner margin. The
lecture ends with one id; its duplicate lived from 697.7 s to 702.3 s. Across the 54 merges in
the Päevakaja exports and the 73-minute Algorütm capture, the median id lived 4.8 s before being folded, p90 26 s. The Algorütm capture goes from 21
ids to 17, Andmebaasid from 16 to 11.

This is a cleanup, not a fix for what remains. Most same-speaker pairs sit below 0.75, the
median at 0.56: those ids hold more than one voice, and merging them would be the dangerous
kind. The older id survives a merge so labels already on screen keep their number; the
pool's segments are relabelled so the rolling grouping sees one voice. The dump keeps both:
`onlineSpeakers` as assigned at the time, `onlineSpeakersMerged` as they stand at Stop.

## A stored name on a rolling chip (2026-09-20)

Until now a stored name could only appear after Stop. The chips drawn during capture always
said "Kõneleja N", on the reasoning that rolling ids are cheap: they open, grow and merge,
and a number that changes costs nothing while a name that changes is a false statement about
a real person.

The value is on the other side. In a meeting, seeing that Mari is speaking *while she is
speaking* is most of what speaker labels are for. So the question was measured rather than
argued.

### The measurement

`experiments/paevakaja_30_validation/scripts/live_names.mjs`, over the 30 Päevakaja pools.

**Leave-one-show-out.** One print per (show, person) is built from the hand annotation the
way a stored voice is built - long uninterrupted runs, seconds-weighted. A show is then
judged against a store made only from the OTHER 29: 454 prints, 325 people, 49 of whom occur
in more than one show. Every match is therefore cross-recording, which is the case the
naming bar actually faces.

The online registry is replayed from each dump under the shipped rule, and naming is the
shipped pass: the naming cosine `IDENTIFY_COSINE_THRESHOLD` and the whole-cluster coherence
bar `PROFILE_MIN_COHERENCE`, applied to one online id's segments once it holds enough clean,
unblended speech. A name is decided once and locked. The truth for an id is the annotated
person who owns most of its speech.

**The registry and the naming gate are walked together, in one pass over the timeline.** An
earlier version of the harness replayed the registry to the end first and named over the
result; every decision could then see merges that had not happened yet, and the two failures
most worth counting - one name on two chips at once, and a merge joining two names - could
not occur by construction. On the corrected walk there are **43 merges** across the 30
recordings, 10 of which join an id that already carries a name. Neither failure occurs, and
the rest of the table is unchanged.

### What it says

| Gate | Bar  | Names | Correct | Wrong | Two chips, one name | Speech under a wrong name |
|-----:|-----:|------:|--------:|------:|--------------------:|--------------------------:|
|  3 s | 0.75 |   146 |     143 |     3 |                   0 |                      1.1% |
|  3 s | 0.80 |   139 |     136 |     3 |                   0 |                      1.1% |
|  3 s | 0.85 |   119 |     116 |     3 |                   0 |                      1.1% |
| 10 s | 0.75 |   146 |     143 |     3 |                   0 |                      1.1% |
| 15 s | 0.75 |   145 |     142 |     3 |                   0 |                      1.1% |

98% of the names shown are right, and 48.9% of all committed speech carries a correct name -
the rest of the pool is ids too small or too mixed to be named at all, which is the intended
outcome for them.

**The two knobs both turned out not to be knobs.** Raising the bar removes a fifth of the
names and none of the errors: all three sit at cosine 0.847, 0.848 and 0.892, well above any
bar that would still name anybody. And the gate decides only *when* a name appears, not
whether it is right - 3, 6, 10 and 15 seconds give the same 143/3. At 3 s the name appears a
median 3 s after that chip's first word. `ROLLING_NAME_MIN_SECONDS` is therefore 3, the
shortest value measured, and the naming bar is the shipped one.

### The three errors, and what Stop does about them

One of them (cos 0.892) is made by the **final** pass too, on the same store - it is an
existing identification error, not a cost of showing it earlier. The other two are
rolling-only, and the Stop pass corrects both: it names those clusters correctly.

Of 146 rolling names, Stop keeps 138, replaces 2 and removes 6 - the removals are clusters
that fail the coherence bar once whole. So the visible failure mode is not a wrong name that
persists; it is **a name that disappears and becomes a number again at Stop**.

### What is not covered

The rolling labels are reconstructed rather than recorded (these pools predate the
`onlineSpeakers` field) and `embedSec` is absent from the dumps, so the replayed trust gate
is the blend bit, the clean ratio and non-zero committed speech. The shipped code applies
`DIART_MIN_UPDATE_SECONDS` as well - the whole gate that decides whether a run may move a
centroid - so it is marginally stricter than what was measured.

**The unit measured is the online id, not the chip.** What the panel labels is a group, and
a rolling pass on the linkage route can put several ids in one. `applyRollingNames` therefore
re-tests the group: every segment in it must come from an id carrying the same one name, and
the group must clear the coherence bar as a whole. That check can only withhold a name, never
invent one or change which name is shown, so the counts above are an upper bound on both the
correct and the wrong names that actually reach a chip. What it does not bound is the
opposite direction: how often a name earned by an id is withheld because the group it landed
in is mixed. That has not been measured - it needs the rolling grouping replayed too, and the
grouping route changes twice inside the first 30 seconds of a capture.

Radio news is the friendly case: studio audio, and people whose stored prints come from the
same kind of recording. A room microphone at three metres is not this measurement.

### What shipped

- `ROLLING_NAME_MIN_SECONDS` = 3 in `speaker/constants.ts`.
- `nameRollingSpeaker()` in `speaker/identity.ts` - the same two bars, nothing stored,
  nothing offered, no profile map posted.
- The gate in `updateRollingName()` in `speaker.worker.ts`. Only speech that would be
  trusted to move a centroid counts towards it, so a run of overlap cannot buy a name. A
  refused id is asked again after another `ROLLING_NAME_MIN_SECONDS` of clean speech,
  because the answer cannot change until the centroid does.
- A merge carries the name onto the surviving id along with the speech. Two DIFFERENT names
  on the ids being joined is a contradiction neither can win, and the chip goes back to its
  number.
- `applyRollingNames()` requires the displayed group to be entirely one named id's speech,
  or several ids carrying the same name. A single id already cleared the coherence bar when
  it earned the name; a group combining several ids must clear it again as a whole.
- The store is reloaded at every Start, not only when the speaker worker is created. A
  worker outlives a capture, and between two captures the user may have renamed somebody,
  deleted a voice, or switched voice memory off. Before this change the rolling pass was the
  only consumer of a store that could be a capture out of date.

The first implementation rediscovered every id's members by scanning the full recording on
each refused-name retry, and recomputed a named single-id group's coherence every 0.5-second
rolling pass. An observed live-podcast delay was consistent with speaker attribution waiting
behind this growing work, although it was not profiled in isolation. Member indices are now
maintained incrementally, and the second coherence pass runs only when clustering combines
several online ids. Initial naming still uses both measured acceptance gates, and the combined
group guard remains in place.

The panel needed no change: a chip drawn during capture is already dimmed, unclickable and
titled "Esialgne oletus. Kõnelejad otsustatakse lõplikult Peata järel."

# Part 8: Voice memory

## `PROFILE_MIN_COHERENCE` 0.75: a named cluster is a permanent claim (2026-08-09)

A man was labelled with a woman's name across two recordings. The cause was not the
matching threshold, the panel, or the assignment - all three were innocent, and two of
them were suspected first.

In the episode where the woman was first named, her cluster held **two people**. Naming
it stored the blend as her voice print. Stored centroids are deliberately frozen (that
decision is measured and still right), so the blend never recovered. It sat between two
speakers, and therefore matched two clusters at once in a later recording - and matched
the wrong one harder:

```
cluster 0 (49s, the man)   -> 0.822 MATCH
cluster 1 (12s, the woman) -> 0.762 MATCH
```

In a store where **no two genuine voices exceed 0.6**. Deleting the profiles fixed it
completely.

### Why three measurements missed it

The threshold had been checked on 2444 cross-episode centroid pairs: zero false matches
at 0.75. That check asked "can two *different people* fall within 0.75". It never asked
"can one profile be the best match for two clusters at once", and it never asked "is this
profile one person at all". A one-to-one assignment fix - the obvious repair, and nearly
the one built - would have made this case **worse**: the man scored higher, so the name
would have moved to him permanently.

### The gate

Coherence is the weighted mean cosine of a cluster's members to their own centroid.
Measured on ten pools against the ERR reference: 124 real speakers, and 793 two-speaker
blends built at the mass ratios that actually occur.

|              |    n | median |   p05 |   p95 |
| ------------ | ---: | -----: | ----: | ----: |
| one speaker  |  124 |  0.845 | 0.757 |     - |
| two speakers |  793 |  0.686 |     - | 0.782 |

Broken down by how balanced the blend is - which is what decides whether it ruins a
centroid - at a 0.75 gate:

| minority share | blends |  rejected | median coherence |
| -------------- | -----: | --------: | ---------------: |
| 30-50%         |    456 | **98.9%** |            0.658 |
| 15-30%         |    265 |     79.2% |            0.711 |
| 5-15%          |     72 |     30.6% |            0.770 |

The gate catches essentially every blend that could poison a print, and what it lets
through are the lopsided mixes that barely move a centroid. It keeps 96.0% of real
speakers, so ~4% of genuine voices go unremembered - the cheap direction, since
forgetting costs one rename and remembering wrong costs every recording after it.

The gate blocks **storage, not the name**. The name goes into the transcript as always;
the panel says why the voice was not kept, because a name that silently fails to stick is
how this went unnoticed for two days.

`experiments/.../coherence.py`. Measured on saved pools, no re-recording.

### It has to be on both paths

The gate first went in only on `identifyClusters()`, which the long-recording path never
calls - so a pool over `HDBSCAN_MAX_SEGMENTS` went through `assignByRegistry()` and could
still freeze a blend. It is now on the registry's cluster-promotion too, with one
difference: there the profile IS the labelling mechanism, so a refused cluster cannot
simply be dropped - its segments would fall through to whichever profile is nearest,
merging two people into a third. It is created and marked `ephemeral`: it labels this
transcript and is filtered out before anything is stored. Same rule as the other path,
label yes and remember no, reached differently.

Run over the ten saved pools with the shipped code (`pool_gate.mjs`): **one refusal in
127 speakers**, no unused profiles left behind. The gate is not destructive on this
material - which is broadcast news. Quiz material with heavy overlap is untested and is
where it would show first.

### The seconds were counted up to six times

`place()` only added. The buffer deliberately keeps already-placed segments until they age
out of the window, so the next flush clusters them again and places them again - with a
180 s window and a flush every 30 s, up to six times for one segment. Nothing depended on
`seconds` except store trimming, so it was invisible until the panel started showing it
beside every voice, where a print resting on one minute of speech read as six. It now
moves the seconds on re-placement rather than adding them; `registry_seconds.mjs` asserts
the books balance, and they do to 0.0000 s on all ten pools.

## `PROFILE_MIN_RUN_SECONDS` 3: build the print from uninterrupted speech (2026-08-10)

A quiz show (Kuldvillak) put the coherence gate under the load it was never measured
under. Three of four speakers were refused, against one refusal in 127 on Päevakaja.

The cause is turn length, and it is not close:

|                    | median turn | turns under 3 s |
| ------------------ | ----------: | --------------: |
| Päevakaja nr-22143 |      16.7 s |            4.1% |
| Päevakaja nr-21013 |      13.5 s |           11.1% |
| Päevakaja nr-22088 |      13.0 s |            8.9% |
| **Kuldvillak**     |   **2.4 s** |       **58.5%** |

At a 0.5 s commit step and `SEG_MIN_EMBED_SECONDS` 0.7, a segment inside rapid
turn-taking necessarily borrows audio from whoever spoke either side of it. Measured
reference-free (a segment is "foreign" when it is nearer another speaker's centroid than
its own): the players carried 5.8%, 12.8% and 20.5% foreign speech, and the host 3.5%.

**The host's profile was stored, with that 3.5% in it.** That is the gate's known blind
spot - lopsided blends pass, and 3.5% is below even the 5-15% band where it rejects 31%.

### The fix is not a better model

`collectLocalSpans` already resolves to `SEG_MIN_TURN_SECONDS` = 0.15 s, so pyannote is
not the limit. The limit is the embedder: ECAPA on sub-second audio is not a voice print,
and no segmentation model changes that. End-to-end diarization (Sortformer, DiariZen)
does address it, but not inside a WASM budget.

What works instead is to stop putting those segments in the print. Labels still need them;
a permanent claim about a voice does not.

### Measured

Sweeping the minimum run length over ten pools (158 speakers) plus the quiz capture:

| material | min run | coherence |  foreign | centroid moves |
| -------- | ------: | --------: | -------: | -------------: |
| news     |    none |     0.882 |     1.1% |              - |
| news     |     3 s |     0.885 |     1.0% |     **0.0000** |
| quiz     |    none |     0.625 |     5.8% |              - |
| quiz     |     3 s |     0.801 | **0.0%** |         0.1054 |

On broadcast news the centroid does not move to four decimal places, across 158
speakers - almost every segment is already inside a long run, so there is nothing to
filter. The change cannot hurt where things already work.

2 s was rejected: the quiz clusters were still at 0.632 there, below the gate, so it would
have been a change that did nothing.

### Verified on the shipped code, and it changed the story

`verify_shipped_profiles.mjs` runs the shipped `longRunMembers`/`buildProfile`:

```
Kuldvillak         full s   clean s   coherence   drift   remembered?
  Liis Allik            236       214       0.801  0.9997   yes
  Madis                20         3       0.828  0.8331   NO
  Arko                 32         4       0.797  0.8946   NO
  Ivo                  15         0       0.000  0.0000   NO
```

The players are **not blends**. Restricted to uninterrupted speech they score 0.797 and
0.828 - cleaner than most Päevakaja speakers. They are simply short: three and four
seconds of it in a nine-minute excerpt.

So the refusal reason changes from "you are two people" to "you did not speak
uninterrupted for long enough", which is both true and self-correcting: a full 30-minute
episode carries roughly three times the material, which would put them over the 6 s bar.
That is arithmetic, not a measurement, and is the open question here.

**Read the clean-seconds column as a LOWER BOUND.** These scripts derive a segment's
speaker from its transcript line, because that is all a saved export carries. A line
boundary is not a speaker boundary, so a run that the worker sees whole gets cut in two
here. The live run bears it out - offline this gave Arko 4 s and predicted a refusal; the
extension found more than 6 s and remembered him:

```
[diar] cluster 2 (236s)  ->  stored
[diar] cluster 1  (33s)  ->  stored
[diar] cluster 3  (19s)  NOT remembered: only 3.2s uninterrupted, under 6s
[diar] cluster 0  (16s)  NOT remembered: only 3.9s uninterrupted, under 6s
```

Two of four remembered, against one of four before the change - and the one that used to
be stored carried 3.5% of somebody else's speech, where this one carries none. The two
refusals are now honest and self-correcting rather than final.

## What cross-recording voice memory still needs (2026-08-10)

**Shipped as experimental, off by default.** It works on a handful of clearly different
voices and degrades in two ways that are now measured rather than suspected. Turning it on
is an informed choice and the panel says so, on the control and again on the edge.

### It is weaker inside one session than across episodes

The threshold was validated on **2444 cross-episode centroid pairs: zero false matches at
0.75.** That is the easy case, and nobody said so at the time - different episodes mean
different mics, rooms and days, and the channel difference does some of the separating for
you. Two guests in one studio share all of it.

Measured on the human reference (`same_session_pairs.mjs`), pairs of *different reference
speakers within one recording*:

```
748 pairs   4 at or above 0.75 (0.53%)   max 0.802   p99 0.643   median 0.189
```

And all four are the same two people in `nr-22088`, in all four repeat captures
(0.764, 0.802, 0.786, 0.774) - a genuinely confusable pair, not noise. Observed live:
a profile stored from the first half of a Kuldvillak episode took over a second player in
the second half. Same studio, same mics, same day, two men.

*(A first version of this measurement used the diarizer's own labels and reported nine
"false matches". Those were over-splits - one person appearing as two chips, which this
pipeline does on purpose - landing on top of themselves. Use the reference.)*

### The store size is the real limit, and 200 is not neutral

`identifyClusters` takes the **maximum over every stored profile**. Each remembered voice
is another chance to clear the bar by accident, and a fixed threshold has no idea how big
the gallery is. With per-pair false-accept p, the chance one speaker is misnamed is
`1 - (1 - p)^N`:

|                         stored voices | same session (p=0.53%) | across episodes (p<=0.12%) |
| ------------------------------------: | ---------------------: | -------------------------: |
|                                    10 |                     5% |                         1% |
|                                    50 |                    23% |                         6% |
|                                   100 |                    41% |                        12% |
| **200** (`MAX_STORED_VOICE_PROFILES`) |                **65%** |                    **22%** |

Per *speaker*; a four-speaker recording compounds it again. So the cap is not a safety
limit, it is roughly where the feature stops working. (Superseded: the cap is 50, and only
named voices count towards it - see "Only named voices are stored" below.)

### AS-norm, built 2026-08-10

**Removed 2026-08-22 - see "AS-norm, removed". The rest of this section is how it was built
and why; none of it ships.**

Item (1) below is done. Identification now scores with adaptive symmetric normalisation
against a cohort of 62 anonymous Estonian broadcast voice prints
(`public/models/cohort/`, 47 KB, built by `build_cohort.mjs` from the same pools).

Measured leave-one-pool-out, 124 reference speakers (genuine = one speaker's segments split
in half by time) against 15038 impostor pairs:

|                          |       EER |          FAR 0.1% costs | misnamed at N=50 |
| ------------------------ | --------: | ----------------------: | ---------------: |
| raw cosine (was shipped) |     0.72% |     89% of true matches |            11.9% |
| AS-norm                  | **0.14%** | **17%** of true matches |         **4.9%** |

The EER is five times better, but the number that mattered is the second column: being
strict used to cost almost everything, and now it costs a sixth. The first operating point
was 0.1% false accepts, `IDENTIFY_NORM_THRESHOLD = 4.0`, with `MAX_STORED_VOICE_PROFILES`
down from 200 to 50 to bound the compounding at ~5%. **Both of those were then superseded -
see the next section.**

### Only named voices are stored, and what that does to the threshold (2026-08-10)

Every cluster the diarizer produced used to be written to storage, named or not. In
practice that meant a store of 43 voices behind a handful of names - so `N` in
`1-(1-p)^N`, and with it nearly all of the wrong-name risk, was being paid for anonymous
prints that bought nothing: matching one shows the same "Kõneleja N" chip as matching
nothing. Voices are now held in memory until a name is typed onto them
(`pendingVoiceProfiles` in `background.ts`), and an existing store is pruned once on
startup. The one real cost is that an unnamed voice no longer accumulates speech across
recordings before being named.

That moves `N` from the forties to a handful, which invalidates the threshold chosen for
the forties. Re-measured on the same 124 speakers / 15038 impostor pairs:

| threshold |    FAR |   misses |  N=3 |  N=5 | N=10 |  N=25 |
| --------: | -----: | -------: | ---: | ---: | ---: | ----: |
|      3.00 | 0.446% | **0.0%** | 1.3% | 2.2% | 4.4% | 10.6% |
|      3.25 | 0.246% |     2.4% | 0.7% | 1.2% | 2.4% |  6.0% |
|      3.50 | 0.193% |     6.5% | 0.6% | 1.0% | 1.9% |  4.7% |
|      4.00 | 0.120% |    16.9% | 0.4% | 0.6% | 1.2% |  2.9% |

`IDENTIFY_NORM_THRESHOLD` is now **3.0**: the last point on the grid that misses nothing.
Below it FAR rises for no gain in recall; above it recall starts being paid for. Against
the old arrangement it is better on *both* axes - 2.2% misnamed at five stored voices,
where 4.0 gave 4.2% at forty-three.

What 4.0 cost is not hypothetical: on 2026-08-10 a live Päevakaja capture refused a genuine
speaker at **z=3.06, cosine 0.776** - above the raw 0.75 bar that AS-norm replaced. The
same run matched another voice correctly at z=6.73, and the misses came with over-splitting
(one speaker arriving as a 71 s and an 86 s cluster), which is a separate lever.

Caveat: 0.0% is 0 of 124, so the true miss rate could be as high as ~2.4%. And if a store
ever grows past ~25 named voices, 3.0 gives 10.6% and needs revisiting.

**A first run said AS-norm did not help** (EER 0.62%, no better than raw at any useful
operating point). The parameter was wrong, not the method: textbook AS-norm keeps only the
nearest few hundred of a cohort of thousands, and keeping the nearest 40 of 62 is mostly
noise. EER by top-K: 10 -> 0.68%, 20 -> 0.63%, 40 -> 0.62%, 80 -> 0.16%, all -> 0.13%.

**The highest cohort score is dropped.** The cohort is Estonian broadcast speech and so is
much of what this extension gets pointed at, so a speaker can be IN it - and a voice
normalised against itself has its mean pulled up by its own near-perfect score, making the
person we most want to recognise the hardest to. Costs 0.01 points of EER.

Two caveats on the numbers. Genuine pairs are two halves of the same recording, which is
easier than two different days - there is no cross-show identity annotation to do better
with. And the cohort used in measurement was leave-one-pool-out (~110 prints, some the same
person repeated); the shipped one is 62 deduplicated people, and the top-K sweep says
bigger is better, so the shipped cohort may be slightly worse than measured. Both want
re-measuring when more annotated material exists.

### What would make it hold

In the order the evidence supports, not in the order of effort:

1. ~~**Score normalisation (AS-norm or similar).**~~ **Done** - see above. It did not turn
   the feature into something that survives hundreds of voices; it made fifty affordable
   where fifty used to be hopeless. The residual error is embedding-space overlap between
   similar voices, and normalisation cannot invent information that is not there.
2. **AS-norm on the registry's SEGMENT matches.** It is applied to the registry's
   centroid match (2026-08-10), which is the same comparison identifyClusters makes and so
   inherits the same measurement. The three per-segment matches - the fast path where a
   0.5 s segment is assigned straight to a stored profile - are still raw cosine against
   `REGISTRY_THRESHOLD`, because AS-norm was measured on centroids built from tens of
   seconds and never on segments. Measuring it there is its own job: genuine and impostor
   pairs of single segments against profile centroids, which the saved pools can supply.
   Only reachable above `HDBSCAN_MAX_SEGMENTS`, i.e. recordings over about 3 h 40 min.

   **The same path is also still scored per PRINT, not per person.** `identifyClusters` was
   changed on 2026-08-11 to combine an identity's prints into one vector before scoring,
   precisely so somebody with five prints does not get five chances to clear the bar -
   `1-(1-FAR)^N` counted in prints instead of people. `assignByRegistry` still loops over
   individual profiles, so on the long-recording path that protection is absent. Not
   implicated in the 2026-08-11 runaway, which was a fifteen-minute episode on the HDBSCAN
   path, but it is the same defect waiting on a longer one.
3. **A margin, not just a bar.** Require the best match to beat the runner-up by some
   distance. Cheap, catches the "two plausible candidates" case that produced the live
   failure, and is measurable on the saved pools today.
4. **Split `REGISTRY_THRESHOLD` in two.** One constant currently does two jobs with very
   different signal: matching a single 0.5 s segment in the registry, and matching a
   cluster centroid built from tens of seconds in `identifyClusters`. The measurement that
   rejected 0.85 was about the *segment* job; nobody has measured the centroid job on its
   own, and a centroid deserves a stricter bar.
5. ~~**Lower `MAX_STORED_VOICE_PROFILES`, or expire by age.**~~ **Done, and then done
   better.** 200 came down to 50 from the error rate; then storing only named voices
   attacked N at the source, which is worth far more than any cap - see above.
6. **Then re-measure.** The cost of any stricter rule is missed true matches, and that
   cannot be measured with what is on disk: the reference has **no cross-show identity
   annotation** in the file this was read from (0 rows of 5006 carry `reference_person`).
   **The annotation exists in a different file in the same folder, and this paragraph is
   wrong - see "Cross-recording pairs, measured against the identity annotation".** Somebody has to label recurring
   speakers across episodes before the trade-off can be scored rather than guessed.

Until at least (1) or (2) exists, the honest ceiling is a few tens of voices that do not
sound alike.

### Several prints per person (designed 2026-08-10, built 2026-08-11)

Recognising a person across recordings is the point of the feature, not a bonus - so this
is how it gets from "a handful of named regulars" to something that actually learns.

**What was built**, in `src/voice/gallery.ts` and the places that use it - the worker when a
recording adds a print, the background when the panel names a voice or trims the store:

- **Scoring is per PERSON, not per print** (`identifyClusters`). An identity's prints are
  combined into one seconds-weighted vector and scored once. Taking the best of several
  prints would have put N back into `1-(1-FAR)^N` counted in prints instead of people -
  quietly undoing the change that made the feature viable at all.
- **A confident match collects the current recording as another print.** Gated three ways:
  the print must qualify on its own (`REGISTRY_MIN_PROFILE_SECONDS`, `PROFILE_MIN_COHERENCE`),
  the match must clear a harder bar than the one that merely shows a name, and the print
  must agree with the identity's existing prints at `GALLERY_ADD_MIN_SIMILARITY`. Writing
  into somebody's identity is permanent and invisible; showing a wrong name costs one label
  in one transcript. The two deserve different bars.
  *(The two bars were z-scores, 4.0 against 3.0, until AS-norm was removed on 2026-08-22.
  They are now cosines, `GALLERY_ADD_THRESHOLD` 0.85 against `IDENTIFY_COSINE_THRESHOLD`
  0.75 - the asymmetry is the point, not the scale.)*
- **`GALLERY_MAX_PRINTS` = 10**, and the print dropped is the one that says least the others
  do not. It was 5, pruned newest-first, until 2026-08-22: a real store showed three of one
  identity's five slots holding a single observation at cosine 0.999, while the print
  covering a different room sat at 0.72 from the rest and was the oldest - so recency would
  have evicted exactly the one worth keeping. `prunePrints` now keeps the newest and then
  chooses farthest-first, and the background calls that same function rather than carrying
  its own copy of the policy - the copy had already drifted once, at 5 against 10. A print
  that says nothing a sibling does not is refused outright now (`GALLERY_DUPLICATE_SIMILARITY`),
  which is what makes a slot worth having.
- **Every print of a named identity carries the name.** Necessary, not tidy: pruning must be
  free to drop any print, and `dropUnnamedStoredVoices` sweeps unnamed profiles at startup,
  so an unnamed print would vanish on the next launch.
- **The store's limit counted people**, not profiles. Trimming by profile would have let ten
  well-covered people fill a fifty-profile store and then started amputating prints from the
  identities that had earned them.
  *(Superseded 2026-08-22: it does not evict at all now. Every stored voice is one the user
  named, so "drop the oldest person" threw away deliberate work silently. The number became
  `VOICE_STORE_WARN_ABOVE` - a line the panel reports, not a capacity.)*
- **The panel shows one row per person**, with the print count (`4× · 240 s`), and deleting
  a row deletes all of that person's prints.
- **Name autocomplete on the rename field.** The one genuinely new piece of UI, and the one
  that must not be skipped: "Jaan tamm" typed where "Jaan Tamm" was meant creates a second
  person sharing none of the first one's evidence, and the two then compete on every pass.

The design and its reasoning follow.

**The shape.** A stored identity holds **several voice prints, one per recording**, never
folded into a single centroid. Where a comparison needs one vector, the identity's centroid
is computed on the fly as the **seconds-weighted** mean of its prints - 200 s of somebody
must not count the same as 10 s. The mean is a derived value, so nothing is ever destroyed.

**Why not average them into one, which is the obvious thing.** Because averaging on match
is not "keeping the profile fresh", it is **greedy online centroid linkage** - one
irreversible merge decision per recording, taken without the data that has not arrived yet.
Two things say no:

- This project has already measured that method against the alternative and it lost:
  HDBSCAN 5.5% median DER against average linkage's 10.6%, with an eightfold tighter
  spread. Running the losing method *online*, one point at a time, is strictly worse than
  the offline version that lost.
- Diarization inside a recording works precisely because it does the opposite: it waits
  until Stop and clusters the whole pool globally. Cross-recording identification is the
  same problem one level up, and **clustering needs the points**. An averaged centroid
  throws the points away and keeps a running summary that can never be revisited.

Keeping the prints also preserves a diagnostic that averaging silently destroys: **how well
an identity's prints agree with each other**, the same coherence measure behind
`PROFILE_MIN_COHERENCE`. If someone's prints stop agreeing, that identity is probably two
people, and the extension can say so instead of averaging them into a description of
nobody.

**Does more material actually help?** Measured before designing anything further, because
if it does not, none of this is worth building. `enrol_growth.mjs`, 124 speakers, each cut
into three equal-time thirds A|B|C, enrol on A vs A+B, test on C, AS-norm as shipped,
leave-one-pool-out cohort:

| enrolment            |   EER | FAR at 95% recall |      FAR at **100%** recall |
| -------------------- | ----: | ----------------: | --------------------------: |
| one third            | 0.31% |            0.266% | **4.302%** (threshold 1.56) |
| two, averaged        | 0.30% |        **0.180%** | **0.306%** (threshold 3.15) |
| two, separate prints | 0.31% |        **0.180%** |     0.339% (threshold 3.04) |

Doubling the material cuts per-pair FAR by a third at 95% recall - modest. The real result
is the last column: the threshold at which *no* true match is missed goes from 1.56 (FAR
4.3%) to 3.15 (FAR 0.31%), a fourteenfold difference, and the genuine p05 rises 3.16 ->
3.62. **More material barely moves the typical match; it cuts off the tail** - which is
exactly where the failures live. The live miss that prompted all of this was z=3.06.

Note that averaged and multi-print score **identically** (0.180% both). The argument for
keeping prints separate is reversibility and re-clusterability, *not* accuracy - an earlier
claim that mean-of-scores would beat mean-of-centroids was wrong, and the measurement says
so.

**Who adds a print.** The **system**, automatically, on a confident match; the user's power
is removal, not consent. The alternative - the user confirms each one - was considered and
rejected because it fails in exactly the case that matters: when the match is *correct*
the user does nothing, so the gallery would only ever grow through mistakes, and the
cross-channel benefit that is the entire point would never arrive.

Automatic addition is a write permission, so it needs two gates:
- a **confident** match, on a higher bar than the one that shows a name
- the new print must be **close enough to the existing prints** of that identity, or it is
  not that person, it is somebody who happened to pass by

**UI, deliberately almost none.** The correction mechanism already exists: a wrong match is
fixed by **renaming the speaker in the transcript**, which should move the print to the
right identity. That is the flow the user already uses, so no new screen is needed.

1. **Name autocomplete on the rename field.** The one genuinely new element, and the one
   that must not be skipped: without it "Jaan tamm" and "Jaan Tamm" become two identities and
   the gallery fragments on typos.
2. **Print count in the "Hääled" row** - `Jaan Tamm · 4 salvestust · 240 s`. Nearly free,
   and it says the thing that matters: how well covered that voice is.
3. **Deleting a single print: deferred.** Deleting the whole voice already exists. Building
   a per-print row before anyone has hit the case is building on a guess.

**Left open, honestly:**
- The **cross-channel gain is unmeasured and cannot be measured** with what is on disk. The
  thirds above come from *one* recording, so they show that more material helps, not that
  material from a different room and microphone helps more - which is the whole hope. The
  file read here has no cross-show identity annotation (0 of 5006 rows carry
  `reference_person`) - but the folder does, in blind_validation_30_annotation_blocks.csv.
  Everything above this line is measured; this was not, and now can be.
- **Weighted vs unweighted across prints.** Weighted is chosen and is statistically right.
  But unweighted would give every recording equal say, and equal representation of rooms
  and microphones is arguably what removes the nuisance direction. Unmeasured.
- **Re-clustering the gallery** - the thing keeping prints makes possible, and the part that
  was NOT built: periodically cluster all stored prints globally, so earlier splits and
  merges can be *revised* rather than only accumulated. If this is ever built, the user's
  names and manual merges must enter as **must-link / cannot-link constraints**, not as
  inputs, or re-clustering could silently rename somebody after the fact.
- **The three gate values are reasoned, not measured.** 4.0 is the old 0.1%-false-accept
  operating point reused for the job it was originally chosen for, the agreement bar borrows
  `PROFILE_MIN_COHERENCE`, and 5 prints is a guess about where the returns stop. The one
  thing that IS measured is that the second print matters - the rest awaits the same
  cross-show annotation everything else here is waiting for.

## A raw-cosine floor beside the AS-norm bar: measured, rejected (2026-08-12)

**Overturned 2026-08-22.** The floor is now the only bar - see "AS-norm, removed",
which also explains why the "cannot be calibrated" conclusion below was
answerable with data that already existed. Kept because the protocol and the trap it fell
into are worth reading.

Do not propose this again without reading this section. It is an attractive idea, it is
cheap to build, and the data says it buys almost nothing.

**Where it came from.** Live identification logs show matches being *considered* at raw
cosines of 0.43-0.58 - `cos 0.429`, `cos 0.489`, `cos 0.578` - which look far too loose for
"this is the same person". The theory was that AS-norm is doing all the work: it asks "is
this remarkable compared to how close each side gets to strangers", so a voice that sits far
from the 62-print cohort has a low stranger-mean and gets a high z at a modest cosine. Add a
plain-cosine floor beside the z bar, the reasoning went, and those go away - the same shape
`GALLERY_ADD_MIN_SIMILARITY` already has on the write path.

**Measured** with `experiments/paevakaja_30_validation/probes/cosine_floor.mjs`, same
protocol as `asnorm_threshold.mjs`: 10 pools, 124 reference speakers, genuine = the two
time-halves of one speaker, impostor = different speakers within and across pools, cohort =
leave-one-pool-out. 124 genuine pairs, 15038 impostor pairs, at the shipped bar z >= 3.

```
genuine  cosine:  min 0.661   p01 0.804   p05 0.843   median 0.941
impostor cosine:  median 0.182   p99 0.603   max 0.976

at z>=3 alone:  124/124 genuine accepted,  67/15038 impostors accepted
  those 67 by cosine:  min 0.409   MEDIAN 0.875   max 0.976

floor   genuine kept   impostors through   FAR      misnamed at N=5 / N=25
0.00    124/124        67/15038            0.446%   2.2% / 10.6%
0.45    124/124        61/15038            0.406%   2.0% /  9.7%
0.55    124/124        58/15038            0.386%   1.9% /  9.2%
0.65    124/124        54/15038            0.359%   1.8% /  8.6%
0.70    123/124        54/15038            0.359%   1.8% /  8.6%
```

**The premise was wrong.** The false accepts that clear z >= 3 have a **median cosine of
0.875**. They are not weak matches inflated by normalisation - they are genuinely similar
voices, which is the one thing no normalisation and no floor can help with. The floor cuts
at the bottom of a distribution that has almost nothing in it: 13 of 67 at best, FAR 0.446%
-> 0.359%.

**And the number it would be calibrated on is the wrong number.** The genuine pairs here are
two halves of ONE session - median cosine 0.941, minimum 0.661. That is within-session
variation. The live cross-recording matches this was meant to police sit at 0.43-0.58, an
entirely different regime. "0.65 loses no true matches" is true of this measurement and
almost certainly false of the case it would be applied to. Until there is cross-show
identity annotation (still 0 of 5006 rows in THAT file carry `reference_person`; the
annotation blocks file beside it does have it), a floor cannot be
calibrated at all, only guessed - and guessing a constant here is exactly what produced the
`GALLERY_ADD_NORM_THRESHOLD` 4.0 -> 5.1 overshoot that stopped the gallery learning
altogether.

### False accepts by cosine, and the 13 low-cosine ones

Prompted by an objection from live use: AS-norm had not visibly changed anything, and without
it men and women had not been confused. Both halves of that deserved a measurement rather
than an argument, and the answer is split.

```
old rule: cos >= 0.75    true 123/124   false  94/15038   FAR 0.625%   N=25 14.5%
                         those false accepts by cosine: min 0.764  median 0.803

new rule: z >= 3         true 124/124   false  67/15038   FAR 0.446%   N=25 10.6%
                         those false accepts by cosine: min 0.409  median 0.875

both together            true 123/124   false  54/15038   FAR 0.359%   N=25  8.6%

admitted by z but NOT by the old cosine bar:  13 impostors (cos 0.409-0.602), 1 genuine
```

**AS-norm did earn its place.** 94 false accepts down to 67, and it stopped missing a true
match at the same time - better on both axes, not a trade.

**And the complaint is still right.** Thirteen impostor pairs enter through the new rule
that the old bar would never have allowed, all of them between cosine 0.41 and 0.60. That is
new territory, and it is where a cross-gender confusion would live: 13/15038 is 0.086% and
invisible in an aggregate, but "a man got a woman's name" is far more noticeable than two
similar men being swapped, so a rate that small can still dominate what a user sees.

**This does not rescue the floor, and the reason is one number.** The genuine pairs bottom
out at cosine **0.661**. A floor at 0.65 sits flush against that minimum with no margin at
all - and that minimum comes from two halves of ONE session. Cross-recording genuine pairs
are necessarily lower. So the floor that measures free here would cost an unknown number of
true matches in the only regime it would actually run in, and there is nothing on disk to
measure that with.

The honest state: **the 13 are real, the floor is not calibratable, and the choice between
them is a judgement call, not a measurement.** Nothing was changed.

**Still open, and moved rather than answered:** whether the male/female confusion is real.
This measurement says most false accepts live in the high-cosine group - vectors that
genuinely are close - which no threshold helps with; the 13 low-cosine admissions are the
only place a normalisation-induced confusion could be. Telling those apart needs gender
labels, and there are none: the cohort is 62 bare 192-value vectors, and the reference CSV
has no gender column.

## A corpus-scale AS-norm cohort: built, measured, and most of the win was leakage (2026-08-20)

**Superseded 2026-08-22: AS-norm was removed entirely. The comparison below also turns out to
be confounded - see "Two things the record should not overstate" in "AS-norm, removed".**

The shipped cohort is 62 prints. A sibling annotation project has a 1000-episode Päevakaja
corpus, and an AS-norm cohort of 2175 prints already built from it. The obvious move is to
take that file. It cannot be taken, and the reason is worth remembering.

### Two things called ECAPA-TDNN, both 192-d, entirely different spaces

The annotation cohort was embedded with NeMo's `ecapa_tdnn`. The extension runs WeSpeaker's
`voxceleb_ECAPA512_LM`. Same architecture family, same output width, different training and
different learned basis - a cosine between them is meaningless. The file would have loaded
without complaint, the dimensions would have matched, and every z-score would have been
noise. **Check the embedder, not the shape.**

### Rebuilding it in the extension's space

`scripts/wespeaker_cohort/` in the annotation project holds the diarization constant (the same
NeMo scale-4 subsegments and cluster labels) and swaps only the embedder, using the
extension's own kaldi fbank parameters and its own ONNX file. Verified rather than assumed:
the Python fbank matches the extension's TypeScript fbank to **1.8e-4** on a synthetic
waveform, which is float32 rounding.

**The trap that nearly produced a silently bad cohort.** The first run kept zero clusters -
every coherence landed at 0.48-0.60 against the 0.75 gate. It would have been easy to
conclude the corpus was dirty and lower the gate. The real cause: NeMo subsegments are ~0.5 s
and were being embedded one at a time, and **ECAPA cannot describe a speaker from half a
second**. The extension never asks it to - it pools contiguous spans into runs (gap <=
`SEG_POOL_MAX_GAP_SECONDS`) and embeds the run. With runs of ~6-7 s, coherence is 0.91-0.94.
A gate rejecting everything is a claim about the input, not always about the data.

965 episodes, 62.8 minutes on CPU, 8130 cluster prints.

### The dedup is the opposite of what it looks like

Selecting prints greedily with a 0.60 dedup - copied from the annotation build, and correct
there - gave 1249 prints and an EER of 0.72%, which is **exactly the raw-cosine EER**.
AS-norm was doing nothing at all, at every top-K from 20 to 1300.

The cause is that dedup and AS-norm want opposite things. Dedup exists to stop one anchor
appearing three hundred times; AS-norm reads **how crowded the neighbourhood around a voice
is**. Cutting every print that resembles another leaves every voice with an identical, empty
neighbourhood, and the normalisation has nothing to read. Measured, FAR at fixed recall:

```
                        keep 95%   keep 85%   keep 70%
dedup 0.60  (1249)       0.293%     0.239%     0.186%
dedup 0.80  (2665)       0.213%     0.213%     0.106%
dedup 0.90  (3783)       0.120%     0.106%     0.000%
dedup 0.99  (4000, capped) 0.585%   0.033%     0.000%
62-print baseline        0.193%     0.120%     0.066%
```

### And then most of that improvement turned out to be leakage

The cohort excludes the 30 validation **episodes**. It cannot exclude the validation
**people** - Päevakaja anchors appear in hundreds of other episodes, and the corpus has no
identity annotation (0 of 5006 rows carry `reference_person`). `cohortStats` drops the single
nearest cohort entry for exactly this reason, which is enough at dedup 0.60 where each voice
appears once, and not enough at 0.90 where it can appear many times.

Measured with `experiments/.../cohort_leakage.mjs` - how many cohort prints sit near each
evaluation speaker, then the same comparison with each speaker's own neighbours removed:

```
prints near an evaluation speaker (3783-print cohort):
  >= 0.661 (the same-person floor): median 8, max 29, 111 of 124 speakers
  >= 0.850:                         median 2, max  9,  68 of 124
  nearest: 0.971
```

**The shipped 62-print cohort is worse in kind**: its nearest print to an evaluation speaker
is **1.000**, because `build_cohort.mjs` built it from these very pools. So the honest
comparison applies the same removal to both. FAR at the shipping threshold z=3.0, each
speaker's own neighbours (>= 0.661) removed from their background:

```
62-print cohort     1.490%
3783-print cohort   0.625%     2.4x better
```

At fixed recall the gap nearly closes (0.359% vs 0.386% at keep-95%, and the 62-print cohort
is marginally ahead at keep-85%), which is within the resolution of 124 genuine pairs.

**So: the corpus cohort is better, at the operating point that ships, by less than the first
measurement said.** The headline "0.120% against 0.446%" was mostly speakers grading
themselves. Recorded here because that number was reported before it was checked, and it
looked entirely plausible.

**What cannot be settled with this corpus:** removing prints above 0.661 removes leakage and
legitimate near-neighbour density *at the same time* - the two are the same prints. Both
columns above are therefore understated by an unknown amount. A clean answer needs
person-level exclusion, which needs identity annotation that does not exist.

### Adopted 2026-08-20, reverted 2026-08-21, and the live test is the only clean number here

It was shipped as an experiment - 3783 prints, `COHORT_TOP_K` 110, and the two z thresholds
moved to keep their operating points. It recognised **nobody**.

The controlled comparison, one episode recorded twice against the same store of 8 named
voices, with nothing changed but the cohort and the thresholds it carries:

```
                        big cohort, bar 4.0    62-print cohort, bar 3.0
clusters                        12                      11
stored voices                    8                       8
RECOGNISED                       0                       3
```

Same audio, same store, one variable. **That is the only measurement in this whole section
taken on the thing the feature actually does**, and it points the other way from every
proxy above it.

### The trap underneath it, which is worth more than the cohort

The thresholds tried on the big cohort - 2.5, then 4.0 - were both picked by the rule "the
strictest bar that misses none of the 124 genuine pairs". Those pairs are **two halves of
one session**: same room, same microphone, minutes apart. Real cross-recording matches, read
off the live logs, sit at **z = 1.3 to 3.9**. So the rule was being applied to a
distribution that has almost nothing to do with the one the bar judges, and a bar that
measured as costing nothing recognised nobody at all.

This applies to `IDENTIFY_NORM_THRESHOLD` = 3.0 as well. It is back not because the
measurement behind it is sound - it is not - but because it has run on live material for
weeks. Every number in this file derived from within-session genuine pairs is suspect in the
same direction, and the fix is not a better cohort but genuine pairs from DIFFERENT
recordings, which needs the cross-show identity annotation that does not exist.

The corpus cohort and its build pipeline are kept in the annotation project. Reviving it needs
a way to measure on cross-recording pairs first; without that there is no honest way to
choose its thresholds, and this attempt is what that looks like.

## AS-norm, removed (2026-08-22)

The cohort is gone: `speaker/asnorm.ts`, `public/models/cohort/`, `COHORT_TOP_K`,
`IDENTIFY_NORM_THRESHOLD`, `GALLERY_ADD_NORM_THRESHOLD`, and the `scoreCentroid` hook in the
registry. Identification and gallery writes are plain cosine against
`IDENTIFY_COSINE_THRESHOLD` = 0.75 and `GALLERY_ADD_THRESHOLD` = 0.85.

**What forced it.** Two names on the wrong people in one 20-minute episode, both across
gender: a male guest labelled with a female host's name, a female guest with a male host's.
Neither was a mixed cluster, so the coherence gate added the day before did not apply.

### The measurement

`probes/accept_margin.mjs` and `probes/raw_vs_norm.mjs`: all 11 saved pools, 146 cluster
centroids, scored against an exported store of hand-named voices (20 prints, 10 named people). This is
the first measurement in this file taken on **cross-recording** pairs of **cluster
centroids** - the thing the bar actually judges - rather than on two time-halves of one
session.

Best cosine per cluster, and the highest z the cohort gave anything in that band:

```
cos          clusters   max z    cleared z>=3.0
0.0-0.5        58        1.90     0
0.5-0.7        30        2.85     0
0.7-0.8         1        3.09     1     <- genuine
0.8-1.0        16        8.41    16     <- all genuine
```

Per pool, the highest scoring clear non-match against the lowest clear match, in both scales:

```
                                cos: miss  match | z: miss  match
nr-22088_r1758                       0.62  0.88  |   2.95  3.68
nr-22088_r2007                       0.62  0.81  |   2.94  3.15
nr-22088_r2037                       0.63  0.81  |   2.97  3.14
paevakaja-nr-21013                   0.46  0.86  |   1.90  4.48
paevakaja-nr-22143                   0.64  0.90  |   3.26  4.06
paevakaja-nr-22143_teine_jooks       0.64  0.90  |   3.27  4.07
paevakaja-paevakaja-nr-19117         0.55  0.92  |   2.65  4.27
paevakaja-paevakaja-nr-19798         0.61  0.94  |   2.84  4.22

worst-case gap, cosine:  +0.165
worst-case gap, z:       -0.123
```

**The decisive number is the negative one.** In `nr-22143` a cosine-0.643 stranger scores
z 3.27; in `nr-22088_r2037` a cosine-0.808 genuine match scores z 3.14. The normalisation
ranks the stranger **above** the match, in both repeat captures of that pool. No threshold on
that scale separates them, so this is not a tuning failure - AS-norm was reordering pairs
that cosine had already separated with 0.165 of margin.

The mechanism is the one the 2026-08-12 chapter theorised and then dismissed: a cluster
sitting far from the whole cohort gets a small `std`, and a modest cosine divided by a small
number becomes a large z. That chapter dismissed it because the false accepts it could see
had a median cosine of 0.875 - but it was looking at within-session half-splits, where
everything is high. On cross-recording centroids the inflated-low-cosine case is not a tail,
it is the failure.

**AS-norm never gave a genuine match that cosine missed.** Every cluster clearing z >= 3.0
is at cosine 0.643 or above, and every cluster at cosine 0.797 or above clears it. The
accepted set is `{cos >= 0.797}` plus two impostors. The balance sheet is empty on one side.

### Why the 2026-08-12 conclusion no longer holds

"A raw-cosine floor: measured, rejected (2026-08-12)" concluded that a floor is uncalibratable
until cross-show identity annotation exists, because the genuine pairs on hand bottom out at
cosine 0.661 and are all within-session.

That annotation does exist, in a working voice store: **a store of hand-named
voices is cross-show identity annotation.** Scored against it, cross-recording genuine
matches bottom out at **0.797**, not below 0.661 - higher, not lower, because these are
cluster centroids built from tens of seconds rather than half-splits of a single speaker's
segments. The earlier reasoning had the direction of the correction backwards.

### Limits of the cohort comparison

**The big cohort was never cleanly beaten.** The 3783-print cohort was tested at a bar
carried over from a differently-scaled score, so "recognised nobody" mixes cohort size with
an uncalibrated threshold. What is established is that both cohorts lose to cosine, not that
bigger is worse.

**What shipped was S-norm, not AS-norm.** `COHORT_TOP_K = 1000` against 62 prints makes
`keep = min(1000, 61)`, so the top-K selection - the *adaptive* part - never ran. The
normalisation this file has argued about for twelve days was the non-adaptive kind.

**And the class labels here are partly circular:** "clear match" was defined as cosine >= 0.8
and "clear miss" as < 0.7, which guarantees cosine separates them. The ordering inversion does
not depend on that - it only needs cosine 0.643 and cosine 0.808 to be different people, which
no labelling rule is doing any work to establish.

### What would bring it back

A recording where cosine misses a genuine match that normalisation would have caught. Or a
move to genuinely mixed material - telephone, field recordings, YouTube alongside broadcast -
where there is cross-channel variance to divide out; the one YouTube pool measured here has
its nearest stranger at cosine 0.43, nowhere near anything. Even then the first thing to try
is **within-recording** normalisation, using the other clusters of the same recording as the
impostor set: no shipped cohort, no channel mismatch, nothing to keep in sync.

The scripts and the build pipeline stay in the annotation project. A sibling project got a real
gain from AS-norm on two-participant material, so this is a verdict about our material, not
about the method.

### Within-recording normalisation: measured, changes no decision

The best surviving version of the AS-norm idea drops the shipped cohort and uses **the other
clusters of the same recording** as the impostor set. It is channel-matched by construction,
needs nothing kept in sync, and asks a question that actually bites: not "is this cluster
near Jaan Tamm" but "is it nearer to him than the other people in this studio are".

Two forms, and the difference decides everything:

- **As a z-score** - divide by the standard deviation of those impostor scores. Do not do
  this. A recording has 2 to 23 clusters, so the estimate comes from 1 to 22 samples, where
  61 was already noisy enough to inflate a 0.643 stranger to z 3.27. The impostor set is also
  contaminated *by construction*: when the diarizer splits a host in two, the target speaker
  is in his own impostor set - which is the exact material `resolveRivalClaims` exists for.
- **As a rank/margin** - cosine to the claimed person, minus the best cosine any other cluster
  of that recording reaches to the same person. No variance estimate, so a handful of clusters
  is enough.

Measured with `probes/within_recording_margin.mjs`, 146 clusters over 11 pools against the
same store:

```
                    margin (cos to the claimed person - best any other cluster reaches)
17 named            min +0.261   p25 +0.331   median +0.405   max +0.717
2 known false       +0.139, +0.140
129 unnamed         median -0.116   p95 +0.179   max +0.434
```

**The margin separates.** A bar at 0.20 keeps all 17 names and rejects both false accepts,
and nothing genuine sits below 0.261. The rank form of the idea is real.

**And it is redundant.** Both false accepts are at cosine 0.610 and 0.609, already under the
0.75 naming bar. Over 146 clusters the margin rule changes **no decision at all**. Building it
would add a constant and a code path for zero measured gain, which is the same trade that
just cost us the cohort.

So: not built. It becomes relevant the first time a wrong name clears cosine 0.75 - the only
failure the shipped bar cannot see - and at that point the design and the operating point are
already here, plus a genuine positive to calibrate against.

**Its limit, stated so it is not forgotten:** the 0.20 bar rests on **two** negative examples.
Two points are not a distribution, and half this file is warnings about exactly that.

Note also that margin **alone** would be a bad rule: the unnamed clusters reach +0.434 at the
top. It only works beside the cosine bar, never instead of it.

## Cross-recording pairs, measured against the identity annotation (2026-08-22)

Nine places in this file say some version of "cross-show identity annotation does not
exist", and one of them was used to conclude that a cosine floor "cannot be calibrated at
all". The sentence they all trace to is:

> 0 of 5006 rows carry `reference_person`

That is true, of `reference/blind_validation_30_raw_rttm_segments.csv` - the file the
harnesses read, because the regression test needed `speaker_cluster` and took it from
there. Beside it, in the same folder, in this repository:

```
blind_validation_30_raw_rttm_segments.csv   5006 rows,  0 named
blind_validation_30_annotation_blocks.csv   3154 rows,  2763 named, 358 people
```

Hand annotation, real names, `show_id` + `start_seconds` + `end_seconds` +
`speaker_cluster`. **53 of those people appear in more than one show.** Nothing was
missing; one file was being read and its neighbour was not.

### Results

`scripts/cross_show_truth.mjs` builds one print per (show, person) from the saved pools -
long runs only, seconds-weighted, the way a stored voice is built - and compares them.
Repeat captures of one show are excluded, so a "genuine" pair is always two different
recordings.

Six of the eleven pools are distinct shows, giving 77 prints over 69 people:

```
GENUINE cross-recording pairs      9    min 0.777  p25 0.792  median 0.840  max 0.976
IMPOSTOR pairs                  2917    median 0.170  p99 0.519  p999 0.652  max 0.751

bar              genuine kept        impostors through
suggest  0.65     9/9  (100%)         3/2917  (0.103%)
name     0.75     9/9  (100%)         1/2917  (0.034%)
write    0.85     4/9  ( 44%)         0/2917  (0.000%)
```

**The naming bar misses nothing and lets one impostor through.** That one is Jaan Tamm
against Margus Kivi at **0.751** - over the bar by a thousandth.

### What it corrects

**The gap is 0.026, not 0.165.** The earlier figure - "every stranger 0.64 or below, every
match 0.797 or above" - came from scoring 146 clusters against a store of ten people. Ten
people cannot produce the hard pair; sixty-nine can. 0.75 still sits between genuine and
impostor, but with 0.001 of margin below it rather than 0.11.

**And the false-accept rate has a number for the first time: 0.034%** at the naming bar.
That feeds the arithmetic `VOICE_STORE_WARN_ABOVE` was always meant to rest on -
`1-(1-FAR)^N` per cluster:

```
   N =  50     1.7%
   N = 100     3.3%
   N = 200     6.6%
   N = 400    12.7%
```

Against roughly twenty clusters in a recording that is a 29% chance of at least one wrong
name at fifty people and 74% at two hundred. Which matches what live use shows: occasional
wrong names, caught by eye.

### The cluster count is the assumed term, and it is measurable (2026-08-22)

Twenty is an estimate, and the answer moves a long way with it: at FAR 0.034% and fifty
stored voices, 4 clusters is ~7%, 10 is ~16%, 20 is ~29%. It also matters WHICH clusters
are counted. Every diarization produces scraps - the 2026-08-22 YouTube capture came out
466 s / 2 s / 3 s / 1 s - and a wrong name on a two-second cluster costs one line, so
counting all of them overstates the damage. Only clusters carrying real speech are worth
the term.

That argued for a much smaller number until the material was looked at properly:
**Päevakaja runs about ten substantial speakers and twenty is not unthinkable**, because
each block has its own presenter plus interviewees. The property that makes it good
validation material is the same one that makes it the highest-exposure case for false
accepts.

**And none of it needed estimating (measured 2026-08-23).**
`blind_validation_30_annotation_blocks.csv` holds 3154 hand-annotated blocks over all
thirty shows, each with a person and a duration. Grouping by show and counting distinct
`reference_person` above a speech floor - no pools, no captures, all thirty episodes
rather than the six with embeddings:

```
  speech floor   median   min   max
      any            16     2    28
      >= 6 s         15     2    25
      >= 15 s        14     2    24
      >= 30 s        10     2    22
      >= 60 s         6     2    11
```

So the working estimate was right at the >= 30 s reading and the "twenty is not
unthinkable" was right too: nine of the thirty episodes carry more than twenty people.
`src/info/info.html` assumes twenty and is close to the median once splits and scraps are
allowed for - it was never the conservative figure it looked like.

At FAR 0.0343% and fifty stored voices, the chance that at least one cluster gets a wrong
name:

```
  clusters            N=10   N=50  N=100  N=200
   6  (>= 60 s)        2.0    9.8   18.6   33.7
  10  (>= 30 s)        3.4   15.8   29.0   49.6
  16  (all, median)    5.3   24.0   42.2   66.6
  20  (info.html)      6.6   29.0   49.6   74.6
```

**The honest band at fifty voices is 16-24%**, depending on whether the term counts every
cluster or only the ones whose wrong name would cost something. An earlier claim that only
three or four clusters per show matter, and that 29% was therefore pessimistic, came from
generalising one solo YouTube capture and is wrong by a factor of five for this material.

Two things not to over-read. Annotated PEOPLE are a floor on clusters, since the diarizer
splits some speakers and adds scraps, so the true term is higher than the table. And this
is a statement about PÄEVAKAJA: the 2026-08-22 captures produced 4, 6 and 4 clusters,
because a single-presenter talk is not a news magazine. The cluster count is a property of
the material, and this material is the high end.

### The suggestion bar compounds too, at three times the rate (2026-08-23)

`IDENTIFY_SUGGEST_THRESHOLD` 0.65 lets 3 of 2917 impostor pairs through - **0.103%**,
three times the naming bar. That is the intended trade: a suggestion states nothing, marks
the chip with a question mark and costs one click to dismiss.

It compounds over the same product, so it arrives sooner:

```
  clusters x stored people      expected false question marks
       5 x  59  (observed)                0.3
      16 x  59                            1.0
      16 x 200                            3.3
```

Observed on a 2026-08-23 panel discussion: one cluster offered "Mari Mets" at 0.692
against a store of 59, and she is not in the recording. One false suggestion where 0.3 were
expected - unremarkable on its own.

What it costs is not the click. A transcript carrying three question marks, all wrong,
teaches the reader to dismiss them without looking, and then the one that is right is
dismissed too. The rate is fine and the multiplication is what eats it - the same shape as
every other threshold in this file.

### False accepts by print length: cannot be read from this sample (2026-08-23)

The one impostor pair over the naming bar was 33 s against 37 s, which suggested the
0.0343% is an average over a pool including short prints and that long-long pairs are
safer. The script already bands the impostors by the shorter print's seconds, so this cost
one rerun:

```
  shorter print    0- 10 s   n=370   max 0.623   over the bar: 0
  shorter print   10- 20 s   n=602   max 0.598   over the bar: 0
  shorter print   20- 40 s   n=915   max 0.751   over the bar: 1
  shorter print   40- 80 s   n=757   max 0.652   over the bar: 0
  shorter print   80-  + s   n=273   max 0.546   over the bar: 0
```

**One event cannot be split five ways.** Banding makes the estimate WORSE, not better: zero
events in the 273 long-long pairs puts the upper bound there near 1.1%, thirty times
looser than the 0.0343% the pooled sample gives. Whatever is true of long prints, this
sample cannot say it.

The hypothesis is not even the right shape. The maxima are 0.623 / 0.598 / **0.751** /
0.652 / 0.546 - not monotone, and the single crossing is in the MIDDLE band while the
shortest prints are the safest in it. There is a plausible reason: a very short print is
noise, and noise in 192 dimensions lands far from everything rather than near something.
Only once a print describes a voice well enough can it resemble the wrong one. The one
band that does support the idea is 80 s+, whose maximum of 0.546 sits two tenths clear of
the bar - the widest margin in the table, and still zero events.

**What the same rerun did settle, without being asked:**

```
  name    0.75   genuine kept 9/9 (100%)   impostors through 1/2917 (0.034%)
  write   0.85   genuine kept 4/9 (44%)    impostors through 0/2917 (0.000%)
```

**The write bar refuses 56% of genuine cross-recording pairs.** So a recognised speaker
whose print is not admitted is the ordinary case, not bad luck - the 0.849 near-miss on
2026-08-22 was the rule showing itself. That makes `offerRefusedPrints()` load-bearing
rather than a courtesy: without the offer, the store would decline to learn from more than
half the recordings in which it correctly recognises someone.

### Sample limits

**Nine genuine pairs.** The minimum, 0.777, is one observation, and every threshold argued
from it inherits that. The false-accept rate is one pair in 2917, so its confidence
interval runs from zero to about 0.1%.

**And six shows of thirty.** The other twenty-four are annotated and their audio is on
disk; what is missing is embedding pools for them, which needs the speaker model run
offline rather than through a capture. That is the single cheapest way to make every number
above five times stronger, and it needs no new recording.

## Storing a voice print as int8 (2026-09-20)

The store keeps a 192-dimensional unit vector per print, written to `chrome.storage.local`
as a JSON array of floats - about 3.9 KB each. Persisted as int8 with a per-vector scale it
is a fifth of that, and on the validation corpus the whole store, metadata included, goes
from **1833 KB to 203 KB for 454 prints, 9x smaller**.

The bars that read those vectors were calibrated on the float ones, so the question is not
whether the error is small but whether any pair changes which side of a bar it is on. Every
pair of the 454 prints, scored as stored before and after a round trip through the codec:

| measure                                   | value   |
| ----------------------------------------- | ------- |
| pairs scored both ways                    | 102 831 |
| mean absolute drift in cosine             | 5.3e-4  |
| worst drift                               | 3.1e-3  |
| pairs crossing `IDENTIFY_COSINE_THRESHOLD`|       0 |
| pairs crossing `GALLERY_ADD_THRESHOLD`    |       0 |
| pairs crossing `PROFILE_MIN_COHERENCE`    |       0 |
| pairs crossing `IDENTIFY_SUGGEST_THRESHOLD` |     1 |

One pair in a hundred thousand moves across the suggestion bar, which is the gentlest of the
four: the panel asks a question it would not otherwise have asked, or does not ask one it
would have. No pair changes whether a name is applied, whether a print is written, or
whether a cluster counts as one voice.

**The decode restores unit length.** `cosineSimilarity` is a bare dot product - it does not
divide by the norms - and every one of those bars is calibrated against unit vectors.
Rounding each component breaks that invariant by a little, and the store is the one place
vectors are reconstructed from, so it is the one place the invariant could quietly stop
holding. After the round trip the largest deviation from unit length is 1.9e-8.

Probe: `probes/quantized_store_drift.mjs`.

# Part 9: Microphone, hardware and models

## The same handheld passes in Balanced and falls behind in Quiet (2026-09-20)

A 13-minute Päevakaja capture was run on a Lenovo Legion Go with a Ryzen Z1 Extreme. In
Quiet mode the live pipeline could not keep up. Repeating the test in Balanced mode kept
the transcript usable in real time, and the Stop-time final diarization pass completed
quickly.

This was a qualitative device smoke test, not a benchmark: wall times, package power,
temperature and backlog were not recorded. It therefore does not establish a minimum CPU
requirement. It does show that the same hardware can sit on either side of real time solely
because of its power profile, so a failure in an aggressive battery-saving mode is not by
itself evidence that the processor class is unsupported.

**An M2 Pro handled it too** (2026-09-20). A 23:43 episode ran on an Apple M2 Pro: the live
side kept up and the Stop-time pass finished, on a pool of roughly 2700 segments - the range
where that pass does the most work below the registry cap. Again qualitative, with no timings
recorded, and again it is one capture. What the three machines together establish is only
coverage: x86 desktop, an x86 handheld at two power profiles, and Apple Silicon, on two
operating systems, all produce a usable transcript. Whether Apple's memory bandwidth actually
beats the desktop on the Stop-time pass, as the distance work would suggest, is unmeasured:
that needs the same recording on both machines and the Stop-to-finished time compared.

## No echo from Chrome's own sound, with echo cancellation on (2026-10-05)

Stage 2 lets the microphone run beside the tab, and the plan was to mark a microphone line
that nearly repeats a tab line as "võimalik kaja" - never to delete it - once the echo had
been measured. The microphone opens with `echoCancellation: true, noiseSuppression: true,
autoGainControl: true` (`offscreen/capture-channel.ts`), and the tab's sound is played by
Chrome itself, through the offscreen monitor. Two captures on a development machine, the
sound from its speakers, not the headset; the microphone was a headset's boom microphone
(JBL Quantum 910) - in the first capture laid beside the speakers, in the second at the
author's mouth; the volume was not noted:

| Capture                         | Microphone in | Author silent | Microphone lines | Of them echo |
| ------------------------------- | ------------: | ------------: | ---------------: | -----------: |
| 63-minute talk, 727 lines       |      ~15-20 s |     not noted |                2 |            0 |
| 2-minute programme presentation |         ~75 s |         ~65 s |                3 |            0 |

In the second, the speakers talked for about 65 s with the microphone open and nobody in
the room speaking: not one microphone line, and **the level meter did not move** - it reads
the track after Chrome's processing, so the sound was gone before the extension saw it.
The tester's own three sentences came through whole, the one said over the video placed
between its lines.

**Chrome's processing took it out, not the distance.** In the second capture a boom
microphone at the mouth hears the speakers only faintly, so on its own it would prove
little; but in the first the same microphone lay beside the speakers, and nothing leaked
through either. What is left is Chrome's processing, and of that, removing speech is the
echo canceller's work - noise suppression is not built to take out a voice. A laptop's
built-in microphone, omnidirectional, is a different microphone, but not a harder case
than one laid against the speaker.

**For now nothing is marked**, and "võimalik kaja" is not built. What this does not cover:
- sound Chrome does not play. A meeting in an application of its own (Teams as an app)
  plays through the system, and Chrome's canceller may not know it is there. Not measured;
  the first real meeting will say;
- loud speakers, another room, another machine or microphone: one machine, one headset;
- the canceller on a long capture: 75 s is the longest stretch measured.

The first try of all, step 0 of stage 2 (2026-09-29), was a meeting through a headset: no
echo either, but a headset hears no speakers, so it said nothing about this. What it did
find was that opening the microphone made the headset drop the meeting's own mute - which
is why the Mikrofon switch mutes and never reopens the device (ARCHITECTURE.md, step 3).

## Model downloads pinned to the shipped files (2026-12-14)

A build from a fresh clone of the public repository, following the README step by step,
produced a `dist/` with the same file list as the development build, but not the same
models. The Silero download took `master`, and `master` no longer holds the model the
extension was tuned with: the clean clone got a 2 204 103-byte file (SHA-256 `f6f4407b...`),
the shipped one is 2 327 524 bytes (`1a153a22...`). Every Silero tag from v5.1 to v6.2.1
was fetched and hashed:

| Tag            | SHA-256 (first 16)  |
| -------------- | ------------------- |
| v5.1, v5.1.2   | `2623a2953f6ff3d2`  |
| v6.0, v6.1     | `597d30b3ec076608`  |
| v6.2, v6.2.1   | `1a153a22f4509e29`  |

So the shipped VAD is v6.2, and every VAD threshold in this file was measured on it. Nothing
here says the newer model is worse; it was simply never measured, and a build that picks it
up does so silently. The scripts and the README now name `v6.2.1`.

The Hugging Face downloads were not affected yet, but pointed at `main` the same way. Each
is now pinned to a commit whose files were checked against the shipped ones - LFS SHA-256
for the ONNX files, the git blob hash for `tokens.txt`, all matching:

| Model                                      | Commit     |
| ------------------------------------------ | ---------- |
| Wespeaker/wespeaker-ecapa-tdnn512-LM       | `a2f3dcb1` |
| onnx-community/pyannote-segmentation-3.0   | `733a93b6` |
| TalTechNLP/streaming-zipformer-large.et-en | `2812262b` |

The same clean build also showed that `npm run wordlist` alone gives the OpenSubtitles list
(224 323 forms), not the shipped one (234 243). Merging the kept Riigikogu frequency file
with `--merge` reproduces the shipped list byte for byte; fetching the stenograms anew was
not tried, so whether today's API returns the same counts is open. The README now gives both
commands.

# Open

Repeated 8-grams in the ASR output run 0.18% in the older cohort against 0.72% in
the newer one. The four `nr-15938` runs show no such increase, so this is not
attributable to the configuration change on current evidence. One episode
(`nr-21825`) hit 21.3% on a first capture and 1.04% on a clean re-run of the same
audio, so at least part of it is an intermittent duplicate-commit fault worth
chasing on the ASR side. Since 2026-09-21 soft commits follow word time
("Soft-commit boundaries follow word time"), which removes one way a phrase could repeat. No
later 8-gram rate is recorded here.

Overlapping speech is the other open item: see "Overlapping speech: decoded by the
segmenter, unused" for what was done and what was not.
