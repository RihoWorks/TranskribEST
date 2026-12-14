# Testing

Two suites, one place to look at what they cover, and - the part a directory listing could
never give you - what they do not.

## The two suites

|            | command                   | files        | duration | needs                                                |
| ---------- | ------------------------- | ------------ | -------- | ---------------------------------------------------- |
| Fast       | `npm test`                | 66           | ~5 s     | nothing                                              |
| Regression | `npm run test:regression` | 1 (14 cases) | ~110 s   | local pools, or falls back to two committed fixtures |

They are split by config rather than by folder, because vitest will not let a filter
override an exclude: `vitest.config.ts` excludes `*.regression.test.ts` by name and
`vitest.regression.config.ts` includes only those. **A suite that takes two minutes stops
being run**, and one that stops being run costs more than it catches.

Tests sit beside the code they cover, not in a tree of their own. That is deliberate: the
stale tests this project has had were all found while editing the neighbouring module, and
a test two directories away is not seen when that module changes.

## Validation exports

The Chrome Web Store build omits internal diagnostics from user JSON exports. Before a
browser capture whose export will be replayed or scored from its embedding dump, set both
`EXPORT_DIAGNOSTICS` in `src/content/export.ts` and `EXPORT_DIARIZATION_EMBEDDINGS` in
`src/workers/speaker/constants.ts` to `true`, then run `npm run build`. Both flags are
required: the embedding dump is nested inside diagnostics.

Restore both flags to `false` before a release build. `make_pool.mjs` is different: it
forces the embedding flag on in its temporary worker bundle and writes its own
diagnostic-shaped output, so it does not require changing the source flags manually.

## What the fast suite covers

The table highlights representative decisions, not every test file. The 66-file fast
suite passed 535 tests on 2026-12-14.

| area                 | file                                      | what it pins down                                                                                  |
| -------------------- | ----------------------------------------- | -------------------------------------------------------------------------------------------------- |
| Speaker clustering   | `workers/speaker/kmeans.test.ts`          | k-means returns exactly the pinned count, honours cannot-link, is deterministic, weights by speech |
| Speaker clustering   | `workers/speaker/final-cleanup.test.ts`   | the outlier pass moves the obvious and nothing else, and never empties a cluster                   |
| Speaker clustering   | `workers/speaker/noise-fold.test.ts`      | HDBSCAN's noise goes to the nearest centroid, and stays unplaced when nothing is near              |
| Speaker clustering   | `workers/speaker/merge-threshold.test.ts` | the Otsu bar is derived only from a distribution that can carry one                                |
| Speaker segmentation | `workers/speaker/powerset.test.ts`        | pyannote's powerset output decodes to the right local speakers                                     |
| Speaker segmentation | `workers/speaker/change-scan.test.ts`     | a speaker change inside one segment is found where it happened                                     |
| Identity             | `workers/speaker/identity.test.ts`        | who gets a stored name, who only gets a suggestion, and what is refused                            |
| Identity             | `voice/gallery.test.ts`                   | prints group per person, and the combined vector is weighted by seconds                            |
| Identity             | `background/print-agreement.test.ts`      | how close a print sits to its neighbours - low is good                                             |
| Identity             | `background/voice-limits.test.ts`         | the store's own ceilings                                                                           |
| Identity             | `background/voice-reconcile.test.ts`      | renaming and merging survive a round trip through storage                                          |
| Transcript           | `content/lines.test.ts`                   | line joining, ordering and the timestamp floor                                                     |
| Transcript           | `content/relabel.test.ts`                 | the Stop pass rewrites labels without losing names the user set                                    |
| Transcript           | `content/srt.test.ts`                     | cue numbering and `hh:mm:ss,mmm` timing                                                            |
| Transcript           | `offscreen/turn-mapping.test.ts`          | diarization turns map onto transcript lines by time overlap                                        |
| Transcript           | `content/paragraphs.test.ts`              | where the paragraph view breaks: speaker change, a finished sentence past 45 s, 120 s regardless   |
| Transcript           | `content/export.test.ts`                  | TXT per line and per paragraph, marks under their line, JSON's marks list, file names              |
| ASR protocol         | `workers/asr-protocol.test.ts`            | the untyped ASR worker handles, reads and posts exactly what `types/messages/asr.ts` declares      |
| ASR stuck recovery   | `workers/asr-stuck-replay.test.ts`        | replay after an empty endpoint, original word times and a fallback span for untimed words          |
| Capture sources      | `shared/capture-source.test.ts`           | every source-specific decision in one table: no playback of a muted-at-source, no page for a memo  |
| Capture sources      | `offscreen/mic-mute.test.ts`              | a mute pressed while Start loads reaches the microphone that opens after it                        |
| Capture lifecycle    | `offscreen/capture-lifecycle.dom.test.ts` | failed Start frees the device, Stop frees it before clustering, stale acks ignored, worker errors  |
| Capture lifecycle    | `offscreen/capture-flow.dom.test.ts`      | ASR segment to line and speaker, held audio, audio-clock times, Stop flush, relabel, mic level     |
| Capture lifecycle    | `background/capture-lifecycle.test.ts`    | Start/Stop in turn, routing by tab and seq, ownership, unexpected ends, closed tabs, reloads       |
| Resampling           | `workers/shared.test.ts`                  | the streaming resampler keeps pace with the exact clock for an hour and leaves no seam at frames   |
| Background stores    | `background/stores.test.ts`               | transcripts park per tab, two voice changes at once both land, failed writes lose no other data    |
| Background stores    | `background/serial-queue.test.ts`         | jobs take turns, so read-modify-write never interleaves, and one failure does not stop the rest    |
| Offscreen transport  | `offscreen/runtime-transport.test.ts`     | a line that failed to send is retried and arrives in order; diagnostics may drop, bounded warnings |
| Offscreen queues     | `offscreen/serial-request-queue.test.ts`  | one request at a time, stale answers ignored, a dispatch that throws costs one item, not the queue |
| Offscreen parts      | `offscreen/worker-pool.test.ts`           | workers made once; a lease hears its own and later sessions, never an older one; errors routed     |
| Offscreen parts      | `offscreen/channel-recognizer.test.ts`    | commit at end of speech, idle flush unless sound returns, none while draining, held audio, flush   |
| Offscreen parts      | `offscreen/capture-status.test.ts`        | the status line derived from its parts: loading, silence, backlog, rolling passes, the error       |
| Offscreen parts      | `offscreen/session-audio.test.ts`         | one audio context per capture, the first channel at 0 and a later one on the shared clock          |
| Offscreen (jsdom)    | `offscreen/add-mic.dom.test.ts`           | the microphone added mid-capture: own recognizer, "Mikrofon" lines, a refused or late add undone   |
| Panel (jsdom)        | `content/dismissed-panel.dom.test.ts`     | a panel the user closed stays closed when they come back to the tab                                |
| Panel (jsdom)        | `content/reinjection.dom.test.ts`         | ten reinjections leave one panel's listeners, and the newest panel is the one that hears           |
| Panel (jsdom)        | `content/microphone-switch.dom.test.ts`   | the two switches: tab on at load, a memo, the microphone in and muted, Mikrofon lines kept apart   |
| Panel (jsdom)        | `content/two-channels.dom.test.ts`        | a live line per channel; a late line placed where it was said; no join across the other channel    |
| Panel                | `content/transcript-store.test.ts`        | ordered on the shared clock across a seek back; only the tab's lines can say a new show began      |
| Panel (jsdom)        | `content/capture-source.dom.test.ts`      | tab, microphone, tab again: each recording keeps its source through Stop, reload and export        |
| Panel (jsdom)        | `content/capture-id.dom.test.ts`          | an earlier capture's text is dropped; relabels, joins and links touch only the capture they name   |
| Panel (jsdom)        | `content/transcript-flow.dom.test.ts`     | joining, casing, word and estimated times, a new show, relabels over user names, a whole reload    |
| Panel (jsdom)        | `content/bookmarks.dom.test.ts`           | bookmarks: order, notes, TXT/JSON, reload, removal, the capture button, the paragraph view         |
| Panel (jsdom)        | `content/panel-views.dom.test.ts`         | paragraph view and its export, text editing (Enter, Escape), clearing parks the empty state at once |
| Panel (jsdom)        | `content/speaker-menu.dom.test.ts`        | rename, move a line or a paragraph, new speaker, merge and undo; no menu while capturing           |
| Panel (jsdom)        | `content/panel-width.dom.test.ts`         | the left edge: drag, limits, keyboard, double-click reset, remembered width                        |
| Panel (jsdom)        | `content/status-and-clock.dom.test.ts`    | tab lines on the video's time, memo lines off it with the video playing; latency; status texts     |
| Panel (jsdom)        | `content/voice-memory.dom.test.ts`        | the voice list (switch, forget one or a print, forget all twice) and the menu's stored-voice items |

## What the regression suite covers

`workers/speaker/clustering.regression.test.ts` replays recorded embedding pools through the
shipped Stop-time decision - blend demotion, HDBSCAN, the coherence rescue, the noise fold -
and scores the result against the annotation. It is the only test that answers "did the
pipeline as a whole get worse", which no unit test can: the 2026-08-20 noise failure, where
a solo recording came back as four speakers, had no single wrong function.

Two pools are committed under `workers/speaker/fixtures/` so it runs on any clone. The full
local set is used instead when it is present. `POOLS=fixtures` forces the committed pair even
on a machine that has both, so the clone path can be exercised.

## What is NOT tested

Written down because it is the half that matters, and because a green suite is otherwise
easy to mistake for a covered one.

- **The wiring.** `finalizeOfflineDiarization` decides which clusterer runs - HDBSCAN,
  k-means for a pinned count, the registry above the cap, the online-label last resort - and
  none of that is under test. It reads module-level state and posts messages, so testing it
  needs a seam that does not exist yet. This is not theoretical: on 2026-08-25 a pinned count
  silently stopped reaching k-means when re-diarizing after Stop, and the whole suite stayed
  green. The user found it by asking.
- **The regression replay duplicates that decision** rather than calling it. Today the two
  agree. Nothing enforces that they keep agreeing, and a replay that has drifted from what it
  replays is worse than no replay, because it reports green. Lifting the decision into one
  pure function used by both is the single highest-value change available here.
- **Anything that needs a real capture.** The audio graph, tabCapture, the offscreen
  lifecycle. Behaviour during a recording is verified by recording something.
- **Parts of the panel, and all of its looks.** Since 2026-09-28 the suite loads the real
  panel into jsdom (`content/panel-fixture.ts`: the same Chrome stand-in as the harness, an
  opened shadow root, downloads caught as text) and covers the table above. Each of those
  files was checked by planting a bug per behaviour and watching it fail. Writing them
  found three real bugs: a panel injected mid-recording showed the chosen source instead
  of the running one; a new recording's first line could join the last recording's; and
  the status line hid every untyped note containing "kõneleja" outside a capture - which
  swallowed the warnings about a voice not being remembered. Not covered: everything
  visual - jsdom does no layout, so the width test plays the CSS rule itself - and the
  panel's behaviour against a real background, which the stand-in only imitates. Files named `*.dom.test.ts`
  start with `// @vitest-environment jsdom`; the rest run in plain Node. jsdom is pinned
  to 26: 27 and later need Node 22, and this machine runs 20.
- **Encoding and documents.** Both are checked by hand after the fact, which is how mojibake
  once reached a commit.

## When a check is worth writing

The tests that have earned their place here share a shape: they pin a decision that is easy
to get wrong quietly. `kmeans.test.ts` exists because "exactly N speakers" is a promise to
the user; `final-cleanup.test.ts` exists because that promise was being broken somewhere
else.

**Verify a guard by removing it.** A test written for a guard should be checked by taking the
guard out and watching the test fail. Twice on 2026-08-25 a test for the emptying guard
passed against the bug, because nothing in the fixture qualified to move at all. A test that
has never failed has not been tested.
