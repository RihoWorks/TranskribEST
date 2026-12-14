// TalTech streaming Zipformer (Estonian + English). The four runtime files live
// under public/sherpa/zipformer-et-en/ and are produced by a sherpa-onnx WASM
// build with this model baked in - see docs/BUILD_WASM.md.
// Cosmetic label for status messages; set from the loaded package on INIT.
let MODEL_ID = "TalTechNLP/streaming-zipformer-large.et-en";
// Default package; INIT can point this at another baked package (e.g. English).
let MODEL_BASE = "../sherpa/zipformer-et-en/";
const RUNTIME_FILES = [
  "sherpa-onnx-asr.js",
  "sherpa-onnx-wasm-main-asr.js",
  "sherpa-onnx-wasm-main-asr.wasm",
  "sherpa-onnx-wasm-main-asr.data"
];
const MIN_TEXT_LENGTH = 2;
const RUNTIME_INIT_TIMEOUT_MS = 45_000;
// How often to push a live partial hypothesis to the UI while someone is talking.
const PARTIAL_INTERVAL_MS = 250;
// Trailing silence (after speech) that ends an utterance. Raised above sherpa's
// 1.2s default: soft-flush already keeps latency low, and the longer threshold
// stops brief mid-word hesitations from firing a spurious endpoint that splits a
// word across segments ("algorit" | "mide", "proo" | "vile").
const RULE2_MIN_TRAILING_SILENCE = 2.2;
// sherpa's rule 3 ends an utterance at this length whatever the audio is doing, so it cut
// continuous speech every 20 s - mid-word, with the tail padding closing the word early
// and the reset dropping letters. Measured natively on the thirty episodes: WER 14.8% ->
// 12.0%, CER 7.2% -> 5.5%, and 282 of 558 split words sat on those cuts. Resets at real
// pauses (rules 1 and 2) cost almost nothing (12.0% vs 11.8% with endpointing off), so
// only this rule goes. See experiments/.../scripts/endpoint_splits.py.
const RULE3_MIN_UTTERANCE_LENGTH = 1e9;
// Podcast insurance: commit a segment to translation after this many stable
// words even without an endpoint, so a 20s+ pauseless monologue still streams
// Estonian instead of waiting for the utterance to end. Kept fairly low so text
// reaches the translator sooner rather than piling up.
const SOFT_SEGMENT_WORDS = 8;
// Never commit the last few words - the streaming decoder may still revise them.
const VOLATILE_TAIL_WORDS = 3;
// Before finalizing at an endpoint, feed this much trailing silence so the
// streaming decoder gets the lookahead to finish the last word instead of biting
// it off ("pohito" -> "pohitodede"). We reset right after, so padding is safe.
// Same idea as kiirkirjutaja's TurnDecoder tail padding (~0.66s there).
const TAIL_PADDING_SECONDS = 0.6;
// Without rule 3 a stream is reset only in a 2.2 s pause, and a lively conversation can go
// minutes without one while every read copies the whole hypothesis. Once a stream is this
// old, a VAD pause arms a reset, and it fires only on audio this worker has itself taken
// in: PAUSE_RESET_QUIET_MS of it in a row with every slice quiet, reset before the next
// frame. So no word is in progress, which is what made rule 3's cuts expensive. The reset
// is still padded like an endpoint: the decoder emits in blocks, and after 600 ms of real
// silence the last token of the word before the pause is often still waiting on frames -
// unpadded, it landed in the next segment ("naita | ma") on a third of resets. Padding
// silence onto silence cuts nothing. Decoder output cannot replace the audio test: a new
// word's first token lags its audio, so "no new word yet" is also what the start of the
// next speaker looks like.
const PAUSE_RESET_AFTER_MS = 60_000;
const PAUSE_RESET_QUIET_MS = 600;
// Quiet means every 10 ms slice at least this far below the recent speech level, which
// is the loudest slice decaying with PAUSE_LEVEL_HALF_LIFE_MS. Measured with
// endpoint_splits.py; see docs/TUNING.md.
const PAUSE_RESET_QUIET_DB = 32;
const PAUSE_QUIET_SLICE_MS = 10;
const PAUSE_LEVEL_HALF_LIFE_MS = 3000;
// Live English is a rolling window of the utterance tail, not the whole thing,
// so a long monologue doesn't grow into a wall of text.
const PARTIAL_DISPLAY_WORDS = 14;
// The last word of a segment has no following word to bound it, so it gets this much
// and no more. Only an estimate, and it is the one time in a line that is.
const LAST_WORD_TAIL_MS = 200;
const MAX_CLOCK_SALVAGE_SHIFT_MS = 20 * 60 * 1000;
// How far the last committed word may have moved, in time and in position, before the
// realignment is distrusted and the old word count is used instead. See
// realignedCommitIndex below.
const COMMIT_BOUNDARY_MAX_SHIFT_MS = 750;
const COMMIT_BOUNDARY_MAX_WORDS = 2;
const WORKER_BUILD = "0.9.4-silero-vad-gate-endpoint2.2-tailpad0.6-anchored-boundary-no-rule3-quiet-reset60-stuck3-hyp-replay-empty";
const DEBUG_ASR_WORKER = false;
// Recognised words are the user's audio in text form. The timing diagnostics used to
// carry samples of them into the console and into the message stream, which was useful
// exactly once - while chasing why token counts disagreed with the text - and is a
// transcript fragment sitting in DevTools every other day. Counts answer the same
// question. Turn this on to get the words back while debugging that specific thing.
const DEBUG_TIMING_TOKEN_SAMPLES = false;

var Module;

let recognizer;
let stream;
let runtimePromise;
let activeSessionId = 0;
let lastPartialText = "";
let lastPartialAt = 0;
// The whole hypothesis as of the last frame, for telling a working decoder from a stuck one.
let lastHypothesisText = "";
// Words of the current utterance already handed to translation (via soft flush).
let committedWordCount = 0;
// The last word the latest soft commit handed on, as text and start time. Unlike a word
// index it still identifies the same place after the recognizer inserts or removes an
// earlier word. It is the last COMMITTED word rather than the first held one because that
// one has already been judged stable; the held tail is exactly what the decoder may still
// rewrite.
let committedAnchor;
// Last sample rate seen on STREAM_AUDIO, so a FLUSH (which carries no audio) can
// pad and finalize the stream at the right rate.
let lastSampleRate = 16000;
// The capture's audio clock at the first frame this worker actually accepted. The
// offscreen buffers frames while the runtime loads, so this normally matches the start
// of capture. Every token time is `asrEpochMs + (start_time + timestamp) * 1000` from here.
let asrEpochMs;
// Audio accepted so far, in ms, EXCLUDING the silence padding fed at an endpoint. The
// padding buys the decoder lookahead to finish the last word, but the token it then
// emits is timestamped inside that padding - "Paevakaja" came out as "ka"@0.44
// "ja"@1.20, three quarters of a second of one word that is not there. Word times are
// clamped to this so a segment can never claim time that was never captured.
let acceptedAudioMs = 0;
// Total invented silence fed into the recognizer's stream, in ms. `start_time` and the
// token timestamps are positions in EVERYTHING the stream has swallowed, padding
// included; `acceptedAudioMs` counts only real captured audio. The two axes differ by
// exactly this, which is why comparing them directly said "128 ms" and meant nothing.
let paddedMs = 0;
// acceptedAudioMs when the stream was last reset, so its age can be told.
let streamStartedAtMs = 0;
// Armed by a VAD pause in an old stream while the audio is still quiet.
let pauseResetArmed = false;
// Consecutive quiet audio at the end of what the stream has taken in, and the speech level
// it is measured against.
let quietRunMs = 0;
let speechLevel = 0;
let timingDiagnostics = emptyTimingDiagnostics();
// Why a hole is a hole. A stall in delivery (the worklet stops handing frames over) and a
// stall in output (frames arrive, nothing comes out) look identical on screen and are
// different bugs, so both are counted here against the worker's own wall clock.
const FEED_STALL_REPORT_MS = 400;
const OUTPUT_GAP_REPORT_MS = 4000;
const FEED_EVENT_LIMIT = 60;
let feedDiagnostics = emptyFeedDiagnostics();
let lastFrameWallMs;
let lastOutputAudioMs = 0;
// Quiet audio since the last output. The stuck recovery reads it to tell a decoder stuck on
// speech from a pause, and a reported gap carries it for the same reason.
let gapQuietMs = 0;
// The gap report's own clock. It must not share lastOutputAudioMs: the stuck recovery
// decides on that one, and a report restarting it delayed the recovery by a full wait -
// and did so only until FEED_EVENT_LIMIT reports, so the recovery's timing depended on how
// many holes the session had already seen.
let lastGapReportMs = 0;
// Where the CURRENT stream object began, on the capture clock and on the padding total.
// Only a new stream moves these. recognizer.reset keeps the stream's own frame counter
// running, so after a reset `start_time` is still measured from the first frame the stream
// ever swallowed - but a replacement stream starts that counter at zero, and without these
// every word it times would land back at the beginning of the capture.
let streamOriginMs = 0;
let streamPadOriginMs = 0;
let replaySpan;
// Crosstalk can knock the decoder into emitting nothing but blanks, and it does not come
// back on its own, even once one voice is left. recognizer.reset clears only the decoder's
// state; the encoder's streaming cache lives in the stream object and survives it, so the
// endpoints firing inside such a hole do not end it. A replacement stream does. Loud audio
// that has produced no new text for this long is taken as stuck. Measurements in
// docs/TUNING.md, "Crosstalk collapses the encoder".
const STUCK_RECOVERY_MS = 3000;
let lastStuckAudioMs = -STUCK_RECOVERY_MS;
// The last STUCK_RECOVERY_MS of accepted audio, as the frames that carried it. When the stuck
// stream gives nothing at all, the replacement hears these again: the speech said while the
// hole was being noticed is often clean single-speaker speech after the overlap has ended,
// and without a replay it is lost. Only when the stream gave nothing - "stuck" means no NEW
// text for the wait, so words still in the hypothesis come out at the switch, and some of
// them were said inside the window and came out twice. docs/TUNING.md, "Replaying the
// stuck window".
let recentFrames = [];
let recentFramesMs = 0;

if (DEBUG_ASR_WORKER) {
  console.info("[TranskribEST] Sherpa ASR worker build", WORKER_BUILD);
}

self.onmessage = (event) => {
  const message = event.data;

  if (message.type === "CLEAR_CONTEXT") {
    activeSessionId = message.sessionId;
    resetStream();
    return;
  }

  if (message.type === "INIT") {
    const requestedSessionId = message.sessionId;
    if (message.modelBase) {
      MODEL_BASE = message.modelBase;
      MODEL_ID = MODEL_BASE.includes("zipformer-en")
        ? "k2-fsa/streaming-zipformer-en"
        : "TalTechNLP/streaming-zipformer-large.et-en";
    }
    post({
      type: "MODEL_TARGET",
      preferredDevice: "wasm",
      modelId: MODEL_ID
    });
    ensureRuntime()
      .then(() => {
        // A cached runtime does not run onRuntimeInitialized again. Acknowledge every
        // INIT here so each capture can leave its loading state deterministically.
        post({ type: "MODEL_READY", device: "wasm", modelId: MODEL_ID, sessionId: requestedSessionId });
      })
      .catch((error) => {
        runtimePromise = undefined;
        post({
          type: "MODEL_FALLBACK",
          error: error instanceof Error ? error.message : String(error),
          sessionId: requestedSessionId
        });
      });
    return;
  }

  if (message.type === "FLUSH") {
    // Stop drain: finalize the in-flight hypothesis (if this is still the active
    // session), then ack so the offscreen can move on to draining punctuation.
    if (message.sessionId === activeSessionId) {
      finalizeStream(message.sessionId, lastSampleRate);
      postTimingDiagnostics(message.sessionId);
    }
    post({ type: "ASR_FLUSHED", sessionId: message.sessionId });
    return;
  }

  if (message.type === "IDLE_FLUSH") {
    // A long VAD silence after SOFT_COMMIT means there may be no next hypothesis to
    // release the held sentence tail. Finalize normally, but do not send the Stop ack.
    if (message.sessionId === activeSessionId) {
      feedDiagnostics.idleFlushes += 1;
      finalizeStream(message.sessionId, lastSampleRate, "idle");
    }
    return;
  }

  if (message.type === "SOFT_COMMIT") {
    // The VAD saw a speech->silence pause: commit what is stable, without cutting the
    // stream. The tail still comes off, exactly as on the word-count path.
    //
    // This used to commit words.length - the whole hypothesis, tail included - reasoning
    // that a pause means the last word is finished. A pause in the AUDIO is not the same
    // as the decoder having finished with it: an endpoint feeds TAIL_PADDING_SECONDS of
    // silence first precisely so the lookahead can complete that word, and there is no
    // equivalent here. The branch had never actually run (the VAD was inert until the
    // context bug was fixed), and the first run that exercised it bit words in half across
    // segment boundaries - "kahesendis|te", "Belja|jeva" - for +1.5 WER on nr-19798.
    //
    // Held-back words are not lost, only deferred to the next commit, and sentence
    // boundaries do not move: the segmenter cuts on punctuation, not on segment edges.
    if (message.sessionId === activeSessionId && recognizer && stream) {
      const result = recognizer.getResult(stream);
      const text = collapseWhitespace(result.text || "");
      const words = text ? text.split(" ") : [];
      const stableCount = words.length - VOLATILE_TAIL_WORDS;
      if (stableCount > committedWordCount) {
        postStableSegment(message.sessionId, words, stableCount, timedWordsFor(result, words.length));
      }
      // A pause the stream has already left behind - it is taking in sound again by the
      // time the VAD's message arrives - is not used; the next one is.
      if (acceptedAudioMs - streamStartedAtMs >= PAUSE_RESET_AFTER_MS && quietRunMs > 0) {
        pauseResetArmed = true;
      }
    }
    return;
  }

  if (message.type === "STREAM_AUDIO") {
    feedAudio(message);
  }
};

// A continuous feed: hand every incoming frame straight to the persistent
// stream, decode what's ready, publish the running hypothesis, and cut a
// finalized segment whenever the recognizer reports an endpoint (a speech
// pause). No pause-cutting upstream - the recognizer's own endpointer needs the
// silence that the chunker would otherwise strip.
function feedAudio(message) {
  // Runtime still loading (or torn down) / stale session - drop the frame.
  if (!recognizer || !stream || message.sessionId !== activeSessionId) {
    feedDiagnostics.dropped += 1;
    return;
  }

  const now = performance.now();
  lastSampleRate = message.sampleRate;
  feedDiagnostics.frames += 1;
  const frameMs = (message.audio.length / message.sampleRate) * 1000;
  if (lastFrameWallMs !== undefined) {
    // Time this frame took to arrive minus the audio the previous one carried: what the
    // pipeline waited for rather than played.
    const stall = now - lastFrameWallMs - frameMs;
    if (stall >= FEED_STALL_REPORT_MS && feedDiagnostics.feedStalls.length < FEED_EVENT_LIMIT) {
      feedDiagnostics.feedStalls.push({ atMs: Math.round(acceptedAudioMs), stallMs: Math.round(stall) });
    }
  }
  lastFrameWallMs = now;

  try {
    stream.acceptWaveform(message.sampleRate, message.audio);
    // Counted only once the stream has actually swallowed the frame: on a throw above,
    // the epoch must not anchor to, and the ceiling must not claim, audio the recognizer
    // never saw. The first accepted frame fixes the origin of every timestamp this
    // worker will report.
    if (asrEpochMs === undefined && typeof message.frameStartMs === "number") {
      asrEpochMs = message.frameStartMs;
    }
    acceptedAudioMs += frameMs;
    rememberFrame(message.audio, frameMs);
    trackQuiet(message.audio, message.sampleRate);
    while (recognizer.isReady(stream)) {
      recognizer.decode(stream);
    }
  } catch (error) {
    post({
      type: "ASR_ERROR",
      requestId: 0,
      sessionId: message.sessionId,
      error: error instanceof Error ? error.message : String(error)
    });
    return;
  }

  const result = recognizer.getResult(stream);
  const text = collapseWhitespace(result.text || "");
  const words = text ? text.split(" ") : [];
  // A decoder that is working changes its hypothesis. This, and not the posting of a
  // partial, is what counts as output for the stuck recovery: partials are throttled on the
  // WALL clock, and frames that arrive in a burst - the backlog released once the runtime
  // has loaded, or a queue that built up while the machine was busy - can carry more than
  // STUCK_RECOVERY_MS of audio through one throttle window. Counted on partials, a healthy
  // decoder then looked stuck and had its stream replaced in the middle of a word.
  if (text && text !== lastHypothesisText) {
    markOutput();
  }
  lastHypothesisText = text;
  // Nothing emitted for this long, although the audio kept coming: the hole is downstream
  // of delivery. `words` says whether the decoder had anything to emit at the time. One
  // entry per OUTPUT_GAP_REPORT_MS of a hole, each with the whole stall so far, so a long
  // hole reads as a growing `stalledMs`. Observes only: see lastGapReportMs.
  if (
    acceptedAudioMs - lastOutputAudioMs >= OUTPUT_GAP_REPORT_MS &&
    acceptedAudioMs - lastGapReportMs >= OUTPUT_GAP_REPORT_MS &&
    feedDiagnostics.outputGaps.length < FEED_EVENT_LIMIT
  ) {
    feedDiagnostics.outputGaps.push({
      atMs: Math.round(acceptedAudioMs),
      stalledMs: Math.round(acceptedAudioMs - lastOutputAudioMs),
      // Quiet for all of the stall is a hole in the audio; quiet for none of it is a hole
      // in the decoder.
      quietMs: Math.round(gapQuietMs),
      hypothesisWords: words.length,
      committedWords: committedWordCount
    });
    lastGapReportMs = acceptedAudioMs;
  }

  if (recognizer.isEndpoint(stream)) {
    // The recognizer hit an acoustic endpoint (a pause). Finalize the utterance:
    // pad + decode so the last word isn't bitten off, emit the remainder, reset.
    feedDiagnostics.endpoints += 1;
    finalizeStream(message.sessionId, message.sampleRate);
    return;
  }

  if (pauseResetArmed) {
    if (quietRunMs === 0) {
      // Sound again before the pause was long enough: this pause is not the one.
      pauseResetArmed = false;
    } else if (quietRunMs >= PAUSE_RESET_QUIET_MS) {
      feedDiagnostics.pauseResets += 1;
      finalizeStream(message.sessionId, message.sampleRate);
      return;
    }
  }

  // Stuck on blanks: loud audio going in, nothing coming out. Replace the stream rather
  // than reset it, and do not credit this as output - lastOutputAudioMs stays where it was,
  // so a recovery that did not work is still visible as one long hole.
  const stalledMs = acceptedAudioMs - lastOutputAudioMs;
  if (
    stalledMs >= STUCK_RECOVERY_MS &&
    acceptedAudioMs - lastStuckAudioMs >= STUCK_RECOVERY_MS &&
    gapQuietMs < stalledMs / 2
  ) {
    feedDiagnostics.stuckRecoveries += 1;
    lastStuckAudioMs = acceptedAudioMs;
    finalizeStream(message.sessionId, message.sampleRate, undefined, true);
    return;
  }

  // Mid-utterance soft commit: once enough stable (non-tail) words have piled up
  // past what we've sent, translate that slice without cutting the stream.
  const stableCount = words.length - VOLATILE_TAIL_WORDS;
  if (stableCount - committedWordCount >= SOFT_SEGMENT_WORDS) {
    postStableSegment(message.sessionId, words, stableCount, timedWordsFor(result, words.length));
  }

  const display = words.slice(-PARTIAL_DISPLAY_WORDS).join(" ");
  if (display && display !== lastPartialText && now - lastPartialAt >= PARTIAL_INTERVAL_MS) {
    lastPartialText = display;
    lastPartialAt = now;
    post({ type: "ASR_PARTIAL", sessionId: message.sessionId, text: display });
  }
}

// Group the recognizer's tokens into words on the capture's audio clock. This model
// marks a word start with a LEADING SPACE on the token (" kuus", " ohtul"), not with
// the sentencepiece glyph, and returns an empty `words` array of its own, so the
// grouping has to be done here.
//
// Returns undefined unless the result is completely usable, and the caller then falls
// back to the old estimate. Half a timing array is worse than none: it would still
// line up against the text for a while and put every later word on the wrong second.
function timedWordsFor(result, expectedWordCount) {
  timingDiagnostics.batches += 1;
  if (asrEpochMs === undefined) {
    return rejectTiming("no epoch: no frame has been accepted with a frameStartMs yet");
  }
  const tokens = result.tokens || [];
  const times = result.timestamps || [];
  // Nothing decoded yet. The two lengths AGREE here - both zero - so this is not the
  // token/timestamp disagreement below and must not be counted as one. Its own reason,
  // because a caller asking to time a result that has no tokens is worth seeing, and
  // lumping it in hid the real disagreements behind a number ten times their size.
  if (tokens.length === 0) {
    return rejectTiming(`nothing decoded yet: 0 tokens for ${expectedWordCount} word(s) of text`);
  }
  if (tokens.length !== times.length) {
    recordTokenTimestampMismatch(tokens, times, expectedWordCount);
    return rejectTiming(`tokens ${tokens.length} vs timestamps ${times.length}`);
  }
  // Two axes, and they are not the same one. `start_time` and the token timestamps are
  // positions in everything the stream has swallowed - including the silence we invent at
  // each endpoint (finalizeStream). `acceptedAudioMs`, and therefore the capture clock this
  // has to line up with, counts only real audio. So subtract the padding fed before this
  // segment began, or every token reads late by 0.6 s per endpoint so far.
  //
  // Measured on nr-19798: with the subtraction, tokens over the ceiling went 20/31, 26/62,
  // 23/86, 27/113, 25/137 -> 0 in every case, and the first word of the opening sentence
  // landed within a few ms of where the reference has it. Without it, a segment that had
  // not yet drifted past the ceiling still passed every check carrying a 3 s error.
  const baseMs =
    asrEpochMs + streamOriginMs + (result.start_time || 0) * 1000 - (paddedMs - streamPadOriginMs);
  const ceilingMs = asrEpochMs + acceptedAudioMs;
  const rawTimes = times.map((time) => baseMs + time * 1000);
  const timing = salvageRecognizerClock(rawTimes, ceilingMs);
  const tokenTimes = timing.times;
  // Which tokens the ceiling had to pull back. Where they sit matters more than how many:
  // the newest words legitimately sit at the edge of the audio accepted so far, because
  // the decoder has not heard past them yet. A clamped token with a MEASURED one after it
  // cannot be explained that way - there the clamp is not trimming an overshoot, it is
  // inventing the answer.
  const clamped = [];
  for (let i = 0; i < tokens.length; i += 1) {
    clamped.push(tokenTimes[i] > ceilingMs);
  }

  // WORD BOUNDARIES COME FROM THE TEXT, and the tokens only say when each one was decoded.
  //
  // They used to be derived from the tokens instead - start a word wherever a token
  // carries whitespace - and the two sources then disagreed about how many words there
  // were, which loses the whole batch's timing because everything downstream indexes the
  // word array against the text. Measured on a 36-minute capture: 5 batches of 676.
  //
  // The disagreement is always about PUNCTUATION, and it is not a rule we could have
  // guessed. A punctuation token arrives with a leading space (" ---", or a
  // whitespace-only token followed by ","), so the old grouping opened a word - while
  // sherpa's own `result.text` glues that punctuation to the word before it with no space:
  //
  //   tokens  " aastat", " ---", " re", "s", "on"   text  "aastat---", "resonantsi"
  //   tokens  " te", "-", " ", ",", " teine"        text  "te-,", "teine"
  //
  // What holds in both, and is the whole basis of this: the two differ ONLY in whitespace.
  // Strip it from each and they are the same characters in the same order. So walk the
  // text's own words and, for each, look up which token contributed its first character -
  // that token's timestamp is the word's start. A token is atomic in time, so a word made
  // of several tokens takes the first one's, and several words inside one token all take
  // that same one; there is nothing finer to give them.
  //
  // The count cannot disagree any more: the words ARE the text's words. What can still
  // fail is the alignment itself, and that is a real fault rather than a spacing
  // convention - so it keeps a rejection, with its own narrower reason.
  const textWords = collapseWhitespace(result.text || "").split(" ").filter(Boolean);
  const bare = tokens.map((token) => token.replace(/\s+/g, ""));
  const tokenChars = bare.join("");
  if (tokenChars !== textWords.join("")) {
    return rejectTiming(
      `tokens and text differ by more than whitespace` +
        (DEBUG_TIMING_TOKEN_SAMPLES ? `: ${describeCharDivergence(tokenChars, textWords, tokens)}` : "")
    );
  }
  if (textWords.length === 0) {
    return rejectTiming(`no word survived grouping ${tokens.length} tokens`);
  }
  // Character position -> the token that produced it, so a word can find its own token in
  // one lookup rather than by rescanning.
  const tokenOfChar = new Int32Array(tokenChars.length);
  let cursor = 0;
  for (let i = 0; i < bare.length; i += 1) {
    for (let k = 0; k < bare[i].length; k += 1) {
      tokenOfChar[cursor] = i;
      cursor += 1;
    }
  }
  const words = [];
  let at = 0;
  for (const word of textWords) {
    const atMs = Math.min(tokenTimes[tokenOfChar[at]], ceilingMs);
    words.push({ text: word, startMs: atMs, endMs: atMs });
    at += word.length;
  }
  let lastMeasured = -1;
  for (let i = clamped.length - 1; i >= 0; i -= 1) {
    if (!clamped[i]) {
      lastMeasured = i;
      break;
    }
  }
  let interiorClamped = 0;
  for (let i = 0; i < lastMeasured; i += 1) {
    if (clamped[i]) {
      interiorClamped += 1;
    }
  }
  // Reject timing batches whose token times would need interior clamping. Mixing
  // measured and substituted word times produces plausible-looking but shifted
  // spans, so callers should fall back to segment-level timing instead.
  if (lastMeasured === -1 || interiorClamped > 0) {
    if (lastMeasured === -1) {
      recordClockSkew(rawTimes, ceilingMs, timing.shiftMs, tokens.length, result.start_time || 0);
    }
    return rejectTiming(
      lastMeasured === -1
        ? `all ${tokens.length} tokens past the accepted audio - the recognizer clock is ahead of its input`
        : `${interiorClamped} of ${tokens.length} tokens clamped with measured tokens after them`
    );
  }
  // A word runs up to where the next one starts. The last has no successor, so it gets
  // a nominal tail - bounded by the audio actually captured.
  for (let i = 0; i < words.length - 1; i += 1) {
    words[i].endMs = words[i + 1].startMs;
  }
  const last = words[words.length - 1];
  last.endMs = Math.min(last.startMs + LAST_WORD_TAIL_MS, ceilingMs);
  // An invariant now rather than a check that fires: the words above ARE the text's words,
  // and the caller split the same string the same way. Kept because it costs nothing and
  // because a future caller passing a count from somewhere else should be told, not
  // silently indexed against the wrong array.
  if (words.length !== expectedWordCount) {
    return rejectTiming(`word count ${words.length} does not match the caller's ${expectedWordCount}`);
  }
  if (timing.salvaged) {
    timingDiagnostics.salvaged += 1;
    reportTimingSalvage(timing.shiftMs, tokens.length);
  }
  timingDiagnostics.timed += 1;
  postTimingDiagnostics(activeSessionId);
  return words;
}

// Where the two character streams stop agreeing. Whitespace differences are expected and
// removed before this is ever reached, so anything it reports is a real disagreement about
// what was said - a token the text does not contain, or vice versa.
//
// Only called behind DEBUG_TIMING_TOKEN_SAMPLES, because it puts recognised words in the
// console.
function describeCharDivergence(tokenChars, textWords, tokens) {
  const textChars = textWords.join("");
  let at = 0;
  while (at < tokenChars.length && at < textChars.length && tokenChars[at] === textChars[at]) {
    at += 1;
  }
  // Which token holds that character, so the report names the token rather than an offset
  // nobody can look up.
  let token = 0;
  let seen = 0;
  for (let i = 0; i < tokens.length; i += 1) {
    seen += tokens[i].replace(/\s+/g, "").length;
    if (seen > at) {
      token = i;
      break;
    }
  }
  const window = (s) => JSON.stringify(s.slice(Math.max(0, at - 12), at + 12));
  return (
    `diverges at character ${at} of ${tokenChars.length} (token ${token})
` +
    `    tokens ${Math.max(0, token - 3)}..${token + 4}: ${JSON.stringify(tokens.slice(Math.max(0, token - 3), token + 5))}
` +
    `    tokens: ${window(tokenChars)}
` +
    `    text  : ${window(textChars)}`
  );
}

function salvageRecognizerClock(rawTimes, ceilingMs) {
  if (rawTimes.length === 0 || rawTimes.some((time) => !Number.isFinite(time))) {
    return { times: rawTimes, salvaged: false, shiftMs: 0 };
  }
  const allPastCeiling = rawTimes.every((time) => time > ceilingMs);
  if (!allPastCeiling) {
    return { times: rawTimes, salvaged: false, shiftMs: 0 };
  }
  const shiftMs = rawTimes[rawTimes.length - 1] - ceilingMs;
  if (shiftMs <= 0 || shiftMs > MAX_CLOCK_SALVAGE_SHIFT_MS) {
    return { times: rawTimes, salvaged: false, shiftMs };
  }
  const shifted = rawTimes.map((time) => time - shiftMs);
  for (let i = 1; i < shifted.length; i += 1) {
    if (shifted[i] < shifted[i - 1]) {
      return { times: rawTimes, salvaged: false, shiftMs };
    }
  }
  return { times: shifted, salvaged: true, shiftMs };
}

let salvagedTimingBatches = 0;
function reportTimingSalvage(shiftMs, tokenCount) {
  salvagedTimingBatches += 1;
  if (salvagedTimingBatches === 1 || salvagedTimingBatches % 50 === 0) {
    console.debug(
      `[TranskribEST][asr] salvaged ${salvagedTimingBatches} recognizer-clock timing batch(es); ` +
        `last shift ${(shiftMs / 1000).toFixed(2)}s for ${tokenCount} tokens`
    );
  }
}

// One line per distinct reason, once. Timing that silently does not arrive is the
// failure this whole change is most exposed to.
const reportedTimingGaps = new Set();
function rejectTiming(reason) {
  timingDiagnostics.rejected += 1;
  const reasonKey = timingReasonKey(reason);
  timingDiagnostics.rejectionReasons[reasonKey] = (timingDiagnostics.rejectionReasons[reasonKey] || 0) + 1;
  const logKey = reason.slice(0, 40);
  if (reportedTimingGaps.has(logKey)) {
    postTimingDiagnostics(activeSessionId);
    return undefined;
  }
  reportedTimingGaps.add(logKey);
  console.warn(`[TranskribEST][asr] no word timing - ${reason}`);
  postTimingDiagnostics(activeSessionId);
  return undefined;
}

function timingReasonKey(reason) {
  // Anchored on the whole shape, not on the first word: "tokens and text differ..." also
  // begins with "tokens " and is a different fault entirely.
  if (/^tokens \d+ vs timestamps/.test(reason)) {
    return "tokens-vs-timestamps";
  }
  if (reason.startsWith("tokens and text differ")) {
    return "tokens-vs-text";
  }
  if (reason.startsWith("nothing decoded yet")) {
    return "no-tokens-yet";
  }
  if (reason.startsWith("all ") && reason.includes("tokens past the accepted audio")) {
    return "all-tokens-past-accepted-audio";
  }
  if (reason.includes("tokens clamped with measured tokens after them")) {
    return "interior-clamped-tokens";
  }
  if (reason.startsWith("no word survived grouping")) {
    return "no-words-after-grouping";
  }
  if (reason.startsWith("word count ")) {
    return "caller-word-count";
  }
  if (reason.startsWith("no epoch:")) {
    return "no-epoch";
  }
  return reason.slice(0, 80);
}

function emptyFeedDiagnostics() {
  return {
    frames: 0,
    // Frames the worker threw away because it had no stream or the session had moved on.
    dropped: 0,
    endpoints: 0,
    pauseResets: 0,
    stuckRecoveries: 0,
    // Of those, how many gave nothing and had their window replayed into the new stream.
    stuckReplays: 0,
    idleFlushes: 0,
    // Wall-clock stretches where no frame arrived, beyond the audio each frame carries.
    feedStalls: [],
    // Stretches of accepted audio that produced no partial and no segment.
    outputGaps: []
  };
}

function emptyTimingDiagnostics() {
  return {
    batches: 0,
    timed: 0,
    // Of `timed`, how many only counted because salvageRecognizerClock shifted them. A
    // salvaged batch is a reconstruction, not a measurement: it pins the last token to the
    // edge of accepted audio, which is roughly right mid-utterance and drags a whole batch
    // late at an endpoint. Exported separately so the two can never again be read as the
    // same thing - with only `timed` in the file, the runs the stale-stream bug had been
    // silently rescuing were indistinguishable from clean ones after the fact.
    salvaged: 0,
    rejected: 0,
    rejectionReasons: {},
    tokenTimestampLengths: {},
    tokenTimestampExamples: [],
    clockSkewExamples: []
  };
}

function recordTokenTimestampMismatch(tokens, times, expectedWordCount) {
  const key = `tokens=${tokens.length},timestamps=${times.length},delta=${tokens.length - times.length}`;
  timingDiagnostics.tokenTimestampLengths[key] = (timingDiagnostics.tokenTimestampLengths[key] || 0) + 1;
  if (timingDiagnostics.tokenTimestampExamples.length < 5) {
    timingDiagnostics.tokenTimestampExamples.push({
      tokens: tokens.length,
      timestamps: times.length,
      textWords: expectedWordCount,
      sampleTokens: DEBUG_TIMING_TOKEN_SAMPLES ? tokens.slice(0, 16) : []
    });
  }
}

function recordClockSkew(rawTimes, ceilingMs, shiftMs, tokenCount, startTimeSeconds) {
  if (rawTimes.length === 0 || timingDiagnostics.clockSkewExamples.length >= 8) {
    return;
  }
  timingDiagnostics.clockSkewExamples.push({
    tokens: tokenCount,
    firstDeltaMs: Math.round(rawTimes[0] - ceilingMs),
    lastDeltaMs: Math.round(rawTimes[rawTimes.length - 1] - ceilingMs),
    shiftMs: Math.round(shiftMs),
    startTimeMs: Math.round(startTimeSeconds * 1000),
    acceptedAudioMs: Math.round(acceptedAudioMs),
    paddedMs: Math.round(paddedMs)
  });
}

function postTimingDiagnostics(sessionId) {
  post({
    type: "ASR_TIMING_DIAGNOSTICS",
    sessionId,
    diagnostics: {
      batches: timingDiagnostics.batches,
      timed: timingDiagnostics.timed,
      salvaged: timingDiagnostics.salvaged,
      rejected: timingDiagnostics.rejected,
      rejectionReasons: { ...timingDiagnostics.rejectionReasons },
      tokenTimestampLengths: { ...timingDiagnostics.tokenTimestampLengths },
      tokenTimestampExamples: timingDiagnostics.tokenTimestampExamples.map((example) => ({
        tokens: example.tokens,
        timestamps: example.timestamps,
        textWords: example.textWords,
        sampleTokens: [...example.sampleTokens]
      })),
      clockSkewExamples: timingDiagnostics.clockSkewExamples.map((example) => ({ ...example })),
      feed: {
        ...feedDiagnostics,
        acceptedAudioMs: Math.round(acceptedAudioMs),
        feedStalls: feedDiagnostics.feedStalls.map((stall) => ({ ...stall })),
        outputGaps: feedDiagnostics.outputGaps.map((gap) => ({ ...gap }))
      }
    }
  });
}

function postStableSegment(sessionId, words, stableCount, timed) {
  const from = uncommittedWordIndex(words, timed);
  const segment = words.slice(from, stableCount).join(" ");
  // Refused, not committed. The counter used to advance before this check, which made a
  // one-character word committed alone - the SOFT_COMMIT path can commit a single word -
  // vanish for good: never posted here, and skipped by the endpoint's own flush, which
  // starts from committedWordCount. Left uncommitted it simply rides with the next
  // commit, or with the final, which has no length gate.
  if (segment.length < MIN_TEXT_LENGTH) {
    return;
  }
  const segmentWords = timed?.slice(from, stableCount);
  const segmentReplaySpan = replaySpanFor(segmentWords);
  committedWordCount = stableCount;
  committedAnchor =
    timed?.length === words.length && stableCount > 0
      ? { text: words[stableCount - 1], startMs: timed[stableCount - 1].startMs }
      : undefined;
  markOutput();
  post({ type: "ASR_SEGMENT", sessionId, text: segment, final: false, words: segmentWords, replaySpan: segmentReplaySpan });
}

function replaySpanFor(words) {
  // Timed chunks use their own ranges. Without times, only the first chunk may fall back
  // to the replay window; later chunks must not go back to audio we already attributed.
  return words?.length || committedWordCount === 0 ? replaySpan : undefined;
}

// Where the not-yet-emitted words start in a hypothesis the recognizer may have revised.
function uncommittedWordIndex(words, timed) {
  const fallback = Math.min(committedWordCount, words.length);
  const index = realignedCommitIndex(words, timed, committedAnchor, fallback);
  if (index !== fallback && DEBUG_ASR_WORKER) {
    console.debug(`[TranskribEST][asr] realigned committed boundary ${fallback} -> ${index}`);
  }
  return index;
}

// --- commit boundary (pure; tested in src/workers/asr-commit-boundary.test.ts) ---
//
// The streaming hypothesis is mutable, and `committedWordCount` is only a position in it.
// When the recognizer inserts a word before that position, the count points one word early
// and the last word already emitted comes out again at the start of the next line - the
// repeated phrase at line boundaries. When it removes one, the count points one word late
// and a word is skipped.
//
// So the boundary is found again by the word it follows: the last word committed, matched
// by its text AND its start time, and the boundary is the word after it. Both are needed.
// Text alone cannot tell "et, et" apart; time alone lands on whatever word now starts
// nearest, which on a vague match can be several words off - duplicating if it lands early,
// and silently dropping every word in between if it lands late.
//
// Anything short of a confident match falls back to the count, which is the old behaviour
// and wrong by at most the words the recognizer actually changed. The realignment itself is
// capped at COMMIT_BOUNDARY_MAX_WORDS for the same reason: that is the size of the error it
// exists to fix, and a larger answer is more likely a wrong match than a real revision.
function realignedCommitIndex(words, timed, anchor, fallback) {
  if (!anchor || !timed || timed.length !== words.length || words.length === 0) {
    return fallback;
  }
  const key = commitBoundaryKey(anchor.text);
  if (!key) {
    return fallback;
  }
  let match = -1;
  let matchDelta = Infinity;
  // Two equally good matches are no match. timedWordsFor gives every word inside one token
  // that token's time, so "et et" decoded as one token is two words at the same instant,
  // and neither text nor time can say which one was committed last. Picking one would put
  // the boundary between them and re-emit the other on an unchanged hypothesis.
  let tied = false;
  for (let index = 0; index < words.length; index += 1) {
    if (commitBoundaryKey(words[index]) !== key) {
      continue;
    }
    const delta = Math.abs(timed[index].startMs - anchor.startMs);
    if (delta < matchDelta) {
      match = index;
      matchDelta = delta;
      tied = false;
    } else if (delta === matchDelta) {
      tied = true;
    }
  }
  if (match < 0 || tied || matchDelta > COMMIT_BOUNDARY_MAX_SHIFT_MS) {
    return fallback;
  }
  const index = match + 1;
  return Math.abs(index - fallback) > COMMIT_BOUNDARY_MAX_WORDS ? fallback : index;
}

// A revision may recase a word or move a comma onto it ("et" -> "et,") without it becoming
// a different word, so the comparison ignores both.
function commitBoundaryKey(word) {
  return String(word)
    .toLowerCase()
    .replace(/^[^\p{L}\p{N}]+|[^\p{L}\p{N}]+$/gu, "");
}
// --- end commit boundary ---

// Finalize the current utterance: feed a short silence tail so the decoder's
// lookahead finishes the last word, emit whatever wasn't already soft-committed
// as final=true (even empty, so the segmenter can flush its held sentence), then
// reset the stream. Used both at an acoustic endpoint and on a Stop-drain FLUSH,
// so the last words in flight are never dropped.
function finalizeStream(sessionId, sampleRate, flushSource, fresh) {
  if (!recognizer || !stream) {
    return;
  }
  const padding = new Float32Array(Math.floor(sampleRate * TAIL_PADDING_SECONDS));
  stream.acceptWaveform(sampleRate, padding);
  while (recognizer.isReady(stream)) {
    recognizer.decode(stream);
  }
  // Read token timing after tail padding, but keep acceptedAudioMs on real captured
  // audio so padded silence cannot extend exported word spans.
  const finalResult = recognizer.getResult(stream);
  const finalText = collapseWhitespace(finalResult.text || "");
  const finalWords = finalText ? finalText.split(" ") : [];
  // Not asked for at all when the endpoint carried no words. An endpoint on music or on
  // silence is the normal end of a pause, not a batch whose timing failed, and counting it
  // as one made "rejected" a measure of how much of the recording was not speech: 436 of
  // 832 on one episode, every single one an empty result.
  const timed = finalWords.length > 0 ? timedWordsFor(finalResult, finalWords.length) : undefined;
  // Taken before anything below can touch the frames: only a stuck stream that gave nothing
  // has its window heard again.
  const replay = fresh && finalWords.length === 0 ? recentAudio() : undefined;
  const from = uncommittedWordIndex(finalWords, timed);
  const remainder = from < finalWords.length ? finalWords.slice(from).join(" ") : "";
  // Counted only now, after this segment has been read. The padding is inside the stream
  // already, but it comes AFTER this segment started - so this segment's own token times
  // must be corrected by the padding fed before it, not including this one. The next
  // segment sees it.
  paddedMs += TAIL_PADDING_SECONDS * 1000;
  // Only real text counts as output. Finalizing on silence emits an empty segment - that is
  // its job, the segmenter needs it - but crediting it here restarted the gap clock every
  // endpoint, so a hole never reached the reporting threshold and outputGaps stayed empty
  // through five visible holes.
  if (remainder) {
    markOutput();
  }
  // The replay continues this audio interval. Do not send an extra empty boundary before it.
  if (!replay) {
    const segmentWords = remainder ? timed?.slice(from, finalWords.length) : undefined;
    post({
      type: "ASR_SEGMENT",
      sessionId,
      text: remainder,
      final: true,
      ...(flushSource ? { flushSource } : {}),
      words: segmentWords,
      replaySpan: remainder ? replaySpanFor(segmentWords) : undefined
    });
  }
  replaySpan = undefined;
  if (fresh) {
    // Built before the old one is freed: should createStream throw, `stream` must still be
    // a live object and not a handle to freed memory.
    const replaced = stream;
    stream = recognizer.createStream();
    replaced?.free?.();
    // The new stream's own clock starts here, so the timing origin has to move with it.
    streamOriginMs = acceptedAudioMs;
    streamPadOriginMs = paddedMs;
    if (replay) {
      stream.acceptWaveform(sampleRate, replay.audio);
      while (recognizer.isReady(stream)) {
        recognizer.decode(stream);
      }
      // Its first sample is the window's start, not the present.
      streamOriginMs = acceptedAudioMs - replay.ms;
      if (asrEpochMs !== undefined) {
        replaySpan = { startMs: asrEpochMs + streamOriginMs, endMs: asrEpochMs + acceptedAudioMs };
      }
      feedDiagnostics.stuckReplays += 1;
    }
  } else {
    recognizer.reset(stream);
  }
  streamStartedAtMs = acceptedAudioMs;
  pauseResetArmed = false;
  committedWordCount = 0;
  committedAnchor = undefined;
  lastPartialText = "";
  lastPartialAt = 0;
  lastHypothesisText = "";
}

function ensureRuntime() {
  if (!runtimePromise) {
    runtimePromise = loadRuntime();
  }
  return runtimePromise;
}

async function loadRuntime() {
  post({ type: "MODEL_LOADING", device: "wasm", modelId: MODEL_ID });
  post({
    type: "MODEL_DOWNLOAD_PROGRESS",
    source: "asr",
    label: "Sherpa ASR",
    detail: `crossOriginIsolated=${self.crossOriginIsolated ? "true" : "false"}`
  });
  await assertRuntimeFiles();

  const baseUrl = new URL(MODEL_BASE, self.location.href).href;
  importScripts(baseUrl + "sherpa-onnx-asr.js");

  await new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      reject(
        new Error(
          `Sherpa WASM runtime did not initialize after ${RUNTIME_INIT_TIMEOUT_MS}ms. ` +
            `crossOriginIsolated=${self.crossOriginIsolated ? "true" : "false"}.`
        )
      );
    }, RUNTIME_INIT_TIMEOUT_MS);

    Module = self.Module = {
      mainScriptUrlOrBlob: baseUrl + "sherpa-onnx-wasm-main-asr.js",
      locateFile(path) {
        return baseUrl + path;
      },
      monitorRunDependencies(count) {
        post({
          type: "MODEL_DOWNLOAD_PROGRESS",
          source: "asr",
          label: "Sherpa ASR",
          detail: count > 0 ? `Initializing runtime... (${count} dependencies)` : "Initializing runtime..."
        });
      },
      setStatus(status) {
        if (status) {
          post({
            type: "MODEL_DOWNLOAD_PROGRESS",
            source: "asr",
            label: "Sherpa ASR",
            detail: status
          });
        }
      },
      onRuntimeInitialized() {
        try {
          clearTimeout(timer);
          recognizer = createOnlineRecognizer(Module, buildRecognizerConfig());
          stream = recognizer.createStream();
          resolve();
        } catch (error) {
          clearTimeout(timer);
          reject(error);
        }
      }
    };

    try {
      importScripts(baseUrl + "sherpa-onnx-wasm-main-asr.js");
    } catch (error) {
      clearTimeout(timer);
      reject(error);
    }
  });
}

// Mirrors the transducer default that sherpa-onnx-asr.js builds (model files are
// preloaded at the MEMFS root by the .data package), but quiets the debug log
// and shortens the endpoint trailing silence for snappier segment cuts.
function buildRecognizerConfig() {
  return {
    featConfig: { sampleRate: 16000, featureDim: 80 },
    modelConfig: {
      transducer: {
        encoder: "./encoder.onnx",
        decoder: "./decoder.onnx",
        joiner: "./joiner.onnx"
      },
      paraformer: { encoder: "", decoder: "" },
      zipformer2Ctc: { model: "" },
      nemoCtc: { model: "" },
      toneCtc: { model: "" },
      tokens: "./tokens.txt",
      numThreads: 1,
      provider: "cpu",
      debug: 0,
      modelType: "",
      modelingUnit: "cjkchar",
      bpeVocab: ""
    },
    // No language model, and greedy rather than beam search. Every LM at every scale scored
    // worse than beam search alone (2026-08-30, two episodes against reference transcripts).
    // Beam search itself was tried again on 2026-09-29, once the twenty-second cut that had
    // eaten its word endings was gone: the endings held, but where it is unsure of a word -
    // an English term in an Estonian lecture - it emits the model's "---" in its place,
    // three times as often as greedy. Greedy writes something the reader can still repair;
    // "---" is a word deleted. Word boundaries are fixed after the fact instead, in the
    // Stop-time repair pass. See docs/TUNING.md, "Beam search again, without the cut".
    //
    // The binding defaults an absent lmConfig to scale 0.5, so state the empty one. The
    // shallowFusion flag stays 1 as it has been: with no model it selects nothing, and 0 is
    // the rescoring mode in sherpa rather than "off".
    lmConfig: { model: "", scale: 0, numThreads: 1, provider: "cpu", shallowFusion: 1 },
    decodingMethod: "greedy_search",
    maxActivePaths: 4,
    blankPenalty: 0,
    enableEndpoint: 1,
    rule1MinTrailingSilence: 2.4,
    rule2MinTrailingSilence: RULE2_MIN_TRAILING_SILENCE,
    rule3MinUtteranceLength: RULE3_MIN_UTTERANCE_LENGTH,
    hotwordsFile: "",
    hotwordsScore: 1.5,
    ctcFstDecoderConfig: { graph: "", maxActive: 3000 },
    ruleFsts: "",
    ruleFars: ""
  };
}

async function assertRuntimeFiles() {
  const missing = [];

  for (const file of RUNTIME_FILES) {
    const url = new URL(MODEL_BASE + file, self.location.href).href;
    try {
      const response = await fetch(url, { method: "HEAD" });
      if (!response.ok) {
        missing.push(file);
      }
    } catch {
      missing.push(file);
    }
  }

  if (missing.length > 0) {
    throw new Error(
      `Sherpa Zipformer assets are missing: ${missing.join(", ")}. Run scripts/download_taltech_et_en_model.ps1, then npm run build.`
    );
  }

  const loaderUrl = new URL(MODEL_BASE + "sherpa-onnx-wasm-main-asr.js", self.location.href).href;
  const loader = await fetch(loaderUrl).then((response) => {
    if (!response.ok) {
      throw new Error(`Sherpa Zipformer loader is not readable: ${response.status} ${response.url}`);
    }
    return response.text();
  });
  const badReferences = [
    "sherpa-onnx-wasm-main-asr.data",
    "sherpa-onnx-wasm-main-asr.wasm"
  ].filter((file) => !loader.includes(file));

  if (badReferences.length > 0) {
    throw new Error(
      `Sherpa Zipformer loader does not reference the expected runtime file(s): ${badReferences.join(", ")}. ` +
        `Rebuild the WASM package and keep the generated .js/.wasm/.data names in sync.`
    );
  }
}

function resetStream() {
  // A NEW stream, not recognizer.reset(stream). `reset` clears the decoder's hypotheses,
  // which is what it says on the tin and what we trusted it for - but the stream keeps
  // counting its own frames for as long as the object lives, and `start_time` is read off
  // that counter. Since the offscreen document is never closed, one stream survived every
  // Start/Stop in a browser session while the counters below went back to zero, and the
  // two axes in timedWordsFor stopped sharing an origin.
  //
  // Measured on nr-18698, the fifth run in a row: start_time 2060.8 s against 12.9 s
  // of accepted audio - every token 34 minutes in the future. salvageRecognizerClock is
  // built for exactly that shape and quietly rescued the four runs before it; this one was
  // past MAX_CLOCK_SALVAGE_SHIFT_MS, so all 347 batches were rejected and the run exported
  // with no measured word times at all. Only the first capture after a reload was ever
  // honest.
  if (recognizer) {
    // New before free, as in finalizeStream.
    const replaced = stream;
    stream = recognizer.createStream();
    replaced?.free?.();
  }
  committedWordCount = 0;
  committedAnchor = undefined;
  lastPartialText = "";
  lastPartialAt = 0;
  lastHypothesisText = "";
  // Start/Stop restarts the offscreen's audio clock from zero, so the origin this
  // worker recorded against the previous run is meaningless now. Forgetting it makes
  // the next capture re-measure; keeping it would date every line by the length of
  // the last one.
  asrEpochMs = undefined;
  acceptedAudioMs = 0;
  paddedMs = 0;
  streamStartedAtMs = 0;
  // resetStream has just built a stream, and both counters below it start from zero here.
  streamOriginMs = 0;
  streamPadOriginMs = 0;
  replaySpan = undefined;
  lastStuckAudioMs = -STUCK_RECOVERY_MS;
  recentFrames = [];
  recentFramesMs = 0;
  pauseResetArmed = false;
  quietRunMs = 0;
  speechLevel = 0;
  timingDiagnostics = emptyTimingDiagnostics();
  feedDiagnostics = emptyFeedDiagnostics();
  lastFrameWallMs = undefined;
  lastOutputAudioMs = 0;
  lastGapReportMs = 0;
  gapQuietMs = 0;
  reportedTimingGaps.clear();
}

// Extend or break the run of quiet audio at the end of the stream with one accepted frame.
// A frame is quiet only if every slice of it is: a frame that ends in the onset of the next
// word must break the run, whatever its average says.
function trackQuiet(audio, sampleRate) {
  const slice = Math.max(1, Math.round((sampleRate * PAUSE_QUIET_SLICE_MS) / 1000));
  const decay = Math.pow(0.5, PAUSE_QUIET_SLICE_MS / PAUSE_LEVEL_HALF_LIFE_MS);
  const factor = Math.pow(10, -PAUSE_RESET_QUIET_DB / 20);
  let quiet = true;
  for (let start = 0; start < audio.length; start += slice) {
    const end = Math.min(audio.length, start + slice);
    let sum = 0;
    for (let i = start; i < end; i += 1) {
      sum += audio[i] * audio[i];
    }
    const rms = Math.sqrt(sum / (end - start));
    speechLevel = Math.max(rms, speechLevel * decay);
    if (rms > speechLevel * factor) {
      quiet = false;
    } else {
      gapQuietMs += ((end - start) / sampleRate) * 1000;
    }
  }
  quietRunMs = quiet ? quietRunMs + (audio.length / sampleRate) * 1000 : 0;
}

// Keep the frames that cover the last STUCK_RECOVERY_MS: the oldest goes once the rest
// cover the window without it.
function rememberFrame(audio, ms) {
  recentFrames.push({ audio, ms });
  recentFramesMs += ms;
  while (recentFrames.length > 1 && recentFramesMs - recentFrames[0].ms >= STUCK_RECOVERY_MS) {
    recentFramesMs -= recentFrames.shift().ms;
  }
}

function recentAudio() {
  if (recentFrames.length === 0) {
    return undefined;
  }
  const audio = new Float32Array(recentFrames.reduce((sum, frame) => sum + frame.audio.length, 0));
  let at = 0;
  for (const frame of recentFrames) {
    audio.set(frame.audio, at);
    at += frame.audio.length;
  }
  return { audio, ms: recentFramesMs };
}

// Something reached the outside world: the gap clock and what it measured start again.
function markOutput() {
  lastOutputAudioMs = acceptedAudioMs;
  lastGapReportMs = acceptedAudioMs;
  gapQuietMs = 0;
}

function collapseWhitespace(text) {
  return text.replace(/\s+/g, " ").trim();
}

function post(message) {
  self.postMessage(message);
}
