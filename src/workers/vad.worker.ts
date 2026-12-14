import * as ort from "onnxruntime-web";
import type { VadCommand, VadEvent } from "../types/messages/vad";
import { resampleLinear } from "./shared";

// Silero VAD (v5) as the ASR commit gate: it tells the pipeline where speech turns
// to silence, and only there does the ASR commit its hypothesis - so a word is
// never cut mid-token (an energy gate mistook a plosive closure for a pause).
const TARGET_SAMPLE_RATE = 16_000;
const VAD_MODEL_URL = new URL("/models/silero/silero_vad.onnx", self.location.href).href;
const VAD_WINDOW = 512;
// Silero v5 expects 64 samples of previous-window context before each 512-sample frame.
// The model accepts a shorter symbolic input without error but produces invalid scores.
const VAD_CONTEXT = 64;
// Entering speech takes a confident probability; staying in it takes much less.
// Without that gap a quiet syllable or an unstressed word-ending dips under one
// fixed threshold and starts the silence count mid-word. Silero's own VADIterator
// uses the same trick (it drops the exit threshold by 0.15).
const VAD_THRESHOLD = 0.5;
const VAD_EXIT_THRESHOLD = 0.35;
// Quiet windows required to end speech. This trades commit latency for preserving short
// within-word and breathing pauses.
const VAD_HANGOVER_WINDOWS = 12;
const WORKER_BUILD = "0.1.0-silero-vad-gate";

// Point ORT at the WASM assets bundled in the extension (MV3 CSP blocks CDNs);
// single-threaded so it needs no cross-origin isolation.
ort.env.wasm.wasmPaths = {
  mjs: new URL("/vendor/ort-wasm-simd-threaded.jsep.mjs", self.location.href).href,
  wasm: new URL("/vendor/ort-wasm-simd-threaded.jsep.wasm", self.location.href).href
};
ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;

console.info("[TranskribEST] VAD worker build", WORKER_BUILD);

let sessionPromise: Promise<ort.InferenceSession | undefined> | undefined;
const sampleRateTensor = new ort.Tensor("int64", BigInt64Array.from([BigInt(TARGET_SAMPLE_RATE)]), []);
let state = freshState();
// Resampled 16 kHz samples not yet forming a full window, carried to the next frame.
let resampleTail = new Float32Array(0);
// The last VAD_CONTEXT samples of the previous window. Zeros before the first one, which
// is what Silero's own wrapper starts with.
let vadContext = new Float32Array(VAD_CONTEXT);
let inSpeech = false;
let silenceWindows = 0;
// Where the current speech stretch began, and where its probability first fell, both on
// the capture's audio clock. `silenceStartMs` is provisional until the hangover expires:
// a dip that recovers is inside speech, not the end of it.
let speechStartMs: number | undefined;
let silenceStartMs: number | undefined;
// Counters behind the published regions, so their absence is diagnosable from the export
// instead of from a log that production builds strip. Reported every this many windows -
// ~8 s of audio - which is often enough to catch a run that goes quiet early and rare
// enough to cost nothing.
const SUMMARY_EVERY_WINDOWS = 250;
// Bins of 0.05 across the model's output range, so both thresholds fall on a bin edge:
// VAD_EXIT_THRESHOLD 0.35 is bin 7 and VAD_THRESHOLD 0.5 is bin 10.
const PROB_BINS = 20;
let probHistogram: number[] = new Array<number>(PROB_BINS).fill(0);
let firstCrossMs: number | undefined;
let windowsProcessed = 0;
let firstWindowMs: number | undefined;
let lastWindowMs: number | undefined;
let speechEntries = 0;
let speechExits = 0;
let regionsPosted = 0;
let regionsDropped = 0;
let activeSessionId = 0;
// Serialize frame processing so overlapping async runs can't corrupt VAD state.
let chain: Promise<void> = Promise.resolve();

function freshState(): ort.Tensor {
  return new ort.Tensor("float32", new Float32Array(2 * 128), [2, 1, 128]);
}

function resetState() {
  state = freshState();
  resampleTail = new Float32Array(0);
  vadContext = new Float32Array(VAD_CONTEXT);
  inSpeech = false;
  silenceWindows = 0;
  speechStartMs = undefined;
  silenceStartMs = undefined;
  probHistogram = new Array<number>(PROB_BINS).fill(0);
  firstCrossMs = undefined;
  windowsProcessed = 0;
  firstWindowMs = undefined;
  lastWindowMs = undefined;
  speechEntries = 0;
  speechExits = 0;
  regionsPosted = 0;
  regionsDropped = 0;
}

self.addEventListener("message", (event: MessageEvent<VadCommand>) => {
  const message = event.data;
  if (message.type === "INIT") {
    getSession().catch(() => {
      sessionPromise = undefined;
    });
    return;
  }
  if (message.type === "CLEAR_CONTEXT") {
    // Flush a region still open at the boundary, or the last stretch of every capture is
    // missing from the measurement - exactly the part a Stop-drain is about.
    if (inSpeech && speechStartMs !== undefined) {
      postRegion(activeSessionId, speechStartMs, silenceStartMs ?? speechStartMs);
    }
    // Final counters for the session being torn down. A fresh Start carries the new id, so
    // the offscreen may drop this one; the periodic summary has already covered it.
    postSummary(activeSessionId);
    activeSessionId = message.sessionId;
    resetState();
    return;
  }
  if (message.type === "VAD_FRAME") {
    chain = chain.then(() => processFrame(message)).catch(() => undefined);
  }
});

function getSession(): Promise<ort.InferenceSession | undefined> {
  if (!sessionPromise) {
    sessionPromise = loadSession();
  }
  return sessionPromise;
}

async function loadSession(): Promise<ort.InferenceSession | undefined> {
  try {
    const response = await fetch(VAD_MODEL_URL);
    if (!response.ok) {
      throw new Error(`Silero VAD not found (${response.status}) at ${VAD_MODEL_URL}.`);
    }
    const bytes = new Uint8Array(await response.arrayBuffer());
    const session = await ort.InferenceSession.create(bytes, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all"
    });
    post({ type: "VAD_MODEL_READY" });
    return session;
  } catch (error) {
    post({ type: "VAD_MODEL_BYPASSED", error: error instanceof Error ? error.message : String(error) });
    return undefined;
  }
}

async function processFrame(message: Extract<VadCommand, { type: "VAD_FRAME" }>) {
  if (message.sessionId !== activeSessionId) {
    return;
  }
  const session = await getSession();
  if (!session || message.sessionId !== activeSessionId) {
    return;
  }

  const resampled =
    message.sampleRate === TARGET_SAMPLE_RATE
      ? message.audio
      : resampleLinear(message.audio, message.sampleRate, TARGET_SAMPLE_RATE);
  const carriedSamples = resampleTail.length;
  const buffer = carriedSamples ? concat(resampleTail, resampled) : resampled;
  // The carried tail is audio from BEFORE this frame, so the buffer starts that much
  // earlier than the frame does. Re-derived from `frameStartMs` every frame: no window
  // counter to fall behind, and a frame that arrives short or late corrects itself.
  const bufferStartMs = message.frameStartMs - (carriedSamples / TARGET_SAMPLE_RATE) * 1000;

  let offset = 0;
  while (offset + VAD_WINDOW <= buffer.length) {
    const chunk = buffer.slice(offset, offset + VAD_WINDOW);
    const windowStartMs = bufferStartMs + (offset / TARGET_SAMPLE_RATE) * 1000;
    offset += VAD_WINDOW;
    // Context first, then the window. The timestamp still belongs to the window: the
    // context is audio already reported on, replayed only so the model can frame this one.
    const input = new Float32Array(VAD_CONTEXT + VAD_WINDOW);
    input.set(vadContext, 0);
    input.set(chunk, VAD_CONTEXT);
    vadContext = chunk.slice(VAD_WINDOW - VAD_CONTEXT);
    const output = await session.run({
      input: new ort.Tensor("float32", input, [1, VAD_CONTEXT + VAD_WINDOW]),
      state,
      sr: sampleRateTensor
    });
    if (message.sessionId !== activeSessionId) {
      return;
    }
    state = output.stateN as ort.Tensor;
    const prob = (output.output.data as Float32Array)[0];
    windowsProcessed += 1;
    // Clamped rather than trusted: a probability outside [0,1) would mean the graph is
    // not returning what this code thinks it is, and a bin overflow would hide that.
    probHistogram[Math.max(0, Math.min(PROB_BINS - 1, Math.floor(prob * PROB_BINS)))] += 1;
    if (firstCrossMs === undefined && prob >= VAD_THRESHOLD) {
      firstCrossMs = windowStartMs;
    }
    if (firstWindowMs === undefined) {
      firstWindowMs = windowStartMs;
    }
    lastWindowMs = windowStartMs;
    updateSpeech(prob, message.sessionId, windowStartMs);
    if (windowsProcessed % SUMMARY_EVERY_WINDOWS === 0) {
      postSummary(message.sessionId);
    }
  }
  resampleTail = buffer.slice(offset);
}

function updateSpeech(prob: number, sessionId: number, windowStartMs: number) {
  // Hysteresis: once speech is under way it takes a clearly lower probability to be
  // called silence, so brief dips don't reset the utterance.
  if (prob >= (inSpeech ? VAD_EXIT_THRESHOLD : VAD_THRESHOLD)) {
    if (!inSpeech) {
      speechStartMs = windowStartMs;
      speechEntries += 1;
    }
    inSpeech = true;
    silenceWindows = 0;
    silenceStartMs = undefined;
    return;
  }
  if (!inSpeech) {
    return;
  }
  if (silenceWindows === 0) {
    silenceStartMs = windowStartMs;
  }
  silenceWindows += 1;
  if (silenceWindows >= VAD_HANGOVER_WINDOWS) {
    speechExits += 1;
    if (speechStartMs !== undefined) {
      postRegion(sessionId, speechStartMs, silenceStartMs ?? windowStartMs);
    }
    inSpeech = false;
    silenceWindows = 0;
    speechStartMs = undefined;
    silenceStartMs = undefined;
    post({ type: "VAD_OFFSET", sessionId });
  }
}

// Measurement only, so a region that disagrees with itself is dropped rather than
// published: a zero- or negative-width span would score as nothing and read as a real
// observation.
function postRegion(sessionId: number, startMs: number, endMs: number) {
  if (!(endMs > startMs)) {
    regionsDropped += 1;
    return;
  }
  regionsPosted += 1;
  post({ type: "VAD_SPEECH_REGION", sessionId, startMs: Math.round(startMs), endMs: Math.round(endMs) });
  // Include current counters with each region; periodic ticks still cover sessions that
  // produce no regions at all.
  postSummary(sessionId);
}

function postSummary(sessionId: number) {
  post({
    type: "VAD_SUMMARY",
    sessionId,
    summary: {
      windows: windowsProcessed,
      firstWindowMs: firstWindowMs === undefined ? undefined : Math.round(firstWindowMs),
      lastWindowMs: lastWindowMs === undefined ? undefined : Math.round(lastWindowMs),
      entries: speechEntries,
      exits: speechExits,
      posted: regionsPosted,
      dropped: regionsDropped,
      histogram: [...probHistogram],
      firstCrossMs: firstCrossMs === undefined ? undefined : Math.round(firstCrossMs)
    }
  });
}

function concat(a: Float32Array, b: Float32Array): Float32Array {
  const out = new Float32Array(a.length + b.length);
  out.set(a);
  out.set(b, a.length);
  return out;
}

function post(message: VadEvent) {
  self.postMessage(message);
}
