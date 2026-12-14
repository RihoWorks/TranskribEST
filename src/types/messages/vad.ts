// A stretch of speech as the VAD measured it, on the capture's audio clock.
// `endMs` is where speech probability fell, not where the silence hangover expired.
// The overlay uses these regions for latency display and for bounding estimated line
// spans without treating measured silence as speech.
export type VadSpeechRegion = { startMs: number; endMs: number };

// Counters distinguish missing input, unclosed speech and lost region delivery. Sent
// independently because a summary coupled to regions cannot report their absence.
export type VadSummary = {
  windows: number;
  firstWindowMs?: number;
  lastWindowMs?: number;
  entries: number;
  exits: number;
  posted: number;
  dropped: number;
  // Session output distribution in 0.05 bins, used to distinguish poor threshold placement
  // from non-discriminating model output. `firstCrossMs` localizes a silent opening.
  histogram: number[];
  firstCrossMs?: number;
};

// --- VAD worker (Silero speech detection -> commit-at-pause signal) ---

export type VadCommand =
  // `frameStartMs` is the capture clock at this frame's FIRST sample - the same value
  // the ASR worker gets. The VAD positions every window against it rather than counting
  // windows since Start, so a dropped or short frame cannot shift everything after it.
  | { type: "VAD_FRAME"; sessionId: number; audio: Float32Array; sampleRate: number; frameStartMs: number }
  | { type: "CLEAR_CONTEXT"; sessionId: number }
  | { type: "INIT" };

export type VadEvent =
  | { type: "VAD_OFFSET"; sessionId: number }
  | { type: "VAD_SPEECH_REGION"; sessionId: number; startMs: number; endMs: number }
  | { type: "VAD_SUMMARY"; sessionId: number; summary: VadSummary }
  | { type: "VAD_MODEL_READY" }
  | { type: "VAD_MODEL_BYPASSED"; error: string };
