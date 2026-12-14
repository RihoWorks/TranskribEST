export type AsrTimingDiagnostics = {
  batches: number;
  timed: number;
  // Subset of `timed` whose token times were shifted into range rather than measured.
  salvaged?: number;
  rejected: number;
  rejectionReasons: Record<string, number>;
  tokenTimestampLengths?: Record<string, number>;
  tokenTimestampExamples?: Array<{ tokens: number; timestamps: number; textWords: number; sampleTokens: string[] }>;
  // Why a hole is a hole: whether frames stopped arriving, or arrived and produced
  // nothing. `feedStalls` is wall-clock time the worker waited beyond the audio each frame
  // carried; `outputGaps` is accepted audio that produced no partial and no text segment,
  // one entry per 4 s of a hole: `atMs` where it was taken, `stalledMs` since the last
  // output, and `quietMs` of that below the speech level. A stall that is all quiet is a
  // hole in the audio, one with none is a hole in the decoder.
  feed?: {
    frames: number;
    dropped: number;
    endpoints: number;
    pauseResets: number;
    // Streams replaced because loud audio was producing no text at all.
    stuckRecoveries: number;
    // Of those, the ones that gave nothing and had the last 3 s replayed into the new stream.
    stuckReplays: number;
    idleFlushes: number;
    acceptedAudioMs: number;
    feedStalls: Array<{ atMs: number; stallMs: number }>;
    outputGaps: Array<{
      atMs: number;
      stalledMs: number;
      quietMs: number;
      hypothesisWords: number;
      committedWords: number;
    }>;
  };
  // Filled in by the offscreen as it relays this: how many items passed each stage between
  // the recognizer and the panel, and where nothing passed for seconds. `queued` is how
  // deep the two worker queues were when this was taken.
  stages?: Record<string, { count: number; gaps: Array<{ atMs: number; gapMs: number }> } | { speaker: number; segmenter: number }>;
  clockSkewExamples?: Array<{
    tokens: number;
    firstDeltaMs: number;
    lastDeltaMs: number;
    shiftMs: number;
    startTimeMs: number;
    acceptedAudioMs: number;
    paddedMs: number;
  }>;
};

// One word on the capture's audio clock, in milliseconds. `endMs` is normally the next
// word's start; the last word of a segment gets a bounded estimate.
export type TimedWord = { text: string; startMs: number; endMs: number };

// --- ASR worker protocol (matches public/workers/sherpa-asr.worker.js) ---

export type AsrCommand =
  // Capture audio-clock position at this frame's first sample; the ASR stream may start
  // later than capture, so every frame carries its own origin.
  | { type: "STREAM_AUDIO"; sessionId: number; audio: Float32Array; sampleRate: number; frameStartMs: number }
  // Stop drain: finalize the current (un-endpointed) hypothesis instead of losing it.
  | { type: "FLUSH"; sessionId: number }
  // A VAD-detected pause: commit the current stable hypothesis (word is complete).
  | { type: "SOFT_COMMIT"; sessionId: number }
  // A longer VAD silence after SOFT_COMMIT: finalize the held live tail without Stop ack.
  | { type: "IDLE_FLUSH"; sessionId: number }
  | { type: "CLEAR_CONTEXT"; sessionId: number }
  // modelBase selects which baked sherpa package to load. sessionId lets the
  // ready acknowledgement belong to the capture that requested it.
  | { type: "INIT"; sessionId: number; modelBase?: string };

export type AsrEvent =
  | { type: "MODEL_TARGET"; preferredDevice: "wasm"; modelId: string }
  | { type: "MODEL_LOADING"; device: "wasm"; modelId: string }
  | { type: "MODEL_READY"; device: "wasm"; modelId: string; sessionId: number }
  | { type: "MODEL_FALLBACK"; error: string; sessionId: number }
  | { type: "MODEL_DOWNLOAD_PROGRESS"; source: "asr"; label: string; detail: string }
  | { type: "ASR_PARTIAL"; sessionId: number; text: string }
  // Word spans on the capture clock. Absent unless timings are complete and aligned;
  // consumers then use their estimation fallback.
  | {
      type: "ASR_SEGMENT";
      sessionId: number;
      text: string;
      final: boolean;
      words?: TimedWord[];
      // Re-fed audio on the capture clock. Only the first chunk can use it without word times.
      replaySpan?: { startMs: number; endMs: number };
      flushSource?: "idle";
    }
  | { type: "ASR_TIMING_DIAGNOSTICS"; sessionId: number; diagnostics: AsrTimingDiagnostics }
  // Ack for FLUSH: the stream has been finalized and reset, drain can proceed.
  | { type: "ASR_FLUSHED"; sessionId: number }
  | { type: "ASR_ERROR"; requestId: number; sessionId: number; error: string };
