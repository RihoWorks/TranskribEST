// A channel's speech recognition: the ASR and VAD workers as one channel uses them. It
// feeds them the channel's frames, holds the audio that arrives while the model loads,
// turns the VAD's end of speech into a commit, flushes the stream at Stop, and says what
// the ASR heard. It does not know what becomes of a segment - speaker attribution and
// lines are the session's. In stage 2 each channel has its own (ARCHITECTURE.md, stage
// 1.5).
import type { AsrCommand, AsrEvent, AsrTimingDiagnostics } from "../types/messages/asr";
import type { VadCommand, VadEvent, VadSpeechRegion, VadSummary } from "../types/messages/vad";
import type { ChannelFrame } from "./capture-channel";

// The baked sherpa package. Estonian-first bilingual model: it also handles the
// English that turns up mid-sentence, which is why there is no language picker.
const ASR_MODEL_BASE = "../sherpa/zipformer-et-en/";
// Audio kept for the ASR while its model loads - normally a few seconds. Beyond this the
// oldest is dropped, and said so, rather than holding a stalled load's audio forever.
const PENDING_ASR_MAX_SECONDS = 120;

export type AsrSegment = Extract<AsrEvent, { type: "ASR_SEGMENT" }>;

// What the recognizer asks of the capture it works for.
export type RecognizerContext = {
  sessionId(): number;
  // A capture is running: not stopped, not torn down.
  capturing(): boolean;
  // Stop is draining: no new commits.
  draining(): boolean;
};

export type RecognizerEvents = {
  modelStatus(detail: string): void;
  ready(): void;
  failed(error: string): void;
  partial(text: string): void;
  segment(segment: AsrSegment): void;
  timing(diagnostics: AsrTimingDiagnostics): void;
  vadRegion(region: VadSpeechRegion): void;
  vadSummary(summary: VadSummary): void;
};

export type RecognizerTimings = {
  idleFlushAfterSilenceMs: number;
  flushTimeoutMs: number;
};

export class ChannelRecognizer {
  private asrReady = false;
  private pendingFrames: Array<{ sessionId: number; audio: Float32Array; sampleRate: number; startMs: number }> = [];
  private pendingOverflowReported = false;
  private idleFlushTimer: ReturnType<typeof setTimeout> | undefined;
  // With the session it waits for: an ack that arrives after its own drain timed out must
  // not end the next capture's drain early.
  private pendingFlush: { sessionId: number; resolve: () => void } | undefined;

  constructor(
    private readonly asr: Worker,
    private readonly vad: Worker | undefined,
    private readonly context: RecognizerContext,
    private readonly events: RecognizerEvents,
    private readonly timings: RecognizerTimings
  ) {}

  get ready(): boolean {
    return this.asrReady;
  }

  // Warm the models for a new session.
  start(sessionId: number): void {
    this.asr.postMessage({ type: "INIT", sessionId, modelBase: ASR_MODEL_BASE } satisfies AsrCommand);
    this.vad?.postMessage({ type: "INIT" } satisfies VadCommand);
  }

  // Reset any leftover context from a prior run.
  clear(sessionId: number): void {
    this.cancelIdleFlush();
    this.asr.postMessage({ type: "CLEAR_CONTEXT", sessionId } satisfies AsrCommand);
    this.vad?.postMessage({ type: "CLEAR_CONTEXT", sessionId } satisfies VadCommand);
  }

  // Everything this capture held, dropped: the capture is over.
  reset(): void {
    this.cancelIdleFlush();
    this.asrReady = false;
    this.pendingFrames = [];
    this.pendingOverflowReported = false;
    this.pendingFlush = undefined;
  }

  // Sound, as opposed to silence: an idle flush waiting for silence to last is not needed.
  heardSound(): void {
    this.cancelIdleFlush();
  }

  // Called last for a frame: the ASR takes the frame's own buffer.
  feed(frame: ChannelFrame): void {
    const sessionId = this.context.sessionId();
    const { samples, sampleRate, startMs } = frame;
    // Both workers get the same anchor, so their positions are comparable without a
    // conversion. The VAD gets its own copy.
    if (this.vad) {
      const vadFrame = samples.slice();
      this.vad.postMessage(
        { type: "VAD_FRAME", sessionId, audio: vadFrame, sampleRate, frameStartMs: startMs } satisfies VadCommand,
        [vadFrame.buffer]
      );
    }
    // Loading the first WASM package can take several seconds. Keep those frames rather
    // than presenting a silent "Listening" state and losing the start of the recording.
    if (!this.asrReady) {
      this.pendingFrames.push({ sessionId, audio: samples, sampleRate, startMs });
      if (this.pendingFrames.length * samples.length > PENDING_ASR_MAX_SECONDS * sampleRate) {
        this.pendingFrames.shift();
        if (!this.pendingOverflowReported) {
          this.pendingOverflowReported = true;
          console.warn(`[TranskribEST] ASR still loading after ${PENDING_ASR_MAX_SECONDS}s - dropping the oldest held audio`);
        }
      }
      return;
    }
    this.stream(sessionId, samples, sampleRate, startMs);
  }

  // Stop: finalize the stream's last un-endpointed hypothesis and wait for the ack, never
  // longer than the timeout.
  flush(sessionId: number): Promise<void> {
    return new Promise<void>((resolve) => {
      const timer = setTimeout(() => {
        this.pendingFlush = undefined;
        resolve();
      }, this.timings.flushTimeoutMs);
      this.pendingFlush = {
        sessionId,
        resolve: () => {
          clearTimeout(timer);
          resolve();
        }
      };
      this.asr.postMessage({ type: "FLUSH", sessionId } satisfies AsrCommand);
    });
  }

  readonly handleAsrMessage = (event: MessageEvent<AsrEvent>) => {
    const message = event.data;
    const sessionId = this.context.sessionId();

    if (message.type === "MODEL_TARGET") {
      this.events.modelStatus(`Sihtmudel: ${message.modelId}`);
      return;
    }
    if (message.type === "MODEL_LOADING") {
      this.events.modelStatus(`Laen: ${message.modelId}`);
      return;
    }
    if (message.type === "MODEL_DOWNLOAD_PROGRESS") {
      this.events.modelStatus(`${message.label}: ${message.detail}`);
      return;
    }
    if (message.type === "MODEL_READY") {
      if (message.sessionId !== sessionId || !this.context.capturing()) {
        return;
      }
      this.events.modelStatus("valmis");
      this.asrReady = true;
      this.releasePendingFrames(message.sessionId);
      this.events.ready();
      return;
    }
    if (message.type === "MODEL_FALLBACK") {
      if (message.sessionId !== sessionId || !this.context.capturing()) {
        return;
      }
      this.events.modelStatus(`ei käivitunud: ${shorten(message.error)}`);
      this.events.failed(`ASR ei käivitunud: ${message.error}`);
      return;
    }
    if (message.type === "ASR_PARTIAL") {
      if (message.sessionId === sessionId && message.text) {
        this.events.partial(message.text);
      }
      return;
    }
    if (message.type === "ASR_SEGMENT") {
      if (message.sessionId === sessionId && (message.text || message.final)) {
        this.events.segment(message);
      }
      return;
    }
    if (message.type === "ASR_FLUSHED") {
      const pending = this.pendingFlush;
      if (pending?.sessionId !== message.sessionId) {
        return;
      }
      this.pendingFlush = undefined;
      pending.resolve();
      return;
    }
    if (message.type === "ASR_TIMING_DIAGNOSTICS") {
      if (message.sessionId === sessionId && this.context.capturing()) {
        this.events.timing(message.diagnostics);
      }
      return;
    }
    if (message.type === "ASR_ERROR") {
      if (message.sessionId === sessionId) {
        this.events.failed(`ASR viga: ${message.error}`);
      }
    }
  };

  readonly handleAsrError = (event: ErrorEvent) => {
    const message = event.message || "ASR worker crashed before it could report an error.";
    this.events.failed(`ASR workeri viga: ${message}`);
  };

  readonly handleAsrMessageError = () => {
    this.events.failed("ASR worker saatis loetamatu sõnumi.");
  };

  readonly handleVadMessage = (event: MessageEvent<VadEvent>) => {
    const message = event.data;
    const sessionId = this.context.sessionId();
    if (message.type === "VAD_OFFSET") {
      // Speech turned to silence: tell the ASR to commit its current hypothesis.
      if (message.sessionId === sessionId && !this.context.draining()) {
        this.asr.postMessage({ type: "SOFT_COMMIT", sessionId } satisfies AsrCommand);
        this.scheduleIdleFlush(sessionId);
      }
      return;
    }
    // Diagnostics. The ones that matter most arrive during teardown - the VAD is still
    // draining its queued frames - so whether they still have somewhere to go is the
    // capture's question, not this one's.
    if (message.type === "VAD_SPEECH_REGION") {
      if (message.sessionId === sessionId) {
        this.events.vadRegion({ startMs: message.startMs, endMs: message.endMs });
      }
      return;
    }
    if (message.type === "VAD_SUMMARY") {
      if (message.sessionId === sessionId) {
        this.events.vadSummary(message.summary);
      }
      return;
    }
    if (message.type === "VAD_MODEL_BYPASSED") {
      console.warn("[TranskribEST] VAD unavailable, ASR commits on word count only", message.error);
    }
  };

  // Nothing waits on the VAD: without it the ASR commits on word count, as when its model
  // is missing.
  readonly handleVadError = (event: ErrorEvent) => {
    event.preventDefault();
    console.warn("[TranskribEST] VAD worker error", event.message);
  };

  private stream(sessionId: number, audio: Float32Array, sampleRate: number, startMs: number): void {
    this.asr.postMessage(
      { type: "STREAM_AUDIO", sessionId, audio, sampleRate, frameStartMs: startMs } satisfies AsrCommand,
      [audio.buffer]
    );
  }

  private releasePendingFrames(sessionId: number): void {
    const frames = this.pendingFrames;
    this.pendingFrames = [];
    for (const frame of frames) {
      if (frame.sessionId === sessionId) {
        this.stream(frame.sessionId, frame.audio, frame.sampleRate, frame.startMs);
      }
    }
  }

  private scheduleIdleFlush(sessionId: number): void {
    this.cancelIdleFlush();
    this.idleFlushTimer = setTimeout(() => {
      this.idleFlushTimer = undefined;
      if (sessionId !== this.context.sessionId() || this.context.draining()) {
        return;
      }
      this.asr.postMessage({ type: "IDLE_FLUSH", sessionId } satisfies AsrCommand);
    }, this.timings.idleFlushAfterSilenceMs);
  }

  private cancelIdleFlush(): void {
    if (this.idleFlushTimer !== undefined) {
      clearTimeout(this.idleFlushTimer);
      this.idleFlushTimer = undefined;
    }
  }
}

function shorten(text: string): string {
  return text.length > 160 ? `${text.slice(0, 157)}...` : text;
}
