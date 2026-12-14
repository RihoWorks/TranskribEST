// The part of a capture that exists once per channel: the channel's audio, its recognizer,
// and the segmenter that turns its text into sentences - with the segmenter's queue, the
// sentence it holds back, and where its last line ended. Each of these assumes one stream
// of text; two channels through one of them would splice two people's sentences
// together. What is per capture - speaker attribution, diarization, line numbers, the
// status - stays with CaptureSession (ARCHITECTURE.md, stage 2).
import type { TimedWord } from "../types/messages/asr";
import type { SpeakerInfo } from "../types/messages/common";
import type { SegmenterCommand, SegmenterEvent } from "../types/messages/segmenter";
import type { CaptureChannel } from "./capture-channel";
import type { ChannelRecognizer } from "./channel-recognizer";
import { SerialRequestQueue } from "./serial-request-queue";

export type PendingSegmenter = {
  requestId: number;
  sessionId: number;
  seq: number;
  text: string;
  final: boolean;
  // Audio-clock position when the ASR committed this segment. Superseded by `words`
  // when the recognizer supplied timing: this is arrival, those are when it was said.
  atMs: number;
  speaker: SpeakerInfo;
  boundaryPreviousSpeaker?: SpeakerInfo;
  words?: TimedWord[];
  // Set on an idle flush: three seconds of silence after the VAD's pause, so the
  // segmenter may empty its buffer instead of waiting for words that are not coming.
  drain?: boolean;
};

export type SegmenterRequestContext = {
  requestId: number;
  sessionId: number;
  atMs: number;
  speaker: SpeakerInfo;
  boundaryPreviousSpeaker?: SpeakerInfo;
};

export type SegmentedResult = Extract<SegmenterEvent, { type: "SEGMENTED_RESULT" }>;
export type BoundaryRepaired = Extract<SegmenterEvent, { type: "LINE_BOUNDARIES_REPAIRED" }>;

export type ChannelPipelineEvents = {
  // A pipeline stage passed, for the capture's stage diagnostics.
  stage(name: string): void;
  // Sentences for this channel, which the session places on the timeline and posts.
  segmented(pipeline: ChannelPipeline, context: SegmenterRequestContext, result: SegmentedResult): void;
  // The final pass's boundary repair came back from this channel's segmenter.
  boundaryRepaired(result: BoundaryRepaired): void;
};

// Whoever spoke last is unknown: the first line of a capture, or a flush with nothing held.
export const DEFAULT_SPEAKER: SpeakerInfo = { speakerId: "speaker-1", speakerLabel: "Kõneleja 1", speakerConfidence: 0 };
// The microphone added to a tab capture: one speaker, the channel's, which no speaker pass
// touches. It names the side, not the person - several people can sit behind one
// microphone (ARCHITECTURE.md, stage 2).
export const MICROPHONE_SPEAKER: SpeakerInfo = { speakerId: "microphone", speakerLabel: "Mikrofon", speakerConfidence: 0 };

export class ChannelPipeline {
  // Set when the session takes its lease, and when it builds the recognizer.
  segmenter: Worker | undefined;
  recognizer: ChannelRecognizer | undefined;
  // Last emitted spoken end, used to divide one segment's interval among multiple lines.
  lastLineAtMs = 0;
  // Being taken out of a capture that goes on: no new audio, its last sentence finishing.
  closing = false;
  // Speaker of the most recent segmenter request, so a Stop-drain FLUSH can attribute
  // the leftover buffer to whoever was last speaking.
  private lastSpeaker: SpeakerInfo | undefined;
  private readonly requests = new SerialRequestQueue<PendingSegmenter>((item) => this.dispatch(item));
  // Requests whose sentence the segmenter still holds back, by request id.
  private readonly delayed = new Map<number, SegmenterRequestContext>();

  constructor(
    // Which worker slot this channel's ASR, VAD and segmenter are in; see WorkerPool.
    readonly slot: number,
    readonly channel: CaptureChannel,
    private readonly events: ChannelPipelineEvents,
    // Set for a channel whose lines all have one speaker and skip speaker attribution.
    readonly fixedSpeaker?: SpeakerInfo
  ) {}

  get lastSegmenterSpeaker(): SpeakerInfo {
    return this.fixedSpeaker ?? this.lastSpeaker ?? DEFAULT_SPEAKER;
  }

  // Nothing queued for the segmenter and nothing in its hands.
  get idle(): boolean {
    return this.requests.idle;
  }

  // Idle, and nothing held back either: every sentence of this channel has come out.
  get settled(): boolean {
    return this.requests.idle && this.delayed.size === 0;
  }

  get depth(): number {
    return this.requests.depth;
  }

  enqueue(item: PendingSegmenter): void {
    this.events.stage("segmenterIn");
    this.requests.enqueue(item);
  }

  // The Stop drain's last step: the segmenter lets go of the sentence it holds and any
  // leftover clause, attributed to whoever spoke last.
  flush(requestId: number, sessionId: number, seq: number, atMs: number): void {
    if (!this.segmenter) {
      return;
    }
    this.delayed.set(requestId, { requestId, sessionId, atMs, speaker: this.lastSegmenterSpeaker });
    this.segmenter.postMessage({ type: "FLUSH", requestId, sessionId, seq } satisfies SegmenterCommand);
  }

  // The capture is over: nothing queued or held survives into the next.
  clear(): void {
    this.requests.clear();
    this.delayed.clear();
    this.lastSpeaker = undefined;
  }

  readonly handleMessage = (event: MessageEvent<SegmenterEvent>) => {
    const message = event.data;

    if (message.type === "SEGMENTED_RESULT") {
      this.events.stage("segmenterOut");
      const active = this.requests.complete(message.requestId, message.sessionId);
      const delayed = active ? undefined : this.delayed.get(message.requestId);
      const context = active ?? delayed;
      if (!context || context.sessionId !== message.sessionId) {
        return;
      }
      if (message.pending) {
        this.delayed.set(message.requestId, context);
      } else {
        this.delayed.delete(message.requestId);
      }
      this.events.segmented(this, context, message);
      if (active) {
        this.requests.pump();
      }
      return;
    }
    if (message.type === "LINE_BOUNDARIES_REPAIRED") {
      this.events.boundaryRepaired(message);
      return;
    }
    if (message.type === "SEGMENTER_PENDING_CLEARED") {
      this.delayed.delete(message.requestId);
      return;
    }
    if (message.type === "SEGMENTER_ERROR") {
      const active = this.requests.complete(message.requestId, message.sessionId);
      if (!active && !this.delayed.has(message.requestId)) {
        return;
      }
      this.delayed.delete(message.requestId);
      console.warn("[TranskribEST] segmentation failed", message.error);
      if (active) {
        this.requests.pump();
      }
    }
  };

  // An error that escaped the worker, which never got to post its own SEGMENTER_ERROR,
  // fails the request it was on the same way, so the queue moves on instead of waiting
  // for an answer that is not coming.
  readonly handleError = (event: ErrorEvent) => {
    event.preventDefault();
    const active = this.requests.active;
    if (!active) {
      console.warn("[TranskribEST] segmenter worker error", event.message);
      return;
    }
    this.handleMessage(
      new MessageEvent("message", {
        data: {
          type: "SEGMENTER_ERROR",
          requestId: active.requestId,
          sessionId: active.sessionId,
          seq: active.seq,
          error: event.message || "segmenter worker error"
        } satisfies SegmenterEvent
      })
    );
  };

  private dispatch(item: PendingSegmenter): boolean {
    if (!this.segmenter) {
      return false;
    }
    this.lastSpeaker = item.speaker;
    this.segmenter.postMessage({
      type: "SEGMENT_TEXT",
      requestId: item.requestId,
      sessionId: item.sessionId,
      seq: item.seq,
      text: item.text,
      final: item.final,
      ...(item.drain ? { drain: true } : {}),
      words: item.words
    } satisfies SegmenterCommand);
    return true;
  }
}
