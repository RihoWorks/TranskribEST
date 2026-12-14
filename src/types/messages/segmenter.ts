import type { TimedWord } from "./asr";

export type TextRepairJoinExample = {
  first: string;
  second: string;
  joined: string;
  reason: "brokenHead" | "strandedTail" | "strongJoined";
  firstCount: number;
  secondCount: number;
  joinedCount: number;
};

export type TextRepairDiagnostics = {
  sentences: number;
  tokens: number;
  joinAttempts: number;
  joinsApplied: number;
  rejected: {
    missingSecond: number;
    boundary: number;
    capitalizedTail: number;
    missingParts: number;
    missingJoined: number;
    weakEvidence: number;
  };
  applied: Record<TextRepairJoinExample["reason"], number>;
  examples: TextRepairJoinExample[];
};

// --- Segmenter worker: cuts the ASR's already-punctuated stream into finished
// lines and repairs words the ASR split in two. The et-en model emits punctuation
// and casing natively, so no restoration model is involved. ---

// One finished line handed to the boundary pass, and one line it rewrote. `seq` is the
// same key TRANSCRIBE_RELABEL already uses to find a row in the overlay.
export type BoundaryLine = { seq: number; text: string; speakerId?: string };
// Atomic boundary join. Send the two words and merged form because overlay row merging
// may move the original line boundary; replacing whole line text would lose content.
export type LineBoundaryJoin = {
  firstSeq: number;
  secondSeq: number;
  first: string;
  second: string;
  joined: string;
};

export type SegmenterCommand =
  // `drain` says the speaker has stopped for good as far as anything upstream can tell -
  // an idle flush after silence - so the buffer is emptied instead of holding its last
  // sentence back for words that are not coming.
  | { type: "SEGMENT_TEXT"; requestId: number; sessionId: number; seq: number; text: string; final: boolean; drain?: boolean; words?: TimedWord[] }
  // Stop drain: force-emit every held/buffered word so nothing is left in pendingRaw.
  | { type: "FLUSH"; requestId: number; sessionId: number; seq: number }
  | { type: "CLEAR_CONTEXT"; sessionId: number }
  // Stop-time boundary pass sees adjacent finalized lines and runs after speaker labels
  // are final, so joins across speakers can be refused.
  | { type: "REPAIR_LINE_BOUNDARIES"; requestId: number; sessionId: number; lines: BoundaryLine[] }
  | { type: "INIT" };

export type SegmenterEvent =
  // One entry per finished line. The worker already knows where the sentence
  // boundaries are; emitting them separately is what lets a speaker change inside
  // one ASR segment end up on its own line instead of being glued to its neighbour.
  | {
      type: "SEGMENTED_RESULT";
      requestId: number;
      sessionId: number;
      seq: number;
      texts: string[];
      // Parallel to `texts`: each entry spans that line's first through last word on the
      // capture clock. Null means that line is incomplete; absence means no line was timed.
      spans?: Array<{ startMs: number; endMs: number } | null>;
      pending?: boolean;
      diagnostics?: TextRepairDiagnostics;
    }
  | { type: "SEGMENTER_PENDING_CLEARED"; requestId: number; sessionId: number }
  // Only the lines the boundary pass actually rewrote. An empty array is the ordinary
  // answer - most episodes have a handful of these, not a hundred.
  | {
      type: "LINE_BOUNDARIES_REPAIRED";
      requestId: number;
      sessionId: number;
      joins: LineBoundaryJoin[];
      examined: number;
    }
  | { type: "SEGMENTER_ERROR"; requestId: number; sessionId: number; seq: number; error: string };
