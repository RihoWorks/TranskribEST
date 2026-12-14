// Segments the final clusterer could not safely place. This is a bag of unknown voices,
// not one unnamed speaker, so it is never named, stored or matched against voice memory.
export const UNIDENTIFIED_SPEAKER_ID = "speaker-unknown";
export const UNIDENTIFIED_SPEAKER_LABEL = "Tuvastamata";

export type TranscriberStatus = "Idle" | "Loading model" | "Listening" | "Waiting for audio" | "Error";

// Expected number of distinct speakers. 0 = auto (estimate the count from the
// audio, current behavior); a positive number constrains diarization to exactly
// that many speakers so it can't over-split into phantom voices.
export type SpeakerCount = number;

// Where a capture takes its audio: the tab's own sound, or the user's microphone (a memo,
// dictation). One at a time for now; a meeting mode with both is planned.
export type CaptureSource = "tab" | "mic";

// "mic-loading": the model of a microphone added to a tab capture is still loading - shown
// on the microphone's own live line, not on the status line.
export type StatusDetailPart = { text: string; active: boolean; kind?: "speaker-work" | "status" | "mic-loading" };

// "partial" is the live in-progress hypothesis; "final" is a finished sentence
// appended to the running transcript (with an elapsed timestamp).
export type TranscriptKind = "partial" | "final";

export type SpeakerInfo = {
  speakerId?: string;
  speakerLabel?: string;
  speakerConfidence?: number;
};

// Result of a global re-clustering pass: a final speaker for each transcript line,
// keyed by the line's seq.
export type SpeakerAssignment = {
  seq: number;
  speakerId: string;
  speakerLabel: string;
  speakerConfidence: number;
};

// Where a line's final speaker label came from. "offline" = a pyannote + ECAPA
// diarization pass claimed it; "live" = no offline turn overlapped it, so it kept
// the provisional online guess. Live lines are the weaker ones and are flagged in
// the export so downstream analysis can treat them separately.
export type SpeakerSource = "live" | "offline";
export type TimingSource = "word" | "estimated";

// Where a line sits in time, in two forms, better first.
//
// `audioStartMs`/`audioEndMs` are absolute positions on the capture's audio clock, present
// when the recognizer supplied word timing; the overlay converts them to its own media
// timeline. When they are present the fractions are ignored.
//
// `start`/`end` are the line's fractional share of its emitted batch, used when word
// timings are absent so several lines from one ASR segment do not collapse to one instant.
export type LineSpan = { start: number; end: number; audioStartMs?: number; audioEndMs?: number };

// Shared by workers for model download/init progress reporting.
export type ModelProgressEvent = {
  type: "MODEL_DOWNLOAD_PROGRESS";
  source: "asr" | "speaker";
  label: string;
  detail: string;
};
