import type { AsrTimingDiagnostics } from "./asr";
import type {
  CaptureSource,
  LineSpan,
  SpeakerAssignment,
  SpeakerInfo,
  SpeakerSource,
  StatusDetailPart,
  TimingSource,
  TranscriptKind,
  TranscriberStatus
} from "./common";
import type { LineBoundaryJoin, TextRepairDiagnostics } from "./segmenter";
import type { DiarizationDiagnostics, DiarizationProgress, SpeakerProfileLink, StoredVoiceSummary } from "./speaker";
import type { VadSpeechRegion, VadSummary } from "./vad";

// Every event about one capture names it. The background makes the id at Start and
// accepts an event only from the capture it is for - the running one, or for the final
// pass's results the last finished one until the next Start (see ARCHITECTURE.md, stage
// 1.5). A tab id says where an event goes; this says whether it is still wanted.
export type CaptureId = string;

export type RuntimeEvent =
  // `detail` is the status line's suffix, not necessarily a failure: it also carries
  // the silent-stream hint and the rolling-diarization notice.
  | {
      target: "background";
      type: "TRANSCRIBE_OFFSCREEN_STATUS";
      // A status is about one capture like everything else: one posted during a Stop's
      // drain can arrive after the background has gone Idle, and must not say "listening".
      captureId: CaptureId;
      status: TranscriberStatus;
      detail?: string;
      detailParts?: StatusDetailPart[];
    }
  | ({
      target: "background";
      type: "TRANSCRIBE_TEXT";
      tabId: number;
      captureId: CaptureId;
      seq: number;
      kind: TranscriptKind;
      // Which of the capture's channels said it: the tab, or the microphone - in a memo, or
      // added to a tab capture.
      channel: CaptureSource;
      text: string;
      atMs?: number;
      span?: LineSpan;
      timingSource?: TimingSource;
    } & SpeakerInfo)
  | { target: "background"; type: "TRANSCRIBE_ASR_TIMING_DIAGNOSTICS"; tabId: number; captureId: CaptureId; diagnostics: AsrTimingDiagnostics }
  | { target: "background"; type: "TRANSCRIBE_TEXT_REPAIR_DIAGNOSTICS"; tabId: number; captureId: CaptureId; diagnostics: TextRepairDiagnostics }
  | { target: "background"; type: "TRANSCRIBE_DIARIZATION_DIAGNOSTICS"; tabId: number; captureId: CaptureId; diagnostics: DiarizationDiagnostics }
  | ({ target: "background"; type: "TRANSCRIBE_DIARIZATION_PROGRESS"; tabId: number; captureId: CaptureId } & DiarizationProgress)
  | { target: "background"; type: "TRANSCRIBE_VAD_REGION"; tabId: number; captureId: CaptureId; region: VadSpeechRegion }
  | { target: "background"; type: "TRANSCRIBE_VAD_SUMMARY"; tabId: number; captureId: CaptureId; summary: VadSummary }
  | { target: "background"; type: "TRANSCRIBE_CAPTURE_ENDED"; tabId: number; captureId: CaptureId; error?: string }
  // The microphone added to a tab capture went away by itself - unplugged, or the device
  // switched off. Only the microphone ended; the capture goes on without it.
  | { target: "background"; type: "TRANSCRIBE_MIC_ENDED"; tabId: number; captureId: CaptureId; error: string }
  | { target: "background"; type: "TRANSCRIBE_RELABEL"; tabId: number; captureId: CaptureId; assignments: SpeakerAssignment[] }
  // Rewritten line text from the Stop-time boundary pass. Same shape and same route as
  // TRANSCRIBE_RELABEL because it answers the same question: which row, what changed.
  | { target: "background"; type: "TRANSCRIBE_RETEXT"; tabId: number; captureId: CaptureId; joins: LineBoundaryJoin[]; examined: number }
  | { target: "background"; type: "TRANSCRIBE_PROFILE_MAP"; tabId: number; captureId: CaptureId; entries: SpeakerProfileLink[] }
  // The microphone's loudness, 0..1 on a decibel scale, a few times a second. Microphone
  // captures only: it is how the user sees that the right device is listening.
  | { target: "background"; type: "TRANSCRIBE_MIC_LEVEL"; tabId: number; captureId: CaptureId; level: number };

// The panel's visible state, parked in the background so it survives page reloads and
// service-worker eviction. Long-term data still leaves only through export or voice memory.
// A line the user flagged to come back to, with an optional note. It rides on the line
// itself rather than on a time: times restart at every source divider, and a line is never
// split after it is shown, so the line is the one identity that cannot point elsewhere.
export type LineMark = { note?: string };

export type TranscriptSnapshot = {
  // Speaker labels ride along inside the lines, so a restored transcript reads correctly
  // even if everything below is empty.
  lines: Array<{
    ts: string;
    text: string;
    // Its start on the capture's shared audio clock, the order it was placed in.
    clockMs: number;
    atMs?: number;
    pausedMs?: number;
    endMs?: number;
    spokenEndMs?: number;
    seq?: number;
    speakerId?: string;
    speakerLabel?: string;
    speakerConfidence?: number;
    speakerSource?: SpeakerSource;
    timingSource?: TimingSource;
    marker?: string;
    mark?: LineMark;
    // Absent on lines from before the microphone: those were all tab audio.
    source?: CaptureSource;
    // The capture's channel that said it.
    channel?: CaptureSource;
    // The capture that said it. Absent on lines parked before the panel knew captures.
    captureId?: CaptureId;
  }>;
  // Which speaker ids the user has named, and what to. Without these the on-Stop pass
  // would overwrite restored names with "Kõneleja N".
  labels: Array<[string, string]>;
  custom: string[];
  // Of `custom`, the ones the user typed rather than the store supplied. Optional: older
  // snapshots do not carry it, and are read as all-user, which keeps a restored rename
  // working. See src/content/relabel.ts.
  userNamed?: string[];
  // The links a rename needs to reach a stored voice after the panel is restored.
  profileLinks: Array<[string, string[]]>;
  learnedLinks: Array<[string, string[]]>;
  offeredLinks: Array<[string, string]>;
  // Optional: snapshots written before suggestions existed do not carry it.
  suggestedNames?: Array<[string, string]>;
  notRemembered: Array<[string, "short" | "mixed"]>;
  // `source` is absent in snapshots from before the microphone existed; they were all tab.
  // `pageTitle` is the page's own title once its audio is in the transcript, which a memo
  // recorded first would otherwise hide behind "memo". `host` likewise: absent while the
  // transcript holds only memos, which came from no page.
  origin?: { host?: string; title: string; at: number; source?: CaptureSource; pageTitle?: string };
  lastMediaMs?: number;
  // The page's audio-to-media offset, so the lines a reload's Stop delivers after the page
  // is gone still land on the media's timeline. See CarriedClock.
  clockOffsetMs?: number;
};

export type OverlayArea = "live" | "final";

export type OverlayMessage =
  | { target: "content"; type: "TRANSCRIBE_OVERLAY_SHOW" }
  | { target: "content"; type: "TRANSCRIBE_OVERLAY_CAPTURE_STARTED"; captureId: CaptureId }
  | {
      target: "content";
      type: "TRANSCRIBE_OVERLAY_STATUS";
      status: TranscriberStatus;
      detail?: string;
      detailParts?: StatusDetailPart[];
      capturingElsewhere?: boolean;
    }
  | ({
      target: "content";
      type: "TRANSCRIBE_OVERLAY_TEXT";
      area: OverlayArea;
      // Which capture said it, so what later arrives for that capture finds its lines and
      // no other capture's: line numbers are not unique across offscreen documents.
      captureId: CaptureId;
      channel: CaptureSource;
      text: string;
      seq?: number;
      atMs?: number;
      span?: LineSpan;
      timingSource?: TimingSource;
    } & SpeakerInfo)
  | { target: "content"; type: "TRANSCRIBE_OVERLAY_ASR_TIMING_DIAGNOSTICS"; diagnostics: AsrTimingDiagnostics }
  | { target: "content"; type: "TRANSCRIBE_OVERLAY_TEXT_REPAIR_DIAGNOSTICS"; diagnostics: TextRepairDiagnostics }
  | { target: "content"; type: "TRANSCRIBE_OVERLAY_DIARIZATION_DIAGNOSTICS"; diagnostics: DiarizationDiagnostics }
  | ({ target: "content"; type: "TRANSCRIBE_OVERLAY_DIARIZATION_PROGRESS" } & DiarizationProgress)
  | { target: "content"; type: "TRANSCRIBE_OVERLAY_PROFILE_MAP"; captureId: CaptureId; entries: SpeakerProfileLink[] }
  // The voice store after the Stop-time pass wrote to it. Pushed, not answered: it only
  // ever travelled inside a BackgroundStatusResponse, so a panel showed a stale count until
  // the user happened to press something else.
  | {
      target: "content";
      type: "TRANSCRIBE_OVERLAY_VOICE_MEMORY";
      rememberVoices: boolean;
      storedVoices: number;
      storedVoiceList: StoredVoiceSummary[];
    }
  | { target: "content"; type: "TRANSCRIBE_OVERLAY_VAD_REGION"; region: VadSpeechRegion }
  | { target: "content"; type: "TRANSCRIBE_OVERLAY_VAD_SUMMARY"; summary: VadSummary }
  | { target: "content"; type: "TRANSCRIBE_OVERLAY_RELABEL"; captureId: CaptureId; assignments: SpeakerAssignment[] }
  | { target: "content"; type: "TRANSCRIBE_OVERLAY_RETEXT"; captureId: CaptureId; joins: LineBoundaryJoin[]; examined: number }
  | { target: "content"; type: "TRANSCRIBE_OVERLAY_MIC_LEVEL"; level: number };
// Transcript clearing is owned by the panel's Idle -> capturing transition, not by a
// background message, so single-page apps cannot reuse labels from the previous recording.
