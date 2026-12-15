// The panel's transcript, without the DOM: the finished lines and how a new one is taken
// in - joined to the last, timed, marked as a new show - the live line's state, the names
// its speakers go by and where each name came from, the stored voices they are linked to,
// relabels and boundary joins from the final pass, where the transcript came from, and the
// snapshot that parks it with the background and brings it back after a reload. It says
// what changed and does not draw; the panel draws from it and keeps no copy
// (ARCHITECTURE.md, stage 2.5).
import { traitsOf } from "../shared/capture-source";
import { UNIDENTIFIED_SPEAKER_ID, UNIDENTIFIED_SPEAKER_LABEL } from "../types/messages/common";
import type { CaptureSource, SpeakerAssignment, SpeakerSource, TimingSource } from "../types/messages/common";
import type { LineMark, OverlayMessage, TranscriptSnapshot } from "../types/messages/overlay";
import type { LineBoundaryJoin } from "../types/messages/segmenter";
import { applyBoundaryRepairs, type BoundaryRepairDiagnostics } from "./boundary-joins";
import { formatElapsed } from "./clock";
import {
  capitalizeFirst,
  joinFinalText,
  mergeConfidence,
  minSpokenMs,
  normalizeFinalTranscript,
  shouldJoinFinalLine
} from "./lines";
import { carryUserLabels } from "./relabel";

type OverlayTextMessage = Extract<OverlayMessage, { type: "TRANSCRIBE_OVERLAY_TEXT" }>;

// Display-only coverage after the last word. Kept below the ASR endpoint silence.
const LINE_HOLD_MS = 2000;
// Small backwards jumps are seeks or stalls; only a large reset denotes a new source.
const SOURCE_RESET_BACKWARD_MS = 60_000;

// Finalized, timestamped transcript lines.
export type TranscriptLine = {
  ts: string;
  text: string;
  // Where the line starts on the capture's own audio clock, which both channels share and
  // which never jumps: the order lines are placed in. `atMs` is the time shown, in the
  // chosen time base, and moves with a seek.
  clockMs: number;
  atMs?: number;
  // Said while the media stood still: `atMs` is the point it stood at, and this how long it
  // had stood by then. Shown as "02:30 +11 s".
  pausedMs?: number;
  endMs?: number;
  // Recognized speech end without the display-only hold in `endMs`. Used for latency
  // and as the fallback start of the next line.
  spokenEndMs?: number;
  seq?: number;
  speakerId?: string;
  speakerLabel?: string;
  speakerConfidence?: number;
  // "live" until the on-Stop global pass claims the line; see SpeakerSource.
  speakerSource?: SpeakerSource;
  timingSource?: TimingSource;
  // A divider before this line. Keeping it as metadata preserves the invariant that
  // `lines` contains transcript lines only.
  marker?: string;
  mark?: LineMark;
  // Which capture source said it. A transcript can hold a tab recording and a memo one
  // after the other, and an export of one part must name that part's source. A microphone
  // line in a tab capture is the microphone's.
  source?: CaptureSource;
  // Which of the capture's channels said it. A line joins, and takes its timing from, only
  // its own channel's lines.
  channel?: CaptureSource;
  // Which capture said it. What a capture's final pass sends later - relabels, joins,
  // voice links - applies to its own lines only: line numbers are one series per
  // offscreen document, and a new document starts again at 1.
  captureId?: string;
};

export type TranscriptOrigin = { host?: string; title: string; at: number; source?: CaptureSource; pageTitle?: string };

export type TranscriptSection = { label: string; lines: TranscriptLine[] };

// What taking a line in needs from the panel: the media clock, the VAD's speech, and the
// recording the line belongs to.
export type TranscriptContext = {
  // The audio clock converted to media time, or undefined when there is no media clock.
  toMediaMs(audioMs?: number): number | undefined;
  // A measured span on the media timeline, both ends on the offset of its start.
  bridgedSpan(audioStartMs: number, audioEndMs: number): { start: number; end: number } | undefined;
  // How long the media had stood still - paused or ended - when this audio was captured;
  // undefined while it played, or with no media clock.
  pausedMsAt(audioMs: number): number | undefined;
  // The end of speech at or before `ms`, as the VAD measured it; undefined when unknown.
  speechEndAt(ms: number): number | undefined;
  // The source of the capture running now, or of the last one.
  source(): CaptureSource;
  pageTitle(): string;
  host(): string;
};

// A line taken in: a new row at `index`, or the text added to the row before it.
export type AcceptedLine = { line: TranscriptLine; joined: boolean; index: number };

// A channel's line in the making: its partial, and what its next final is timed from.
export type LiveLine = {
  // The partial on the live line.
  text: string;
  // Captured together at the first partial: media time places the line, while audio
  // time measures its duration without including pipeline latency.
  lineStart: { mediaMs?: number; atMs?: number } | undefined;
  // Media-time anchor for already-spoken text still waiting in the live panel. Its
  // lifetime differs from `lineStart`, which belongs to line placement.
  owedFromMs: number | undefined;
};

// Stored prints the voice store should hold as one person, keyed by `identity`; null parts
// them into separate people.
export type VoiceLink = { profileIds: string[]; identity: string | null };

// One undo step for a speaker merge. Merge is intentionally quick because over-split
// speakers are common; undo handles the expensive mistake without blocking the common case.
type MergeUndo = {
  intoId: string;
  intoLabelWasCustom: boolean;
  intoLabelBefore?: string;
  fromLabel?: string;
  fromWasCustom: boolean;
  lines: Array<{ line: TranscriptLine; speakerId?: string; speakerLabel?: string; speakerConfidence?: number }>;
  // Snapshot profile links with labels so undo restores later rename targets as well.
  fromProfiles?: string[];
  intoProfiles?: string[];
  fromLearned?: string[];
  intoLearned?: string[];
};

export function speakerNumber(speakerId?: string): number {
  const match = speakerId?.match(/^speaker-(\d+)$/);
  return match ? Number(match[1]) : 0;
}

export function defaultSpeakerLabel(speakerId: string): string {
  if (speakerId === UNIDENTIFIED_SPEAKER_ID) {
    return UNIDENTIFIED_SPEAKER_LABEL;
  }
  const number = speakerNumber(speakerId);
  return number > 0 ? `Kõneleja ${number}` : "Kõneleja ?";
}

// How far into a standstill a line was said: " +11 s", and from a minute on " +1:15".
function pausedSuffix(pausedMs: number): string {
  const seconds = Math.round(pausedMs / 1000);
  return seconds < 60 ? ` +${seconds} s` : ` +${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
}

export function markerStamp(at: number): string {
  return new Date(at).toLocaleTimeString("et-EE", { hour: "2-digit", minute: "2-digit" });
}

export class TranscriptStore {
  readonly lines: TranscriptLine[] = [];
  // The name each speaker id goes by now.
  readonly speakerLabels = new Map<string, string>();
  // Speaker ids renamed by hand - kept across the on-Stop re-cluster so a custom name
  // isn't overwritten by the default "Kõneleja N".
  readonly customLabels = new Set<string>();
  // User-entered names outrank re-clustering; store-supplied names do not.
  readonly userNamed = new Set<string>();
  // Which stored voice each speaker in this transcript is, so a rename or a merge reaches
  // the profile behind it. Empty unless the registry path ran with memory on.
  readonly profileLinks = new Map<string, string[]>();
  // Why a speaker has no voice behind them, when the worker declined to store one. Kept
  // beside profileLinks so a rename can say what happened instead of failing quietly.
  readonly notRemembered = new Map<string, "short" | "mixed">();
  // Prints learned from this recording, tracked separately so rejection can undo only them.
  readonly learnedLinks = new Map<string, string[]>();
  // Prints awaiting explicit acceptance after automatic storage declined them.
  readonly offeredLinks = new Map<string, string>();
  // A stored name this speaker came near without reaching the bar. Never displayed as the
  // label - it marks the chip and fills one menu item, and only a click applies it.
  readonly suggestedNames = new Map<string, string>();
  // Source metadata lets retained transcript lines explain where they came from.
  origin: TranscriptOrigin | undefined;
  // A divider waiting for the next line to attach itself to. Set when a new capture starts
  // over an existing transcript, and when the page swaps the media out mid-capture.
  pendingMarker: string | undefined;
  // Detects a media timeline reset so a new source can be marked in the transcript. The
  // tab's lines only: a microphone line's media time is not the page's media moving.
  lastMediaMs: number | undefined;
  // Each channel's line in the making. A microphone partial must neither replace the tab's
  // on screen nor anchor the tab's next line.
  private readonly liveLines = new Map<CaptureSource, LiveLine>();

  // The last merge, while it can still be taken back.
  private lastMerge: MergeUndo | undefined;

  constructor(private readonly context: TranscriptContext) {}

  // Everything gone: a cleared panel, or a retired one letting go of what it held.
  clear(): void {
    this.lines.length = 0;
    this.speakerLabels.clear();
    this.customLabels.clear();
    this.userNamed.clear();
    this.profileLinks.clear();
    this.notRemembered.clear();
    this.learnedLinks.clear();
    this.offeredLinks.clear();
    this.suggestedNames.clear();
    this.origin = undefined;
    this.pendingMarker = undefined;
    this.lastMediaMs = undefined;
    this.liveLines.clear();
    this.lastMerge = undefined;
  }

  // A channel's line in the making; an empty one for a channel not heard yet.
  live(channel: CaptureSource): LiveLine {
    let live = this.liveLines.get(channel);
    if (!live) {
      live = { text: "", lineStart: undefined, owedFromMs: undefined };
      this.liveLines.set(channel, live);
    }
    return live;
  }

  // Every channel's anchor dropped: the media timeline moved under them.
  forgetLineStarts(): void {
    this.liveLines.forEach((live) => (live.lineStart = undefined));
  }

  // Nothing is owed on any channel.
  forgetOwed(): void {
    this.liveLines.forEach((live) => (live.owedFromMs = undefined));
  }

  // A new capture starts over this transcript. Speaker ids are recording-local, so the names
  // and voice links go; the lines stay, with their labels as drawn, and the next line opens
  // a new section under `sectionLabel`.
  beginCapture(sectionLabel: string): void {
    this.speakerLabels.clear();
    this.customLabels.clear();
    this.userNamed.clear();
    this.profileLinks.clear();
    this.learnedLinks.clear();
    this.offeredLinks.clear();
    this.suggestedNames.clear();
    this.notRemembered.clear();
    this.lastMerge = undefined;
    // Retain existing lines, but mark the new capture so repeated timestamps remain intelligible.
    if (this.lines.length > 0) {
      this.pendingMarker = `${sectionLabel} · ${markerStamp(Date.now())}`;
    }
    this.lastMediaMs = undefined;
  }

  // The name a speaker goes by now.
  labelOf(speakerId: string): string {
    return this.speakerLabels.get(speakerId) ?? defaultSpeakerLabel(speakerId);
  }

  // Rows this speaker holds.
  lineCount(speakerId: string): number {
    return this.lines.filter((line) => line.speakerId === speakerId).length;
  }

  // Speakers actually present in the transcript plus one fresh number, so a line can be
  // split off to a new person (one speaker -> offer Kõneleja 1 and Kõneleja 2). Based on the
  // lines, not the label map, so a no-longer-used id doesn't linger.
  speakers(currentId?: string): Array<{ speakerId: string; label: string; isNew?: boolean }> {
    const ids = new Set<string>();
    for (const line of this.lines) {
      if (line.speakerId) {
        ids.add(line.speakerId);
      }
    }
    if (currentId) {
      ids.add(currentId);
    }
    let maxNumber = 0;
    for (const id of ids) {
      maxNumber = Math.max(maxNumber, speakerNumber(id));
    }
    const newSpeakerId = `speaker-${maxNumber + 1}`;
    ids.add(newSpeakerId);
    // The bag sorts last: it is where rows come FROM, so it does not belong among the
    // numbered speakers a row is usually moved to.
    const rank = (id: string) => (id === UNIDENTIFIED_SPEAKER_ID ? Number.MAX_SAFE_INTEGER : speakerNumber(id));
    return [...ids]
      .sort((a, b) => rank(a) - rank(b))
      .map((id) => ({
        speakerId: id,
        label: this.labelOf(id),
        ...(id === newSpeakerId ? { isNew: true } : {})
      }));
  }

  // A name the user typed, on the speaker and every line of theirs.
  rename(speakerId: string, name: string): void {
    this.lastMerge = undefined;
    this.speakerLabels.set(speakerId, name);
    this.customLabels.add(speakerId);
    this.userNamed.add(speakerId);
    for (const line of this.lines) {
      if (line.speakerId === speakerId) {
        line.speakerLabel = name;
      }
    }
  }

  // Lines moved to a speaker by hand. Their confidence described the cluster they left.
  assignLines(lines: TranscriptLine[], speakerId: string): void {
    this.lastMerge = undefined;
    const label = this.labelOf(speakerId);
    this.speakerLabels.set(speakerId, label);
    for (const line of lines) {
      line.speakerId = speakerId;
      line.speakerLabel = label;
      line.speakerConfidence = undefined;
    }
  }

  // Two speakers made one, keeping what undo needs. The voices the store should now hold as
  // one person; undefined when there was nothing to merge.
  merge(fromId: string, intoId: string): VoiceLink | undefined {
    if (fromId === intoId) {
      return undefined;
    }
    const label = this.labelOf(intoId);
    const into = this.profileLinks.get(intoId) ?? [];
    const from = this.profileLinks.get(fromId) ?? [];
    this.lastMerge = {
      intoId,
      intoLabelWasCustom: this.customLabels.has(intoId),
      intoLabelBefore: this.speakerLabels.get(intoId),
      fromLabel: this.speakerLabels.get(fromId),
      fromWasCustom: this.customLabels.has(fromId),
      lines: this.lines
        .filter((line) => line.speakerId === fromId)
        .map((line) => ({
          line,
          speakerId: line.speakerId,
          speakerLabel: line.speakerLabel,
          speakerConfidence: line.speakerConfidence
        })),
      fromProfiles: [...from],
      intoProfiles: [...into],
      fromLearned: [...(this.learnedLinks.get(fromId) ?? [])],
      intoLearned: [...(this.learnedLinks.get(intoId) ?? [])]
    };
    this.speakerLabels.set(intoId, label);
    for (const line of this.lines) {
      if (line.speakerId === fromId) {
        line.speakerId = intoId;
        line.speakerLabel = label;
        // The confidence described how well the line matched the cluster it was in, and
        // that cluster is gone. Keeping the number would attach it to a decision the user
        // made by hand, which no measurement stands behind.
        line.speakerConfidence = undefined;
      }
    }
    this.speakerLabels.delete(fromId);
    this.customLabels.delete(fromId);
    // Persist a merge as a shared profile identity while retaining both centroids for undo.
    // Recording-local speaker ids are not stable identity keys.
    const merged = [...from, ...into];
    // Merge panel profile links too, so later renames reach every print of the merged identity.
    if (merged.length > 0) {
      this.profileLinks.set(intoId, merged);
    }
    this.profileLinks.delete(fromId);
    const learnedMerged = [...(this.learnedLinks.get(fromId) ?? []), ...(this.learnedLinks.get(intoId) ?? [])];
    if (learnedMerged.length > 0) {
      this.learnedLinks.set(intoId, learnedMerged);
    }
    this.learnedLinks.delete(fromId);
    return { profileIds: merged, identity: into[0] ?? from[0] ?? null };
  }

  // What the undo button offers: how many lines go back, and to whom.
  get mergeUndo(): { lines: number; fromLabel?: string } | undefined {
    return this.lastMerge ? { lines: this.lastMerge.lines.length, fromLabel: this.lastMerge.fromLabel } : undefined;
  }

  // Any other hand edit makes the snapshot describe a transcript that no longer exists, so
  // it is dropped rather than replayed over newer changes.
  forgetMergeUndo(): void {
    this.lastMerge = undefined;
  }

  // The last merge taken back. The two speakers' voices, each to be held as its own person
  // again; undefined when there was nothing to undo.
  undoMerge(): VoiceLink[] | undefined {
    const undo = this.lastMerge;
    if (!undo) {
      return undefined;
    }
    for (const entry of undo.lines) {
      entry.line.speakerId = entry.speakerId;
      entry.line.speakerLabel = entry.speakerLabel;
      entry.line.speakerConfidence = entry.speakerConfidence;
    }
    if (undo.fromLabel !== undefined) {
      const fromId = undo.lines[0]?.speakerId;
      if (fromId !== undefined) {
        this.speakerLabels.set(fromId, undo.fromLabel);
        if (undo.fromWasCustom) {
          this.customLabels.add(fromId);
        }
      }
    }
    if (undo.intoLabelBefore === undefined) {
      this.speakerLabels.delete(undo.intoId);
    } else {
      this.speakerLabels.set(undo.intoId, undo.intoLabelBefore);
    }
    if (!undo.intoLabelWasCustom) {
      this.customLabels.delete(undo.intoId);
    }
    // And the profile links, which the merge rewrote. Restoring the labels without these
    // leaves the panel believing the two speakers still share one set of prints, so a rename
    // afterwards would name the wrong set - or name only half of it.
    const restore = (map: Map<string, string[]>, speakerId: string | undefined, before: string[] | undefined) => {
      if (speakerId === undefined) {
        return;
      }
      if (before && before.length > 0) {
        map.set(speakerId, before);
      } else {
        map.delete(speakerId);
      }
    };
    const restoredFromId = undo.lines[0]?.speakerId;
    restore(this.profileLinks, restoredFromId, undo.fromProfiles);
    restore(this.profileLinks, undo.intoId, undo.intoProfiles);
    restore(this.learnedLinks, restoredFromId, undo.fromLearned);
    restore(this.learnedLinks, undo.intoId, undo.intoLearned);
    this.lastMerge = undefined;
    // Undo gives each restored side its own shared identity key. Null would split every
    // print into a separate person; any stable profile id can key the group.
    const fromRestored = restoredFromId !== undefined ? (this.profileLinks.get(restoredFromId) ?? []) : [];
    const intoRestored = this.profileLinks.get(undo.intoId) ?? [];
    return [
      { profileIds: fromRestored, identity: fromRestored[0] ?? null },
      { profileIds: intoRestored, identity: intoRestored[0] ?? null }
    ];
  }

  // A name the store put on a speaker, taken back: "Kõneleja N" again, and no link to the
  // identity the user has just said it is not. The prints this recording taught that
  // identity, for the store to forget.
  rejectIdentity(speakerId: string): string[] {
    this.lastMerge = undefined;
    const learned = this.learnedLinks.get(speakerId) ?? [];
    this.offeredLinks.delete(speakerId);
    this.speakerLabels.set(speakerId, defaultSpeakerLabel(speakerId));
    this.customLabels.delete(speakerId);
    this.userNamed.delete(speakerId);
    // The link goes too, or a later rename on this speaker would write into the very
    // identity the user has just said it is not.
    this.profileLinks.delete(speakerId);
    this.learnedLinks.delete(speakerId);
    for (const line of this.lines) {
      if (line.speakerId === speakerId) {
        line.speakerLabel = defaultSpeakerLabel(speakerId);
      }
    }
    return learned;
  }

  // The print the store offered for this speaker, taken off the offer: it is one print from
  // one pass, and an offer that could be accepted twice would write it twice.
  takeOffered(speakerId: string): string | undefined {
    const offered = this.offeredLinks.get(speakerId);
    this.offeredLinks.delete(speakerId);
    return offered;
  }

  // An accepted print, linked to the speaker - and tracked as learned from this recording,
  // so rejecting the name later can undo it.
  linkLearned(speakerId: string, printId: string): void {
    this.learnedLinks.set(speakerId, [...(this.learnedLinks.get(speakerId) ?? []), printId]);
    this.profileLinks.set(speakerId, [...(this.profileLinks.get(speakerId) ?? []), printId]);
  }

  // Stored voices that are gone: no speaker here may point at them, or a later rename would
  // write to a profile that no longer exists.
  dropProfiles(profileIds: readonly string[]): void {
    const gone = new Set(profileIds);
    for (const [speakerId, ids] of [...this.profileLinks]) {
      const kept = ids.filter((id) => !gone.has(id));
      if (kept.length > 0) {
        this.profileLinks.set(speakerId, kept);
      } else {
        this.profileLinks.delete(speakerId);
      }
    }
  }

  // A channel's live line's new text, normalized; the first partial of a line anchors its
  // timing.
  setLive(channel: CaptureSource, text: string, atMs?: number): string {
    const live = this.live(channel);
    const clean = text.toLowerCase().replace(/\s+/g, " ").trim();
    const next = clean ? capitalizeFirst(clean) : "";
    if (next && !live.text && live.lineStart === undefined) {
      // Convert the partial's captured audio time; otherwise keep the interval on the audio clock.
      const mediaMs = this.context.toMediaMs(atMs) ?? atMs;
      if (mediaMs !== undefined || atMs !== undefined) {
        live.lineStart = { mediaMs, atMs };
      }
    }
    // An empty live panel settles any outstanding transcript debt.
    if (!next) {
      live.owedFromMs = undefined;
    }
    live.text = next;
    return next;
  }

  // A finished line from the recognizer, taken in: placed by when it was said among its
  // capture's lines, and joined to the row before it when that row is its own channel's and
  // it continues it. Undefined when it had no text.
  acceptFinal(message: OverlayTextMessage): AcceptedLine | undefined {
    const { text, seq, atMs, span, speakerId, speakerLabel, speakerConfidence, timingSource, captureId, channel } = message;
    const clean = normalizeFinalTranscript(text);
    if (!clean) {
      return undefined;
    }
    const live = this.live(channel);
    const speaker = this.normalizeSpeaker(speakerId, speakerLabel);
    // Convert the segment's audio-clock end to media time; reading currentTime on delivery
    // would include pipeline latency.
    const nowMs = this.context.toMediaMs(atMs) ?? atMs;
    // A new capture, or the page swapping its media, restarts the clock. Decided before
    // anything reads the previous line: across that boundary the previous line is another
    // recording's, and it must not lend this one its timing, its hold or its text - a line
    // joined across it would lose the divider and keep the old recording's source. Judged
    // by where the line began, as its timestamp is: a sentence begun before the page loops
    // its video back to the start and closed after it - by Stop, say - belongs to the show
    // it was said in.
    if (channel === "tab") {
      this.noteSourceContinuity(live.lineStart?.mediaMs ?? nowMs);
    }
    const atBoundary = this.pendingMarker !== undefined;
    // Without a partial anchor, start after the previous line's spoken end, not its display
    // hold - the channel's own previous line: the other channel's says nothing of this one.
    const previousLine = atBoundary ? undefined : this.previousOf(channel, captureId);
    const pendingLineStart = live.lineStart;
    const batchStartMs = pendingLineStart?.mediaMs ?? previousLine?.spokenEndMs ?? previousLine?.endMs ?? nowMs;
    const elapsedMs =
      atMs !== undefined && pendingLineStart?.atMs !== undefined ? Math.max(0, atMs - pendingLineStart.atMs) : undefined;
    const measuredEndMs = elapsedMs !== undefined && batchStartMs !== undefined ? batchStartMs + elapsedMs : nowMs;
    const batchEndMs =
      measuredEndMs !== undefined ? Math.max(measuredEndMs, batchStartMs ?? measuredEndMs) : batchStartMs;
    // Split a multi-line ASR segment across its interval so diarization can overlap each line.
    const share = span ? Math.max(span.end - span.start, 0.01) : 1;
    const width = Math.max((batchEndMs ?? 0) - (batchStartMs ?? 0), minSpokenMs(clean) / share);
    // Convert word timings from the audio clock to the media timeline.
    const anchorMediaMs = pendingLineStart?.mediaMs;
    const anchorAtMs = pendingLineStart?.atMs;
    const measuredBounds = span?.audioStartMs !== undefined && span.audioEndMs !== undefined;
    // While the media stands, the media clock does not move with the audio: a distance
    // measured from the partial's anchor would put the line before the point it stands at.
    // Words or anchor in a standstill take the bridge's time, which is that point.
    const standing =
      (span?.audioStartMs !== undefined && this.context.pausedMsAt(span.audioStartMs) !== undefined) ||
      (anchorAtMs !== undefined && this.context.pausedMsAt(anchorAtMs) !== undefined);
    const spoken = !measuredBounds
      ? undefined
      : anchorMediaMs !== undefined && anchorAtMs !== undefined && !standing
        ? {
            start: anchorMediaMs + (span!.audioStartMs! - anchorAtMs),
            end: anchorMediaMs + (span!.audioEndMs! - anchorAtMs)
          }
        : this.context.bridgedSpan(span!.audioStartMs!, span!.audioEndMs!);
    const lineAtMs = spoken ? spoken.start : span && batchStartMs !== undefined ? batchStartMs + span.start * width : batchStartMs;
    const lineEndMs = spoken
      ? Math.max(spoken.end, spoken.start)
      : span && batchStartMs !== undefined
        ? batchStartMs + span.end * width
        : batchEndMs;
    // Keep the shared clock anchor until every line in the batch is placed.
    live.lineStart =
      span && span.end < 1 && pendingLineStart ? { mediaMs: batchStartMs, atMs: pendingLineStart.atMs } : undefined;
    // A partial left after commit is already-spoken output still owed by the transcript.
    live.owedFromMs = live.text ? lineEndMs : undefined;
    // On the shared clock: from the words when they were heard, else the same estimate as
    // `lineAtMs`, moved back by what the media clock adds at this line. With no partial to
    // anchor it either, that estimate is the previous line's end, which after a long
    // silence is far too early - the other channel's lines in between would all come after
    // it - so the line is taken to have been spoken just before its segment closed. Never
    // before the channel's own previous line: one channel's lines arrive in the order they
    // were said, and an estimate a hair early must not put a line above the one it follows.
    let estimatedClockMs =
      span?.audioStartMs ??
      (lineAtMs !== undefined && atMs !== undefined && nowMs !== undefined ? lineAtMs - (nowMs - atMs) : undefined) ??
      atMs ??
      this.lines.at(-1)?.clockMs ??
      0;
    if (span?.audioStartMs === undefined && !pendingLineStart && atMs !== undefined) {
      estimatedClockMs = Math.max(estimatedClockMs, atMs - minSpokenMs(clean));
    }
    const clockMs = Math.max(estimatedClockMs, previousLine?.clockMs ?? -Infinity);
    const index = atBoundary ? this.lines.length : this.placeFor(clockMs, captureId);
    // Only a line the tab did not say: the tab's audio is the media itself, so if it was
    // heard, the media was playing - a standstill that seems to begin a moment before its
    // last words is the estimate of where it began, not a pause.
    const pausedMs = channel === "tab" ? undefined : this.context.pausedMsAt(clockMs);
    const previous = previousLine;
    // Only into the row right before, and only when that is the channel's own: another
    // channel's line in between ends it, and a row never grows across a reply. Never into
    // another capture's row, whatever the timing says.
    if (
      previous &&
      this.lines[index - 1] === previous &&
      previous.captureId === captureId &&
      shouldJoinFinalLine(previous, speaker.speakerId, lineAtMs)
    ) {
      previous.text = joinFinalText(previous.text, clean);
      previous.seq = seq;
      previous.endMs = lineEndMs;
      previous.spokenEndMs = lineEndMs;
      previous.speakerConfidence = mergeConfidence(previous.speakerConfidence, speakerConfidence);
      live.text = "";
      return { line: previous, joined: true, index: index - 1 };
    }

    // Token times can precede the sound's end; extend coverage only within measured speech
    // and never beyond the next line.
    if (previous && previous.endMs !== undefined && lineAtMs !== undefined) {
      const previousAtMs = previous.atMs ?? lineAtMs;
      const floored = Math.max(previous.endMs, previousAtMs + minSpokenMs(previous.text));
      if (lineAtMs > previousAtMs) {
        // Missing VAD data is unknown, not evidence of silence.
        const held = previous.endMs + LINE_HOLD_MS;
        const speechEnd = this.context.speechEndAt(previous.endMs);
        previous.endMs = Math.min(Math.max(floored, speechEnd === undefined ? held : Math.min(held, speechEnd)), lineAtMs);
      } else {
        previous.endMs = floored;
      }
    }

    // A new line capitalizes its first letter only when it begins a sentence; a
    // continuation (previous line didn't end on .!?) keeps the worker's lowercase.
    const startsSentence = !previous || /[.!?]$/.test(previous.text.trim());
    const source = this.context.source();
    // Capture source metadata with the first line so retained transcripts remain attributable.
    if (this.lines.length === 0 && !this.origin) {
      // A memo has nothing to do with the page it was spoken over, so it is neither named
      // after it nor told where it was.
      const { fileTitle } = traitsOf(source);
      const title = fileTitle === "page" ? this.context.pageTitle() : fileTitle;
      this.origin = { title, at: Date.now(), source };
    }
    // The page's title and host, kept the first time the page's own audio reaches the
    // transcript - a memo may have come first and named the transcript "memo", and an export
    // that includes the page's lines is still named after the page.
    if (this.origin && traitsOf(source).fileTitle === "page") {
      this.origin.pageTitle ??= this.context.pageTitle();
      this.origin.host ??= this.context.host();
    }
    const marker = this.pendingMarker;
    this.pendingMarker = undefined;
    const line: TranscriptLine = {
      ...(marker ? { marker } : {}),
      // Prefer media position; fall back to elapsed capture time.
      ts: formatElapsed(lineAtMs) + (pausedMs !== undefined ? pausedSuffix(pausedMs) : ""),
      text: startsSentence ? capitalizeFirst(clean) : clean,
      clockMs,
      atMs: lineAtMs,
      ...(pausedMs !== undefined ? { pausedMs } : {}),
      endMs: lineEndMs,
      // Recorded before any hold is applied to endMs above.
      spokenEndMs: lineEndMs,
      seq,
      ...speaker,
      speakerConfidence: speaker.speakerId ? speakerConfidence : undefined,
      speakerSource: "live",
      // Describe the displayed timestamp, which may be estimated even when audio bounds were measured.
      timingSource: spoken ? (timingSource ?? "word") : "estimated",
      // The transcript is named after the capture above; the line after its channel.
      source: channel,
      channel,
      ...(captureId ? { captureId } : {})
    };
    this.lines.splice(index, 0, line);
    live.text = "";
    return { line, joined: false, index };
  }

  // The channel's newest line in this capture's current section: what a new line of it is
  // timed from and continues. Not past a divider, which starts another recording.
  private previousOf(channel: CaptureSource, captureId: string): TranscriptLine | undefined {
    for (let index = this.lines.length - 1; index >= 0; index -= 1) {
      const line = this.lines[index];
      if (line.captureId !== captureId) {
        return undefined;
      }
      if (line.channel === channel) {
        return line;
      }
      if (line.marker) {
        return undefined;
      }
    }
    return undefined;
  }

  // Where a line said at `clockMs` goes: after every line of its capture said before it,
  // and never above the divider that opens the section it belongs to.
  private placeFor(clockMs: number, captureId: string): number {
    let index = this.lines.length;
    while (index > 0) {
      const before = this.lines[index - 1];
      if (before.captureId !== captureId || before.clockMs <= clockMs || before.marker) {
        break;
      }
      index -= 1;
    }
    return index;
  }

  // A speaker's name: one the user gave wins over what the worker sends.
  normalizeSpeaker(speakerId?: string, speakerLabel?: string): Pick<TranscriptLine, "speakerId" | "speakerLabel"> {
    if (!speakerId) {
      return {};
    }
    // Preserve user renames over later worker defaults for the same speaker.
    const custom = this.customLabels.has(speakerId) ? this.speakerLabels.get(speakerId) : undefined;
    const label = custom || speakerLabel?.trim() || this.speakerLabels.get(speakerId) || defaultSpeakerLabel(speakerId);
    this.speakerLabels.set(speakerId, label);
    return { speakerId, speakerLabel: label };
  }

  // Called for every finalized line, before it is pushed.
  private noteSourceContinuity(atMs: number | undefined): void {
    if (atMs === undefined) {
      return;
    }
    if (
      this.lastMediaMs !== undefined &&
      this.lastMediaMs - atMs > SOURCE_RESET_BACKWARD_MS &&
      this.pendingMarker === undefined &&
      this.lines.length > 0
    ) {
      // The page changed media and reset its clock without starting a new capture.
      this.pendingMarker = `Uus saade · ${markerStamp(Date.now())}`;
    }
    this.lastMediaMs = atMs;
  }

  // Apply the final pass's speakers to the capture it names: each line's speaker from its
  // seq. Lines the model never embedded (no seq match) keep their live label. The lines
  // whose visible speaker changed; undefined when the relabel was not for this capture.
  relabel(assignments: SpeakerAssignment[], captureId: string): TranscriptLine[] | undefined {
    // The speaker maps are the latest capture's, and the lines by number are only this
    // capture's: another capture's line 3 is not this one's.
    if (assignments.length === 0 || captureId !== this.latestCaptureId()) {
      return undefined;
    }
    const ownLines = this.lines.filter((line) => line.captureId === captureId);
    const bySeq = new Map<number, SpeakerAssignment>();
    for (const assignment of assignments) {
      bySeq.set(assignment.seq, assignment);
    }

    // The re-cluster renumbers speakers, so a name bound to an old id would be lost. Only
    // names the USER typed are carried: a store-supplied name from an earlier pass loses to
    // this one, which ran on the final clustering. See relabel.ts.
    const carriedNames = carryUserLabels(assignments, ownLines, (speakerId) =>
      this.userNamed.has(speakerId) ? this.speakerLabels.get(speakerId) : undefined
    );

    for (const assignment of assignments) {
      const carried = carriedNames.get(assignment.speakerId);
      if (carried) {
        this.speakerLabels.set(assignment.speakerId, carried);
        this.customLabels.add(assignment.speakerId);
        this.userNamed.add(assignment.speakerId);
        continue;
      }
      this.speakerLabels.set(assignment.speakerId, assignment.speakerLabel);
      this.userNamed.delete(assignment.speakerId);
      // The pass's own label may still be a name - it applies stored names to its turns - so
      // "has a label" is decided by what it says, not by where it came from.
      if (assignment.speakerLabel === defaultSpeakerLabel(assignment.speakerId)) {
        this.customLabels.delete(assignment.speakerId);
      } else {
        this.customLabels.add(assignment.speakerId);
      }
    }

    // Rolling passes often repeat the same labels; report only lines whose visible state changes.
    const changedLines: TranscriptLine[] = [];
    for (const line of ownLines) {
      if (line.seq === undefined) {
        continue;
      }
      const assignment = bySeq.get(line.seq);
      if (!assignment) {
        continue;
      }
      const label = this.speakerLabels.get(assignment.speakerId) ?? assignment.speakerLabel;
      if (
        line.speakerId !== assignment.speakerId ||
        line.speakerLabel !== label ||
        line.speakerConfidence !== assignment.speakerConfidence
      ) {
        changedLines.push(line);
      }
      line.speakerId = assignment.speakerId;
      line.speakerLabel = label;
      line.speakerConfidence = assignment.speakerConfidence;
      // Claimed by the global pass; lines the pass didn't cover keep "live".
      line.speakerSource = "offline";
    }
    return changedLines;
  }

  /**
   * Apply the Stop-time boundary joins to the capture they name. Placement lives in
   * boundary-joins.ts, which knows that a panel row is not always one of the segmenter's
   * lines - see the note there. Undefined when the capture has no lines here.
   *
   * Safe to rewrite text at all only because this arrives before editing opens: the panel
   * refuses edits while a capture is running, and this pass is part of finishing it.
   */
  applyBoundaryRepairs(
    joins: LineBoundaryJoin[],
    examined: number,
    captureId: string
  ): { changed: boolean; diagnostics: BoundaryRepairDiagnostics } | undefined {
    const block = this.captureBlock(captureId);
    if (!block) {
      return undefined;
    }
    const result = applyBoundaryRepairs(this.lines.slice(block.start, block.end), joins, examined);
    if (result.changed) {
      this.lines.splice(block.start, block.end - block.start, ...result.lines);
    }
    return { changed: result.changed, diagnostics: result.diagnostics };
  }

  // The capture of the newest line: the one the speaker maps belong to.
  latestCaptureId(): string | undefined {
    return this.lines.at(-1)?.captureId;
  }

  // A capture's lines, which sit together: captures follow one another.
  captureBlock(captureId: string): { start: number; end: number } | undefined {
    const start = this.lines.findIndex((line) => line.captureId === captureId);
    if (start < 0) {
      return undefined;
    }
    let end = start;
    while (end < this.lines.length && this.lines[end].captureId === captureId) {
      end += 1;
    }
    return { start, end };
  }

  // The transcript cut at its dividers. One entry when nothing has changed source, which is
  // almost always.
  sections(): TranscriptSection[] {
    const sections: TranscriptSection[] = [];
    for (const line of this.lines) {
      if (sections.length === 0 || line.marker) {
        sections.push({
          label: line.marker ?? (this.origin?.title || this.origin?.host || "Algus"),
          lines: []
        });
      }
      sections[sections.length - 1].lines.push(line);
    }
    return sections;
  }

  // What the background parks. The media-clock offset is the panel's to add.
  snapshot(): TranscriptSnapshot {
    return {
      lines: this.lines.map((line) => ({ ...line })),
      labels: [...this.speakerLabels],
      custom: [...this.customLabels],
      userNamed: [...this.userNamed],
      profileLinks: [...this.profileLinks],
      learnedLinks: [...this.learnedLinks],
      offeredLinks: [...this.offeredLinks],
      suggestedNames: [...this.suggestedNames],
      notRemembered: [...this.notRemembered],
      ...(this.origin ? { origin: this.origin } : {}),
      ...(this.lastMediaMs !== undefined ? { lastMediaMs: this.lastMediaMs } : {})
    };
  }

  // A parked transcript taken back, into an empty store.
  restore(snapshot: TranscriptSnapshot): void {
    this.lines.push(...snapshot.lines);
    for (const [id, label] of snapshot.labels) {
      this.speakerLabels.set(id, label);
    }
    for (const id of snapshot.custom) {
      this.customLabels.add(id);
    }
    // Absent in snapshots written before the two were told apart. Treating those as
    // user-typed keeps a restored rename working, which is the safer way to be wrong.
    for (const id of snapshot.userNamed ?? snapshot.custom) {
      this.userNamed.add(id);
    }
    for (const [id, ids] of snapshot.profileLinks) {
      this.profileLinks.set(id, ids);
    }
    for (const [id, ids] of snapshot.learnedLinks) {
      this.learnedLinks.set(id, ids);
    }
    for (const [id, offered] of snapshot.offeredLinks) {
      this.offeredLinks.set(id, offered);
    }
    for (const [id, suggested] of snapshot.suggestedNames ?? []) {
      this.suggestedNames.set(id, suggested);
    }
    for (const [id, reason] of snapshot.notRemembered) {
      this.notRemembered.set(id, reason);
    }
    this.origin = snapshot.origin;
    this.lastMediaMs = snapshot.lastMediaMs;
  }
}
