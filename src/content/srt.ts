// Transcript lines to subtitle cues.
//
// Cues must run forward and never overlap: a player meeting an inverted file may drop
// everything after it. Separate from overlay.ts, which touches the DOM at import time, so
// that invariant can be tested.

import type { SpeakerSource, TimingSource } from "../types/messages/common";

export type SrtLine = {
  text: string;
  atMs?: number;
  endMs?: number;
  speakerLabel?: string;
  speakerSource?: SpeakerSource;
  timingSource?: TimingSource;
};

export type SrtCue = { startMs: number; endMs: number; text: string };

// Streaming word times lag speech onset, so subtitle cues get a measured presentation lead.
// The adjustment lives only in SRT output; transcript and diarization timestamps remain
// unchanged. Validation results are in docs/TUNING.md.
const SRT_LEAD_MS = 400;
// Prefer a readable duration without extending a cue into the next line's speech.
const SRT_MIN_CUE_MS = 1000;
// Wrap long sentences rather than inventing an unmeasured split time.
const SRT_WRAP_CHARS = 42;

export function srtCues(lines: SrtLine[]): SrtCue[] {
  // A line with no position cannot be placed on a timeline, and a subtitle guessed onto
  // one is worse than a missing one. Sorting matters: line starts can invert (2 of 7212
  // measured), and a player reading an out-of-order file may drop everything after it.
  const placed = lines
    .filter((line) => line.atMs !== undefined)
    .map((line) => ({ line, startMs: Math.max(0, line.atMs! - SRT_LEAD_MS), endMs: line.endMs ?? line.atMs! }))
    .sort((a, b) => a.startMs - b.startMs);

  const cues: { startMs: number; endMs: number; text: string }[] = [];
  let lastLabel: string | undefined;
  for (const [index, entry] of placed.entries()) {
    // The lead may pull a cue back over its predecessor; the predecessor keeps its ground.
    const startMs = Math.max(entry.startMs, cues.at(-1)?.endMs ?? 0);
    const nextStartMs = placed[index + 1]?.startMs;
    const wanted = Math.max(entry.endMs, startMs + SRT_MIN_CUE_MS);
    const endMs = Math.max(startMs + 1, nextStartMs === undefined ? wanted : Math.min(wanted, nextStartMs));
    // Naming the speaker on every cue is noise; naming them on a change is the point.
    const label = entry.line.speakerLabel;
    const prefix = label && label !== lastLabel ? `${label}: ` : "";
    lastLabel = label ?? lastLabel;
    cues.push({ startMs, endMs, text: wrapSubtitle(`${prefix}${entry.line.text}`) });
  }
  return cues;
}

function wrapSubtitle(text: string): string {
  const rows: string[] = [];
  let row = "";
  for (const word of text.split(/\s+/).filter(Boolean)) {
    if (!row) {
      row = word;
    } else if (row.length + 1 + word.length <= SRT_WRAP_CHARS) {
      row += ` ${word}`;
    } else {
      rows.push(row);
      row = word;
    }
  }
  if (row) {
    rows.push(row);
  }
  return rows.join("\n");
}

