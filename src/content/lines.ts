// The decisions that turn a stream of recognizer output into transcript lines: whether a
// finished line continues the previous one, how the two texts join, and what the joined
// line's confidence and minimum duration are.
//
// Pure string and number work, separate from overlay.ts so it can be tested - that file
// touches the DOM at import time.

import type { SpeakerSource, TimingSource } from "../types/messages/common";

// Faster than anyone sustains, so it yields the shortest duration a line's words
// could plausibly have taken. Used only as a floor on a measured span, never to
// replace one: exports of real speech run 0.4-5.3 words/s.
const MAX_WORDS_PER_SECOND = 5;

// Only the fields these decisions read. The panel's TranscriptLine has more.
export type JoinableLine = {
  text: string;
  atMs?: number;
  endMs?: number;
  speakerId?: string;
  speakerSource?: SpeakerSource;
  timingSource?: TimingSource;
};

export function normalizeFinalTranscript(text: string): string {
  let clean = text.replace(/\s+/g, " ").trim();
  if (!clean) {
    return "";
  }

  clean = clean
    .replace(/\s+([,.;:!?])/g, "$1")
    .replace(/,+\s*([.!?])/g, "$1")
    .replace(/([,;:])\1+/g, "$1")
    .replace(/\.{2,}/g, ".")
    .replace(/\?{2,}/g, "?")
    .replace(/!{2,}/g, "!")
    .replace(/([.!?])[,;:]+/g, "$1")
    .replace(/^[,.;:!?]+\s*/g, "")
    .replace(/([,.;:!?])(?=\S)/g, "$1 ")
    .replace(/\s+/g, " ")
    .trim();

  // Casing comes from the segmenter worker (which knows sentence continuation);
  // appendFinal only capitalizes a line that begins a new sentence.
  return clean;
}

// The least time this text can have taken to say. A line always has words, so a
// zero-width span is never a measurement - it is a measurement that failed.
export function minSpokenMs(text: string): number {
  const words = text.trim().split(/\s+/).filter(Boolean).length;
  return (Math.max(1, words) / MAX_WORDS_PER_SECOND) * 1000;
}

export function shouldJoinFinalLine(previous: JoinableLine, speakerId?: string, atMs?: number): boolean {
  if (previous.speakerId !== speakerId) {
    return false;
  }
  // Nor across a clock that went backwards - a new recording or a new source starts at
  // zero - whatever the gap looks like.
  if (previous.atMs !== undefined && atMs !== undefined && (atMs < previous.atMs || atMs - previous.atMs > 3000)) {
    return false;
  }
  return !/[.!?]$/.test(previous.text.trim());
}

export function joinFinalText(previous: string, next: string): string {
  // The join only happens mid-sentence (previous didn't end on .!?), so the worker
  // already cased `next` as a continuation - keep it as-is.
  const separator = /\s$/.test(previous) ? "" : " ";
  return normalizeFinalTranscript(`${previous}${separator}${next}`);
}

export function mergeConfidence(previous?: number, next?: number): number | undefined {
  if (previous === undefined) {
    return next;
  }
  if (next === undefined) {
    return previous;
  }
  return Math.min(previous, next);
}

export function capitalizeFirst(text: string): string {
  return text ? text[0].toUpperCase() + text.slice(1) : text;
}
