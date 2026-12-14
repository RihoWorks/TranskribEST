import type { CaptureSource } from "../types/messages/common";

// Everything that differs between capture sources, in one table. Code asks for a trait,
// never for a source by name: a place that checks `source === "mic"` is a place that will
// not hear about the next source, and the first such place - an export that named the
// open web page as a memo's source - is what this table exists to prevent. A new source
// is one more row, and the compiler lists every trait it has not decided.
export type CaptureSourceTraits = {
  // How the offscreen document opens the audio: a tab-capture stream id the background
  // fetches, or the microphone, which the document opens itself.
  opens: "tab-stream" | "microphone";
  // Line times follow the page's media element, and timestamps can seek it. Without it,
  // times run from the start of the capture.
  mediaClock: boolean;
  // Captured audio is played back so the user keeps hearing it. Never for a microphone:
  // out of the speakers, it would come straight back in.
  playsBack: boolean;
  // What the panel's "vaigista" silences: the playback for the listener only, or the
  // source itself, so that nothing said reaches the recognizer or a voice print.
  mutes: "playback" | "source";
  // A long silence means something is wrong - a tab that is not playing - and is worth a
  // warning. A quiet microphone is its normal state.
  warnsOnSilence: boolean;
  // A red status mark and a level meter, for a source the user must never be unsure is on.
  liveMark: string | undefined;
  // The speaker count a browser session starts with; 0 is auto. Auto for the microphone
  // too: a memo has one speaker, a meeting round a laptop several, and the panel does not
  // guess which - the user pins a count when they know it.
  defaultSpeakerCount: number;
  // What an export names as its source and its file after: the page, or a fixed word when
  // the audio did not come from the page and a shared file must not give that page away.
  exportSource: "page" | "microphone";
  fileTitle: "page" | "memo";
  // The divider when a capture starts over an existing transcript.
  sectionLabel: string;
  // Said when the audio track ends by itself.
  endedMessage: string;
};

export const CAPTURE_SOURCE_TRAITS: Record<CaptureSource, CaptureSourceTraits> = {
  tab: {
    opens: "tab-stream",
    mediaClock: true,
    playsBack: true,
    mutes: "playback",
    warnsOnSilence: true,
    liveMark: undefined,
    defaultSpeakerCount: 0,
    exportSource: "page",
    fileTitle: "page",
    sectionLabel: "Uus salvestus",
    endedMessage: "Helihõive katkes ootamatult."
  },
  mic: {
    opens: "microphone",
    mediaClock: false,
    playsBack: false,
    mutes: "source",
    warnsOnSilence: false,
    liveMark: "mikrofon",
    defaultSpeakerCount: 0,
    exportSource: "microphone",
    fileTitle: "memo",
    sectionLabel: "Mikrofon",
    endedMessage: "Mikrofon lülitus välja või eemaldati."
  }
};

export const CAPTURE_SOURCES = Object.keys(CAPTURE_SOURCE_TRAITS) as CaptureSource[];

// What a fresh install records, and what anything older than the choice was recorded from.
export const DEFAULT_CAPTURE_SOURCE: CaptureSource = "tab";

export function isCaptureSource(value: unknown): value is CaptureSource {
  return typeof value === "string" && Object.prototype.hasOwnProperty.call(CAPTURE_SOURCE_TRAITS, value);
}

export function traitsOf(source: CaptureSource): CaptureSourceTraits {
  return CAPTURE_SOURCE_TRAITS[source];
}
