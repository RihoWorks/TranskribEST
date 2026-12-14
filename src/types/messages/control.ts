import type { CaptureSource, SpeakerCount, StatusDetailPart, TranscriberStatus } from "./common";
import type { CaptureId, TranscriptSnapshot } from "./overlay";
import type { StoredSpeakerProfile, StoredVoiceSummary } from "./speaker";

export type ControlCommand =
  | { target: "background"; type: "TRANSCRIBE_GET_STATUS" }
  | { target: "background"; type: "TRANSCRIBE_START"; tabId?: number; tabUrl?: string }
  | { target: "background"; type: "TRANSCRIBE_SET_SPEAKER_COUNT"; speakerCount: SpeakerCount }
  // Tab audio or the microphone for the next Start. Only while stopped; each source keeps
  // its own speaker count, so the answer carries the count for the one now chosen.
  | { target: "background"; type: "TRANSCRIBE_SET_SOURCE"; source: CaptureSource }
  // Re-run diarization on the already-recorded transcript with the current speaker
  // count (sent by the overlay when the count changes while stopped).
  | { target: "background"; type: "TRANSCRIBE_RECLUSTER" }
  // Mute/unmute the tab's audio monitoring (the path that keeps the tab audible).
  // Capture and transcription are unaffected - this only silences playback for the
  // listener, e.g. to watch/listen to something else while a second tab keeps
  // transcribing in the background.
  | { target: "background"; type: "TRANSCRIBE_SET_MONITOR_MUTED"; muted: boolean }
  // The panel's own microphone mute. The capture keeps running on silence, so the clock
  // and the transcript carry on; nothing said while muted reaches the recognizer or a
  // voice print.
  | { target: "background"; type: "TRANSCRIBE_SET_MIC_MUTED"; muted: boolean }
  // The microphone switched into, or out of, the tab capture running in the asking tab.
  | { target: "background"; type: "TRANSCRIBE_SET_MICROPHONE"; on: boolean }
  // DIAGNOSTIC. Round-trip to the offscreen document so the overlay can pair the capture
  // audio clock with the page media clock without changing capture state.
  | { target: "background"; type: "TRANSCRIBE_CLOCK_PING" }
  | { target: "background"; type: "TRANSCRIBE_STOP" }
  // Bring the tab that owns the running capture to the front. The way out of a blocked
  // Start: you cannot stop that capture from here, so this takes you where you can.
  | { target: "background"; type: "TRANSCRIBE_FOCUS_CAPTURE_TAB" }
  // Cross-recording voice memory. Off by default: a stored voice print is the only
  // thing this extension keeps about a person once the audio is gone, so it is asked
  // for rather than assumed. `forget` wipes what is already stored.
  | { target: "background"; type: "TRANSCRIBE_SET_REMEMBER_VOICES"; remember: boolean }
  | { target: "background"; type: "TRANSCRIBE_FORGET_VOICES" }
  // Remove selected voice prints without clearing the entire store.
  | { target: "background"; type: "TRANSCRIBE_FORGET_VOICE"; profileIds: string[] }
  // Storage lives in the service worker. An offscreen document does not get
  // chrome.storage - only chrome.runtime - so it asks for the voices rather than
  // reading them, which is how everything else in that document already works.
  | { target: "background"; type: "TRANSCRIBE_LOAD_VOICES" }
  | { target: "background"; type: "TRANSCRIBE_SAVE_VOICES"; profiles: StoredSpeakerProfile[] }
  // A rename in the panel, pushed onto the stored voice so the name survives the
  // recording. An empty name clears it.
  | { target: "background"; type: "TRANSCRIBE_NAME_VOICE"; profileIds: string[]; name: string }
  // A merge in the panel: these voices are one person. Stored as a shared identity rather
  // than an averaged centroid, so both remain usable for matching and the merge can be
  // undone - `identity` of null unlinks them again.
  | { target: "background"; type: "TRANSCRIBE_LINK_VOICES"; profileIds: string[]; identity: string | null }
  // The panel's own state, parked per tab so it survives the document. See
  // TranscriptSnapshot. The tab is taken from the sender, never from the message.
  | { target: "background"; type: "TRANSCRIBE_SAVE_TRANSCRIPT"; snapshot: TranscriptSnapshot }
  | { target: "background"; type: "TRANSCRIBE_LOAD_TRANSCRIPT" }
  // Carry the latest snapshot across top-level navigation because the debounced save may
  // not run before the document is destroyed.
  | { target: "background"; type: "TRANSCRIBE_PAGE_LEAVING"; snapshot: TranscriptSnapshot }
  | { target: "background"; type: "TRANSCRIBE_OVERLAY_READY" }
  // Opens the page describing what the extension does - models, licences, what happens to
  // the audio. In the background because a content script cannot open a tab, and the page
  // is where the CC-BY-4.0 attribution the speaker model requires reaches a user.
  | { target: "background"; type: "TRANSCRIBE_OPEN_INFO" };

// Capture audio clock reported by the offscreen document.
export type ClockPingResponse = { audioMs?: number };

export type BackgroundStatusResponse = {
  ok: boolean;
  status: TranscriberStatus;
  captureId?: CaptureId;
  // The chosen capture source, and the speaker count that belongs to it.
  source: CaptureSource;
  // The source of the last capture - the one a re-cluster after Stop works on. It differs
  // from `source` once the user has picked the other one for the next recording.
  lastSource: CaptureSource;
  speakerCount: SpeakerCount;
  monitorMuted: boolean;
  micMuted: boolean;
  // The microphone is a channel of the tab capture running now.
  micOn?: boolean;
  rememberVoices: boolean;
  // How many voices are stored, so the panel can offer to forget them.
  storedVoices: number;
  // The store itself, newest first, so the panel can inspect and delete individual voices.
  storedVoiceList?: StoredVoiceSummary[];
  detail?: string;
  detailParts?: StatusDetailPart[];
  // True when another tab owns the global capture. The asking tab remains locally idle
  // but must not offer an action that would take over that capture.
  capturingElsewhere?: boolean;
};

export type OffscreenCommand =
  | {
      target: "offscreen";
      type: "TRANSCRIBE_OFFSCREEN_START";
      source: CaptureSource;
      // The tab-capture stream id; absent for the microphone, which the document opens itself.
      streamId?: string;
      tabId: number;
      // Stamped on everything the document posts about this capture.
      captureId: string;
      speakerCount: SpeakerCount;
      monitorMuted: boolean;
    }
  // Re-cluster the retained session embeddings with this speaker count and relabel
  // the transcript in place (no new recording).
  | { target: "offscreen"; type: "TRANSCRIBE_OFFSCREEN_RECLUSTER"; speakerCount: SpeakerCount }
  | { target: "offscreen"; type: "TRANSCRIBE_OFFSCREEN_SET_MONITOR_MUTED"; muted: boolean }
  | { target: "offscreen"; type: "TRANSCRIBE_OFFSCREEN_SET_MIC_MUTED"; muted: boolean }
  // The microphone added to the capture running now, as a second channel. Named by the
  // capture's id: an add meant for a capture that has since ended does nothing.
  | { target: "offscreen"; type: "TRANSCRIBE_OFFSCREEN_ADD_MIC"; captureId: string }
  // The microphone taken out of the running capture again: its last sentence finished, the
  // device let go, the rest of the capture untouched.
  | { target: "offscreen"; type: "TRANSCRIBE_OFFSCREEN_REMOVE_MIC"; captureId: string }
  // Stop is coming: an add still waiting for its device gives up now.
  | { target: "offscreen"; type: "TRANSCRIBE_OFFSCREEN_CANCEL_MIC"; captureId: string }
  // The rolling pass names chips from the store too, so the switch has to reach a capture
  // that is already running rather than waiting for the next Start.
  | { target: "offscreen"; type: "TRANSCRIBE_OFFSCREEN_RELOAD_VOICES" }
  // DIAGNOSTIC, see TRANSCRIBE_CLOCK_PING.
  | { target: "offscreen"; type: "TRANSCRIBE_OFFSCREEN_CLOCK_PING" }
  | { target: "offscreen"; type: "TRANSCRIBE_OFFSCREEN_STOP" };
