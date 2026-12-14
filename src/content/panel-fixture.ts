// Loads the real panel (overlay.ts) into jsdom with the Chrome APIs it talks to replaced by
// a small stand-in for the background - the same idea as tools/overlay-harness, but for
// the test suite. For DOM tests only: import it from a file that starts with
// `// @vitest-environment jsdom`.
import { vi } from "vitest";
import type { CaptureSource, TranscriberStatus } from "../types/messages/common";
import type { BackgroundStatusResponse, ControlCommand } from "../types/messages/control";
import type { OverlayMessage, TranscriptSnapshot } from "../types/messages/overlay";
import type { StoredVoiceSummary } from "../types/messages/speaker";

export type BackgroundState = {
  status: TranscriberStatus;
  captureId?: string;
  source: CaptureSource;
  lastSource: CaptureSource;
  speakerCounts: Record<CaptureSource, number>;
  micMuted: boolean;
  // The microphone is a channel of the running tab capture.
  micOn: boolean;
  // The next microphone switch-on is refused, the way a missing permission is.
  refuseMicrophone?: boolean;
  monitorMuted: boolean;
  // What the panel parked, and what a reloaded panel is given back.
  snapshot: TranscriptSnapshot | undefined;
  stored: Record<string, unknown>;
  // The voice store as the panel sees it.
  rememberVoices: boolean;
  voices: StoredVoiceSummary[];
  // The offscreen capture clock, for the panel's media-clock probe. Absent: no capture.
  audioClockMs: (() => number) | undefined;
  // Another tab owns the capture.
  capturingElsewhere: boolean;
  detail: string | undefined;
};

export type Download = { name: string; text: string };

export type Panel = {
  root: ShadowRoot;
  background: BackgroundState;
  sent: ControlCommand[];
  downloads: Download[];
  // Deliver a message as the background would.
  send(message: OverlayMessage): void;
  // Let the panel's promises and short timers run.
  settle(ms?: number): Promise<void>;
  byId<T extends HTMLElement>(id: string): T;
  hints(): string[];
  // Listeners every panel loaded so far still holds on the runtime and the page. A retired
  // panel must leave none behind.
  listenerCounts(): { runtime: number; page: number };
};

export function freshBackground(overrides: Partial<BackgroundState> = {}): BackgroundState {
  return {
    status: "Idle",
    source: "tab",
    lastSource: "tab",
    speakerCounts: { tab: 0, mic: 0 },
    micMuted: false,
    micOn: false,
    monitorMuted: false,
    snapshot: undefined,
    stored: {},
    rememberVoices: false,
    voices: [],
    audioClockMs: undefined,
    capturingElsewhere: false,
    detail: undefined,
    ...overrides
  };
}

let patched = false;
let lastRoot: ShadowRoot | undefined;
// Kept across loads, like the page and the runtime a reinjected script finds: a panel that
// does not remove its own listeners leaves them here.
const listeners = new Set<(message: OverlayMessage) => void>();
const pageListeners = new Set<EventListenerOrEventListenerObject>();
const PAGE_EVENTS = new Set(["beforeunload", "pagehide", "visibilitychange", "transkribeerija-superseded"]);
let downloads: Download[] = [];
let pendingDownloads: Array<Promise<void>> = [];

function attachedRoot(): ShadowRoot | undefined {
  return lastRoot;
}

// Once per test file: jsdom lacks a few things the panel uses, and the panel's shadow root
// is closed, which a test cannot look into.
function patchDom() {
  if (patched) {
    return;
  }
  patched = true;
  const attachShadow = Element.prototype.attachShadow;
  Element.prototype.attachShadow = function (options: ShadowRootInit) {
    lastRoot = attachShadow.call(this, { ...options, mode: "open" });
    return lastRoot;
  };
  Element.prototype.scrollIntoView = () => undefined;
  for (const target of [window, document] as EventTarget[]) {
    const add = target.addEventListener.bind(target);
    const remove = target.removeEventListener.bind(target);
    target.addEventListener = (type: string, listener: EventListenerOrEventListenerObject | null, options?: boolean | AddEventListenerOptions) => {
      if (listener && PAGE_EVENTS.has(type)) {
        pageListeners.add(listener);
      }
      add(type, listener, options);
    };
    target.removeEventListener = (type: string, listener: EventListenerOrEventListenerObject | null, options?: boolean | EventListenerOptions) => {
      if (listener && PAGE_EVENTS.has(type)) {
        pageListeners.delete(listener);
      }
      remove(type, listener, options);
    };
  }
  let blobs = 0;
  const texts = new Map<string, Blob>();
  URL.createObjectURL = (blob: Blob) => {
    const url = `blob:panel-${(blobs += 1)}`;
    texts.set(url, blob);
    return url;
  };
  URL.revokeObjectURL = () => undefined;
  HTMLAnchorElement.prototype.click = function () {
    const blob = texts.get(this.href);
    const name = this.download;
    if (blob) {
      pendingDownloads.push(readText(blob).then((text) => void downloads.push({ name, text })));
    }
  };
}

// jsdom's Blob has no text(); FileReader it does have.
function readText(blob: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(reader.error);
    reader.readAsText(blob);
  });
}

// A new panel, as after a page load: a fresh module instance against `background`.
export async function loadPanel(background: BackgroundState = freshBackground()): Promise<Panel> {
  patchDom();
  document.documentElement.querySelectorAll("#et-transcriber-host").forEach((host) => host.remove());
  downloads = [];
  pendingDownloads = [];
  lastRoot = undefined;
  const sent: ControlCommand[] = [];
  const response = (): BackgroundStatusResponse => ({
    ok: true,
    status: background.status,
    ...(background.captureId ? { captureId: background.captureId } : {}),
    source: background.source,
    lastSource: background.lastSource,
    speakerCount: background.speakerCounts[background.source],
    monitorMuted: background.monitorMuted,
    micMuted: background.micMuted,
    micOn: background.micOn,
    rememberVoices: background.rememberVoices,
    storedVoices: background.voices.length,
    storedVoiceList: background.voices,
    ...(background.detail ? { detail: background.detail } : {}),
    ...(background.capturingElsewhere ? { capturingElsewhere: true } : {})
  });
  const idle = () => background.status === "Idle" || background.status === "Error";
  const stub = {
    runtime: {
      sendMessage: async (message: ControlCommand) => {
        sent.push(message);
        switch (message.type) {
          case "TRANSCRIBE_LOAD_TRANSCRIPT":
            return background.snapshot;
          case "TRANSCRIBE_SAVE_TRANSCRIPT":
          case "TRANSCRIBE_PAGE_LEAVING":
            background.snapshot = message.snapshot;
            return undefined;
          case "TRANSCRIBE_SET_SOURCE":
            if (idle()) {
              background.source = message.source;
            }
            break;
          case "TRANSCRIBE_SET_SPEAKER_COUNT":
            if (idle()) {
              background.speakerCounts[background.source] = message.speakerCount;
            }
            break;
          case "TRANSCRIBE_SET_MIC_MUTED":
            background.micMuted = message.muted;
            break;
          case "TRANSCRIBE_SET_MICROPHONE": {
            const running = !idle() && background.lastSource === "tab";
            if (!running || background.refuseMicrophone) {
              background.refuseMicrophone = false;
              return { ...response(), ok: false, detail: running ? "Mikrofoni kasutamiseks on vaja sinu luba." : undefined };
            }
            background.micOn = message.on;
            if (message.on) {
              background.micMuted = false;
            }
            break;
          }
          case "TRANSCRIBE_START":
            background.micOn = false;
            background.captureId = "capture-test";
            listeners.forEach((listener) => listener({ target: "content", type: "TRANSCRIBE_OVERLAY_CAPTURE_STARTED", captureId: "capture-test" }));
            background.lastSource = background.source;
            background.micMuted = false;
            background.status = "Listening";
            break;
          case "TRANSCRIBE_STOP":
            background.status = "Idle";
            background.micOn = false;
            break;
          case "TRANSCRIBE_CLOCK_PING":
            return { audioMs: background.audioClockMs?.() };
          case "TRANSCRIBE_SET_MONITOR_MUTED":
            background.monitorMuted = message.muted;
            break;
          case "TRANSCRIBE_SET_REMEMBER_VOICES":
            background.rememberVoices = message.remember;
            break;
          case "TRANSCRIBE_FORGET_VOICES":
            background.voices = [];
            break;
          case "TRANSCRIBE_FORGET_VOICE": {
            const gone = new Set(message.profileIds);
            background.voices = background.voices
              .map((voice) => ({ ...voice, prints: voice.prints.filter((print) => !gone.has(print.id)) }))
              .filter((voice) => voice.prints.length > 0);
            break;
          }
          default:
            break;
        }
        return response();
      },
      onMessage: {
        addListener: (listener: (message: OverlayMessage) => void) => void listeners.add(listener),
        removeListener: (listener: (message: OverlayMessage) => void) => void listeners.delete(listener)
      }
    },
    storage: {
      local: {
        get: async (key: string) => (key in background.stored ? { [key]: background.stored[key] } : {}),
        set: async (values: Record<string, unknown>) => void Object.assign(background.stored, values),
        remove: async (key: string) => void delete background.stored[key]
      }
    }
  };
  (globalThis as unknown as { chrome: unknown }).chrome = stub;

  vi.resetModules();
  await import("./overlay");
  const settle = async (ms = 20) => {
    await new Promise((resolve) => setTimeout(resolve, ms));
    await Promise.all(pendingDownloads);
  };
  // Ready is the panel's own last step of loading: restored, synced, listening.
  for (let tries = 0; tries < 100 && !sent.some((message) => message.type === "TRANSCRIBE_OVERLAY_READY"); tries += 1) {
    await settle(5);
  }
  // Through a call: TypeScript cannot see that the import above assigned it.
  const root = attachedRoot();
  if (!root) {
    throw new Error("The panel did not attach its shadow root");
  }
  const byId = <T extends HTMLElement>(id: string) => {
    const element = root.getElementById(id);
    if (!element) {
      throw new Error(`No #${id} in the panel`);
    }
    return element as T;
  };
  return {
    root,
    background,
    sent,
    downloads,
    send: (message) => listeners.forEach((listener) => listener(message)),
    settle,
    byId,
    hints: () => Array.from(root.querySelectorAll(".et-status-hint")).map((hint) => (hint.textContent ?? "").trim()),
    listenerCounts: () => ({ runtime: listeners.size, page: pageListeners.size })
  };
}

// A finished line from the recognizer, spoken at `atMs` on the capture clock.
export function finalLine(text: string, atMs: number, seq: number, speaker = 1, captureId = "capture-test"): OverlayMessage {
  return {
    target: "content",
    type: "TRANSCRIBE_OVERLAY_TEXT",
    area: "final",
    channel: "tab",
    captureId,
    text,
    seq,
    atMs,
    speakerId: `speaker-${speaker}`,
    speakerLabel: `Kõneleja ${speaker}`,
    speakerConfidence: 0.6
  };
}

// A finished transcript to restore, as the background parks it: one line per entry,
// `[text, atMs, speaker]`, each 4 s long.
export function parkedTranscript(lines: Array<[string, number, number]>): TranscriptSnapshot {
  const stamp = (ms: number) =>
    `${String(Math.floor(ms / 60_000)).padStart(2, "0")}:${String(Math.floor(ms / 1000) % 60).padStart(2, "0")}`;
  const speakers = [...new Set(lines.map(([, , speaker]) => speaker))];
  return {
    lines: lines.map(([text, atMs, speaker], index) => ({
      ts: stamp(atMs),
      text,
      clockMs: atMs,
      atMs,
      endMs: atMs + 4000,
      spokenEndMs: atMs + 4000,
      seq: index + 1,
      speakerId: `speaker-${speaker}`,
      speakerLabel: `Kõneleja ${speaker}`,
      speakerConfidence: 0.93,
      speakerSource: "offline",
      timingSource: "word"
    })),
    labels: speakers.map((speaker) => [`speaker-${speaker}`, `Kõneleja ${speaker}`] as [string, string]),
    custom: [],
    userNamed: [],
    profileLinks: [],
    learnedLinks: [],
    offeredLinks: [],
    suggestedNames: [],
    notRemembered: [],
    origin: { host: "example.test", title: "Näide", at: 0 }
  };
}

// What the panel shows, line by line: [speaker label, text].
export function rows(panel: Panel): Array<[string, string]> {
  return Array.from(panel.root.querySelectorAll(".et-line")).map((row) => [
    row.querySelector(".et-speaker")?.textContent?.trim() ?? "",
    row.querySelector(".et-text")?.textContent?.trim() ?? ""
  ]);
}

// The panel parks with a one-second debounce; a page leaving writes at once.
export async function parkNow(panel: Panel): Promise<TranscriptSnapshot | undefined> {
  window.dispatchEvent(new Event("pagehide"));
  await panel.settle();
  return panel.background.snapshot;
}

export async function downloadText(panel: Panel, buttonId: string): Promise<Download> {
  panel.byId<HTMLButtonElement>(buttonId).click();
  await panel.settle();
  const download = panel.downloads.at(-1);
  if (!download) {
    throw new Error(`${buttonId} downloaded nothing`);
  }
  return download;
}

// A video playing on the page from `startSeconds`, and a capture clock that started with
// it: the audio clock reads 0 when the media reads `startSeconds`. jsdom plays nothing, so
// both are driven by the wall clock. Returns a remover.
export function playingVideo(background: BackgroundState, startSeconds: number): () => void {
  const origin = performance.now();
  const video = document.createElement("video");
  Object.defineProperties(video, {
    currentTime: { get: () => startSeconds + (performance.now() - origin) / 1000, configurable: true },
    paused: { get: () => false, configurable: true },
    ended: { get: () => false, configurable: true },
    playbackRate: { get: () => 1, configurable: true },
    seekable: { get: () => ({ length: 1, start: () => 0, end: () => 3600 }), configurable: true }
  });
  document.body.append(video);
  background.audioClockMs = () => performance.now() - origin;
  return () => {
    video.remove();
    background.audioClockMs = undefined;
  };
}

// Where the capture clock is now, for a line that has just been spoken.
export function audioNow(background: BackgroundState): number {
  return background.audioClockMs?.() ?? 0;
}
