// Loads the real offscreen document (offscreen.ts) with the browser underneath it replaced:
// fake workers the test answers for, a fake microphone or tab stream whose tracks record
// being stopped, and an audio graph that builds but plays nothing. For the capture
// lifecycle - Start, Stop and what they open and let go - not for audio processing.
// Import it from a file that starts with `// @vitest-environment jsdom`.
import { vi } from "vitest";
import type { OffscreenCommand } from "../types/messages/control";
import type { RuntimeEvent } from "../types/messages/overlay";

type Posted = { type: string; [key: string]: unknown };

export class FakeWorker {
  readonly posted: Posted[] = [];
  private readonly listeners: Array<(event: { data: unknown }) => void> = [];
  private readonly errorListeners: Array<(event: { message: string; preventDefault(): void }) => void> = [];
  // Answers the pipeline's messages as the real worker would, where a test needs it to.
  reply: ((message: Posted) => void) | undefined;

  // Typed loosely: the pipeline registers MessageEvent and ErrorEvent handlers, and the
  // fake hands each the few fields it reads.
  addEventListener(type: string, listener: (event: never) => void) {
    if (type === "message") {
      this.listeners.push(listener as (event: { data: unknown }) => void);
    }
    if (type === "error") {
      this.errorListeners.push(listener as (event: { message: string; preventDefault(): void }) => void);
    }
  }

  // Answers arrive later, as from a real worker: never inside the postMessage call, where
  // the sender has not yet recorded what it is waiting for.
  postMessage(message: Posted) {
    this.posted.push(message);
    const reply = this.reply;
    if (reply) {
      setTimeout(() => reply(message), 0);
    }
  }

  emit(data: unknown) {
    this.listeners.forEach((listener) => listener({ data }));
  }

  // An exception that escaped the worker's own handlers, as the Worker reports it.
  crash(message: string) {
    this.errorListeners.forEach((listener) => listener({ message, preventDefault: () => undefined }));
  }

  sent(type: string): Posted[] {
    return this.posted.filter((message) => message.type === type);
  }
}

export type FakeTrack = {
  kind: "audio";
  enabled: boolean;
  stopped: boolean;
  stop(): void;
  addEventListener(type: string, listener: () => void): void;
  // The device going away by itself: unplugged, or the tab's capture ended by Chrome.
  end(): void;
};

type Role = "asr" | "segmenter" | "speaker" | "vad";

export type Offscreen = {
  // The first worker of each role: the one a single-channel capture uses.
  workers: Record<Role, FakeWorker>;
  // Every worker of a role in the order they were created: a second channel's is [1].
  instances(role: Role): FakeWorker[];
  // Every track any Start opened, in order.
  tracks: FakeTrack[];
  openedContexts: number;
  closedContexts: number;
  // Everything the document posted to the background, in order.
  events: RuntimeEvent[];
  eventsOf<T extends RuntimeEvent["type"]>(type: T): Array<Extract<RuntimeEvent, { type: T }>>;
  // One capture frame through the worklet, as the audio thread would deliver it. To the
  // channel connected last, or to the `channel`-th one connected.
  feed(frame: Float32Array, channel?: number): void;
  // The next device open waits until the returned function is called.
  holdNextDevice(): () => void;
  // The next device open fails the way a refused permission does.
  refuseNextDevice(): void;
  // The session id the ASR worker was started with - what its answers must carry.
  asrSession(): number;
  // A command from the background, resolved with the document's answer.
  command(message: OffscreenCommand): Promise<unknown>;
  // Lets queued transcript events reach the background.
  settleEvents(): Promise<void>;
  // Resolves once `check` holds, or throws after `ms`.
  until(check: () => boolean, ms?: number): Promise<void>;
};

export type OffscreenOptions = {
  // The worklet module refuses to load: a Start that fails after the device is open.
  failWorklet?: boolean;
};

export async function loadOffscreen(options: OffscreenOptions = {}): Promise<Offscreen> {
  const workers = {} as Offscreen["workers"];
  const instances: Record<Role, FakeWorker[]> = { asr: [], segmenter: [], speaker: [], vad: [] };
  let deviceGate: Promise<void> | undefined;
  let refuseDevice = false;
  const tracks: FakeTrack[] = [];
  let listener: ((message: OffscreenCommand, sender: unknown, respond: (value: unknown) => void) => boolean) | undefined;
  const state = { openedContexts: 0, closedContexts: 0 };
  const events: RuntimeEvent[] = [];
  const worklets: Array<{ port: { onmessage: ((event: { data: Float32Array }) => void) | null } }> = [];

  class Worker extends FakeWorker {
    constructor(url: string | URL) {
      super();
      const name = String(url);
      const role = name.includes("sherpa")
        ? "asr"
        : name.includes("segmenter")
          ? "segmenter"
          : name.includes("speaker")
            ? "speaker"
            : "vad";
      workers[role] ??= this;
      instances[role].push(this);
    }
  }
  vi.stubGlobal("Worker", Worker);

  const node = () => ({
    connect: <T>(next: T) => next,
    disconnect: () => undefined
  });
  class AudioContext {
    state = "running";
    sampleRate = 48_000;
    currentTime = 0;
    constructor() {
      state.openedContexts += 1;
    }
    destination = {};
    audioWorklet = {
      addModule: async () => {
        if (options.failWorklet) {
          throw new Error("worklet refused");
        }
      }
    };
    async resume() {}
    async close() {
      state.closedContexts += 1;
    }
    createMediaStreamSource() {
      return node();
    }
    createGain() {
      return { ...node(), gain: { value: 1 } };
    }
    createConstantSource() {
      return { ...node(), offset: { value: 0 }, start: () => undefined, stop: () => undefined };
    }
  }
  class AudioWorkletNode {
    port: { onmessage: ((event: { data: Float32Array }) => void) | null } = { onmessage: null };
    constructor() {
      worklets.push(this);
    }
    connect<T>(next: T) {
      return next;
    }
    disconnect() {}
  }
  vi.stubGlobal("AudioContext", AudioContext);
  vi.stubGlobal("AudioWorkletNode", AudioWorkletNode);

  Object.defineProperty(navigator, "mediaDevices", {
    configurable: true,
    value: {
      getUserMedia: async () => {
        const gate = deviceGate;
        deviceGate = undefined;
        await gate;
        if (refuseDevice) {
          refuseDevice = false;
          throw new DOMException("refused", "NotAllowedError");
        }
        const ended: Array<() => void> = [];
        const track: FakeTrack = {
          kind: "audio",
          enabled: true,
          stopped: false,
          stop() {
            this.stopped = true;
          },
          addEventListener: (type, listener) => {
            if (type === "ended") {
              ended.push(listener);
            }
          },
          end() {
            this.stopped = true;
            ended.forEach((listener) => listener());
          }
        };
        tracks.push(track);
        return { getTracks: () => [track], getAudioTracks: () => [track] };
      }
    }
  });

  vi.stubGlobal("chrome", {
    runtime: {
      getURL: (path: string) => `chrome-extension://test/${path}`,
      sendMessage: async (message: { type: string; target?: string }) => {
        if (message.type === "TRANSCRIBE_LOAD_VOICES") {
          return [];
        }
        events.push(message as RuntimeEvent);
        return undefined;
      },
      onMessage: { addListener: (added: typeof listener) => void (listener = added) }
    }
  });

  vi.resetModules();
  await import("./offscreen");
  if (!listener) {
    throw new Error("The offscreen document did not listen for commands");
  }
  const onMessage = listener;

  return {
    workers,
    tracks,
    get openedContexts() {
      return state.openedContexts;
    },
    get closedContexts() {
      return state.closedContexts;
    },
    events,
    eventsOf: <T extends RuntimeEvent["type"]>(type: T) =>
      events.filter((event): event is Extract<RuntimeEvent, { type: T }> => event.type === type),
    instances: (role) => instances[role],
    holdNextDevice: () => {
      let release = () => undefined as void;
      deviceGate = new Promise<void>((resolve) => (release = resolve));
      return () => release();
    },
    refuseNextDevice: () => {
      refuseDevice = true;
    },
    feed: (frame, channel) => {
      const port = (channel === undefined ? worklets.at(-1) : worklets[channel])?.port;
      if (!port?.onmessage) {
        throw new Error("No capture worklet is listening");
      }
      port.onmessage({ data: frame });
    },
    asrSession: () => {
      const init = workers.asr?.sent("INIT").at(-1);
      if (!init) {
        throw new Error("The ASR worker was never started");
      }
      return init.sessionId as number;
    },
    command: (message) =>
      new Promise((resolve) => {
        if (!onMessage(message, {}, resolve)) {
          resolve(undefined);
        }
      }),
    settleEvents: () => new Promise((resolve) => setTimeout(resolve, 50)),
    until: async (check, ms = 3000) => {
      const started = performance.now();
      while (!check()) {
        if (performance.now() - started > ms) {
          throw new Error("Timed out waiting");
        }
        await new Promise((resolve) => setTimeout(resolve, 10));
      }
    }
  };
}

// The answers a Stop needs to finish when nothing was said: the ASR and segmenter flushes
// acknowledged, and the speaker worker's passes returning nothing to relabel. A test that
// wants to hold one step replaces that worker's `reply`.
export function answerStop(offscreen: Offscreen) {
  const { asr, segmenter, speaker } = offscreen.workers;
  asr.reply = (message) => {
    if (message.type === "FLUSH") {
      asr.emit({ type: "ASR_FLUSHED", sessionId: message.sessionId });
    }
  };
  segmenter.reply = (message) => {
    if (message.type === "FLUSH") {
      segmenter.emit({ type: "SEGMENTED_RESULT", requestId: message.requestId, sessionId: message.sessionId, seq: message.seq, texts: [] });
    }
  };
  speaker.reply = (message) => {
    if (message.type === "FINALIZE_OFFLINE_DIARIZATION") {
      speaker.emit({ type: "OFFLINE_DIARIZATION_TURNS", requestId: message.requestId, sessionId: message.sessionId, turns: [] });
    }
    if (message.type === "FINALIZE_DIARIZATION") {
      speaker.emit({ type: "DIARIZATION_FINALIZED", requestId: message.requestId, sessionId: message.sessionId, assignments: [] });
    }
  };
}
