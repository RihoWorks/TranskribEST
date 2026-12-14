import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { SessionAudio } from "./session-audio";

// A stand-in AudioContext whose clock the test moves by hand.
class FakeContext {
  static created: FakeContext[] = [];
  state = "running";
  currentTime = 0;
  closed = 0;
  modules: string[] = [];
  keepAlive = { started: 0, stopped: 0 };
  destination = {};
  audioWorklet = { addModule: async (url: string) => void this.modules.push(url) };
  constructor() {
    FakeContext.created.push(this);
  }
  async resume() {}
  async close() {
    this.closed += 1;
  }
  createConstantSource() {
    const keepAlive = this.keepAlive;
    return {
      offset: { value: 0 },
      connect: <T>(next: T) => next,
      disconnect: () => undefined,
      start: () => void (keepAlive.started += 1),
      stop: () => void (keepAlive.stopped += 1)
    };
  }
}

describe("the audio a session's channels share", () => {
  beforeEach(() => {
    FakeContext.created = [];
    vi.stubGlobal("AudioContext", FakeContext);
    vi.stubGlobal("chrome", { runtime: { getURL: (path: string) => `chrome-extension://test/${path}` } });
  });
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("is one context, with the capture worklet loaded and kept alive once, however many channels attach", async () => {
    const audio = new SessionAudio();
    await audio.open();
    await audio.open();

    expect(FakeContext.created).toHaveLength(1);
    const [context] = FakeContext.created;
    expect(context.modules).toEqual(["chrome-extension://test/worklets/audio-capture-processor.js"]);
    expect(context.keepAlive.started).toBe(1);
    expect(audio.context).toBe(context as unknown as AudioContext);
  });

  it("puts the first channel at 0, and a later one where the session's clock stands when it attaches", async () => {
    const audio = new SessionAudio();
    await audio.open();
    const [context] = FakeContext.created;
    context.currentTime = 3.25;

    expect(audio.attachOffsetMs()).toBe(0);
    context.currentTime = 5.75;
    expect(audio.attachOffsetMs()).toBe(2500);
  });

  it("closes the context once, and is live only between open and close", async () => {
    const audio = new SessionAudio();
    expect(audio.live).toBe(false);
    await audio.open();
    expect(audio.live).toBe(true);

    await audio.close();
    await audio.close();
    const [context] = FakeContext.created;
    expect(context.closed).toBe(1);
    expect(context.keepAlive.stopped).toBe(1);
    expect(audio.live).toBe(false);
    expect(audio.context).toBeUndefined();
  });

  it("can be closed after an open that failed half way, and lets go of the context", async () => {
    class RefusingContext extends FakeContext {
      audioWorklet = {
        addModule: async () => {
          throw new Error("worklet refused");
        }
      };
    }
    vi.stubGlobal("AudioContext", RefusingContext);
    const audio = new SessionAudio();

    await expect(audio.open()).rejects.toThrow("worklet refused");
    await audio.close();
    expect(FakeContext.created[0].closed).toBe(1);
  });
});
