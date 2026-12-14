import { afterEach, describe, expect, it, vi } from "vitest";
import { ChannelRecognizer, type RecognizerEvents } from "./channel-recognizer";

type Posted = { type: string; [key: string]: unknown };
const fakeWorker = () => {
  const posted: Posted[] = [];
  return { posted, worker: { postMessage: (message: Posted) => void posted.push(message) } as unknown as Worker };
};

function recognizer(state = { sessionId: 3, capturing: true, draining: false }) {
  const asr = fakeWorker();
  const vad = fakeWorker();
  const events = {
    modelStatus: vi.fn(),
    ready: vi.fn(),
    failed: vi.fn(),
    partial: vi.fn(),
    segment: vi.fn(),
    timing: vi.fn(),
    vadRegion: vi.fn(),
    vadSummary: vi.fn()
  } satisfies RecognizerEvents;
  const subject = new ChannelRecognizer(
    asr.worker,
    vad.worker,
    { sessionId: () => state.sessionId, capturing: () => state.capturing, draining: () => state.draining },
    events,
    { idleFlushAfterSilenceMs: 1000, flushTimeoutMs: 4000 }
  );
  return { subject, asr, vad, events, state };
}

const frame = (startMs: number) => ({
  samples: new Float32Array(4096),
  sampleRate: 48_000,
  startMs,
  rms: 0,
  samples16k: new Float32Array(1365)
});
const vadSays = (subject: ChannelRecognizer, data: unknown) => subject.handleVadMessage(new MessageEvent("message", { data }) as never);
const asrSays = (subject: ChannelRecognizer, data: unknown) => subject.handleAsrMessage(new MessageEvent("message", { data }) as never);

afterEach(() => {
  vi.useRealTimers();
});

describe("ChannelRecognizer", () => {
  it("commits at the end of speech, and flushes an idle stream once silence has lasted", () => {
    vi.useFakeTimers();
    const { subject, asr } = recognizer();
    vadSays(subject, { type: "VAD_OFFSET", sessionId: 3 });
    expect(asr.posted.map((message) => message.type)).toEqual(["SOFT_COMMIT"]);
    vi.advanceTimersByTime(1000);
    expect(asr.posted.map((message) => message.type)).toEqual(["SOFT_COMMIT", "IDLE_FLUSH"]);
  });

  it("does not flush an idle stream when sound comes back first", () => {
    vi.useFakeTimers();
    const { subject, asr } = recognizer();
    vadSays(subject, { type: "VAD_OFFSET", sessionId: 3 });
    subject.heardSound();
    vi.advanceTimersByTime(5000);
    expect(asr.posted.map((message) => message.type)).toEqual(["SOFT_COMMIT"]);
  });

  it("commits nothing while Stop drains", () => {
    const { subject, asr, state } = recognizer();
    state.draining = true;
    vadSays(subject, { type: "VAD_OFFSET", sessionId: 3 });
    expect(asr.posted).toEqual([]);
  });

  it("gives the VAD a copy and the ASR the frame, held until the model is ready", () => {
    const { subject, asr, vad, events } = recognizer();
    subject.feed(frame(0));
    subject.feed(frame(85));
    expect(vad.posted.map((message) => message.frameStartMs)).toEqual([0, 85]);
    expect(asr.posted).toEqual([]);

    asrSays(subject, { type: "MODEL_READY", device: "wasm", modelId: "zipformer", sessionId: 3 });
    expect(events.ready).toHaveBeenCalledOnce();
    expect(asr.posted.map((message) => [message.type, message.frameStartMs])).toEqual([
      ["STREAM_AUDIO", 0],
      ["STREAM_AUDIO", 85]
    ]);
  });

  it("gives up waiting for a flush ack after the timeout, so Stop always ends", async () => {
    vi.useFakeTimers();
    const { subject, asr } = recognizer();
    let done = false;
    void subject.flush(3).then(() => (done = true));
    expect(asr.posted.map((message) => message.type)).toEqual(["FLUSH"]);
    await vi.advanceTimersByTimeAsync(3999);
    expect(done).toBe(false);
    await vi.advanceTimersByTimeAsync(1);
    expect(done).toBe(true);
  });

  it("fails the capture when the model does not start, and reports what the ASR heard", () => {
    const { subject, events } = recognizer();
    asrSays(subject, { type: "ASR_PARTIAL", sessionId: 3, text: "tere" });
    asrSays(subject, { type: "ASR_SEGMENT", sessionId: 3, text: "Tere.", final: true });
    asrSays(subject, { type: "MODEL_FALLBACK", sessionId: 3, error: "no wasm" });
    expect(events.partial).toHaveBeenCalledWith("tere");
    expect(events.segment).toHaveBeenCalledWith(expect.objectContaining({ text: "Tere." }));
    expect(events.failed).toHaveBeenCalledWith("ASR ei käivitunud: no wasm");
  });
});
