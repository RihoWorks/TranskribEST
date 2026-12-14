import { readFileSync } from "node:fs";
import path from "node:path";
import { createContext, runInContext } from "node:vm";
import { beforeEach, describe, expect, it } from "vitest";

// The ASR worker is a classic script, so it runs here whole, in its own context, with a
// recognizer that decodes nothing: each stream answers whatever the test sets on it. What
// is under test is the worker's own bookkeeping around a stuck stream - which audio the
// replacement hears, and on what clock its words land.
const source = readFileSync(path.resolve(__dirname, "../../public/workers/sherpa-asr.worker.js"), "utf8");

const RATE = 16000;
const FRAME = RATE / 10;
const EPOCH_MS = 1000;
const SESSION = 1;

type Result = { text: string; tokens: string[]; timestamps: number[]; start_time: number };

class FakeStream {
  accepted = 0;
  endpoint = false;
  result: Result = { text: "", tokens: [], timestamps: [], start_time: 0 };
  acceptWaveform(_rate: number, audio: Float32Array) {
    this.accepted += audio.length;
  }
  free() {}
}

let context: ReturnType<typeof createContext>;
let posted: Array<Record<string, unknown>>;
let streams: FakeStream[];
let fed: number;

function run<T>(code: string): T {
  return runInContext(code, context) as T;
}

function current(): FakeStream {
  return run<FakeStream>("stream");
}

// Loud, steady noise: never quiet, so a stall in it is a stuck decoder and not a pause.
function frame(): Float32Array {
  const audio = new Float32Array(FRAME);
  for (let i = 0; i < FRAME; i += 1) {
    audio[i] = i % 2 === 0 ? 0.3 : -0.3;
  }
  return audio;
}

function feed(count: number) {
  for (let i = 0; i < count; i += 1) {
    send({ type: "STREAM_AUDIO", sessionId: SESSION, audio: frame(), sampleRate: RATE, frameStartMs: EPOCH_MS + fed * 100 });
    fed += 1;
  }
}

function send(data: Record<string, unknown>) {
  run<{ onmessage: (event: { data: unknown }) => void }>("self").onmessage({ data });
}

beforeEach(() => {
  posted = [];
  streams = [];
  fed = 0;
  const recognizer = {
    createStream() {
      const stream = new FakeStream();
      streams.push(stream);
      return stream;
    },
    isReady: () => false,
    decode() {},
    getResult: (stream: FakeStream) => stream.result,
    isEndpoint: (stream: FakeStream) => stream.endpoint,
    reset(stream: FakeStream) {
      stream.endpoint = false;
      stream.result = { text: "", tokens: [], timestamps: [], start_time: 0 };
    }
  };
  context = createContext({
    self: { postMessage: (message: Record<string, unknown>) => posted.push(message) },
    performance,
    console
  });
  run(source);
  context.fake = recognizer;
  run("recognizer = fake; stream = recognizer.createStream();");
  send({ type: "CLEAR_CONTEXT", sessionId: SESSION });
});

describe("stuck stream replacement", () => {
  it("replays the last 3 s into the new stream when the stuck one gave nothing", () => {
    const stuck = current();
    feed(30);
    expect(current()).not.toBe(stuck);
    expect(current().accepted).toBe(3 * RATE);
    expect(run<{ stuckRecoveries: number; stuckReplays: number }>("feedDiagnostics")).toMatchObject({
      stuckRecoveries: 1,
      stuckReplays: 1
    });
  });

  it("sends no empty segment before a replay, so the speaker audio stays for the recovered words", () => {
    feed(30);
    expect(posted.filter((message) => message.type === "ASR_SEGMENT")).toEqual([]);
  });

  it("does not replay when the stuck stream still had words to give", () => {
    // Words that stopped changing: the decoder is stuck, but finalizing still emits these,
    // and some of them were said inside the window a replay would hear again.
    current().result = { text: "tere", tokens: [" tere"], timestamps: [0.05], start_time: 0 };
    const stuck = current();
    feed(31);
    expect(current()).not.toBe(stuck);
    expect(current().accepted).toBe(0);
    expect(run<{ stuckReplays: number }>("feedDiagnostics").stuckReplays).toBe(0);
    expect(posted.filter((message) => message.type === "ASR_SEGMENT").map((message) => message.text)).toEqual(["tere"]);
  });

  it("times replayed words from before an empty endpoint on the original clock", () => {
    feed(23);
    current().endpoint = true;
    feed(1);
    expect(posted.filter((message) => message.type === "ASR_SEGMENT")).toMatchObject([{ text: "", final: true }]);
    feed(6);
    const replacement = current();
    // Two more seconds, so a word placed 3 s too late would still be inside the captured
    // audio and pass every check rather than be clamped.
    feed(20);
    replacement.result = { text: "tere", tokens: [" tere"], timestamps: [0.5], start_time: 0 };
    send({ type: "FLUSH", sessionId: SESSION });
    const segment = posted.find((message) => message.type === "ASR_SEGMENT" && message.text === "tere");
    // The stream's first sample is 0 ms into the capture, so 0.5 s into it is 500 ms in.
    expect(segment?.words).toEqual([{ text: "tere", startMs: EPOCH_MS + 500, endMs: EPOCH_MS + 700 }]);
    expect(segment?.replaySpan).toEqual({ startMs: EPOCH_MS, endMs: EPOCH_MS + 3000 });

    feed(8);
    replacement.result = { text: "uus", tokens: [" uus"], timestamps: [0.1], start_time: 5.6 };
    send({ type: "FLUSH", sessionId: SESSION });
    expect(posted.find((message) => message.type === "ASR_SEGMENT" && message.text === "uus")?.replaySpan).toBeUndefined();
  });

  it("uses the replay window only for the first of several untimed chunks", () => {
    feed(30);
    const first = "üks kaks kolm neli viis kuus seitse kaheksa";
    const second = "üheksa kümme üksteist kaksteist";
    const tail = "viimased kolm sõna";
    current().result = { text: `${first} üheksa kümme üksteist`, tokens: [], timestamps: [], start_time: 0 };
    feed(1);
    feed(8);
    current().result.text = `${first} ${second} ${tail}`;
    send({ type: "SOFT_COMMIT", sessionId: SESSION });
    send({ type: "IDLE_FLUSH", sessionId: SESSION });

    const segments = posted.filter((message) => message.type === "ASR_SEGMENT");
    expect(segments.map(({ text, final, words, replaySpan }) => ({ text, final, words, replaySpan }))).toEqual([
      { text: first, final: false, words: undefined, replaySpan: { startMs: EPOCH_MS, endMs: EPOCH_MS + 3000 } },
      { text: second, final: false, words: undefined, replaySpan: undefined },
      { text: tail, final: true, words: undefined, replaySpan: undefined }
    ]);
  });

  it("still routes a later timed chunk to its own audio within the replay window", () => {
    feed(30);
    const tokens = ["üks", " kaks", " kolm", " neli", " viis", " kuus", " seitse", " kaheksa", " üheksa", " kümme", " üksteist"];
    current().result = {
      text: tokens.join(""),
      tokens,
      timestamps: tokens.map((_, index) => (index + 1) / 5),
      start_time: 0
    };
    feed(1);
    send({ type: "FLUSH", sessionId: SESSION });

    const final = posted.find((message) => message.type === "ASR_SEGMENT" && message.final);
    expect(final).toMatchObject({
      text: "üheksa kümme üksteist",
      words: [{ startMs: EPOCH_MS + 1800 }, { startMs: EPOCH_MS + 2000 }, { startMs: EPOCH_MS + 2200 }],
      replaySpan: { startMs: EPOCH_MS, endMs: EPOCH_MS + 3000 }
    });
  });
});
