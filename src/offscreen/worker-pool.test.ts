import { describe, expect, it, vi } from "vitest";
import { WorkerPool, workerKey, type WorkerRole } from "./worker-pool";

// Enough of a Worker for the pool: listeners, and a way to make it speak.
class StubWorker extends EventTarget {
  say(data: unknown) {
    this.dispatchEvent(new MessageEvent("message", { data }));
  }
  fail(message: string) {
    const event = new Event("error") as Event & { message: string };
    event.message = message;
    this.dispatchEvent(event);
  }
}

function pool() {
  const created: StubWorker[] = [];
  const make = () => {
    const worker = new StubWorker();
    created.push(worker);
    return worker as unknown as Worker;
  };
  const workers = new WorkerPool({ asr: make, segmenter: make, speaker: make, vad: make } satisfies Record<WorkerRole, () => Worker>);
  return { workers, created };
}

describe("WorkerPool", () => {
  it("creates each worker once and keeps it across leases", () => {
    const { workers, created } = pool();
    const first = workers.get("asr");
    workers.lease({ base: 1, handlers: {} });
    workers.lease({ base: 5, handlers: {} });
    expect(workers.get("asr")).toBe(first);
    expect(created).toHaveLength(1);
  });

  it("hands a lease what its workers say, and nothing about an older session", () => {
    const { workers } = pool();
    const asr = workers.get("asr") as unknown as StubWorker;
    const message = vi.fn();
    workers.lease({ base: 4, handlers: { asr: { message } } });

    asr.say({ type: "ASR_SEGMENT", sessionId: 3 });
    asr.say({ type: "ASR_SEGMENT", sessionId: 4 });
    // The capture's own post-Stop work carries later numbers, and still belongs to it.
    asr.say({ type: "ASR_FLUSHED", sessionId: 5 });
    // Not about any session: model progress, and the like.
    asr.say({ type: "MODEL_LOADING" });
    expect(message.mock.calls.map(([event]) => event.data)).toEqual([
      { type: "ASR_SEGMENT", sessionId: 4 },
      { type: "ASR_FLUSHED", sessionId: 5 },
      { type: "MODEL_LOADING" }
    ]);
  });

  it("gives a new lease everything from then on, and the old one nothing", () => {
    const { workers } = pool();
    const speaker = workers.get("speaker") as unknown as StubWorker;
    const old = vi.fn();
    const current = vi.fn();
    workers.lease({ base: 1, handlers: { speaker: { message: old } } });
    workers.lease({ base: 3, handlers: { speaker: { message: current } } });
    speaker.say({ type: "SPEAKER_ATTRIBUTED", sessionId: 3 });
    expect(old).not.toHaveBeenCalled();
    expect(current).toHaveBeenCalledOnce();
  });

  it("keeps a second channel's worker apart: its own instance, heard by its own handler", () => {
    const { workers, created } = pool();
    const first = workers.get("asr") as unknown as StubWorker;
    const second = workers.get("asr", 1) as unknown as StubWorker;
    expect(second).not.toBe(first);
    expect(workers.get("asr", 1)).toBe(second as unknown as Worker);
    expect(created).toHaveLength(2);
    expect(workerKey("asr", 0)).toBe("asr");

    const tab = vi.fn();
    const mic = vi.fn();
    workers.lease({ base: 1, handlers: { asr: { message: tab }, [workerKey("asr", 1)]: { message: mic } } });
    second.say({ type: "ASR_SEGMENT", sessionId: 1, text: "mikrofon" });
    first.say({ type: "ASR_SEGMENT", sessionId: 1, text: "vahekaart" });
    expect(tab.mock.calls.map(([event]) => event.data.text)).toEqual(["vahekaart"]);
    expect(mic.mock.calls.map(([event]) => event.data.text)).toEqual(["mikrofon"]);
  });

  it("passes a worker's error to the lease that holds it", () => {
    const { workers } = pool();
    const segmenter = workers.get("segmenter") as unknown as StubWorker;
    const error = vi.fn();
    workers.lease({ base: 1, handlers: { segmenter: { message: vi.fn(), error } } });
    segmenter.fail("segmenter threw");
    expect(error.mock.calls[0][0].message).toBe("segmenter threw");
  });
});
