import { describe, expect, it, vi } from "vitest";
import type { RuntimeEvent } from "../types/messages/overlay";
import { OffscreenRuntimeTransport } from "./runtime-transport";

describe("OffscreenRuntimeTransport", () => {
  it("stores and sends the latest status", () => {
    const send = vi.fn((_message: RuntimeEvent) => Promise.resolve());
    const transport = new OffscreenRuntimeTransport(send);

    transport.postStatus("capture-1", "Listening", "asr: valmis");

    expect(transport.status).toEqual({ status: "Listening", detail: "asr: valmis", detailParts: undefined });
    expect(send).toHaveBeenCalledWith({
      target: "background",
      type: "TRANSCRIBE_OFFSCREEN_STATUS",
      captureId: "capture-1",
      status: "Listening",
      detail: "asr: valmis",
      detailParts: undefined
    });
  });

  it("reports a transcript event only once its retries are spent", async () => {
    const error = new Error("worker asleep");
    const warn = vi.fn();
    const send = vi.fn((_message: RuntimeEvent) => Promise.reject(error));
    const transport = new OffscreenRuntimeTransport(send, warn, [1, 1]);

    transport.post({
      target: "background",
      type: "TRANSCRIBE_CAPTURE_ENDED",
      tabId: 4,
      captureId: "capture-4",
      error: "capture ended"
    });
    await vi.waitFor(() => expect(warn).toHaveBeenCalledOnce());

    expect(send).toHaveBeenCalledTimes(3);
    expect(warn.mock.calls[0][0]).toContain("1 lost after 3 tries");
    expect(warn.mock.calls[0][1]).toBe(error);
  });

  it("delivers a line that failed once, and keeps the lines in order", async () => {
    const delivered: number[] = [];
    let failures = 1;
    const send = vi.fn(async (message: RuntimeEvent) => {
      if (failures > 0) {
        failures -= 1;
        throw new Error("worker restarting");
      }
      delivered.push((message as Extract<RuntimeEvent, { type: "TRANSCRIBE_TEXT" }>).seq);
    });
    const transport = new OffscreenRuntimeTransport(send, vi.fn(), [5]);
    const line = (seq: number): RuntimeEvent => ({
      target: "background",
      type: "TRANSCRIBE_TEXT",
      tabId: 4,
      kind: "final",
      text: `rida ${seq}`,
      seq,
      atMs: seq * 1000,
      speakerId: "speaker-1",
      speakerLabel: "Kõneleja 1",
      speakerConfidence: 1
    } as RuntimeEvent);

    transport.post(line(1));
    transport.post(line(2));
    await vi.waitFor(() => expect(delivered).toEqual([1, 2]));
  });

  it("rate-limits repeated delivery warnings per event type", async () => {
    const warn = vi.fn();
    const transport = new OffscreenRuntimeTransport(() => Promise.reject(new Error("worker asleep")), warn);
    const event: RuntimeEvent = {
      target: "background",
      type: "TRANSCRIBE_OFFSCREEN_STATUS",
      captureId: "capture-1",
      status: "Listening"
    };

    for (let index = 0; index < 25; index += 1) {
      transport.post(event);
    }
    await vi.waitFor(() => expect(warn).toHaveBeenCalledTimes(2));

    expect(warn.mock.calls.map(([message]) => message)).toEqual([
      expect.stringContaining("1 dropped"),
      expect.stringContaining("25 dropped")
    ]);
  });
});
