// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from "vitest";
import type { OffscreenCommand } from "../types/messages/control";
import { answerStop, loadOffscreen } from "./offscreen-fixture";

afterEach(() => {
  vi.unstubAllGlobals();
});

const START: OffscreenCommand = {
  target: "offscreen",
  type: "TRANSCRIBE_OFFSCREEN_START",
  source: "mic",
  tabId: 7,
  captureId: "capture-7",
  speakerCount: 0,
  monitorMuted: false
};
const STOP: OffscreenCommand = { target: "offscreen", type: "TRANSCRIBE_OFFSCREEN_STOP" };

describe("the capture lifecycle", () => {
  it("lets the microphone go when Start fails after opening it", async () => {
    const offscreen = await loadOffscreen({ failWorklet: true });
    const answer = (await offscreen.command(START)) as { ok: boolean; error?: string };
    expect(answer).toMatchObject({ ok: false, error: "worklet refused" });
    expect(offscreen.tracks).toHaveLength(1);
    expect(offscreen.tracks[0].stopped).toBe(true);
    expect(offscreen.closedContexts).toBe(1);
    // Said once, as the capture's status: the error is the whole of it.
    await offscreen.settleEvents();
    const errors = offscreen.eventsOf("TRANSCRIBE_OFFSCREEN_STATUS").filter((event) => event.status === "Error");
    expect(errors).toEqual([expect.objectContaining({ status: "Error", detail: "worklet refused" })]);
  });

  it("releases the microphone when Stop is pressed, not when the final clustering ends", async () => {
    const offscreen = await loadOffscreen();
    expect(await offscreen.command(START)).toEqual({ ok: true });
    answerStop(offscreen);
    // Hold the Stop-time clustering, which on a long recording takes minutes.
    const { speaker } = offscreen.workers;
    const answerSpeaker = speaker.reply;
    speaker.reply = (message) => {
      if (message.type !== "FINALIZE_OFFLINE_DIARIZATION") {
        answerSpeaker?.(message);
      }
    };

    let stopped = false;
    const stopping = offscreen.command(STOP).then((answer) => {
      stopped = true;
      return answer;
    });
    await offscreen.until(() => speaker.sent("FINALIZE_OFFLINE_DIARIZATION").length > 0);
    expect(stopped).toBe(false);
    expect(offscreen.tracks[0].stopped).toBe(true);
    expect(offscreen.closedContexts).toBe(1);

    const pass = speaker.sent("FINALIZE_OFFLINE_DIARIZATION")[0];
    speaker.emit({ type: "OFFLINE_DIARIZATION_TURNS", requestId: pass.requestId, sessionId: pass.sessionId, turns: [] });
    speaker.reply = answerSpeaker;
    expect(await stopping).toEqual({ ok: true });
  });

  it("opens one audio context per capture and closes it with the capture", async () => {
    const offscreen = await loadOffscreen();
    await offscreen.command(START);
    answerStop(offscreen);
    expect(offscreen.openedContexts).toBe(1);
    await offscreen.command(STOP);
    expect(offscreen.closedContexts).toBe(1);

    await offscreen.command({ ...START, captureId: "capture-8" });
    expect(offscreen.openedContexts).toBe(2);
    await offscreen.command(STOP);
    expect(offscreen.closedContexts).toBe(2);
  });

  it("does not let a late flush ack from an earlier drain end this one early", async () => {
    const offscreen = await loadOffscreen();
    await offscreen.command(START);
    answerStop(offscreen);
    const { asr, segmenter } = offscreen.workers;
    asr.reply = undefined;

    const stopping = offscreen.command(STOP);
    await offscreen.until(() => asr.sent("FLUSH").length > 0);
    const sessionId = asr.sent("FLUSH")[0].sessionId as number;

    asr.emit({ type: "ASR_FLUSHED", sessionId: sessionId - 1 });
    await new Promise((resolve) => setTimeout(resolve, 100));
    // Still waiting for its own ack: the segmenter has not been told to flush.
    expect(segmenter.sent("FLUSH")).toHaveLength(0);

    asr.emit({ type: "ASR_FLUSHED", sessionId });
    await offscreen.until(() => segmenter.sent("FLUSH").length > 0);
    expect(await stopping).toEqual({ ok: true });
  });
});

describe("a worker error", () => {
  it("fails the segmenter's request in hand and lets the next one through", async () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    const offscreen = await loadOffscreen();
    await offscreen.command(START);
    const { asr, segmenter } = offscreen.workers;
    const sessionId = asr.sent("INIT")[0].sessionId;
    // Idle-flushed segments go straight to the segmenter, one at a time.
    asr.emit({ type: "ASR_SEGMENT", sessionId, text: "esimene lause", final: true, flushSource: "idle" });
    asr.emit({ type: "ASR_SEGMENT", sessionId, text: "teine lause", final: true, flushSource: "idle" });
    expect(segmenter.sent("SEGMENT_TEXT").map((message) => message.text)).toEqual(["esimene lause"]);

    segmenter.crash("segmenter threw");
    expect(segmenter.sent("SEGMENT_TEXT").map((message) => message.text)).toEqual(["esimene lause", "teine lause"]);
    warn.mockRestore();
  });
});
