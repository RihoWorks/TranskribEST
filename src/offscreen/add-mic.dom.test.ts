// @vitest-environment jsdom
// The microphone added to a running tab capture as a second channel (ARCHITECTURE.md,
// stage 2, step 3): its own recognizer and segmenter, lines as "Mikrofon" that no speaker
// pass touches, both channels drained at Stop - and an add that fails, or arrives too late,
// leaving the tab exactly as it was.
import { afterEach, describe, expect, it, vi } from "vitest";
import type { OffscreenCommand } from "../types/messages/control";
import { answerStop, loadOffscreen, type FakeWorker, type Offscreen } from "./offscreen-fixture";

afterEach(() => {
  vi.unstubAllGlobals();
});

const START: OffscreenCommand = {
  target: "offscreen",
  type: "TRANSCRIBE_OFFSCREEN_START",
  source: "tab",
  streamId: "stream-7",
  tabId: 7,
  captureId: "capture-7",
  speakerCount: 0,
  monitorMuted: false
};
const ADD_MIC: OffscreenCommand = { target: "offscreen", type: "TRANSCRIBE_OFFSCREEN_ADD_MIC", captureId: "capture-7" };
const REMOVE_MIC: OffscreenCommand = { target: "offscreen", type: "TRANSCRIBE_OFFSCREEN_REMOVE_MIC", captureId: "capture-7" };
const STOP: OffscreenCommand = { target: "offscreen", type: "TRANSCRIBE_OFFSCREEN_STOP" };
const CANCEL_MIC: OffscreenCommand = { target: "offscreen", type: "TRANSCRIBE_OFFSCREEN_CANCEL_MIC", captureId: "capture-7" };

const frame = (amplitude = 0.1) => Float32Array.from({ length: 4096 }, (_, index) => amplitude * Math.sin(index / 5));

// Each segmenter makes every segment one line; the speaker worker names every tab segment
// Kõneleja 2.
function answerLines(offscreen: Offscreen) {
  const { speaker } = offscreen.workers;
  const speakerStop = speaker.reply;
  speaker.reply = (message) => {
    if (message.type === "ATTRIBUTE_SEGMENT") {
      speaker.emit({
        type: "SPEAKER_ATTRIBUTED",
        requestId: message.requestId,
        sessionId: message.sessionId,
        speakerChanged: false,
        speakerId: "speaker-2",
        speakerLabel: "Kõneleja 2",
        speakerConfidence: 0.7
      });
      return;
    }
    speakerStop?.(message);
  };
  for (const segmenter of offscreen.instances("segmenter")) {
    answerSegmenter(segmenter);
  }
}

function answerSegmenter(segmenter: FakeWorker) {
  segmenter.reply = (message) => {
    if (message.type === "SEGMENT_TEXT") {
      // Words with times make a measured span, the only kind the final pass maps turns onto.
      const words = message.words as Array<{ startMs: number; endMs: number }> | undefined;
      const spans = words?.length ? [{ startMs: words[0].startMs, endMs: words[words.length - 1].endMs }] : undefined;
      segmenter.emit({
        type: "SEGMENTED_RESULT",
        requestId: message.requestId,
        sessionId: message.sessionId,
        seq: message.seq,
        texts: [message.text],
        ...(spans ? { spans } : {})
      });
    }
    if (message.type === "FLUSH") {
      segmenter.emit({ type: "SEGMENTED_RESULT", requestId: message.requestId, sessionId: message.sessionId, seq: message.seq, texts: [] });
    }
  };
}

function answerFlush(asr: FakeWorker) {
  asr.reply = (message) => {
    if (message.type === "FLUSH") {
      asr.emit({ type: "ASR_FLUSHED", sessionId: message.sessionId });
    }
  };
}

async function tabRunning(): Promise<Offscreen> {
  const offscreen = await loadOffscreen();
  expect(await offscreen.command(START)).toEqual({ ok: true });
  answerStop(offscreen);
  answerLines(offscreen);
  offscreen.workers.asr.emit({ type: "MODEL_READY", device: "wasm", modelId: "zipformer", sessionId: offscreen.asrSession() });
  return offscreen;
}

// The tab capture with the microphone added, and the second recognizer's model loaded.
async function bothRunning(): Promise<{ offscreen: Offscreen; micAsr: FakeWorker; micSegmenter: FakeWorker }> {
  const offscreen = await tabRunning();
  expect(await offscreen.command(ADD_MIC)).toEqual({ ok: true });
  const micAsr = offscreen.instances("asr")[1];
  const micSegmenter = offscreen.instances("segmenter")[1];
  answerSegmenter(micSegmenter);
  answerFlush(micAsr);
  micAsr.emit({ type: "MODEL_READY", device: "wasm", modelId: "zipformer", sessionId: offscreen.asrSession() });
  return { offscreen, micAsr, micSegmenter };
}

const lines = (offscreen: Offscreen) =>
  offscreen
    .eventsOf("TRANSCRIBE_TEXT")
    .filter((event) => event.kind === "final")
    .map((event) => `${event.text}:${event.speakerLabel ?? "-"}`);

describe("adding the microphone to a running capture", () => {
  it("gives it its own recognizer and segmenter, and its lines are Mikrofon's", async () => {
    const { offscreen, micAsr, micSegmenter } = await bothRunning();
    const session = offscreen.asrSession();
    expect(micAsr).not.toBe(offscreen.workers.asr);
    expect(micAsr.sent("INIT")[0]?.sessionId).toBe(session);

    // Its frames reach its own recognizer, not the tab's.
    const tabFrames = offscreen.workers.asr.sent("STREAM_AUDIO").length;
    offscreen.feed(frame(), 1);
    expect(micAsr.sent("STREAM_AUDIO")).toHaveLength(1);
    expect(offscreen.workers.asr.sent("STREAM_AUDIO")).toHaveLength(tabFrames);

    micAsr.emit({ type: "ASR_SEGMENT", sessionId: session, text: "Mina räägin mikrofoni.", final: true });
    await offscreen.until(() => lines(offscreen).length === 1);
    expect(lines(offscreen)).toEqual(["Mina räägin mikrofoni.:Mikrofon"]);
    // Straight to its segmenter: the speaker worker never hears the microphone.
    expect(micSegmenter.sent("SEGMENT_TEXT")).toHaveLength(1);
    expect(offscreen.workers.speaker.sent("ATTRIBUTE_SEGMENT")).toHaveLength(0);
  });

  it("keeps each channel's sentences in its own segmenter", async () => {
    const { offscreen, micAsr, micSegmenter } = await bothRunning();
    const session = offscreen.asrSession();
    offscreen.feed(frame(), 0);
    offscreen.workers.asr.emit({ type: "ASR_SEGMENT", sessionId: session, text: "Vahekaart räägib.", final: true });
    micAsr.emit({ type: "ASR_SEGMENT", sessionId: session, text: "Mikrofon vastab.", final: true });
    await offscreen.until(() => lines(offscreen).length === 2);
    expect(offscreen.workers.segmenter.sent("SEGMENT_TEXT").map((message) => message.text)).toEqual(["Vahekaart räägib."]);
    expect(micSegmenter.sent("SEGMENT_TEXT").map((message) => message.text)).toEqual(["Mikrofon vastab."]);
    expect(lines(offscreen).sort()).toEqual(["Mikrofon vastab.:Mikrofon", "Vahekaart räägib.:Kõneleja 2"]);
  });

  it("says which channel each line and each partial came from", async () => {
    const { offscreen, micAsr } = await bothRunning();
    const session = offscreen.asrSession();
    offscreen.feed(frame(), 0);
    offscreen.workers.asr.emit({ type: "ASR_PARTIAL", sessionId: session, text: "vahekaart rää" });
    micAsr.emit({ type: "ASR_PARTIAL", sessionId: session, text: "mikrofon vas" });
    offscreen.workers.asr.emit({ type: "ASR_SEGMENT", sessionId: session, text: "Vahekaart räägib.", final: true });
    micAsr.emit({ type: "ASR_SEGMENT", sessionId: session, text: "Mikrofon vastab.", final: true });
    await offscreen.until(() => lines(offscreen).length === 2);
    const channels = offscreen
      .eventsOf("TRANSCRIBE_TEXT")
      .map((event) => `${event.kind}:${event.text}:${event.channel}`)
      .sort();
    expect(channels).toEqual([
      "final:Mikrofon vastab.:mic",
      "final:Vahekaart räägib.:tab",
      "partial:mikrofon vas:mic",
      "partial:vahekaart rää:tab"
    ]);
  });

  it("drains both channels at Stop, and the final pass relabels only the tab's lines", async () => {
    const { offscreen, micAsr, micSegmenter } = await bothRunning();
    const session = offscreen.asrSession();
    for (let index = 0; index < 12; index += 1) {
      offscreen.feed(frame(), 0);
    }
    offscreen.workers.asr.emit({
      type: "ASR_SEGMENT",
      sessionId: session,
      text: "Vahekaardi rida.",
      final: true,
      words: [{ text: "Vahekaardi", startMs: 100, endMs: 600 }, { text: "rida.", startMs: 700, endMs: 900 }]
    });
    micAsr.emit({
      type: "ASR_SEGMENT",
      sessionId: session,
      text: "Mikrofoni rida.",
      final: true,
      words: [{ text: "Mikrofoni", startMs: 150, endMs: 650 }, { text: "rida.", startMs: 700, endMs: 950 }]
    });
    await offscreen.until(() => lines(offscreen).length === 2);
    const micSeq = offscreen.eventsOf("TRANSCRIBE_TEXT").find((event) => event.text === "Mikrofoni rida.")?.seq;
    const { speaker } = offscreen.workers;
    const answer = speaker.reply;
    speaker.reply = (message) => {
      if (message.type === "FINALIZE_OFFLINE_DIARIZATION") {
        speaker.emit({
          type: "OFFLINE_DIARIZATION_TURNS",
          requestId: message.requestId,
          sessionId: message.sessionId,
          turns: [{ startMs: 0, endMs: 60_000, speakerId: "speaker-3", speakerLabel: "Kõneleja 3" }]
        });
        return;
      }
      answer?.(message);
    };

    expect(await offscreen.command(STOP)).toEqual({ ok: true });
    expect(offscreen.workers.asr.sent("FLUSH")).toHaveLength(1);
    expect(micAsr.sent("FLUSH")).toHaveLength(1);
    expect(offscreen.workers.segmenter.sent("FLUSH")).toHaveLength(1);
    expect(micSegmenter.sent("FLUSH")).toHaveLength(1);
    await offscreen.until(() => offscreen.eventsOf("TRANSCRIBE_RELABEL").length > 0);
    const relabelled = offscreen.eventsOf("TRANSCRIBE_RELABEL").flatMap((event) => event.assignments.map((assignment) => assignment.seq));
    expect(relabelled.length).toBeGreaterThan(0);
    expect(relabelled).not.toContain(micSeq);
    // Both devices let go.
    expect(offscreen.tracks.every((track) => track.stopped)).toBe(true);
  });

  it("mutes the microphone alone, and the monitor mute leaves it be", async () => {
    const { offscreen } = await bothRunning();
    const [tab, mic] = offscreen.tracks;
    await offscreen.command({ target: "offscreen", type: "TRANSCRIBE_OFFSCREEN_SET_MIC_MUTED", muted: true });
    expect(mic.enabled).toBe(false);
    expect(tab.enabled).toBe(true);
  });
});

describe("an add that does not happen", () => {
  it("leaves the tab running when the microphone is refused, and lets it go", async () => {
    const offscreen = await tabRunning();
    offscreen.refuseNextDevice();
    const answer = (await offscreen.command(ADD_MIC)) as { ok: boolean; code?: string };
    expect(answer).toMatchObject({ ok: false, code: "mic-permission" });
    expect(offscreen.tracks).toHaveLength(1);
    expect(offscreen.tracks[0].stopped).toBe(false);
    // The tab goes on as before.
    const before = offscreen.workers.asr.sent("STREAM_AUDIO").length;
    offscreen.feed(frame(), 0);
    expect(offscreen.workers.asr.sent("STREAM_AUDIO")).toHaveLength(before + 1);
    await offscreen.settleEvents();
    expect(offscreen.eventsOf("TRANSCRIBE_OFFSCREEN_STATUS").some((event) => event.status === "Error")).toBe(false);
    // And a second try can still add it.
    expect(await offscreen.command(ADD_MIC)).toEqual({ ok: true });
  });

  it("closes a microphone that opens after Stop has begun, and adds nothing", async () => {
    const offscreen = await tabRunning();
    const release = offscreen.holdNextDevice();
    const adding = offscreen.command(ADD_MIC);
    const stopping = offscreen.command(STOP);
    await new Promise((resolve) => setTimeout(resolve, 20));
    release();
    expect(await adding).toMatchObject({ ok: false });
    expect(await stopping).toEqual({ ok: true });
    expect(offscreen.tracks.every((track) => track.stopped)).toBe(true);
    expect(offscreen.instances("asr")[1]?.sent("STREAM_AUDIO") ?? []).toHaveLength(0);
  });

  it("says the microphone's model is loading until its recognizer is ready", async () => {
    const offscreen = await tabRunning();
    expect(await offscreen.command(ADD_MIC)).toEqual({ ok: true });
    const loading = () =>
      offscreen.eventsOf("TRANSCRIBE_OFFSCREEN_STATUS").at(-1)?.detailParts?.some((part) => part.kind === "mic-loading") ?? false;
    expect(loading()).toBe(true);
    offscreen.instances("asr")[1].emit({ type: "MODEL_READY", device: "wasm", modelId: "zipformer", sessionId: offscreen.asrSession() });
    await offscreen.until(() => !loading());
    // Never said for the tab's own recognizer.
    expect(offscreen.eventsOf("TRANSCRIBE_OFFSCREEN_STATUS").at(-1)?.status).toBe("Listening");
  });

  it("answers an add cancelled while the device opens at once, and closes the device when it opens", async () => {
    // A headset switching profiles can keep the device from opening for seconds; Stop must
    // not wait for it.
    const offscreen = await tabRunning();
    const release = offscreen.holdNextDevice();
    const adding = offscreen.command(ADD_MIC);
    await new Promise((resolve) => setTimeout(resolve, 10));
    expect(await offscreen.command(CANCEL_MIC)).toEqual({ ok: true });
    expect(await adding).toMatchObject({ ok: false });

    release();
    await offscreen.until(() => offscreen.tracks.length === 2 && offscreen.tracks[1].stopped);
    // The tab goes on, and the microphone never reached a recognizer.
    expect(offscreen.tracks[0].stopped).toBe(false);
    expect(offscreen.instances("asr")[1]?.sent("STREAM_AUDIO") ?? []).toHaveLength(0);
  });

  it("does nothing for a capture that is not the running one, or when the microphone is already in", async () => {
    const offscreen = await tabRunning();
    expect(await offscreen.command({ ...ADD_MIC, captureId: "capture-old" } as OffscreenCommand)).toMatchObject({ ok: false });
    expect(offscreen.tracks).toHaveLength(1);
    expect(await offscreen.command(ADD_MIC)).toEqual({ ok: true });
    expect(await offscreen.command(ADD_MIC)).toMatchObject({ ok: false });
    expect(offscreen.tracks).toHaveLength(2);
  });
});

describe("switching the microphone off mid-capture", () => {
  // The microphone's recognizer still holds a sentence when it is told to finish.
  function holdLastSentence(micAsr: FakeWorker, text: string) {
    micAsr.reply = (message) => {
      if (message.type === "FLUSH") {
        micAsr.emit({ type: "ASR_SEGMENT", sessionId: message.sessionId, text, final: true });
        micAsr.emit({ type: "ASR_FLUSHED", sessionId: message.sessionId });
      }
    };
  }

  it("finishes its last sentence, lets the device go, and the tab goes on", async () => {
    const { offscreen, micAsr } = await bothRunning();
    holdLastSentence(micAsr, "Viimane lause mikrofoni.");
    expect(await offscreen.command(REMOVE_MIC)).toEqual({ ok: true });
    await offscreen.until(() => lines(offscreen).includes("Viimane lause mikrofoni.:Mikrofon"));
    const [tab, mic] = offscreen.tracks;
    expect(mic.stopped).toBe(true);
    expect(tab.stopped).toBe(false);

    // The tab keeps its recognizer and its frames; at Stop only it is drained.
    const before = offscreen.workers.asr.sent("STREAM_AUDIO").length;
    offscreen.feed(frame(), 0);
    expect(offscreen.workers.asr.sent("STREAM_AUDIO")).toHaveLength(before + 1);
    expect(await offscreen.command(STOP)).toEqual({ ok: true });
    expect(offscreen.workers.asr.sent("FLUSH")).toHaveLength(1);
    expect(micAsr.sent("FLUSH")).toHaveLength(1);
  });

  it("can be switched on again, on the same warm workers", async () => {
    const { offscreen, micAsr } = await bothRunning();
    holdLastSentence(micAsr, "Esimene kord.");
    expect(await offscreen.command(REMOVE_MIC)).toEqual({ ok: true });
    expect(await offscreen.command(ADD_MIC)).toEqual({ ok: true });
    expect(offscreen.instances("asr")).toHaveLength(2);
    expect(offscreen.tracks).toHaveLength(3);
    expect(offscreen.tracks[2].stopped).toBe(false);
  });

  it("refuses when there is no microphone in the capture", async () => {
    const offscreen = await tabRunning();
    expect(await offscreen.command(REMOVE_MIC)).toMatchObject({ ok: false });
    expect(offscreen.tracks[0].stopped).toBe(false);
  });

  it("lets a Stop pressed meanwhile wait for it, and drains the microphone once", async () => {
    const { offscreen, micAsr } = await bothRunning();
    holdLastSentence(micAsr, "Kohe lõpp.");
    const removing = offscreen.command(REMOVE_MIC);
    const stopping = offscreen.command(STOP);
    expect(await removing).toEqual({ ok: true });
    expect(await stopping).toEqual({ ok: true });
    expect(micAsr.sent("FLUSH")).toHaveLength(1);
    expect(offscreen.tracks.every((track) => track.stopped)).toBe(true);
    expect(lines(offscreen)).toContain("Kohe lõpp.:Mikrofon");
  });
});

describe("a microphone that goes away by itself", () => {
  it("leaves the capture running, and says only the microphone ended", async () => {
    const { offscreen, micAsr } = await bothRunning();
    const [tab, mic] = offscreen.tracks;
    mic.end();
    await offscreen.until(() => offscreen.eventsOf("TRANSCRIBE_MIC_ENDED").length > 0);
    expect(offscreen.eventsOf("TRANSCRIBE_MIC_ENDED")[0]).toMatchObject({ tabId: 7, captureId: "capture-7", error: "Mikrofon lülitus välja või eemaldati." });
    expect(offscreen.eventsOf("TRANSCRIBE_CAPTURE_ENDED")).toEqual([]);
    expect(tab.stopped).toBe(false);
    // Taken out like a switch-off: at Stop only the tab is drained.
    await offscreen.until(() => micAsr.sent("FLUSH").length === 1);
    expect(await offscreen.command(STOP)).toEqual({ ok: true });
    expect(micAsr.sent("FLUSH")).toHaveLength(1);
  });
});
