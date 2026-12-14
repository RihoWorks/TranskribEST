// @vitest-environment jsdom
// How a capture's audio and the workers' answers become transcript events, written
// before the offscreen document is reorganised, to hold it to what it does now.
import { afterEach, describe, expect, it, vi } from "vitest";
import type { OffscreenCommand } from "../types/messages/control";
import { answerStop, loadOffscreen, type Offscreen } from "./offscreen-fixture";

afterEach(() => {
  vi.unstubAllGlobals();
});

const start = (source: "tab" | "mic" = "mic"): Extract<OffscreenCommand, { type: "TRANSCRIBE_OFFSCREEN_START" }> => ({
  target: "offscreen",
  type: "TRANSCRIBE_OFFSCREEN_START",
  source,
  ...(source === "tab" ? { streamId: "stream-7" } : {}),
  tabId: 7,
  captureId: "capture-7",
  speakerCount: 0,
  monitorMuted: false
});
const STOP: OffscreenCommand = { target: "offscreen", type: "TRANSCRIBE_OFFSCREEN_STOP" };

// A 48 kHz frame of a quiet tone: loud enough to count as sound, the size the worklet sends.
const frame = (amplitude = 0.1) => Float32Array.from({ length: 4096 }, (_, index) => amplitude * Math.sin(index / 5));

// The speaker worker names every segment Kõneleja 2; the segmenter makes each one line.
function answerLines(offscreen: Offscreen) {
  const { speaker, segmenter } = offscreen.workers;
  const speakerStop = speaker.reply;
  speaker.reply = (message) => {
    if (message.type === "ATTRIBUTE_SEGMENT") {
      speaker.emit({
        type: "SPEAKER_ATTRIBUTED",
        requestId: message.requestId,
        sessionId: message.sessionId,
        speakerChanged: false,
        previousSpeaker: { speakerId: "speaker-2", speakerLabel: "Kõneleja 2", speakerConfidence: 0.7 },
        speakerId: "speaker-2",
        speakerLabel: "Kõneleja 2",
        speakerConfidence: 0.7
      });
      return;
    }
    speakerStop?.(message);
  };
  const segmenterStop = segmenter.reply;
  segmenter.reply = (message) => {
    if (message.type === "REPAIR_LINE_BOUNDARIES") {
      segmenter.emit({
        type: "LINE_BOUNDARIES_REPAIRED",
        requestId: message.requestId,
        sessionId: message.sessionId,
        examined: 0,
        joins: []
      });
      return;
    }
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
      return;
    }
    segmenterStop?.(message);
  };
}

async function running(source: "tab" | "mic" = "mic") {
  const offscreen = await loadOffscreen();
  expect(await offscreen.command(start(source))).toEqual({ ok: true });
  answerStop(offscreen);
  answerLines(offscreen);
  offscreen.workers.asr.emit({ type: "MODEL_READY", device: "wasm", modelId: "zipformer", sessionId: offscreen.asrSession() });
  return offscreen;
}

const lines = (offscreen: Offscreen) =>
  offscreen.eventsOf("TRANSCRIBE_TEXT").map((event) => `${event.kind}:${event.text}:${event.speakerLabel ?? "-"}`);

describe("from audio to transcript", () => {
  it("makes a finished ASR segment a line, with the speaker the speaker worker gave it", async () => {
    const offscreen = await running();
    offscreen.feed(frame());
    offscreen.workers.asr.emit({ type: "ASR_PARTIAL", sessionId: offscreen.asrSession(), text: "tere tu" });
    offscreen.workers.asr.emit({ type: "ASR_SEGMENT", sessionId: offscreen.asrSession(), text: "Tere tulemast.", final: true });
    // Transcript events go out one at a time, after the current task.
    await offscreen.until(() => lines(offscreen).length === 2);
    // A partial carries no speaker yet; the finished line does.
    expect(lines(offscreen)).toEqual(["partial:tere tu:-", "final:Tere tulemast.:Kõneleja 2"]);
    expect(offscreen.eventsOf("TRANSCRIBE_TEXT").every((event) => event.tabId === 7)).toBe(true);
    // Sequence numbers only ever grow: the background drops what is not newer.
    const seqs = offscreen.eventsOf("TRANSCRIBE_TEXT").map((event) => event.seq);
    expect(seqs).toEqual([...seqs].sort((a, b) => a - b));
  });

  it("holds the audio that arrives while the model loads, and hands it over in order", async () => {
    const offscreen = await loadOffscreen();
    await offscreen.command(start());
    offscreen.feed(frame());
    offscreen.feed(frame());
    const { asr } = offscreen.workers;
    expect(asr.sent("STREAM_AUDIO")).toHaveLength(0);
    asr.emit({ type: "MODEL_READY", device: "wasm", modelId: "zipformer", sessionId: offscreen.asrSession() });
    const frames = asr.sent("STREAM_AUDIO");
    expect(frames).toHaveLength(2);
    expect((frames[1].frameStartMs as number) > (frames[0].frameStartMs as number)).toBe(true);
    offscreen.feed(frame());
    expect(asr.sent("STREAM_AUDIO")).toHaveLength(3);
  });

  it("ignores what the ASR says for a capture that is no longer running", async () => {
    const offscreen = await running();
    offscreen.workers.asr.emit({ type: "ASR_SEGMENT", sessionId: offscreen.asrSession() - 1, text: "Vana jutt.", final: true });
    offscreen.workers.asr.emit({ type: "ASR_PARTIAL", sessionId: offscreen.asrSession() - 1, text: "vana" });
    await new Promise((resolve) => setTimeout(resolve, 50));
    expect(lines(offscreen)).toEqual([]);
  });

  it("times a line on the audio clock, not the wall clock", async () => {
    const offscreen = await running();
    // Twelve frames at 48 kHz are 1.024 s of audio, however fast they arrive.
    for (let index = 0; index < 12; index += 1) {
      offscreen.feed(frame());
    }
    offscreen.workers.asr.emit({ type: "ASR_SEGMENT", sessionId: offscreen.asrSession(), text: "Üks sekund.", final: true });
    await offscreen.until(() => lines(offscreen).length === 1);
    expect(offscreen.eventsOf("TRANSCRIBE_TEXT")[0].atMs).toBeCloseTo(1024, 0);
  });

  it.each(["timed", "idle"] as const)("attributes %s replayed text to its earlier audio after an empty endpoint", async (kind) => {
    const offscreen = await running("tab");
    const { asr, speaker, segmenter } = offscreen.workers;
    const sessionId = offscreen.asrSession();
    const original = new Float32Array(4096).fill(0.125);
    const later = new Float32Array(4096).fill(-0.25);
    const frameMs = (4096 / 48_000) * 1000;
    for (let i = 0; i < 28; i += 1) {
      offscreen.feed(original);
    }
    asr.emit({ type: "ASR_SEGMENT", sessionId, text: "", final: true });
    expect(speaker.sent("ATTRIBUTE_SEGMENT")).toHaveLength(1);
    for (let i = 0; i < 8; i += 1) {
      offscreen.feed(later);
    }
    // The full replay contains both voices; the timed words only belong to the first.
    const replaySpan = { startMs: 0, endMs: 36 * frameMs };
    asr.emit({
      type: "ASR_SEGMENT", sessionId, text: "Taastatud.", final: true,
      ...(kind === "timed"
        ? { replaySpan, words: [{ text: "Taastatud.", startMs: 5 * frameMs, endMs: 27 * frameMs }] }
        : { replaySpan: { ...replaySpan, endMs: 28 * frameMs }, flushSource: "idle" })
    });
    await offscreen.until(() => speaker.sent("ATTRIBUTE_SEGMENT").length === 2);
    const recovered = speaker.sent("ATTRIBUTE_SEGMENT")[1].audio as Float32Array;
    expect(recovered.length).toBe((kind === "timed" ? 22 : 28) * 4096);
    expect(recovered.every((sample) => sample === 0.125)).toBe(true);
    await offscreen.until(() => segmenter.sent("SEGMENT_TEXT").some((message) => message.text === "Taastatud."));
    expect(segmenter.sent("SEGMENT_TEXT").find((message) => message.text === "Taastatud.")?.drain).toBe(kind === "idle" ? true : undefined);

    asr.emit({ type: "ASR_SEGMENT", sessionId, text: "Järgmine.", final: true });
    await offscreen.until(() => speaker.sent("ATTRIBUTE_SEGMENT").length === 3);
    const next = speaker.sent("ATTRIBUTE_SEGMENT")[2].audio as Float32Array;
    expect(next.length).toBe(8 * 4096);
    expect(next.every((sample) => sample === -0.25)).toBe(true);
    await offscreen.command(STOP);
  });
});

describe("Stop", () => {
  it("flushes what the segmenter still held into the transcript before it answers", async () => {
    const offscreen = await running();
    const { segmenter } = offscreen.workers;
    const segment = segmenter.reply;
    segmenter.reply = (message) => {
      if (message.type === "FLUSH") {
        segmenter.emit({ type: "SEGMENTED_RESULT", requestId: message.requestId, sessionId: message.sessionId, seq: message.seq, texts: ["Viimane lause."] });
        return;
      }
      segment?.(message);
    };
    let answered = false;
    const stopping = offscreen.command(STOP).then(() => (answered = true));
    await stopping;
    await offscreen.until(() => lines(offscreen).length > 0);
    expect(lines(offscreen)).toEqual(["final:Viimane lause.:Kõneleja 1"]);
    expect(answered).toBe(true);
  });

  it("relabels the transcript from the final pass's turns, and can do it again with a new count", async () => {
    const offscreen = await running();
    for (let index = 0; index < 12; index += 1) {
      offscreen.feed(frame());
    }
    offscreen.workers.asr.emit({
      type: "ASR_SEGMENT",
      sessionId: offscreen.asrSession(),
      text: "Rida mida sildistada.",
      final: true,
      words: [
        { text: "Rida", startMs: 100, endMs: 400 },
        { text: "sildistada.", startMs: 500, endMs: 1000 }
      ]
    });
    await offscreen.until(() => lines(offscreen).length === 1);
    const { speaker } = offscreen.workers;
    const answer = speaker.reply;
    const turns = (label: string) => [{ startMs: 0, endMs: 60_000, speakerId: `speaker-${label}`, speakerLabel: `Kõneleja ${label}` }];
    let label = "3";
    speaker.reply = (message) => {
      if (message.type === "FINALIZE_OFFLINE_DIARIZATION") {
        speaker.emit({ type: "OFFLINE_DIARIZATION_TURNS", requestId: message.requestId, sessionId: message.sessionId, turns: turns(label) });
        return;
      }
      answer?.(message);
    };

    await offscreen.command(STOP);
    await offscreen.until(() => offscreen.eventsOf("TRANSCRIBE_RELABEL").length === 1);
    const [relabel] = offscreen.eventsOf("TRANSCRIBE_RELABEL");
    expect(relabel.tabId).toBe(7);
    expect(relabel.assignments).toEqual([expect.objectContaining({ speakerLabel: "Kõneleja 3" })]);

    label = "4";
    await offscreen.command({ target: "offscreen", type: "TRANSCRIBE_OFFSCREEN_RECLUSTER", speakerCount: 2 });
    expect(speaker.sent("SET_SPEAKER_COUNT").at(-1)?.speakerCount).toBe(2);
    await offscreen.until(() => offscreen.eventsOf("TRANSCRIBE_RELABEL").length === 2);
    expect(offscreen.eventsOf("TRANSCRIBE_RELABEL").at(-1)?.assignments).toEqual([expect.objectContaining({ speakerLabel: "Kõneleja 4" })]);
  });
});

describe("the microphone", () => {
  it("reports its level while it listens, and its mute silences the device itself", async () => {
    const offscreen = await running("mic");
    offscreen.feed(frame(0.3));
    const [level] = offscreen.eventsOf("TRANSCRIBE_MIC_LEVEL");
    expect(level.tabId).toBe(7);
    expect(level.level).toBeGreaterThan(0);

    await offscreen.command({ target: "offscreen", type: "TRANSCRIBE_OFFSCREEN_SET_MIC_MUTED", muted: true });
    expect(offscreen.tracks[0].enabled).toBe(false);
  });

  it("says so when the device goes away mid-capture", async () => {
    const offscreen = await running("mic");
    offscreen.tracks[0].end();
    await offscreen.until(() => offscreen.eventsOf("TRANSCRIBE_CAPTURE_ENDED").length > 0);
    expect(offscreen.eventsOf("TRANSCRIBE_CAPTURE_ENDED")[0]).toMatchObject({ tabId: 7, error: "Mikrofon lülitus välja või eemaldati." });
  });
});

describe("tab audio", () => {
  it("reports no microphone level, and refuses to start without a stream id", async () => {
    const offscreen = await running("tab");
    offscreen.feed(frame(0.3));
    expect(offscreen.eventsOf("TRANSCRIBE_MIC_LEVEL")).toEqual([]);

    const fresh = await loadOffscreen();
    const answer = await fresh.command({ ...start("tab"), streamId: undefined } as OffscreenCommand);
    expect(answer).toMatchObject({ ok: false, error: "Vahekaardi heli hõive id puudub." });
  });
});

describe("the capture id", () => {
  it("is on every event about the capture, the final pass's included", async () => {
    const offscreen = await running();
    offscreen.feed(frame());
    offscreen.workers.asr.emit({ type: "ASR_SEGMENT", sessionId: offscreen.asrSession(), text: "Tere.", final: true });
    await offscreen.until(() => lines(offscreen).length === 1);
    await offscreen.command(STOP);
    await offscreen.settleEvents();
    const scoped = offscreen.events.filter((event) => "tabId" in event);
    expect(scoped.length).toBeGreaterThan(1);
    expect(scoped.every((event) => "captureId" in event && event.captureId === "capture-7")).toBe(true);
  });
});

describe("diarization", () => {
  // Two word-timed lines, so the final pass has something to map and the boundary pass
  // something to join.
  async function twoLines(offscreen: Offscreen) {
    for (let index = 0; index < 24; index += 1) {
      offscreen.feed(frame());
    }
    const session = offscreen.asrSession();
    offscreen.workers.asr.emit({
      type: "ASR_SEGMENT",
      sessionId: session,
      text: "andmebaa",
      final: true,
      words: [{ text: "andmebaa", startMs: 100, endMs: 600 }]
    });
    offscreen.workers.asr.emit({
      type: "ASR_SEGMENT",
      sessionId: session,
      text: "sid on olulised.",
      final: true,
      words: [
        { text: "sid", startMs: 700, endMs: 900 },
        { text: "olulised.", startMs: 1000, endMs: 1800 }
      ]
    });
    await offscreen.until(() => lines(offscreen).length === 2);
  }

  it("reports the final pass's progress and voice links, and joins a word split across lines", async () => {
    const offscreen = await running();
    await twoLines(offscreen);
    const { speaker, segmenter } = offscreen.workers;
    const answerSpeaker = speaker.reply;
    speaker.reply = (message) => {
      if (message.type === "FINALIZE_OFFLINE_DIARIZATION") {
        const { requestId, sessionId } = message;
        speaker.emit({ type: "DIARIZATION_PROGRESS", requestId, sessionId, phase: "cluster", fraction: 0.5, segments: 12 });
        speaker.emit({ type: "SPEAKER_PROFILE_MAP", sessionId, entries: [{ speakerId: "speaker-2", profileIds: ["p-1"] }] });
        speaker.emit({
          type: "OFFLINE_DIARIZATION_TURNS",
          requestId,
          sessionId,
          turns: [{ startMs: 0, endMs: 60_000, speakerId: "speaker-2", speakerLabel: "Kõneleja 2" }]
        });
        return;
      }
      answerSpeaker?.(message);
    };
    const answerSegmenter = segmenter.reply;
    segmenter.reply = (message) => {
      if (message.type === "REPAIR_LINE_BOUNDARIES") {
        const [first, second] = message.lines as Array<{ seq: number }>;
        segmenter.emit({
          type: "LINE_BOUNDARIES_REPAIRED",
          requestId: message.requestId,
          sessionId: message.sessionId,
          examined: 1,
          joins: [{ firstSeq: first.seq, secondSeq: second.seq, first: "andmebaa", second: "sid", joined: "andmebaasid" }]
        });
        return;
      }
      answerSegmenter?.(message);
    };

    await offscreen.command(STOP);
    await offscreen.until(() => offscreen.eventsOf("TRANSCRIBE_RETEXT").length === 1);
    const progress = offscreen.eventsOf("TRANSCRIBE_DIARIZATION_PROGRESS");
    expect(progress.map((event) => [event.fraction, event.done ?? false])).toEqual([
      [0.5, false],
      [1, true]
    ]);
    expect(offscreen.eventsOf("TRANSCRIBE_PROFILE_MAP")[0].entries).toEqual([{ speakerId: "speaker-2", profileIds: ["p-1"] }]);
    expect(offscreen.eventsOf("TRANSCRIBE_RELABEL")[0].assignments).toHaveLength(2);
    expect(offscreen.eventsOf("TRANSCRIBE_RETEXT")[0]).toMatchObject({ examined: 1, joins: [expect.objectContaining({ joined: "andmebaasid" })] });
  });

  it("says it is working out speakers while a rolling pass runs, and stops saying so after", async () => {
    const offscreen = await running();
    const { speaker } = offscreen.workers;
    const held: Array<{ requestId: unknown; sessionId: unknown }> = [];
    const answerSpeaker = speaker.reply;
    speaker.reply = (message) => {
      if (message.type === "FINALIZE_OFFLINE_DIARIZATION") {
        held.push({ requestId: message.requestId, sessionId: message.sessionId });
        return;
      }
      answerSpeaker?.(message);
    };
    // Five seconds of audio fills the first rolling window.
    for (let index = 0; index < 60; index += 1) {
      offscreen.feed(frame());
    }
    await offscreen.until(() => held.length === 1);
    const notes = () =>
      offscreen.eventsOf("TRANSCRIBE_OFFSCREEN_STATUS").map((event) => (event.detailParts ?? []).map((part) => part.text).join(" · "));
    expect(notes().at(-1)).toContain("tuvastan kõnelejaid");

    speaker.emit({ type: "OFFLINE_DIARIZATION_TURNS", ...held[0], turns: [] });
    await offscreen.until(() => !(notes().at(-1) ?? "").includes("tuvastan kõnelejaid"));
  });
});

describe("a second capture in the same document", () => {
  it("numbers its lines on from the first's, so a relabel can never name the first's lines", async () => {
    const offscreen = await running();
    offscreen.workers.asr.emit({ type: "ASR_SEGMENT", sessionId: offscreen.asrSession(), text: "Esimene hõive.", final: true });
    await offscreen.until(() => lines(offscreen).length === 1);
    await offscreen.command(STOP);

    await offscreen.command({ ...start(), captureId: "capture-8" });
    offscreen.workers.asr.emit({ type: "MODEL_READY", device: "wasm", modelId: "zipformer", sessionId: offscreen.asrSession() });
    offscreen.workers.asr.emit({ type: "ASR_SEGMENT", sessionId: offscreen.asrSession(), text: "Teine hõive.", final: true });
    await offscreen.until(() => lines(offscreen).length === 2);

    const [first, second] = offscreen.eventsOf("TRANSCRIBE_TEXT").filter((event) => event.kind === "final");
    expect(first.captureId).toBe("capture-7");
    expect(second.captureId).toBe("capture-8");
    expect(second.seq).toBeGreaterThan(first.seq);
  });

  it("neither saves the first capture's voices late nor shows its backlog", async () => {
    const offscreen = await running();
    const firstSession = offscreen.asrSession();
    await offscreen.command(STOP);
    await offscreen.command({ ...start(), captureId: "capture-8" });
    const { speaker } = offscreen.workers;
    // A final pass that timed out, answering after the next capture began.
    speaker.emit({ type: "SPEAKER_PROFILES_UPDATED", sessionId: firstSession, profiles: [] });
    speaker.emit({ type: "CHECKPOINT_STATE", sessionId: firstSession, pending: 40 });
    await offscreen.settleEvents();
    expect(offscreen.events.some((event) => (event as { type: string }).type === "TRANSCRIBE_SAVE_VOICES")).toBe(false);
    const statuses = offscreen.eventsOf("TRANSCRIBE_OFFSCREEN_STATUS").filter((event) => event.captureId === "capture-8");
    expect(statuses.some((event) => event.detail?.includes("klasterdamata"))).toBe(false);

    // The same from this capture is taken.
    speaker.emit({ type: "SPEAKER_PROFILES_UPDATED", sessionId: offscreen.asrSession(), profiles: [] });
    await offscreen.settleEvents();
    expect(offscreen.events.some((event) => (event as { type: string }).type === "TRANSCRIBE_SAVE_VOICES")).toBe(true);
  });

  it("does not hear what the workers say about the first capture", async () => {
    const offscreen = await running();
    const firstSession = offscreen.asrSession();
    await offscreen.command(STOP);
    await offscreen.command({ ...start(), captureId: "capture-8" });
    offscreen.workers.asr.emit({ type: "ASR_SEGMENT", sessionId: firstSession, text: "Vana hõive.", final: true });
    offscreen.workers.asr.emit({ type: "ASR_PARTIAL", sessionId: firstSession, text: "vana" });
    await offscreen.settleEvents();
    expect(lines(offscreen)).toEqual([]);
  });
});
