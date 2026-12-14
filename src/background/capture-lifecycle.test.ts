// The service worker's side of a capture: what it asks of the offscreen document, what it
// tells the panel, and in which order. Written before the capture code is reorganised,
// to hold it to what it does now.
import { afterEach, describe, expect, it, vi } from "vitest";
import type { RuntimeEvent } from "../types/messages/overlay";
import { loadBackground, statusOf, type FakeTab } from "./background-fixture";

afterEach(() => {
  vi.unstubAllGlobals();
});

const START = { target: "background", type: "TRANSCRIBE_START" } as const;
const STOP = { target: "background", type: "TRANSCRIBE_STOP" } as const;
const STATUS = { target: "background", type: "TRANSCRIBE_GET_STATUS" } as const;

const TWO_TABS: FakeTab[] = [
  { id: 1, url: "https://example.test/loeng", windowId: 1, index: 0, active: true },
  { id: 2, url: "https://example.test/teine", windowId: 1, index: 1 }
];

function line(captureId: string, tabId: number, seq: number, text: string, kind: "final" | "partial" = "final"): RuntimeEvent {
  return {
    target: "background",
    type: "TRANSCRIBE_TEXT",
    tabId,
    captureId,
    seq,
    kind,
    channel: "tab",
    text,
    atMs: seq * 1000,
    speakerId: "speaker-1",
    speakerLabel: "Kõneleja 1",
    speakerConfidence: 0.8
  };
}

// A line from the microphone added to the capture: its own channel, its own live line.
function micLine(captureId: string, tabId: number, seq: number, text: string, kind: "final" | "partial" = "final"): RuntimeEvent {
  return {
    ...line(captureId, tabId, seq, text, kind),
    channel: "mic",
    speakerId: "microphone",
    speakerLabel: "Mikrofon",
    speakerConfidence: 0
  } as RuntimeEvent;
}

const texts = (messages: ReturnType<Awaited<ReturnType<typeof loadBackground>>["overlay"]>) =>
  messages.flatMap((message) => (message.type === "TRANSCRIBE_OVERLAY_TEXT" ? [`${message.area}:${message.text}`] : []));

describe("starting and stopping", () => {
  it("starts a tab capture with that tab's stream, and stops it", async () => {
    const background = await loadBackground();
    const started = await background.command(START, 1);
    expect(started).toMatchObject({ ok: true, status: "Loading model", source: "tab" });
    expect(background.offscreen[0]).toMatchObject({
      type: "TRANSCRIBE_OFFSCREEN_START",
      source: "tab",
      streamId: "stream-1",
      tabId: 1,
      speakerCount: 0,
      monitorMuted: false
    });
    expect(background.overlay(1).map((message) => message.type)).toContain("TRANSCRIBE_OVERLAY_SHOW");
    expect(background.overlay(1)).toContainEqual({
      target: "content",
      type: "TRANSCRIBE_OVERLAY_CAPTURE_STARTED",
      captureId: expect.any(String)
    });
    expect((await background.command(STATUS, 1)).captureId).toBe(background.captureId());

    const stopped = await background.command(STOP, 1);
    expect(stopped).toMatchObject({ ok: true, status: "Idle" });
    // Still the finished capture's until the next Start: its last lines may yet arrive.
    expect((await background.command(STATUS, 1)).captureId).toBe(background.captureId());
    expect(background.offscreenTypes()).toEqual(["START", "STOP"]);
    expect(statusOf(background.overlay(1)).at(-1)?.status).toBe("Idle");
  });

  it("starts the microphone without a stream id, with the microphone's own count", async () => {
    const background = await loadBackground();
    await background.command({ target: "background", type: "TRANSCRIBE_SET_SOURCE", source: "mic" }, 1);
    await background.command({ target: "background", type: "TRANSCRIBE_SET_SPEAKER_COUNT", speakerCount: 1 }, 1);
    await background.command(START, 1);
    const start = background.offscreen.find((command) => command.type === "TRANSCRIBE_OFFSCREEN_START");
    expect(start).toMatchObject({ source: "mic", speakerCount: 1 });
    expect(start).not.toHaveProperty("streamId");
    expect((await background.command(STATUS, 1)).lastSource).toBe("mic");
  });

  it("has the new capture's source settled before the panel is injected for it", async () => {
    // The panel injected at Start learns what it records from its first status answer.
    const background = await loadBackground();
    await background.command(START, 1);
    await background.command(STOP, 1);
    await background.command({ target: "background", type: "TRANSCRIBE_SET_SOURCE", source: "mic" }, 1);
    await background.command(START, 1);
    expect(background.injections.at(-1)?.state.lastCaptureSource).toBe("mic");
  });

  it("opens the permission window when the microphone is refused, and reports the error", async () => {
    const background = await loadBackground();
    background.answer = (command) =>
      command.type === "TRANSCRIBE_OFFSCREEN_START" ? { ok: false, error: "Mikrofoni kasutamiseks on vaja sinu luba.", code: "mic-permission" } : { ok: true };
    await background.command({ target: "background", type: "TRANSCRIBE_SET_SOURCE", source: "mic" }, 1);
    const answer = await background.command(START, 1);
    expect(answer).toMatchObject({ ok: false, status: "Error", detail: "Mikrofoni kasutamiseks on vaja sinu luba." });
    expect(background.windowsCreated).toEqual([expect.objectContaining({ url: expect.stringContaining("permission/microphone.html"), type: "popup" })]);
  });

  it("does not stop a Start half way: a Stop waits for it", async () => {
    const background = await loadBackground();
    background.hold.add("TRANSCRIBE_OFFSCREEN_START");
    const starting = background.command(START, 1);
    await background.until(() => background.held.length === 1);
    const stopping = background.command(STOP, 1);
    await background.settle();
    expect(background.offscreenTypes()).toEqual(["START"]);

    background.held[0].release();
    await starting;
    expect(await stopping).toMatchObject({ status: "Idle" });
    expect(background.offscreenTypes()).toEqual(["START", "STOP"]);
  });

  it("runs a second Start after the first has finished, stopping the first", async () => {
    const background = await loadBackground();
    background.hold.add("TRANSCRIBE_OFFSCREEN_START");
    const first = background.command(START, 1);
    await background.until(() => background.held.length === 1);
    const second = background.command(START, 1);
    await background.settle();
    expect(background.offscreenTypes()).toEqual(["START"]);

    background.held[0].release();
    await background.until(() => background.held.length === 2);
    expect(background.offscreenTypes()).toEqual(["START", "STOP", "START"]);
    background.held[1].release();
    await Promise.all([first, second]);
  });
});

describe("routing the transcript", () => {
  it("passes each line to the capturing tab once, in order, and drops what is not newer", async () => {
    const background = await loadBackground(TWO_TABS);
    await background.command(START, 1);
    await background.event(line(background.captureId(), 1, 1, "Esimene lause."));
    await background.event(line(background.captureId(), 1, 2, "Teine", "partial"));
    await background.event(line(background.captureId(), 1, 1, "Esimene lause uuesti."));
    await background.event(line(background.captureId(), 2, 3, "Vale vahekaart."));
    await background.event(line(background.captureId(), 1, 3, "Kolmas lause."));
    expect(texts(background.overlay(1))).toEqual(["final:Esimene lause.", "live:Teine", "final:Kolmas lause."]);
    expect(texts(background.overlay(2))).toEqual([]);
  });

  it("passes on which channel a line came from, the two channels' partials each", async () => {
    const background = await loadBackground();
    await background.command(START, 1);
    const id = background.captureId();
    await background.event(line(id, 1, 1, "vahekaart", "partial"));
    await background.event(micLine(id, 1, 2, "mikrofon", "partial"));
    await background.event(micLine(id, 1, 3, "Mikrofon vastab."));
    const channels = background
      .overlay(1)
      .flatMap((message) => (message.type === "TRANSCRIBE_OVERLAY_TEXT" ? [`${message.area}:${message.text}:${message.channel}`] : []));
    expect(channels).toEqual(["live:vahekaart:tab", "live:mikrofon:mic", "final:Mikrofon vastab.:mic"]);
  });

  it("passes the Stop pass's relabelling on to the panel", async () => {
    const background = await loadBackground();
    await background.command(START, 1);
    await background.command(STOP, 1);
    await background.event({
      target: "background",
      type: "TRANSCRIBE_RELABEL",
      tabId: 1,
      captureId: background.captureId(),
      assignments: [{ seq: 1, speakerId: "speaker-2", speakerLabel: "Kõneleja 2", speakerConfidence: 0.9 }]
    } as RuntimeEvent);
    expect(background.overlay(1).map((message) => message.type)).toContain("TRANSCRIBE_OVERLAY_RELABEL");
  });

  it("parks and returns each tab's transcript by the sender, not the message", async () => {
    const background = await loadBackground(TWO_TABS);
    const snapshot = { lines: [{ ts: "00:01", text: "Tab kaks" }], labels: [], custom: [] };
    await background.command({ target: "background", type: "TRANSCRIBE_SAVE_TRANSCRIPT", snapshot } as never, 2);
    expect(await background.command({ target: "background", type: "TRANSCRIBE_LOAD_TRANSCRIPT" }, 2)).toEqual(snapshot);
    expect(await background.command({ target: "background", type: "TRANSCRIBE_LOAD_TRANSCRIPT" }, 1)).toBeUndefined();
  });
});

describe("who may do what", () => {
  it("shows another tab the capture as running elsewhere, and lets it neither start nor stop", async () => {
    const background = await loadBackground(TWO_TABS);
    await background.command(START, 1);

    const elsewhere = await background.command(STATUS, 2);
    expect(elsewhere).toMatchObject({ status: "Idle", capturingElsewhere: true });
    expect(await background.command(START, 2)).toMatchObject({ ok: false });
    expect(await background.command(STOP, 2)).toMatchObject({ ok: false });
    expect(await background.command({ target: "background", type: "TRANSCRIBE_SET_MIC_MUTED", muted: true }, 2)).toMatchObject({ ok: false });
    expect(background.offscreenTypes()).toEqual(["START"]);

    // The popup belongs to no tab and may stop it.
    expect(await background.command(STOP)).toMatchObject({ ok: true, status: "Idle" });
  });

  it("leaves the settings of the next recording alone while one runs", async () => {
    const background = await loadBackground();
    await background.command(START, 1);
    await background.command({ target: "background", type: "TRANSCRIBE_SET_SOURCE", source: "mic" }, 1);
    await background.command({ target: "background", type: "TRANSCRIBE_SET_SPEAKER_COUNT", speakerCount: 3 }, 1);
    expect(await background.command(STATUS, 1)).toMatchObject({ source: "tab", speakerCount: 0 });
  });
});

describe("a capture that ends by itself", () => {
  it("reports the offscreen document's reason and goes to Error", async () => {
    const background = await loadBackground();
    await background.command(START, 1);
    await background.event({ target: "background", type: "TRANSCRIBE_CAPTURE_ENDED", tabId: 1, captureId: background.captureId(), error: "Mikrofon lülitus välja." });
    await background.until(() => background.offscreenTypes().includes("STOP"));
    await background.settle();
    expect(await background.command(STATUS, 1)).toMatchObject({ status: "Error", detail: "Mikrofon lülitus välja." });
  });

  it("treats Chrome ending the tab capture as an error, but not its own Stop", async () => {
    const background = await loadBackground();
    await background.command(START, 1);
    background.hold.add("TRANSCRIBE_OFFSCREEN_STOP");
    const stopping = background.command(STOP, 1);
    await background.until(() => background.held.length === 1);
    background.tabCaptureStatus(1, "stopped");
    background.held[0].release();
    expect(await stopping).toMatchObject({ status: "Idle" });
    await background.settle();
    expect((await background.command(STATUS, 1)).status).toBe("Idle");

    background.hold.clear();
    await background.command(START, 1);
    background.tabCaptureStatus(1, "stopped");
    await background.until(() => background.offscreenTypes().filter((type) => type === "STOP").length === 2);
    await background.settle();
    expect(await background.command(STATUS, 1)).toMatchObject({ status: "Error", detail: "Helihõive: stopped." });
  });

  it("keeps a failed Start's own reason, even when its teardown ends the tab capture", async () => {
    const background = await loadBackground();
    background.answer = (command) =>
      command.type === "TRANSCRIBE_OFFSCREEN_START" ? { ok: false, error: "worklet refused" } : { ok: true };
    background.hold.add("TRANSCRIBE_OFFSCREEN_START");
    const starting = background.command(START, 1);
    await background.until(() => background.held.length === 1);
    // The offscreen document lets the stream go before it answers; Chrome says so first.
    background.tabCaptureStatus(1, "stopped");
    background.held[0].release();
    await starting;
    await background.settle();
    expect(await background.command(STATUS, 1)).toMatchObject({ status: "Error", detail: "worklet refused" });
  });

  it("keeps it too when Chrome's report of the ended stream comes after the answer", async () => {
    const background = await loadBackground();
    background.answer = (command) =>
      command.type === "TRANSCRIBE_OFFSCREEN_START" ? { ok: false, error: "worklet refused" } : { ok: true };
    await background.command(START, 1);
    background.tabCaptureStatus(1, "stopped");
    await background.settle();
    expect(await background.command(STATUS, 1)).toMatchObject({ status: "Error", detail: "worklet refused" });
    expect(background.offscreenTypes()).toEqual(["START"]);
  });

  it("stops once when the user's Stop and a navigation's arrive together", async () => {
    const background = await loadBackground();
    await background.command(START, 1);
    background.hold.add("TRANSCRIBE_OFFSCREEN_STOP");
    const stopping = background.command(STOP, 1);
    await background.until(() => background.held.length === 1);
    background.tabLoading(1);
    background.tabRemoved(1);
    await background.settle();
    background.held[0].release();
    await stopping;
    await background.settle();
    expect(background.offscreenTypes()).toEqual(["START", "STOP"]);
  });

  it("waits for a Start before stopping for a closed tab", async () => {
    const background = await loadBackground();
    background.hold.add("TRANSCRIBE_OFFSCREEN_START");
    const starting = background.command(START, 1);
    await background.until(() => background.held.length === 1);
    background.tabRemoved(1);
    await background.settle();
    expect(background.offscreenTypes()).toEqual(["START"]);
    background.held[0].release();
    await starting;
    await background.until(() => background.offscreenTypes().includes("STOP"));
    expect(background.offscreenTypes()).toEqual(["START", "STOP"]);
  });

  it("stops the capture when its tab is closed", async () => {
    const background = await loadBackground();
    await background.command(START, 1);
    background.tabRemoved(1);
    await background.until(() => background.offscreenTypes().includes("STOP"));
  });
});

describe("the microphone in a tab capture", () => {
  const MIC_ON = { target: "background", type: "TRANSCRIBE_SET_MICROPHONE", on: true } as const;
  const MIC_OFF = { target: "background", type: "TRANSCRIBE_SET_MICROPHONE", on: false } as const;

  it("is switched on and off in the running capture, named by its id", async () => {
    const background = await loadBackground();
    await background.command(START, 1);
    expect(await background.command(MIC_ON, 1)).toMatchObject({ ok: true, micOn: true });
    expect(background.offscreen.at(-1)).toEqual({ target: "offscreen", type: "TRANSCRIBE_OFFSCREEN_ADD_MIC", captureId: background.captureId() });
    expect((await background.command(STATUS, 1)).micOn).toBe(true);

    expect(await background.command(MIC_OFF, 1)).toMatchObject({ ok: true, micOn: false });
    expect(background.offscreen.at(-1)).toEqual({ target: "offscreen", type: "TRANSCRIBE_OFFSCREEN_REMOVE_MIC", captureId: background.captureId() });
  });

  it("is refused with nothing running, and from another tab", async () => {
    const background = await loadBackground(TWO_TABS);
    expect(await background.command(MIC_ON, 1)).toMatchObject({ ok: false });
    await background.command(START, 1);
    expect(await background.command(MIC_ON, 2)).toMatchObject({ ok: false });
    expect(background.offscreenTypes()).toEqual(["START"]);
  });

  it("opens the permission window when refused, and the capture goes on", async () => {
    const background = await loadBackground();
    await background.command(START, 1);
    background.answer = (command) =>
      command.type === "TRANSCRIBE_OFFSCREEN_ADD_MIC"
        ? { ok: false, error: "Mikrofoni kasutamiseks on vaja sinu luba.", code: "mic-permission" }
        : { ok: true };
    const answer = await background.command(MIC_ON, 1);
    expect(answer).toMatchObject({ ok: false, micOn: false, detail: "Mikrofoni kasutamiseks on vaja sinu luba." });
    expect(answer.status).not.toBe("Error");
    expect(background.windowsCreated).toEqual([expect.objectContaining({ url: expect.stringContaining("permission/microphone.html") })]);
    expect(background.offscreenTypes()).not.toContain("STOP");
  });

  it("is off after Stop, and off at the next Start", async () => {
    const background = await loadBackground();
    await background.command(START, 1);
    await background.command(MIC_ON, 1);
    await background.command(STOP, 1);
    expect((await background.command(STATUS, 1)).micOn).toBe(false);
    await background.command(START, 1);
    expect((await background.command(STATUS, 1)).micOn).toBe(false);
  });

  it("going away by itself switches only the microphone off, and says so", async () => {
    const background = await loadBackground();
    await background.command(START, 1);
    await background.command(MIC_ON, 1);
    await background.event({
      target: "background",
      type: "TRANSCRIBE_MIC_ENDED",
      tabId: 1,
      captureId: background.captureId(),
      error: "Mikrofon lülitus välja või eemaldati."
    });
    await background.settle();
    const status = await background.command(STATUS, 1);
    expect(status.micOn).toBe(false);
    expect(status.status).not.toBe("Error");
    expect(background.offscreenTypes()).not.toContain("STOP");
    expect(statusOf(background.overlay(1)).at(-1)?.detail).toBe("Mikrofon lülitus välja või eemaldati.");
  });

  it("lets Stop through a microphone that is still opening, cancelling it first", async () => {
    const background = await loadBackground();
    await background.command(START, 1);
    background.hold.add("TRANSCRIBE_OFFSCREEN_ADD_MIC");
    const adding = background.command(MIC_ON, 1);
    await background.until(() => background.held.length === 1);
    // The offscreen document answers a cancel by giving up the add at once.
    const answer = background.answer;
    background.answer = (command) => {
      if (command.type === "TRANSCRIBE_OFFSCREEN_CANCEL_MIC") {
        background.held.shift()?.release({ ok: false, error: "Peata katkestas mikrofoni lisamise." });
      }
      return answer(command);
    };
    await background.command(STOP, 1);
    const types = background.offscreenTypes();
    expect(types.indexOf("CANCEL_MIC")).toBeGreaterThan(types.indexOf("ADD_MIC"));
    expect(types.indexOf("STOP")).toBeGreaterThan(types.indexOf("CANCEL_MIC"));
    expect((await adding).micOn).toBe(false);
    expect((await background.command(STATUS, 1)).micOn).toBe(false);
  });

  it("sends no cancel when no microphone is being added", async () => {
    const background = await loadBackground();
    await background.command(START, 1);
    await background.command(MIC_ON, 1);
    await background.command(STOP, 1);
    expect(background.offscreenTypes()).not.toContain("CANCEL_MIC");
  });

  it("going away in an earlier capture leaves the next one's microphone on", async () => {
    const background = await loadBackground();
    await background.command(START, 1);
    const earlier = background.captureId();
    await background.command(STOP, 1);
    await background.command(START, 1);
    await background.command(MIC_ON, 1);
    // The earlier capture's microphone, reported late, on the same tab.
    await background.event({ target: "background", type: "TRANSCRIBE_MIC_ENDED", tabId: 1, captureId: earlier, error: "hiline" });
    await background.settle();
    expect((await background.command(STATUS, 1)).micOn).toBe(true);
    expect(statusOf(background.overlay(1)).some((status) => status.detail === "hiline")).toBe(false);
  });
});

describe("a page that reloads mid-capture", () => {
  it("stops, holds the Stop's last lines, and hands them to the new panel once it is ready", async () => {
    const background = await loadBackground();
    await background.command(START, 1);
    background.hold.add("TRANSCRIBE_OFFSCREEN_STOP");
    background.tabLoading(1);
    await background.until(() => background.held.length === 1);

    // The drain's last line arrives while the old page is gone.
    await background.event(line(background.captureId(), 1, 1, "Viimane lause enne lahkumist."));
    expect(texts(background.overlay(1))).toEqual([]);

    background.held[0].release();
    background.tabComplete(1);
    await background.settle();
    expect(texts(background.overlay(1))).toEqual([]);
    // The new panel asks before it says it is ready. The capture has stopped by then, and
    // the lines it is about to be given are that capture's: without its id, the panel
    // takes them for an older capture's and drops them.
    expect((await background.command(STATUS, 1)).captureId).toBe(background.captureId());
    await background.command({ target: "background", type: "TRANSCRIBE_OVERLAY_READY" }, 1);
    await background.until(() => texts(background.overlay(1)).length > 0);
    expect(texts(background.overlay(1))).toEqual(["final:Viimane lause enne lahkumist."]);
  });
});

describe("which capture an event is for", () => {
  const relabel = (captureId: string): RuntimeEvent =>
    ({
      target: "background",
      type: "TRANSCRIBE_RELABEL",
      tabId: 1,
      captureId,
      assignments: [{ seq: 1, speakerId: "speaker-2", speakerLabel: "Kõneleja 2", speakerConfidence: 0.9 }]
    }) as RuntimeEvent;
  const relabels = (background: Awaited<ReturnType<typeof loadBackground>>) =>
    background.overlay(1).filter((message) => message.type === "TRANSCRIBE_OVERLAY_RELABEL").length;

  it("gives every capture its own id", async () => {
    const background = await loadBackground();
    await background.command(START, 1);
    const first = background.captureId();
    await background.command(STOP, 1);
    await background.command(START, 1);
    expect(background.captureId()).not.toBe(first);
  });

  it("takes only the final pass's results from a finished capture", async () => {
    const background = await loadBackground();
    await background.command(START, 1);
    const id = background.captureId();
    await background.command(STOP, 1);

    await background.event(line(id, 1, 1, "Hilinenud rida."));
    await background.event({ target: "background", type: "TRANSCRIBE_MIC_LEVEL", tabId: 1, captureId: id, level: 0.5 });
    await background.event({ target: "background", type: "TRANSCRIBE_CAPTURE_ENDED", tabId: 1, captureId: id, error: "hiline" });
    expect(texts(background.overlay(1))).toEqual([]);
    expect(background.overlay(1).some((message) => message.type === "TRANSCRIBE_OVERLAY_MIC_LEVEL")).toBe(false);
    expect((await background.command(STATUS, 1)).status).toBe("Idle");

    await background.event(relabel(id));
    expect(relabels(background)).toBe(1);
    // The VAD's tail, still draining when Stop returned, belongs in this capture's export.
    await background.event({ target: "background", type: "TRANSCRIBE_VAD_REGION", tabId: 1, captureId: id, region: { startMs: 0, endMs: 900 } });
    expect(background.overlay(1).some((message) => message.type === "TRANSCRIBE_OVERLAY_VAD_REGION")).toBe(true);
  });

  it("takes nothing from a capture once the next one has started", async () => {
    const background = await loadBackground();
    await background.command(START, 1);
    const old = background.captureId();
    await background.command(STOP, 1);
    await background.command(START, 1);

    // Line numbers restart: this relabel of seq 1 would land on the new capture's first line.
    await background.event(relabel(old));
    await background.event(line(old, 1, 1, "Vana hõive rida."));
    expect(relabels(background)).toBe(0);
    expect(texts(background.overlay(1))).toEqual([]);

    await background.event(line(background.captureId(), 1, 1, "Uue hõive rida."));
    expect(texts(background.overlay(1))).toEqual(["final:Uue hõive rida."]);
  });

  it("takes a status only from the running capture, so a Stop's late one cannot say listening", async () => {
    const background = await loadBackground();
    await background.command(START, 1);
    const id = background.captureId();
    await background.event({ target: "background", type: "TRANSCRIBE_OFFSCREEN_STATUS", captureId: id, status: "Listening" });
    expect((await background.command(STATUS, 1)).status).toBe("Listening");

    await background.command(STOP, 1);
    // Posted during the drain, delivered after the background went Idle.
    await background.event({ target: "background", type: "TRANSCRIBE_OFFSCREEN_STATUS", captureId: id, status: "Listening" });
    expect((await background.command(STATUS, 1)).status).toBe("Idle");
    expect(statusOf(background.overlay(1)).at(-1)?.status).toBe("Idle");
  });

  it("ignores an id it never gave out", async () => {
    const background = await loadBackground();
    await background.command(START, 1);
    await background.event(line("someone-else", 1, 1, "Võõras rida."));
    await background.event(relabel("someone-else"));
    expect(texts(background.overlay(1))).toEqual([]);
    expect(relabels(background)).toBe(0);
  });

  it("remembers the running capture across a service worker restart", async () => {
    const background = await loadBackground();
    await background.command(START, 1);
    const id = background.captureId();
    const stored = { ...background.session.values };

    const restarted = await loadBackground();
    Object.assign(restarted.session.values, stored);
    await restarted.event(line(id, 1, 1, "Pärast taaskäivitust."));
    expect(texts(restarted.overlay(1))).toEqual(["final:Pärast taaskäivitust."]);
  });
});
