// @vitest-environment jsdom
// A tab capture with the microphone in it: two channels, one transcript (ARCHITECTURE.md,
// stage 2, step 4). Each channel has its own live line and its own previous line; lines are
// placed by when they were said, not by when they arrived, and a row never grows across
// the other channel's line.
import { describe, expect, it } from "vitest";
import type { LineSpan } from "../types/messages/common";
import type { OverlayMessage } from "../types/messages/overlay";
import { downloadText, loadPanel, parkNow, rows, type Panel } from "./panel-fixture";

type TextMessage = Extract<OverlayMessage, { type: "TRANSCRIBE_OVERLAY_TEXT" }>;

// Words heard in the half second before `atMs`; null for a line without word times.
const said = (atMs: number): LineSpan => ({ start: 0, end: 1, audioStartMs: atMs - 500, audioEndMs: atMs });

const tab = (text: string, atMs: number, seq: number, span: LineSpan | null = said(atMs)): TextMessage => ({
  target: "content",
  type: "TRANSCRIBE_OVERLAY_TEXT",
  area: "final",
  channel: "tab",
  captureId: "capture-test",
  text,
  seq,
  atMs,
  speakerId: "speaker-1",
  speakerLabel: "Kõneleja 1",
  speakerConfidence: 0.9,
  ...(span ? { span } : {})
});
const mic = (text: string, atMs: number, seq: number, span: LineSpan | null = said(atMs)): TextMessage => ({
  ...tab(text, atMs, seq, span),
  channel: "mic",
  speakerId: "microphone",
  speakerLabel: "Mikrofon",
  speakerConfidence: 0
});
const live = (channel: "tab" | "mic", text: string, atMs?: number): TextMessage => ({
  target: "content",
  type: "TRANSCRIBE_OVERLAY_TEXT",
  area: "live",
  channel,
  captureId: "capture-test",
  text,
  ...(atMs !== undefined ? { atMs } : {})
});

const click = async (panel: Panel, id: string) => {
  panel.byId<HTMLButtonElement>(id).click();
  await panel.settle();
};
const micSwitch = (panel: Panel) => panel.root.querySelector<HTMLButtonElement>('#et-transcriber-source [data-source="mic"]')!;

// A running tab capture with the microphone switched in.
async function bothChannels(): Promise<Panel> {
  const panel = await loadPanel();
  await click(panel, "et-transcriber-start");
  micSwitch(panel).click();
  await panel.settle();
  return panel;
}

async function send(panel: Panel, ...messages: TextMessage[]) {
  messages.forEach((message) => panel.send(message));
  await panel.settle();
}

type JsonLine = { startMs: number; endMs: number; speaker: string; text: string };
async function exported(panel: Panel): Promise<JsonLine[]> {
  await click(panel, "et-transcriber-start");
  return JSON.parse((await downloadText(panel, "et-transcriber-download-json")).text).lines;
}

const liveLine = (panel: Panel) => panel.byId("et-transcriber-live");
const micLiveLine = (panel: Panel) => panel.byId("et-transcriber-live-mic");

describe("the live lines", () => {
  it("are one per channel, and a line from one channel clears only its own", async () => {
    const panel = await bothChannels();
    await send(panel, live("tab", "vahekaart rää"), live("mic", "mikrofon vas"));
    expect(liveLine(panel).textContent).toBe("Vahekaart rää");
    expect(micLiveLine(panel).textContent).toBe("Mikrofon vas");

    await send(panel, tab("Vahekaart räägib.", 2000, 1));
    expect(liveLine(panel).textContent).toBe("");
    expect(micLiveLine(panel).textContent).toBe("Mikrofon vas");
    await send(panel, mic("Mikrofon vastab.", 3000, 2));
    // Its words taken in, it listens on.
    expect(micLiveLine(panel).textContent).toBe("kuulan…");
    expect(micLiveLine(panel).classList.contains("et-live-empty")).toBe(true);
  });

  it("have the microphone's second line only while the microphone is in a tab capture", async () => {
    const panel = await loadPanel();
    await click(panel, "et-transcriber-start");
    expect(micLiveLine(panel).closest("[hidden]")).not.toBeNull();
    micSwitch(panel).click();
    await panel.settle();
    expect(micLiveLine(panel).closest("[hidden]")).toBeNull();
    await click(panel, "et-transcriber-start");
    expect(micLiveLine(panel).closest("[hidden]")).not.toBeNull();
  });

  it("say on the microphone's line what it is doing before its first words", async () => {
    const panel = await bothChannels();
    // The status says its model is still loading: on the microphone's line, not the status line.
    panel.send({
      target: "content",
      type: "TRANSCRIBE_OVERLAY_STATUS",
      status: "Listening",
      detailParts: [{ text: "mikrofoni mudel laeb", active: true, kind: "mic-loading" }]
    });
    await panel.settle();
    expect(micLiveLine(panel).textContent).toBe("laen mudelit…");
    expect(panel.hints().some((hint) => hint.includes("mudel"))).toBe(false);

    panel.send({ target: "content", type: "TRANSCRIBE_OVERLAY_STATUS", status: "Listening" });
    await panel.settle();
    expect(micLiveLine(panel).textContent).toBe("kuulan…");
    expect(micLiveLine(panel).classList.contains("et-live-empty")).toBe(true);

    await send(panel, live("mic", "esimesed sõnad"));
    expect(micLiveLine(panel).textContent).toBe("Esimesed sõnad");
    expect(micLiveLine(panel).classList.contains("et-live-empty")).toBe(false);
  });

  it("are the one live line in a memo, where the microphone is the capture", async () => {
    const panel = await loadPanel();
    panel.root.querySelector<HTMLButtonElement>('#et-transcriber-source [data-source="tab"]')!.click();
    await panel.settle();
    await click(panel, "et-transcriber-start");
    await send(panel, live("mic", "memo algab"));
    expect(liveLine(panel).textContent).toBe("Memo algab");
    expect(micLiveLine(panel).closest("[hidden]")).not.toBeNull();
  });

  it("time each channel's line from that channel's own partial", async () => {
    const panel = await bothChannels();
    await send(panel, live("tab", "vahekaart", 10_000), live("mic", "mikrofon", 30_000));
    await send(panel, mic("Mikrofon lõpetab.", 31_000, 1, null), tab("Vahekaart lõpetab.", 12_000, 2, null));
    const lines = await exported(panel);
    expect(lines.map((line) => [line.speaker, line.startMs])).toEqual([
      ["Kõneleja 1", 10_000],
      ["Mikrofon", 30_000]
    ]);
  });
});

describe("placing the lines", () => {
  it("puts a line that arrives late where it was said, on screen and in the export", async () => {
    const panel = await bothChannels();
    // A tab line waits for its speaker; the microphone's answer, said in between, is there first.
    await send(panel, tab("Üks.", 5000, 1), tab("Kaks.", 9000, 2), mic("Vahepeal.", 7000, 3));
    expect(rows(panel)).toEqual([
      ["Kõneleja 1", "Üks."],
      ["Mikrofon", "Vahepeal."],
      ["Kõneleja 1", "Kaks."]
    ]);
    const lines = await exported(panel);
    expect(lines.map((line) => line.text)).toEqual(["Üks.", "Vahepeal.", "Kaks."]);
  });

  it("orders by word times when a line has them, not by when its segment ended", async () => {
    const panel = await bothChannels();
    // The tab's sentence began at 5 s and its segment closed at 8.5 s; the microphone's
    // short answer at 6 s is there before it. By its segment's end the tab's sentence would
    // go last.
    await send(
      panel,
      mic("Alguses.", 4600, 1, { start: 0, end: 1, audioStartMs: 4000, audioEndMs: 4500 }),
      mic("Jah.", 6600, 2, { start: 0, end: 1, audioStartMs: 6000, audioEndMs: 6500 }),
      tab("Pikk lause vahekaardilt.", 8500, 3, { start: 0, end: 1, audioStartMs: 5000, audioEndMs: 8000 })
    );
    expect(rows(panel).map(([, text]) => text)).toEqual(["Alguses.", "Pikk lause vahekaardilt.", "Jah."]);
  });

  it("redraws the paragraph view around a line put in between", async () => {
    const panel = await bothChannels();
    await click(panel, "et-transcriber-paragraph-view");
    await send(panel, tab("Üks.", 5000, 1), tab("Kaks.", 9000, 2));
    expect(rows(panel)).toEqual([["Kõneleja 1", "Üks. Kaks."]]);
    await send(panel, mic("Vahepeal.", 7000, 3));
    expect(rows(panel)).toEqual([
      ["Kõneleja 1", "Üks."],
      ["Mikrofon", "Vahepeal."],
      ["Kõneleja 1", "Kaks."]
    ]);
  });
});

describe("joining and sentences", () => {
  it("never joins across the other channel's line, and each channel starts its own sentences", async () => {
    const panel = await bothChannels();
    await send(panel, tab("täna räägime", 1000, 1), mic("jah.", 2000, 2), tab("ilmast.", 3000, 3));
    // "ilmast." still continues the tab's sentence, so it keeps its lowercase; "jah." is
    // the microphone's first.
    expect(rows(panel)).toEqual([
      ["Kõneleja 1", "Täna räägime"],
      ["Mikrofon", "Jah."],
      ["Kõneleja 1", "ilmast."]
    ]);
  });

  it("puts a microphone line that falls inside an already joined tab row after it, and cuts nothing", async () => {
    const panel = await bothChannels();
    await send(panel, tab("täna räägime", 1000, 1), tab("ilmast.", 3000, 2), mic("jah.", 2000, 3));
    expect(rows(panel)).toEqual([
      ["Kõneleja 1", "Täna räägime ilmast."],
      ["Mikrofon", "Jah."]
    ]);
  });

  it("gives each line its channel's source and its time on the shared clock", async () => {
    const panel = await bothChannels();
    await send(panel, tab("Vahekaart.", 5000, 1), mic("Mikrofon.", 3000, 2));
    const parked = await parkNow(panel);
    expect(parked?.lines.map((line) => [line.source, line.clockMs])).toEqual([
      ["mic", 2500],
      ["tab", 4500]
    ]);
  });
});
