// @vitest-environment jsdom
// How the panel turns the recognizer's lines into its transcript, and keeps it: joining,
// casing, timing, the live line, relabels over names the user gave, and a parked transcript
// coming back whole. Through the panel's inputs and outputs only, so that these hold while
// the panel is split into modules (ARCHITECTURE.md, stage 2.5).
import { describe, expect, it } from "vitest";
import type { LineSpan } from "../types/messages/common";
import type { OverlayMessage } from "../types/messages/overlay";
import { downloadText, finalLine, loadPanel, parkNow, rows, type Panel } from "./panel-fixture";

const toggle = async (panel: Panel) => {
  panel.byId<HTMLButtonElement>("et-transcriber-start").click();
  await panel.settle();
};

async function capturing(): Promise<Panel> {
  const panel = await loadPanel();
  await toggle(panel);
  return panel;
}

const live = (text: string, atMs?: number): OverlayMessage => ({
  target: "content",
  type: "TRANSCRIBE_OVERLAY_TEXT",
  area: "live",
  channel: "tab",
  captureId: "capture-test",
  text,
  ...(atMs !== undefined ? { atMs } : {})
});

const spanned = (text: string, atMs: number, seq: number, speaker: number, span: LineSpan): OverlayMessage => ({
  ...(finalLine(text, atMs, seq, speaker) as Extract<OverlayMessage, { type: "TRANSCRIBE_OVERLAY_TEXT" }>),
  span
});

type JsonLine = { startMs: number; endMs: number; timingSource: string; speaker: string; text: string };
async function exported(panel: Panel): Promise<{ lines: JsonLine[] } & Record<string, unknown>> {
  return JSON.parse((await downloadText(panel, "et-transcriber-download-json")).text);
}

async function rename(panel: Panel, row: number, name: string) {
  panel.root.querySelectorAll<HTMLElement>(".et-line")[row]?.querySelector<HTMLButtonElement>("button.et-speaker")?.click();
  await panel.settle();
  const menu = panel.root.querySelector<HTMLElement>(".et-menu");
  menu?.querySelector<HTMLButtonElement>(".et-menu-edit")?.click();
  const input = menu?.querySelector<HTMLInputElement>(".et-menu-input");
  if (!input) {
    throw new Error("No rename field in the speaker menu");
  }
  input.value = name;
  input.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter" }));
  await panel.settle();
}

const relabel = (assignments: Array<[number, number]>): OverlayMessage => ({
  target: "content",
  type: "TRANSCRIBE_OVERLAY_RELABEL",
  captureId: "capture-test",
  assignments: assignments.map(([seq, speaker]) => ({
    seq,
    speakerId: `speaker-${speaker}`,
    speakerLabel: `Kõneleja ${speaker}`,
    speakerConfidence: 0.9
  }))
});

describe("taking a finished line in", () => {
  it("joins one speaker's unfinished sentence with its continuation, and nothing else", async () => {
    const panel = await capturing();
    panel.send(finalLine("täna räägime", 1000, 1, 1));
    panel.send(finalLine("ilmast ja kliimast.", 2500, 2, 1));
    // Another speaker, and the same one after a finished sentence: new rows.
    panel.send(finalLine("Mina räägin muust.", 3000, 3, 2));
    panel.send(finalLine("Ja veel.", 4000, 4, 2));
    await panel.settle();
    expect(rows(panel)).toEqual([
      ["Kõneleja 1", "Täna räägime ilmast ja kliimast."],
      ["Kõneleja 2", "Mina räägin muust."],
      ["Kõneleja 2", "Ja veel."]
    ]);
  });

  it("capitalises a line that begins a sentence, and keeps a continuation's lowercase", async () => {
    const panel = await capturing();
    panel.send(finalLine("ma arvan, et", 1000, 1, 1));
    // Another speaker finishing the sentence: a new row, but not a new sentence.
    panel.send(finalLine("hea küll.", 2000, 2, 2));
    panel.send(finalLine("see on nii.", 3000, 3, 1));
    await panel.settle();
    expect(rows(panel).map(([, text]) => text)).toEqual(["Ma arvan, et", "hea küll.", "See on nii."]);
  });

  it("shows the partial on the live line, and a final line clears it", async () => {
    const panel = await capturing();
    panel.send(live("pooleli   LAUSE"));
    await panel.settle();
    expect(panel.byId("et-transcriber-live").textContent).toBe("Pooleli lause");
    panel.send(finalLine("Pooleli lause sai valmis.", 2000, 1, 1));
    await panel.settle();
    expect(panel.byId("et-transcriber-live").textContent).toBe("");
    expect(rows(panel).map(([, text]) => text)).toEqual(["Pooleli lause sai valmis."]);
  });

  it("times a line from its words when a partial opened it, and marks one without them estimated", async () => {
    const panel = await capturing();
    panel.send(live("sõnad ajaga", 10_000));
    panel.send(spanned("Sõnad ajaga.", 11_600, 1, 1, { start: 0, end: 1, audioStartMs: 10_200, audioEndMs: 11_500 }));
    await panel.settle();
    panel.send(finalLine("Rida ilma sõnaajata.", 20_000, 2, 2));
    await panel.settle();
    await toggle(panel);

    const [timed, untimed] = (await exported(panel)).lines;
    expect(timed).toMatchObject({ startMs: 10_200, endMs: 11_500, timingSource: "word" });
    expect(untimed.timingSource).toBe("estimated");
    expect(untimed.startMs).toBeGreaterThanOrEqual(timed.endMs);
  });

  it("starts a new show with a divider when the time jumps far back mid-capture", async () => {
    const panel = await capturing();
    panel.send(finalLine("Saate lõpp", 600_000, 1, 1));
    // The page swapped its media: its clock starts again, and so does the transcript.
    panel.send(finalLine("uue saate algus.", 2000, 2, 1));
    await panel.settle();
    const dividers = Array.from(panel.root.querySelectorAll(".et-divider")).map((divider) => divider.textContent ?? "");
    expect(dividers).toEqual([expect.stringMatching(/^Uus saade · /)]);
    // Not joined across it, although the first line was left unfinished.
    expect(rows(panel).map(([, text]) => text)).toEqual(["Saate lõpp", "Uue saate algus."]);
  });

  it("shares one segment's interval between the lines it was split into", async () => {
    const panel = await capturing();
    panel.send(live("kaks lauset", 20_000));
    panel.send(spanned("Esimene pool.", 24_000, 1, 1, { start: 0, end: 0.5 }));
    panel.send(spanned("Teine pool.", 24_000, 2, 2, { start: 0.5, end: 1 }));
    await panel.settle();
    await toggle(panel);

    const lines = (await exported(panel)).lines;
    expect(lines.map((line) => [line.startMs, line.endMs])).toEqual([
      [20_000, 22_000],
      [22_000, 24_000]
    ]);
  });
});

describe("relabelling a finished capture", () => {
  async function namedCapture() {
    const panel = await capturing();
    panel.send(finalLine("Tere tulemast saatesse.", 1000, 1, 1));
    panel.send(finalLine("Aitäh kutsumast.", 5000, 2, 2));
    panel.send(finalLine("Alustame siis.", 9000, 3, 1));
    await panel.settle();
    await toggle(panel);
    await rename(panel, 0, "Saatejuht");
    return panel;
  }

  it("renumbers the speakers, and a name the user gave follows its lines", async () => {
    const panel = await namedCapture();
    panel.send(relabel([[1, 3], [2, 4], [3, 3]]));
    await panel.settle();
    expect(rows(panel).map(([speaker]) => speaker)).toEqual(["Saatejuht", "Kõneleja 4", "Saatejuht"]);
    const txt = (await downloadText(panel, "et-transcriber-download-txt")).text;
    expect(txt).toContain("Saatejuht");
    expect(txt).toContain("Kõneleja 4");
    expect(txt).not.toContain("Kõneleja 1");
  });

  it("does the same after the page is reloaded", async () => {
    const first = await namedCapture();
    await parkNow(first);
    const panel = await loadPanel(first.background);
    panel.send(relabel([[1, 3], [2, 4], [3, 3]]));
    await panel.settle();
    expect(rows(panel).map(([speaker]) => speaker)).toEqual(["Saatejuht", "Kõneleja 4", "Saatejuht"]);
  });
});

describe("a parked transcript", () => {
  it("comes back whole after a reload: text, times, speakers and names", async () => {
    const panel = await capturing();
    panel.send(live("esimene", 1000));
    panel.send(spanned("Esimene lause.", 3000, 1, 1, { start: 0, end: 1, audioStartMs: 1200, audioEndMs: 2800 }));
    panel.send(finalLine("Teine kõneleja vastab.", 6000, 2, 2));
    panel.send(finalLine("ja jätkab.", 7000, 3, 1));
    await panel.settle();
    await toggle(panel);
    await rename(panel, 1, "Külaline");
    const before = await exported(panel);
    await parkNow(panel);

    const reloaded = await loadPanel(panel.background);
    const after = await exported(reloaded);
    expect(rows(reloaded)).toEqual(rows(panel));
    expect({ ...after, exportedAt: undefined }).toEqual({ ...before, exportedAt: undefined });
  });
});
