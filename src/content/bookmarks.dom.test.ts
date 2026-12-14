// @vitest-environment jsdom
import { describe, expect, it, vi } from "vitest";
import { downloadText, finalLine, freshBackground, loadPanel, parkNow, parkedTranscript, type Panel } from "./panel-fixture";

const transcript = () =>
  parkedTranscript([
    ["Tere tulemast.", 1000, 1],
    ["Täna räägime ilmast.", 5000, 1],
    ["Aitäh kutsumast.", 9000, 2],
    ["Alustame siis.", 13000, 1]
  ]);

function flag(panel: Panel, row: number): HTMLButtonElement {
  const button = panel.root.querySelectorAll<HTMLElement>(".et-line")[row]?.querySelector<HTMLButtonElement>(".et-mark");
  if (!button) {
    throw new Error(`No flag on row ${row}`);
  }
  return button;
}

function items(panel: Panel): Array<[string, string]> {
  return Array.from(panel.root.querySelectorAll(".et-mark-item")).map((item) => [
    item.querySelector(".et-mark-time")?.textContent ?? "",
    (item.querySelector(".et-mark-note") as HTMLInputElement).value
  ]);
}

async function note(panel: Panel, index: number, text: string) {
  const input = panel.root.querySelectorAll<HTMLInputElement>(".et-mark-note")[index];
  input.value = text;
  input.dispatchEvent(new Event("input"));
  input.dispatchEvent(new Event("change"));
  await panel.settle();
}

describe("bookmarks", () => {
  it("are added from a row's flag, listed in transcript order, and take a note", async () => {
    const panel = await loadPanel(freshBackground({ snapshot: transcript() }));
    expect(panel.byId("et-transcriber-marks").hidden).toBe(true);

    flag(panel, 2).click();
    await panel.settle();
    flag(panel, 0).click();
    await panel.settle();
    expect(panel.byId("et-transcriber-marks").hidden).toBe(false);
    expect(panel.root.querySelector(".et-marks-head")?.textContent).toContain("Järjehoidjad (2)");
    // In transcript order, not in the order they were added.
    expect(items(panel)).toEqual([
      ["00:01", ""],
      ["00:09", ""]
    ]);
    // A new bookmark puts the cursor in its note, so a note is one keystroke away.
    expect(panel.root.activeElement?.className).toBe("et-mark-note");

    await note(panel, 1, "  kas nimi õige?  ");
    expect(items(panel)[1]).toEqual(["00:09", "kas nimi õige?"]);
    expect(flag(panel, 2).title).toContain("kas nimi õige?");
    const rowsMarked = Array.from(panel.root.querySelectorAll(".et-line")).map((row) => row.classList.contains("et-marked"));
    expect(rowsMarked).toEqual([true, false, true, false]);
  });

  it("go into the TXT and JSON exports, and nothing changes without them", async () => {
    const plain = await loadPanel(freshBackground({ snapshot: transcript() }));
    const before = await downloadText(plain, "et-transcriber-download-txt");
    expect(before.text).not.toContain("⚑");
    expect(JSON.parse((await downloadText(plain, "et-transcriber-download-json")).text).marks).toBeUndefined();

    const panel = await loadPanel(freshBackground({ snapshot: transcript() }));
    flag(panel, 2).click();
    await panel.settle();
    await note(panel, 0, "kontrolli");
    const txt = (await downloadText(panel, "et-transcriber-download-txt")).text;
    expect(txt).toContain("[00:09] Kõneleja 2: Aitäh kutsumast.\n[⚑ 00:09] kontrolli\n");
    const json = JSON.parse((await downloadText(panel, "et-transcriber-download-json")).text);
    expect(json.marks).toEqual([{ line: 2, start: "00:09", startMs: 9000, speaker: "Kõneleja 2", note: "kontrolli" }]);
  });

  it("survive a reload, and can be removed", async () => {
    const background = freshBackground({ snapshot: transcript() });
    const first = await loadPanel(background);
    flag(first, 1).click();
    await first.settle();
    await note(first, 0, "jääb alles");
    await parkNow(first);

    const reloaded = await loadPanel(background);
    expect(items(reloaded)).toEqual([["00:05", "jääb alles"]]);
    reloaded.root.querySelector<HTMLButtonElement>(".et-mark-remove")?.click();
    await reloaded.settle();
    expect(reloaded.byId("et-transcriber-marks").hidden).toBe(true);
    expect(reloaded.root.querySelectorAll(".et-line.et-marked").length).toBe(0);
  });

  it("during a capture go on the last line on screen, from the button", async () => {
    const panel = await loadPanel(freshBackground({ snapshot: transcript() }));
    panel.byId<HTMLButtonElement>("et-transcriber-start").click();
    await panel.settle();
    const button = panel.byId<HTMLButtonElement>("et-transcriber-mark-last");
    // Shown as soon as a capture runs over a transcript with lines in it.
    expect(button.hidden).toBe(false);
    panel.send(finalLine("Viimane lause siin.", 20_000, 9));
    await panel.settle();
    button.click();
    await panel.settle();
    expect(items(panel).map(([time]) => time)).toEqual(["00:20"]);

    panel.byId<HTMLButtonElement>("et-transcriber-start").click();
    await panel.settle();
    expect(button.hidden).toBe(true);
  });

  it("in the paragraph view flag the paragraph's last sentence and scroll to the sentence", async () => {
    const panel = await loadPanel(freshBackground({ snapshot: transcript() }));
    panel.byId<HTMLButtonElement>("et-transcriber-paragraph-view").click();
    await panel.settle();
    const paragraphs = panel.root.querySelectorAll(".et-line.et-para");
    expect(paragraphs.length).toBe(3);

    // The first paragraph holds two sentences; its flag belongs to the second.
    paragraphs[0].querySelector<HTMLButtonElement>(".et-mark")?.click();
    await panel.settle();
    expect(items(panel).map(([time]) => time)).toEqual(["00:05"]);
    const marked = panel.root.querySelectorAll(".et-sentence-marked");
    expect(Array.from(marked).map((sentence) => sentence.textContent)).toEqual(["Täna räägime ilmast."]);

    const scrolled = vi.spyOn(Element.prototype, "scrollIntoView");
    panel.root.querySelector<HTMLElement>(".et-mark-time")?.click();
    expect(scrolled.mock.contexts.at(-1)).toBe(marked[0]);
    expect(marked[0].classList.contains("et-flash")).toBe(true);
    scrolled.mockRestore();
  });
});
