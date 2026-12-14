// @vitest-environment jsdom
import { describe, expect, it } from "vitest";
import { freshBackground, loadPanel, parkNow, parkedTranscript, rows, type Panel } from "./panel-fixture";

const transcript = () =>
  parkedTranscript([
    ["Tere tulemast.", 1000, 1],
    ["Täna räägime ilmast.", 5000, 1],
    ["Aitäh kutsumast.", 9000, 2],
    ["Alustame siis.", 13000, 1]
  ]);

async function openMenu(panel: Panel, row: number): Promise<HTMLElement> {
  const chip = panel.root.querySelectorAll<HTMLElement>(".et-line")[row]?.querySelector<HTMLButtonElement>("button.et-speaker");
  if (!chip) {
    throw new Error(`No clickable speaker on row ${row}`);
  }
  chip.click();
  await panel.settle();
  const menu = panel.root.querySelector<HTMLElement>(".et-menu");
  if (!menu) {
    throw new Error("The speaker menu did not open");
  }
  return menu;
}

async function pick(panel: Panel, menu: HTMLElement, label: string) {
  const item = Array.from(menu.querySelectorAll<HTMLButtonElement>("button")).find(
    (button) => button.querySelector(".et-menu-item-label")?.textContent === label
  );
  if (!item) {
    throw new Error(`No "${label}" in the menu`);
  }
  item.click();
  await panel.settle();
}

const sections = (menu: HTMLElement) => Array.from(menu.querySelectorAll(".et-menu-section")).map((section) => section.textContent);

describe("the speaker menu", () => {
  it("renames a speaker on every line, and the name is kept", async () => {
    const panel = await loadPanel(freshBackground({ snapshot: transcript() }));
    const menu = await openMenu(panel, 0);
    menu.querySelector<HTMLButtonElement>(".et-menu-edit")?.click();
    const input = menu.querySelector<HTMLInputElement>(".et-menu-input");
    input!.value = "Saatejuht";
    input!.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter" }));
    await panel.settle();

    expect(panel.root.querySelector(".et-menu")).toBeNull();
    expect(rows(panel).map(([speaker]) => speaker)).toEqual(["Saatejuht", "Saatejuht", "Kõneleja 2", "Saatejuht"]);
    const parked = await parkNow(panel);
    expect(parked?.custom).toContain("speaker-1");
    expect(parked?.userNamed).toContain("speaker-1");
  });

  it("moves one line to another speaker, or to a new one", async () => {
    const panel = await loadPanel(freshBackground({ snapshot: transcript() }));
    let menu = await openMenu(panel, 1);
    expect(sections(menu)).toContain("Tõsta see rida");
    await pick(panel, menu, "Kõneleja 2");
    expect(rows(panel).map(([speaker]) => speaker)).toEqual(["Kõneleja 1", "Kõneleja 2", "Kõneleja 2", "Kõneleja 1"]);

    menu = await openMenu(panel, 3);
    await pick(panel, menu, "Uus kõneleja");
    expect(rows(panel).map(([speaker]) => speaker)).toEqual(["Kõneleja 1", "Kõneleja 2", "Kõneleja 2", "Kõneleja 3"]);
  });

  it("merges two speakers, and the merge can be taken back", async () => {
    const panel = await loadPanel(freshBackground({ snapshot: transcript() }));
    const undo = panel.byId<HTMLButtonElement>("et-transcriber-undo-merge");
    expect(undo.hidden).toBe(true);
    const menu = await openMenu(panel, 2);
    expect(sections(menu)).toContain("Sama kõneleja mis");
    await pick(panel, menu, "Kõneleja 1 (3 rida)");
    expect(new Set(rows(panel).map(([speaker]) => speaker))).toEqual(new Set(["Kõneleja 1"]));
    expect(undo.hidden).toBe(false);

    undo.click();
    await panel.settle();
    expect(rows(panel).map(([speaker]) => speaker)).toEqual(["Kõneleja 1", "Kõneleja 1", "Kõneleja 2", "Kõneleja 1"]);
    expect(undo.hidden).toBe(true);
  });

  it("in the paragraph view moves the whole paragraph the chip heads", async () => {
    const panel = await loadPanel(freshBackground({ snapshot: transcript() }));
    panel.byId<HTMLButtonElement>("et-transcriber-paragraph-view").click();
    await panel.settle();
    const menu = await openMenu(panel, 0);
    expect(sections(menu)).toContain("Tõsta see lõik");
    await pick(panel, menu, "Kõneleja 2");
    // Both sentences moved, and now run on into the other speaker's paragraph.
    expect(rows(panel)).toEqual([
      ["Kõneleja 2", "Tere tulemast. Täna räägime ilmast. Aitäh kutsumast."],
      ["Kõneleja 1", "Alustame siis."]
    ]);
  });

  it("is not offered while a capture runs: live labels are provisional", async () => {
    const panel = await loadPanel(freshBackground({ snapshot: transcript() }));
    panel.byId<HTMLButtonElement>("et-transcriber-start").click();
    await panel.settle();
    expect(panel.root.querySelectorAll("button.et-speaker").length).toBe(0);
    expect(panel.root.querySelectorAll(".et-speaker").length).toBe(4);
  });
});
