// @vitest-environment jsdom
import { describe, expect, it } from "vitest";
import { downloadText, freshBackground, loadPanel, parkNow, parkedTranscript, rows, type Panel } from "./panel-fixture";

const transcript = () =>
  parkedTranscript([
    ["Tere tulemast.", 1000, 1],
    ["Täna räägime ilmast.", 5000, 1],
    ["Aitäh kutsumast.", 9000, 2],
    ["Alustame siis.", 13000, 1]
  ]);

const toggle = (panel: Panel) => panel.byId<HTMLButtonElement>("et-transcriber-paragraph-view");
const edit = (panel: Panel) => panel.byId<HTMLButtonElement>("et-transcriber-edit-text");

describe("the paragraph view", () => {
  it("joins one speaker's consecutive sentences, and is named for what a click does", async () => {
    const panel = await loadPanel(freshBackground({ snapshot: transcript() }));
    expect(toggle(panel).textContent).toBe("Koonda read");
    expect(toggle(panel).hasAttribute("aria-pressed")).toBe(false);

    toggle(panel).click();
    await panel.settle();
    expect(toggle(panel).textContent).toBe("Näita ridadena");
    expect(rows(panel)).toEqual([
      ["Kõneleja 1", "Tere tulemast. Täna räägime ilmast."],
      ["Kõneleja 2", "Aitäh kutsumast."],
      ["Kõneleja 1", "Alustame siis."]
    ]);
    // A view only: the lines underneath are the same four.
    expect((await parkNow(panel))?.lines).toHaveLength(4);

    const txt = (await downloadText(panel, "et-transcriber-download-txt")).text;
    expect(txt).toContain("[00:01] Kõneleja 1: Tere tulemast. Täna räägime ilmast.\n\n[00:09] Kõneleja 2: Aitäh kutsumast.");
  });

  it("is remembered across a reload", async () => {
    const background = freshBackground({ snapshot: transcript() });
    const first = await loadPanel(background);
    toggle(first).click();
    await first.settle();
    const reloaded = await loadPanel(background);
    await reloaded.settle();
    expect(rows(reloaded)).toHaveLength(3);
    expect(toggle(reloaded).textContent).toBe("Näita ridadena");
  });

  it("steps aside while text is being edited, and the export follows the screen", async () => {
    const panel = await loadPanel(freshBackground({ snapshot: transcript() }));
    toggle(panel).click();
    await panel.settle();
    edit(panel).click();
    await panel.settle();
    expect(edit(panel).textContent).toBe("Valmis");
    expect(toggle(panel).disabled).toBe(true);
    expect(rows(panel)).toHaveLength(4);
    const txt = (await downloadText(panel, "et-transcriber-download-txt")).text;
    expect(txt).toContain("[00:01] Kõneleja 1: Tere tulemast.\n[00:05] Kõneleja 1: Täna räägime ilmast.");

    edit(panel).click();
    await panel.settle();
    expect(rows(panel)).toHaveLength(3);
  });
});

describe("editing text", () => {
  it("rewrites a line on Enter and keeps it on Escape", async () => {
    const panel = await loadPanel(freshBackground({ snapshot: transcript() }));
    edit(panel).click();
    await panel.settle();
    const texts = () => Array.from(panel.root.querySelectorAll<HTMLElement>(".et-text"));

    texts()[2].click();
    const editor = panel.root.querySelector<HTMLTextAreaElement>(".et-text-editor");
    expect(editor?.value).toBe("Aitäh kutsumast.");
    editor!.value = "Aitäh,   et   kutsusite.";
    editor!.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter" }));
    await panel.settle();
    expect(texts()[2].textContent).toBe("Aitäh, et kutsusite.");

    texts()[3].click();
    const second = panel.root.querySelector<HTMLTextAreaElement>(".et-text-editor");
    second!.value = "midagi muud";
    second!.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape" }));
    await panel.settle();
    expect(texts()[3].textContent).toBe("Alustame siis.");

    edit(panel).click();
    await panel.settle();
    const json = JSON.parse((await downloadText(panel, "et-transcriber-download-json")).text);
    expect(json.lines.map((line: { text: string }) => line.text)).toContain("Aitäh, et kutsusite.");
  });

  // As a browser delivers them: a key bubbles from the editor to the row's text, and a
  // focused editor taken out of the page is blurred.
  it("closes the editor on Enter, and a cancelled edit stays cancelled", async () => {
    const panel = await loadPanel(freshBackground({ snapshot: transcript() }));
    edit(panel).click();
    await panel.settle();
    const texts = () => Array.from(panel.root.querySelectorAll<HTMLElement>(".et-text"));
    const editor = () => panel.root.querySelector<HTMLTextAreaElement>(".et-text-editor");
    // Chrome blurs a focused element while taking it out of the page, before the removal
    // has finished: the editor's blur runs inside whatever replaced it.
    const press = (key: string) => {
      const open = editor()!;
      const body = open.parentElement!;
      const setter = Object.getOwnPropertyDescriptor(Node.prototype, "textContent")!.set!;
      Object.defineProperty(body, "textContent", {
        configurable: true,
        set(value: string) {
          open.dispatchEvent(new FocusEvent("blur"));
          setter.call(this, value);
        }
      });
      open.dispatchEvent(new KeyboardEvent("keydown", { key, bubbles: true }));
      delete (body as unknown as Record<string, unknown>).textContent;
    };

    texts()[2].click();
    editor()!.value = "Aitäh, et kutsusite.";
    press("Enter");
    await panel.settle();
    expect(editor()).toBeNull();
    expect(texts()[2].textContent).toBe("Aitäh, et kutsusite.");

    texts()[3].click();
    editor()!.value = "midagi muud";
    press("Escape");
    await panel.settle();
    expect(editor()).toBeNull();
    expect(texts()[3].textContent).toBe("Alustame siis.");
    // Opened again, it starts from the text that stayed, not from the one cancelled.
    texts()[3].click();
    expect(editor()?.value).toBe("Alustame siis.");
  });

  it("is not offered while a capture runs", async () => {
    const panel = await loadPanel(freshBackground({ snapshot: transcript() }));
    panel.byId<HTMLButtonElement>("et-transcriber-start").click();
    await panel.settle();
    expect(edit(panel).hidden).toBe(true);
    panel.root.querySelectorAll<HTMLElement>(".et-text")[0].click();
    expect(panel.root.querySelector(".et-text-editor")).toBeNull();
  });
});

describe("clearing", () => {
  it("empties the panel and parks the empty state at once, so a reload cannot bring it back", async () => {
    const background = freshBackground({ snapshot: transcript() });
    const panel = await loadPanel(background);
    panel.byId<HTMLButtonElement>("et-transcriber-clear").click();
    await panel.settle();
    expect(rows(panel)).toEqual([]);
    expect(background.snapshot?.lines).toEqual([]);
    expect(panel.byId<HTMLButtonElement>("et-transcriber-download-txt").disabled).toBe(true);
    const reloaded = await loadPanel(background);
    expect(rows(reloaded)).toEqual([]);
  });
});
