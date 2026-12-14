// @vitest-environment jsdom
import { describe, expect, it } from "vitest";
import type { TranscriptSnapshot } from "../types/messages/overlay";
import type { StoredVoiceSummary } from "../types/messages/speaker";
import { freshBackground, loadPanel, parkedTranscript, rows, type Panel } from "./panel-fixture";

const voices = (): StoredVoiceSummary[] => [
  {
    id: "host",
    name: "Saatejuht",
    seconds: 312,
    prints: [
      { id: "p-host-1", seconds: 200, lastHeardAt: Date.UTC(2026, 8, 20), agreement: 0.81 },
      { id: "p-host-2", seconds: 112, lastHeardAt: Date.UTC(2026, 8, 12), agreement: 0.93, duplicate: true }
    ]
  },
  { id: "guest", name: "Külaline", seconds: 45, prints: [{ id: "p-guest", seconds: 45, lastHeardAt: Date.UTC(2026, 8, 25) }] }
];

const button = (panel: Panel) => panel.byId<HTMLButtonElement>("et-transcriber-remember-voices");
const list = (panel: Panel) => panel.byId<HTMLDivElement>("et-transcriber-voice-list");
const names = (panel: Panel) => Array.from(list(panel).querySelectorAll(".et-voice-name")).map((name) => name.textContent);
const clickIn = async (panel: Panel, selector: string, index = 0) => {
  list(panel).querySelectorAll<HTMLButtonElement>(selector)[index]?.click();
  await panel.settle();
};

describe("the voice memory list", () => {
  it("says what is stored even while memory is off, and switching it on is asked for", async () => {
    const panel = await loadPanel(freshBackground({ voices: voices() }));
    expect(button(panel).textContent).toBe("Ei mäleta (2 salves)");
    expect(list(panel).hidden).toBe(true);

    button(panel).click();
    await panel.settle();
    expect(list(panel).hidden).toBe(false);
    expect(button(panel).getAttribute("aria-expanded")).toBe("true");
    expect(names(panel)).toEqual(["Saatejuht", "Külaline"]);
    expect(list(panel).querySelector(".et-voice-tally")?.textContent).toBe("2 inimest · 3 häälejälge");

    await clickIn(panel, ".et-voice-switch-button");
    expect(panel.sent.filter((message) => message.type === "TRANSCRIBE_SET_REMEMBER_VOICES")).toEqual([
      { target: "background", type: "TRANSCRIBE_SET_REMEMBER_VOICES", remember: true }
    ]);
    expect(button(panel).textContent).toBe("Mäletan 2 inimese häält");
    // Opting in is told about its risk where the user is looking.
    expect(panel.hints().some((hint) => hint.includes("võib üks inimene saada teise nime"))).toBe(true);
  });

  it("forgets one voice, or one print of it, without touching the rest", async () => {
    const background = freshBackground({ rememberVoices: true, voices: voices() });
    const panel = await loadPanel(background);
    button(panel).click();
    await panel.settle();

    // A voice with several prints opens to list them, each with its own ×.
    await clickIn(panel, ".et-voice-seconds", 0);
    expect(list(panel).querySelectorAll(".et-voice-print").length).toBe(2);
    expect(list(panel).querySelector(".et-voice-duplicate")?.textContent).toBe("0.93");
    const printRemove = list(panel).querySelectorAll<HTMLButtonElement>(".et-voice-print .et-voice-remove")[1];
    printRemove.click();
    await panel.settle();
    expect(background.voices.map((voice) => voice.prints.map((print) => print.id))).toEqual([["p-host-1"], ["p-guest"]]);

    // The whole person: every print behind them in one request.
    const rowsBefore = list(panel).querySelectorAll(".et-voice-row:not(.et-voice-print) .et-voice-remove");
    (rowsBefore[1] as HTMLButtonElement).click();
    await panel.settle();
    expect(names(panel)).toEqual(["Saatejuht"]);
  });

  it("asks twice before forgetting everyone", async () => {
    const background = freshBackground({ rememberVoices: true, voices: voices() });
    const panel = await loadPanel(background);
    button(panel).click();
    await panel.settle();
    await clickIn(panel, ".et-voice-forget-all");
    expect(background.voices).toHaveLength(2);
    expect(list(panel).querySelector(".et-voice-forget-all")?.textContent).toBe("Kindel? Kustuta kõik");
    await clickIn(panel, ".et-voice-forget-all");
    expect(background.voices).toHaveLength(0);
    expect(button(panel).textContent).toBe("Mäletan hääli");
    expect(list(panel).hidden).toBe(true);
  });
});

// A transcript whose speakers the voice store has already met.
function identified(overrides: Partial<TranscriptSnapshot>): TranscriptSnapshot {
  return {
    ...parkedTranscript([
      ["Tere tulemast.", 1000, 1],
      ["Aitäh kutsumast.", 5000, 2],
      ["Alustame siis.", 9000, 1]
    ]),
    ...overrides
  };
}

async function menuFor(panel: Panel, row: number): Promise<HTMLElement> {
  panel.root.querySelectorAll<HTMLElement>(".et-line")[row].querySelector<HTMLButtonElement>("button.et-speaker")?.click();
  await panel.settle();
  return panel.root.querySelector<HTMLElement>(".et-menu")!;
}

const itemsOf = (menu: HTMLElement) => Array.from(menu.querySelectorAll(".et-menu-item-label")).map((label) => label.textContent);

async function pick(panel: Panel, menu: HTMLElement, label: string) {
  Array.from(menu.querySelectorAll<HTMLButtonElement>("button"))
    .find((item) => item.querySelector(".et-menu-item-label")?.textContent === label)
    ?.click();
  await panel.settle();
}

describe("the speaker menu's stored voices", () => {
  const named = (): Partial<TranscriptSnapshot> => {
    const base = parkedTranscript([
      ["Tere tulemast.", 1000, 1],
      ["Aitäh kutsumast.", 5000, 2],
      ["Alustame siis.", 9000, 1]
    ]);
    return {
      lines: base.lines.map((line) => (line.speakerId === "speaker-1" ? { ...line, speakerLabel: "Saatejuht" } : line)),
      labels: [
        ["speaker-1", "Saatejuht"],
        ["speaker-2", "Kõneleja 2"]
      ],
      custom: ["speaker-1"],
      userNamed: []
    };
  };

  it("adds a print the store only offered to the voice it recognised", async () => {
    const background = freshBackground({
      rememberVoices: true,
      voices: voices(),
      snapshot: identified({ ...named(), profileLinks: [["speaker-1", ["p-host-1"]]], offeredLinks: [["speaker-1", "p-new"]] })
    });
    const panel = await loadPanel(background);
    const menu = await menuFor(panel, 0);
    expect(itemsOf(menu)).toContain("Jäta see ka Saatejuht hääleks");
    await pick(panel, menu, "Jäta see ka Saatejuht hääleks");
    expect(panel.sent.filter((message) => message.type === "TRANSCRIBE_NAME_VOICE")).toEqual([
      { target: "background", type: "TRANSCRIBE_NAME_VOICE", profileIds: ["p-new"], name: "Saatejuht" }
    ]);
    // Offered once: it is not in the menu to be written a second time.
    expect(itemsOf(await menuFor(panel, 0))).not.toContain("Jäta see ka Saatejuht hääleks");
  });

  it("confirms or dismisses a name the store only suggested", async () => {
    const snapshot = identified({ suggestedNames: [["speaker-2", "Külaline"]] });
    const panel = await loadPanel(freshBackground({ rememberVoices: true, voices: voices(), snapshot }));
    const chip = () => panel.root.querySelectorAll<HTMLElement>(".et-line")[1].querySelector(".et-speaker");
    expect(chip()?.classList.contains("et-speaker-suggested")).toBe(true);
    // The suggestion marks the chip with a "?"; it never becomes the label by itself.
    expect(rows(panel)[1][0]).toBe("Kõneleja 2 ?");

    await pick(panel, await menuFor(panel, 1), "See on Külaline");
    expect(rows(panel)[1][0]).toBe("Külaline");
    expect(chip()?.classList.contains("et-speaker-suggested")).toBe(false);

    const again = await loadPanel(freshBackground({ rememberVoices: true, voices: voices(), snapshot: identified({ suggestedNames: [["speaker-2", "Külaline"]] }) }));
    await pick(again, await menuFor(again, 1), "Ei ole Külaline");
    expect(rows(again)[1][0]).toBe("Kõneleja 2");
    expect(itemsOf(await menuFor(again, 1))).not.toContain("See on Külaline");
  });

  it("takes a stored name back, and unlearns only what this recording taught", async () => {
    const learnedHere = freshBackground({
      rememberVoices: true,
      voices: voices(),
      snapshot: identified({ ...named(), profileLinks: [["speaker-1", ["p-host-1", "p-learned"]]], learnedLinks: [["speaker-1", ["p-learned"]]] })
    });
    const panel = await loadPanel(learnedHere);
    await pick(panel, await menuFor(panel, 0), "Ei ole Saatejuht");
    expect(rows(panel).map(([speaker]) => speaker)).toEqual(["Kõneleja 1", "Kõneleja 2", "Kõneleja 1"]);
    expect(panel.sent.filter((message) => message.type === "TRANSCRIBE_FORGET_VOICE")).toEqual([
      { target: "background", type: "TRANSCRIBE_FORGET_VOICE", profileIds: ["p-learned"] }
    ]);

    // Named by an earlier recording only: nothing to unlearn, and the store is left alone.
    const earlier = await loadPanel(
      freshBackground({ rememberVoices: true, voices: voices(), snapshot: identified({ ...named(), profileLinks: [["speaker-1", ["p-host-1"]]] }) })
    );
    await pick(earlier, await menuFor(earlier, 0), "Ei ole Saatejuht");
    expect(earlier.sent.some((message) => message.type === "TRANSCRIBE_FORGET_VOICE")).toBe(false);
    expect(earlier.hints().some((hint) => hint.includes("salves jäi puutumata"))).toBe(true);
  });

  it("joins two linked speakers' voices in a merge, and taking it back parts them again", async () => {
    const panel = await loadPanel(
      freshBackground({
        rememberVoices: true,
        voices: voices(),
        snapshot: identified({ profileLinks: [["speaker-1", ["p-host-1"]], ["speaker-2", ["p-guest"]]] })
      })
    );
    const links = () =>
      panel.sent
        .filter((message) => message.type === "TRANSCRIBE_LINK_VOICES")
        .map((message) => ("profileIds" in message ? [message.profileIds, "identity" in message ? message.identity : undefined] : []));
    await pick(panel, await menuFor(panel, 1), "Kõneleja 1 (2 rida)");
    expect(links()).toEqual([[["p-guest", "p-host-1"], "p-host-1"]]);

    panel.byId<HTMLButtonElement>("et-transcriber-undo-merge").click();
    await panel.settle();
    expect(links().slice(1)).toEqual([
      [["p-guest"], "p-guest"],
      [["p-host-1"], "p-host-1"]
    ]);
    // A rename afterwards names only its own speaker's voice, not the pair.
    const menu = await menuFor(panel, 1);
    menu.querySelector<HTMLButtonElement>(".et-menu-edit")?.click();
    const input = menu.querySelector<HTMLInputElement>(".et-menu-input")!;
    input.value = "Külaline";
    input.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter" }));
    await panel.settle();
    expect(panel.sent.filter((message) => message.type === "TRANSCRIBE_NAME_VOICE").at(-1)).toMatchObject({ profileIds: ["p-guest"] });
  });

  it("pushes a rename onto the linked voice, and says so when there is none to push to", async () => {
    const linked = await loadPanel(
      freshBackground({ rememberVoices: true, voices: voices(), snapshot: identified({ profileLinks: [["speaker-2", ["p-guest"]]] }) })
    );
    const menu = await menuFor(linked, 1);
    menu.querySelector<HTMLButtonElement>(".et-menu-edit")?.click();
    const input = menu.querySelector<HTMLInputElement>(".et-menu-input")!;
    input.value = "Uus nimi";
    input.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter" }));
    await linked.settle();
    expect(linked.sent.filter((message) => message.type === "TRANSCRIBE_NAME_VOICE")).toEqual([
      { target: "background", type: "TRANSCRIBE_NAME_VOICE", profileIds: ["p-guest"], name: "Uus nimi" }
    ]);

    const unlinked = await loadPanel(
      freshBackground({ rememberVoices: true, voices: voices(), snapshot: identified({ notRemembered: [["speaker-2", "short"]] }) })
    );
    const second = await menuFor(unlinked, 1);
    second.querySelector<HTMLButtonElement>(".et-menu-edit")?.click();
    const field = second.querySelector<HTMLInputElement>(".et-menu-input")!;
    field.value = "Lühike";
    field.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter" }));
    await unlinked.settle();
    expect(unlinked.sent.some((message) => message.type === "TRANSCRIBE_NAME_VOICE")).toBe(false);
    expect(unlinked.hints().some((hint) => hint.includes("kõnet on liiga vähe"))).toBe(true);
    expect(rows(unlinked)[1][0]).toBe("Lühike");
  });
});
