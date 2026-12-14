// @vitest-environment jsdom
// The two switches beside Start - Vahekaart and Mikrofon - instead of a choice of one
// (ARCHITECTURE.md, stage 2, step 3). A panel always opens on the tab with the microphone
// off; the microphone joins a running tab capture and leaves it again; the tab switched off
// makes a memo.
import { describe, expect, it } from "vitest";
import type { OverlayMessage } from "../types/messages/overlay";
import { freshBackground, loadPanel, rows, type Panel } from "./panel-fixture";

const switchOf = (panel: Panel, source: "tab" | "mic") =>
  panel.root.querySelector<HTMLButtonElement>(`#et-transcriber-source [data-source="${source}"]`)!;
const pressed = (panel: Panel) => ({
  tab: switchOf(panel, "tab").getAttribute("aria-pressed") === "true",
  mic: switchOf(panel, "mic").getAttribute("aria-pressed") === "true"
});
const click = async (panel: Panel, source: "tab" | "mic") => {
  switchOf(panel, source).click();
  await panel.settle();
};
const toggleCapture = async (panel: Panel) => {
  panel.byId<HTMLButtonElement>("et-transcriber-start").click();
  await panel.settle();
};
// Red while it listens: the switch is the microphone's mark.
const listening = (panel: Panel) => switchOf(panel, "mic").classList.contains("et-source-live");
const muted = (panel: Panel) => switchOf(panel, "mic").classList.contains("et-source-muted");
const microphoneCommands = (panel: Panel) =>
  panel.sent.flatMap((message) => (message.type === "TRANSCRIBE_SET_MICROPHONE" ? [message.on] : []));

describe("the source switches", () => {
  it("are two switches of their own, each with its dot, and no label in front", async () => {
    const panel = await loadPanel();
    const group = panel.root.querySelector("#et-transcriber-source")!;
    expect(group.textContent?.trim().replace(/\s+/g, " ")).toBe("Vahekaart Mikrofon");
    expect(group.getAttribute("role")).toBe("group");
    // Both read as on/off: the tab's on, the microphone's off.
    expect(switchOf(panel, "tab").classList.contains("et-source-on")).toBe(true);
    expect(switchOf(panel, "mic").classList.contains("et-source-on")).toBe(false);
    // The microphone's level is a bar in its own switch, hidden until it listens.
    expect(switchOf(panel, "mic").querySelector("#et-transcriber-mic-level")?.hasAttribute("hidden")).toBe(true);
  });

  it("open on the tab with the microphone off, whatever the last recording was", async () => {
    const background = freshBackground({ source: "mic", lastSource: "mic" });
    const panel = await loadPanel(background);
    expect(pressed(panel)).toEqual({ tab: true, mic: false });
    expect(background.source).toBe("tab");
  });

  it("switch the microphone into a running tab capture, and after that mute and unmute it", async () => {
    const panel = await loadPanel();
    await toggleCapture(panel);
    expect(switchOf(panel, "tab").disabled).toBe(true);
    expect(switchOf(panel, "mic").disabled).toBe(false);

    await click(panel, "mic");
    expect(microphoneCommands(panel)).toEqual([true]);
    expect(pressed(panel)).toEqual({ tab: true, mic: true });
    // Both are on: the switch red, the meter, and the tab's one "vaigista". No second mark
    // on the status line says the same thing again.
    expect(listening(panel)).toBe(true);
    expect(panel.hints()).toContain("aeg: meedia | algusest");
    expect(panel.hints().some((hint) => hint.startsWith("mikrofon"))).toBe(false);
    expect(panel.hints().filter((hint) => hint === "vaigista")).toHaveLength(1);
    expect(panel.byId("et-transcriber-mic-level").hidden).toBe(false);

    // Off, once it is in, is a mute: the device stays open, nothing is reopened - which a
    // headset may answer by dropping a meeting's own mute.
    await click(panel, "mic");
    expect(microphoneCommands(panel)).toEqual([true]);
    expect(panel.background.micMuted).toBe(true);
    expect(pressed(panel)).toEqual({ tab: true, mic: false });
    expect(muted(panel)).toBe(true);
    expect(listening(panel)).toBe(false);
    expect(switchOf(panel, "mic").textContent).toBe("Mikrofon");
    expect(panel.background.monitorMuted).toBe(false);

    await click(panel, "mic");
    expect(panel.background.micMuted).toBe(false);
    expect(pressed(panel)).toEqual({ tab: true, mic: true });
    expect(muted(panel)).toBe(false);
    expect(listening(panel)).toBe(true);
  });

  it("switch in a microphone chosen before Start right after it, and are off again after Stop", async () => {
    const panel = await loadPanel();
    await click(panel, "mic");
    expect(pressed(panel)).toEqual({ tab: true, mic: true });
    expect(panel.background.source).toBe("tab");
    await toggleCapture(panel);
    expect(microphoneCommands(panel)).toEqual([true]);
    expect(panel.background.micOn).toBe(true);

    await toggleCapture(panel);
    expect(pressed(panel)).toEqual({ tab: true, mic: false });
  });

  it("make a memo with the tab off, and never leave both off", async () => {
    const panel = await loadPanel();
    await click(panel, "tab");
    expect(pressed(panel)).toEqual({ tab: false, mic: true });
    expect(panel.background.source).toBe("mic");
    // The microphone is the only one on: clicking it does not switch everything off.
    await click(panel, "mic");
    expect(pressed(panel)).toEqual({ tab: false, mic: true });

    await toggleCapture(panel);
    expect(microphoneCommands(panel)).toEqual([]);
    expect(switchOf(panel, "tab").disabled).toBe(true);
    expect(listening(panel)).toBe(true);
    // In a memo too, the switch is the microphone's mute; the status line has no other.
    expect(panel.hints()).not.toContain("vaigista");
    await click(panel, "mic");
    expect(panel.background.micMuted).toBe(true);
    expect(muted(panel)).toBe(true);
  });

  it("say why when the microphone would not join, and the capture goes on", async () => {
    const panel = await loadPanel(freshBackground({ refuseMicrophone: true }));
    await toggleCapture(panel);
    await click(panel, "mic");
    expect(pressed(panel)).toEqual({ tab: true, mic: false });
    expect(panel.hints()).toContain("Mikrofoni kasutamiseks on vaja sinu luba.");
    expect(panel.background.status).toBe("Listening");
  });
});

describe("the microphone's lines", () => {
  type TextMessage = Extract<OverlayMessage, { type: "TRANSCRIBE_OVERLAY_TEXT" }>;
  const micLine = (text: string, atMs: number, seq: number): TextMessage => ({
    target: "content",
    type: "TRANSCRIBE_OVERLAY_TEXT",
    area: "final",
    channel: "mic",
    captureId: "capture-test",
    text,
    seq,
    atMs,
    speakerId: "microphone",
    speakerLabel: "Mikrofon",
    speakerConfidence: 0
  });
  const tabLine = (text: string, atMs: number, seq: number, speaker: number): TextMessage => ({
    ...micLine(text, atMs, seq),
    channel: "tab",
    speakerId: `speaker-${speaker}`,
    speakerLabel: `Kõneleja ${speaker}`,
    speakerConfidence: 0.9
  });
  const menuItems = async (panel: Panel, row: number) => {
    panel.root.querySelectorAll<HTMLElement>(".et-line")[row].querySelector<HTMLButtonElement>("button.et-speaker")?.click();
    await panel.settle();
    return Array.from(panel.root.querySelectorAll(".et-menu .et-menu-item-label")).map((label) => label.textContent ?? "");
  };

  it("are Mikrofon's, which no tab speaker is merged into or moved to, nor it into them", async () => {
    const panel = await loadPanel();
    await toggleCapture(panel);
    panel.send(tabLine("Vahekaart ütleb.", 1000, 1, 1));
    panel.send(micLine("Mina vastan.", 3000, 2));
    panel.send(tabLine("Teine räägib.", 6000, 3, 2));
    await panel.settle();
    await toggleCapture(panel);
    expect(rows(panel).map(([speaker]) => speaker)).toEqual(["Kõneleja 1", "Mikrofon", "Kõneleja 2"]);

    const fromTab = await menuItems(panel, 0);
    expect(fromTab.some((item) => item.startsWith("Mikrofon"))).toBe(false);
    expect(fromTab.some((item) => item.startsWith("Kõneleja 2"))).toBe(true);
    panel.root.querySelector<HTMLElement>(".et-menu")?.remove();

    const fromMic = await menuItems(panel, 1);
    expect(fromMic.some((item) => item.startsWith("Kõneleja"))).toBe(false);
  });
});
