// @vitest-environment jsdom
import { describe, expect, it } from "vitest";
import type { OverlayMessage } from "../types/messages/overlay";
import { finalLine, freshBackground, loadPanel, parkedTranscript, parkNow, type Panel } from "./panel-fixture";

const PAGE = location.href;

async function record(panel: Panel, lines: Array<[string, number]>, firstSeq: number) {
  panel.byId<HTMLButtonElement>("et-transcriber-start").click();
  await panel.settle();
  // A memo's lines come from its one channel, the microphone.
  const channel = panel.background.source;
  lines.forEach(([text, atMs], index) => panel.send({ ...finalLine(text, atMs, firstSeq + index), channel } as OverlayMessage));
  await panel.settle();
}

async function stop(panel: Panel) {
  panel.byId<HTMLButtonElement>("et-transcriber-start").click();
  await panel.settle();
}

// The source for the next recording, through the switches: the tab off is a memo.
async function choose(panel: Panel, source: "tab" | "mic") {
  const tab = panel.root.querySelector<HTMLButtonElement>(`#et-transcriber-source [data-source="tab"]`)!;
  if ((source === "mic") === (tab.getAttribute("aria-pressed") === "true")) {
    tab.click();
    await panel.settle();
  }
}

async function exportJson(panel: Panel, scope: string = "all") {
  const select = panel.byId<HTMLSelectElement>("et-transcriber-export-scope");
  if (!select.hidden) {
    select.value = scope;
    select.dispatchEvent(new Event("change"));
  }
  panel.byId<HTMLButtonElement>("et-transcriber-download-json").click();
  await panel.settle();
  const download = panel.downloads.at(-1);
  if (!download) {
    throw new Error("No download");
  }
  return { name: download.name, json: JSON.parse(download.text) as { source: string; lines: Array<{ text: string }> } };
}

describe("capture sources in the panel", () => {
  it("keeps each recording's own source through tab, microphone and tab again", async () => {
    const panel = await loadPanel();

    await record(panel, [["Vahekaardi esimene lause.", 1000]], 1);
    expect(panel.hints()).toEqual(expect.arrayContaining(["aeg: meedia | algusest", "vaigista"]));
    expect(panel.root.querySelector('#et-transcriber-source [data-source="mic"]')?.classList.contains("et-source-live")).toBe(false);
    await stop(panel);
    expect((await exportJson(panel)).json.source).toBe(PAGE);

    // Choosing the microphone is about the next recording. The finished one keeps its
    // confidence chips, and a count change must not re-cluster it into one voice.
    await choose(panel, "mic");
    expect(panel.root.querySelectorAll(".et-conf").length).toBe(1);
    const speakers = panel.byId<HTMLSelectElement>("et-transcriber-speakers");
    speakers.value = "2";
    speakers.dispatchEvent(new Event("change"));
    await panel.settle();
    expect(panel.sent.some((message) => message.type === "TRANSCRIBE_RECLUSTER")).toBe(false);

    await record(panel, [["Memo esimene lause.", 2000]], 2);
    // The Mikrofon switch, red while it listens, is the microphone's mark and its mute: a
    // memo has no separate "vaigista".
    expect(panel.root.querySelector('#et-transcriber-source [data-source="mic"]')?.classList.contains("et-source-live")).toBe(true);
    expect(panel.hints()).toContain("aeg: algusest");
    expect(panel.hints()).not.toContain("vaigista");
    expect(panel.byId("et-transcriber-mic-level").hidden).toBe(false);
    await stop(panel);
    expect(panel.byId("et-transcriber-mic-level").hidden).toBe(true);
    expect(panel.root.querySelector(".et-divider")?.textContent).toMatch(/^Mikrofon · /);

    // The whole transcript came partly from the page; the memo part alone did not.
    expect((await exportJson(panel)).json.source).toBe(PAGE);
    const memo = await exportJson(panel, "1");
    expect(memo.json.source).toBe("microphone");
    expect(memo.json.lines.map((line) => line.text)).toEqual(["Memo esimene lause."]);
    expect(memo.name).toMatch(/-memo\.json$/);
    const tabPart = await exportJson(panel, "0");
    expect(tabPart.json.source).toBe(PAGE);

    await choose(panel, "tab");
    await record(panel, [["Vahekaardi teine lause.", 3000]], 3);
    expect(panel.hints()).toEqual(expect.arrayContaining(["aeg: meedia | algusest", "vaigista"]));
    expect(panel.root.querySelector('#et-transcriber-source [data-source="mic"]')?.classList.contains("et-source-live")).toBe(false);
    await stop(panel);
    expect(panel.root.querySelectorAll(".et-divider").length).toBe(2);
  });

  it("never joins a new recording's first line onto the last one's", async () => {
    // The hard case: the first recording ends mid-sentence, the same speaker id comes back,
    // and the new recording's clock starts at zero, so no time gap stands in the way.
    const panel = await loadPanel();
    await record(panel, [["vahekaardi jutt jäi pooleli", 60_000]], 1);
    await stop(panel);
    await choose(panel, "mic");
    await record(panel, [["memo algab siit", 500]], 2);
    await stop(panel);

    const rows = Array.from(panel.root.querySelectorAll(".et-line .et-text")).map((row) => row.textContent);
    expect(rows).toEqual(["Vahekaardi jutt jäi pooleli", "Memo algab siit"]);
    expect(panel.root.querySelector(".et-divider")?.textContent).toMatch(/^Mikrofon · /);
    expect((await exportJson(panel, "1")).json.source).toBe("microphone");
    expect((await exportJson(panel, "0")).json.source).toBe(PAGE);
  });

  it("names an export with the page's lines after the page, even when a memo came first", async () => {
    document.title = "Loeng neli";
    // A panel opens on the tab, whatever was recorded last; the memo is chosen here.
    const panel = await loadPanel(freshBackground({ source: "mic", lastSource: "mic" }));
    await choose(panel, "mic");
    await record(panel, [["Memo enne loengut.", 1000]], 1);
    await stop(panel);
    await choose(panel, "tab");
    await record(panel, [["Loengu esimene lause.", 2000]], 2);
    await stop(panel);

    const whole = await exportJson(panel);
    expect(whole.json.source).toBe(PAGE);
    expect(whole.name).toMatch(/-loeng-neli\.json$/);
    expect((await exportJson(panel, "0")).name).toMatch(/-memo\.json$/);
    expect((await exportJson(panel, "1")).name).toMatch(/-loeng-neli\.json$/);
    // The panel's own origin line still says where the transcript began.
    expect(panel.byId("et-transcriber-origin").textContent).toMatch(/^memo · /);
  });

  it("names a memo 'microphone' after the page is reloaded", async () => {
    const background = freshBackground({ source: "mic", lastSource: "mic", speakerCounts: { tab: 0, mic: 1 } });
    const first = await loadPanel(background);
    await choose(first, "mic");
    await record(first, [["Ainult memo.", 1500]], 1);
    await stop(first);
    window.dispatchEvent(new Event("pagehide"));
    await first.settle();
    expect(background.snapshot?.lines).toHaveLength(1);

    const reloaded = await loadPanel(background);
    expect(reloaded.root.querySelectorAll(".et-line").length).toBe(1);
    // The reloaded panel opens on the tab; the memo's pinned count applies once it is the
    // microphone again that is chosen.
    await choose(reloaded, "mic");
    const exported = await exportJson(reloaded);
    expect(exported.json.source).toBe("microphone");
    expect(exported.name).toMatch(/-memo\.json$/);
    // Pinned to one speaker by the user, the memo shows no confidence percentages.
    expect(reloaded.root.querySelectorAll(".et-conf").length).toBe(0);
  });

  it("keeps no page address for a memo, and takes the page's once its audio joins", async () => {
    const background = freshBackground({ source: "mic", lastSource: "mic" });
    const panel = await loadPanel(background);
    await choose(panel, "mic");
    await record(panel, [["Memo ilma leheta.", 1000]], 1);
    await stop(panel);
    expect((await parkNow(panel))?.origin).not.toHaveProperty("host");

    await choose(panel, "tab");
    await record(panel, [["Nüüd lehe heli.", 2000]], 2);
    await stop(panel);
    expect((await parkNow(panel))?.origin?.host).toBe(location.host);
  });

  it("never says a memo was left behind on another page", async () => {
    const memo = parkedTranscript([["Memo teiselt lehelt.", 1000, 1]]);
    const { host: _host, ...memoOrigin } = memo.origin!;
    const restored = await loadPanel(freshBackground({ snapshot: { ...memo, origin: { ...memoOrigin, title: "memo", source: "mic" } } }));
    expect(restored.byId("et-transcriber-origin").textContent).not.toMatch(/oled nüüd mujal/);

    // A tab transcript from another page still says so.
    const page = await loadPanel(freshBackground({ snapshot: parkedTranscript([["Leht mujal.", 1000, 1]]) }));
    expect(page.byId("et-transcriber-origin").textContent).toMatch(/oled nüüd mujal/);
  });

  it("shows the microphone as the capture's source when the panel is injected mid-recording", async () => {
    // The choice already says tab again, but the running capture started on the microphone.
    const panel = await loadPanel(freshBackground({ status: "Listening", source: "tab", lastSource: "mic" }));
    expect(panel.root.querySelector('#et-transcriber-source [data-source="mic"]')?.classList.contains("et-source-live")).toBe(true);
    expect(panel.hints()).not.toContain("aeg: meedia | algusest");
  });
});
