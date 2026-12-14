// @vitest-environment jsdom
import { afterEach, describe, expect, it } from "vitest";
import { audioNow, finalLine, freshBackground, loadPanel, parkNow, playingVideo, rows, type Panel } from "./panel-fixture";

let stopVideo: (() => void) | undefined;
afterEach(() => {
  stopVideo?.();
  stopVideo = undefined;
});

const start = async (panel: Panel) => {
  panel.byId<HTMLButtonElement>("et-transcriber-start").click();
  // The first media-clock probe goes out as the capture starts.
  await panel.settle(80);
};
const stop = async (panel: Panel) => {
  panel.byId<HTMLButtonElement>("et-transcriber-start").click();
  await panel.settle();
};
// A memo: the tab switched off. A panel always opens on the tab.
const memo = async (panel: Panel) => {
  panel.root.querySelector<HTMLButtonElement>(`#et-transcriber-source [data-source="tab"]`)?.click();
  await panel.settle();
};
const timestamps = (panel: Panel) => Array.from(panel.root.querySelectorAll(".et-line .et-ts")).map((ts) => ts.textContent);

describe("the media clock", () => {
  it("puts a tab line on the video's timeline", async () => {
    const background = freshBackground();
    stopVideo = playingVideo(background, 120);
    const panel = await loadPanel(background);
    await start(panel);
    // The video has played on meanwhile: the line is where the video was when it was said.
    const spokenAt = audioNow(background);
    panel.send(finalLine("Video kaks minutit sees.", spokenAt, 1));
    await panel.settle();
    const seconds = 120 + Math.floor(spokenAt / 1000);
    expect(timestamps(panel)).toEqual([`${String(Math.floor(seconds / 60)).padStart(2, "0")}:${String(seconds % 60).padStart(2, "0")}`]);
    expect(panel.hints()).toContain("aeg: meedia | algusest");
    const active = Array.from(panel.root.querySelectorAll(".et-status-segment-active")).map((segment) => segment.textContent?.trim());
    expect(active).toContain("meedia");
    expect(active).not.toContain("algusest");
  });

  it("keeps a microphone line off the video's timeline, even with the video playing", async () => {
    const background = freshBackground({ source: "mic", lastSource: "mic" });
    stopVideo = playingVideo(background, 120);
    const panel = await loadPanel(background);
    await memo(panel);
    await start(panel);
    panel.send(finalLine("Memo sama video kõrval.", audioNow(background) + 1500, 1));
    await panel.settle();
    expect(timestamps(panel)).toEqual(["00:01"]);
    expect(panel.sent.some((message) => message.type === "TRANSCRIBE_CLOCK_PING")).toBe(false);
    // And a stopped memo's timestamps do not seek the video.
    await stop(panel);
    expect(panel.root.querySelectorAll(".et-ts-seek").length).toBe(0);
  });

  it("puts the lines a reload's Stop delivers on the video's time, joined to the last one", async () => {
    // The capture starts four minutes into the video; the page reloads twenty seconds in.
    const background = freshBackground();
    stopVideo = playingVideo(background, 240);
    const first = await loadPanel(background);
    await start(first);
    first.send(finalLine("Loengus räägiti sellest, et", audioNow(background), 1));
    await first.settle();
    expect(timestamps(first)).toEqual(["04:00"]);
    await parkNow(first);
    const lastAudioMs = audioNow(background) + 20_000;

    // The Stop's last line reaches the new panel, which never probed the clock - and whose
    // page has not started its player again.
    stopVideo?.();
    stopVideo = undefined;
    background.status = "Idle";
    const reloaded = await loadPanel(background);
    reloaded.send(finalLine("andmebaasid on olulised.", lastAudioMs, 2));
    await reloaded.settle();
    expect(reloaded.root.querySelector(".et-divider")).toBeNull();
    expect(rows(reloaded).map(([, text]) => text)).toEqual(["Loengus räägiti sellest, et andmebaasid on olulised."]);
  });

  it("does not hand a carried video offset to a microphone recording started after the reload", async () => {
    const background = freshBackground();
    stopVideo = playingVideo(background, 240);
    const first = await loadPanel(background);
    await start(first);
    first.send(finalLine("Vahekaardi lause.", audioNow(background), 1));
    await first.settle();
    await parkNow(first);

    Object.assign(background, { status: "Idle", source: "mic", lastSource: "tab" });
    const reloaded = await loadPanel(background);
    await memo(reloaded);
    await start(reloaded);
    reloaded.send(finalLine("Memo lause.", 1500, 2));
    await reloaded.settle();
    expect(timestamps(reloaded)).toEqual(["04:00", "00:01"]);
  });

  it("makes a finished tab line's timestamp seek the video", async () => {
    const background = freshBackground();
    stopVideo = playingVideo(background, 30);
    const panel = await loadPanel(background);
    await start(panel);
    panel.send(finalLine("Siia saab tagasi hüpata.", audioNow(background), 1));
    await panel.settle();
    await stop(panel);
    expect(panel.root.querySelectorAll(".et-ts-seek").length).toBe(1);
  });
});

describe("the latency readout", () => {
  it("says how far behind speech the text is while a partial waits, and nothing when stopped", async () => {
    const background = freshBackground();
    stopVideo = playingVideo(background, 60);
    const panel = await loadPanel(background);
    const latency = panel.byId("et-transcriber-latency");
    expect(latency.hidden).toBe(true);

    await start(panel);
    panel.send({ target: "content", type: "TRANSCRIBE_OVERLAY_TEXT", area: "live", channel: "tab", captureId: "capture-test", text: "pooleli lause", atMs: audioNow(background) - 1500 });
    await panel.settle();
    expect(latency.hidden).toBe(false);
    expect(latency.textContent).toMatch(/^1\.\d s taga$/);

    await stop(panel);
    expect(latency.hidden).toBe(true);
    expect(latency.textContent).toBe("");
  });
});

describe("the status line", () => {
  it("names the state in Estonian and shows the pipeline's own notes", async () => {
    const panel = await loadPanel();
    await start(panel);
    panel.send({ target: "content", type: "TRANSCRIBE_OVERLAY_STATUS", status: "Waiting for audio", detail: "vahekaart on vaikne" });
    await panel.settle();
    expect(panel.root.querySelector(".et-status-main")?.textContent).toBe("Ootan heli");
    expect(panel.hints()).toContain("vahekaart on vaikne");

    panel.send({
      target: "content",
      type: "TRANSCRIBE_OVERLAY_STATUS",
      status: "Listening",
      detailParts: [{ text: "täpsustan kõnelejaid", active: true, kind: "speaker-work" }]
    });
    await panel.settle();
    const work = Array.from(panel.root.querySelectorAll(".et-status-hint")).find((hint) => hint.textContent?.includes("tuvastan kõnelejaid"));
    expect(work?.classList.contains("et-status-hint-active")).toBe(true);
  });

  it("mutes the tab for the listener only from its 'vaigista'", async () => {
    const panel = await loadPanel();
    await start(panel);
    const mute = () =>
      Array.from(panel.root.querySelectorAll<HTMLButtonElement>("button.et-status-hint")).find((button) =>
        button.textContent?.includes("vaigist")
      );
    mute()?.click();
    await panel.settle();
    expect(panel.sent.filter((message) => message.type === "TRANSCRIBE_SET_MONITOR_MUTED")).toEqual([
      { target: "background", type: "TRANSCRIBE_SET_MONITOR_MUTED", muted: true }
    ]);
    expect(mute()?.textContent?.trim()).toBe("vaigistatud");
  });

  it("shows an error's text once the capture has failed", async () => {
    const panel = await loadPanel();
    panel.send({ target: "content", type: "TRANSCRIBE_OVERLAY_STATUS", status: "Error", detail: "Helihõive katkes ootamatult." });
    await panel.settle();
    expect(panel.root.querySelector(".et-status-main")?.textContent).toBe("Viga");
    expect(panel.hints()).toContain("Helihõive katkes ootamatult.");
    expect(panel.byId<HTMLButtonElement>("et-transcriber-start").textContent).toBe("Alusta");
  });

  it("will not start over a capture running in another tab, and offers the way there", async () => {
    const panel = await loadPanel(
      freshBackground({ capturingElsewhere: true, detail: "Hõive käib teises vahekaardis." })
    );
    const startButton = panel.byId<HTMLButtonElement>("et-transcriber-start");
    expect(startButton.disabled).toBe(true);
    expect(panel.byId("et-transcriber-focus-tab").hidden).toBe(false);
    expect(panel.hints()).toContain("Hõive käib teises vahekaardis.");
    panel.byId<HTMLButtonElement>("et-transcriber-focus-tab").click();
    await panel.settle();
    expect(panel.sent.some((message) => message.type === "TRANSCRIBE_FOCUS_CAPTURE_TAB")).toBe(true);
    expect(rows(panel)).toEqual([]);
  });
});
