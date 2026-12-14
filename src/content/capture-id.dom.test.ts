// @vitest-environment jsdom
import { describe, expect, it } from "vitest";
import type { OverlayMessage } from "../types/messages/overlay";
import { finalLine, freshBackground, loadPanel, rows, type Panel } from "./panel-fixture";

// Two recordings in one panel, the second from a new offscreen document: its line numbers
// start again at 1, the same numbers the first recording's lines carry.
async function twoCaptures() {
  const panel = await loadPanel();
  const toggle = async () => {
    panel.byId<HTMLButtonElement>("et-transcriber-start").click();
    await panel.settle();
  };
  await toggle();
  panel.send({ target: "content", type: "TRANSCRIBE_OVERLAY_CAPTURE_STARTED", captureId: "capture-a" });
  panel.send(finalLine("Esimese hõive esimene lause.", 1000, 1, 1, "capture-a"));
  panel.send(finalLine("Esimese hõive teine lause.", 5000, 2, 1, "capture-a"));
  await panel.settle();
  await toggle();
  await toggle();
  panel.send({ target: "content", type: "TRANSCRIBE_OVERLAY_CAPTURE_STARTED", captureId: "capture-b" });
  panel.send(finalLine("Teise hõive esimene lause.", 1000, 1, 1, "capture-b"));
  await panel.settle();
  return panel;
}

const relabel = (captureId: string, seq: number): OverlayMessage => ({
  target: "content",
  type: "TRANSCRIBE_OVERLAY_RELABEL",
  captureId,
  assignments: [{ seq, speakerId: "speaker-2", speakerLabel: "Kõneleja 2", speakerConfidence: 0.9 }]
});

const speakers = (panel: Panel) => rows(panel).map(([speaker]) => speaker);

describe("a capture's own lines", () => {
  it("ignores delayed live and final text from the previous capture", async () => {
    const panel = await twoCaptures();
    const before = rows(panel);
    panel.send({ target: "content", type: "TRANSCRIBE_OVERLAY_TEXT", area: "live", channel: "tab", captureId: "capture-a", text: "vana live" });
    panel.send(finalLine("Vana hilinenud lõplik rida.", 9000, 3, 1, "capture-a"));
    await panel.settle();

    expect(rows(panel)).toEqual(before);
    expect(panel.byId("et-transcriber-live").textContent).not.toContain("vana live");

    panel.send({ target: "content", type: "TRANSCRIBE_OVERLAY_TEXT", area: "live", channel: "tab", captureId: "capture-b", text: "uus live" });
    await panel.settle();
    expect(panel.byId("et-transcriber-live").textContent).toContain("Uus live");
    panel.send(finalLine("Uue hõive järgmine rida.", 5000, 2, 1, "capture-b"));
    await panel.settle();
    expect(rows(panel).map(([, text]) => text)).toContain("Uue hõive järgmine rida.");
  });

  it("restores the active capture id when the panel is reinjected", async () => {
    const panel = await loadPanel(freshBackground({ status: "Listening", captureId: "capture-a" }));
    panel.send(finalLine("Sama hõive jätkub.", 1000, 1, 1, "capture-a"));
    panel.send(finalLine("Vale hõive ei ilmu.", 2000, 2, 1, "capture-b"));
    await panel.settle();
    expect(rows(panel).map(([, text]) => text)).toEqual(["Sama hõive jätkub."]);
  });

  it("relabels the lines of the capture it names, not another's with the same number", async () => {
    const panel = await twoCaptures();
    panel.send(relabel("capture-b", 1));
    await panel.settle();
    expect(speakers(panel)).toEqual(["Kõneleja 1", "Kõneleja 1", "Kõneleja 2"]);
  });

  it("takes nothing from a capture the panel has moved on from", async () => {
    const panel = await twoCaptures();
    panel.send(relabel("capture-a", 2));
    panel.send({
      target: "content",
      type: "TRANSCRIBE_OVERLAY_PROFILE_MAP",
      captureId: "capture-a",
      entries: [{ speakerId: "speaker-1", profileIds: ["p-1"], name: "Saatejuht" }]
    });
    await panel.settle();
    expect(speakers(panel)).toEqual(["Kõneleja 1", "Kõneleja 1", "Kõneleja 1"]);
  });

  it("joins a split word within the capture it names, and leaves the other alone", async () => {
    const panel = await loadPanel();
    const toggle = async () => {
      panel.byId<HTMLButtonElement>("et-transcriber-start").click();
      await panel.settle();
    };
    await toggle();
    panel.send({ target: "content", type: "TRANSCRIBE_OVERLAY_CAPTURE_STARTED", captureId: "capture-a" });
    panel.send(finalLine("Räägime andmebaa", 1000, 1, 1, "capture-a"));
    panel.send(finalLine("sid üle.", 20_000, 2, 2, "capture-a"));
    await panel.settle();
    await toggle();
    await toggle();
    panel.send({ target: "content", type: "TRANSCRIBE_OVERLAY_CAPTURE_STARTED", captureId: "capture-b" });
    panel.send(finalLine("Uued andmebaa", 1000, 1, 1, "capture-b"));
    panel.send(finalLine("sid on siin.", 20_000, 2, 2, "capture-b"));
    await panel.settle();
    await toggle();

    panel.send({
      target: "content",
      type: "TRANSCRIBE_OVERLAY_RETEXT",
      captureId: "capture-b",
      examined: 1,
      joins: [{ firstSeq: 1, secondSeq: 2, first: "andmebaa", second: "sid", joined: "andmebaasid" }]
    });
    await panel.settle();
    expect(rows(panel).map(([, text]) => text)).toEqual(["Räägime andmebaa", "sid üle.", "Uued andmebaasid", "on siin."]);
  });
});
