import { describe, expect, it } from "vitest";
import { CaptureStatus, SILENT_STREAM_MESSAGE } from "./capture-status";

// The status line these parts produce is what the background and the panel read today, so
// each case below is a line the old writers sent, pinned.
describe("CaptureStatus", () => {
  it("says what the models are doing while they load", () => {
    const status = new CaptureStatus();
    expect(status.message()).toEqual({ status: "Loading model" });
    status.model("asr", "Laen: zipformer");
    status.model("speaker", "laen");
    expect(status.message()).toEqual({ status: "Loading model", detail: "asr: Laen: zipformer · kõneleja: laen" });
  });

  it("listens with nothing to add, and drops the model notes once running", () => {
    const status = new CaptureStatus();
    status.model("asr", "valmis");
    status.running();
    expect(status.message()).toEqual({ status: "Listening" });
  });

  it("waits for audio while the stream is silent, and listens again when it comes back", () => {
    const status = new CaptureStatus();
    status.running();
    status.setSilent(true);
    expect(status.message()).toEqual({
      status: "Waiting for audio",
      detail: SILENT_STREAM_MESSAGE,
      detailParts: [{ text: SILENT_STREAM_MESSAGE, active: true, kind: "status" }]
    });
    status.setSilent(false);
    expect(status.message()).toEqual({ status: "Listening" });
  });

  it("adds a rolling pass beside the standing notes, and takes only its own note down", () => {
    const status = new CaptureStatus();
    status.running();
    status.setBacklog(12);
    const first = status.speakerWorkStarted();
    const second = status.speakerWorkStarted();
    expect(status.message()).toEqual({
      status: "Listening",
      detail: "tuvastatud, klasterdamata: 12 · tuvastan kõnelejaid",
      detailParts: [
        { text: "tuvastatud, klasterdamata: 12", active: false, kind: "status" },
        { text: "tuvastan kõnelejaid", active: true, kind: "speaker-work" }
      ]
    });
    first();
    first();
    expect(status.message().detail).toContain("tuvastan kõnelejaid");
    second();
    expect(status.message()).toEqual({
      status: "Listening",
      detail: "tuvastatud, klasterdamata: 12",
      detailParts: [{ text: "tuvastatud, klasterdamata: 12", active: false, kind: "status" }]
    });
  });

  it("keeps the rolling pass's note on a silent stream, where it used to restore the wrong status", () => {
    const status = new CaptureStatus();
    status.running();
    const done = status.speakerWorkStarted();
    // The stream went silent while the pass ran. The old writer restored the status it
    // had seen before the pass - Listening - over the warning.
    status.setSilent(true);
    done();
    expect(status.message().status).toBe("Waiting for audio");
  });

  it("reports the error that ended the capture, and only that", () => {
    const status = new CaptureStatus();
    status.running();
    status.setSilent(true);
    status.fail("ASR ei käivitunud: no wasm");
    expect(status.message()).toEqual({ status: "Error", detail: "ASR ei käivitunud: no wasm" });
  });
});
