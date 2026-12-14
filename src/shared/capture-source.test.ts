import { describe, expect, it } from "vitest";
import { CAPTURE_SOURCES, isCaptureSource, traitsOf } from "./capture-source";

describe("capture source traits", () => {
  it("knows exactly the two sources", () => {
    expect([...CAPTURE_SOURCES].sort()).toEqual(["mic", "tab"]);
    expect(isCaptureSource("tab")).toBe(true);
    expect(isCaptureSource("mic")).toBe(true);
    expect(isCaptureSource("both")).toBe(false);
    expect(isCaptureSource(undefined)).toBe(false);
    expect(isCaptureSource("toString")).toBe(false);
  });

  it("never plays back a source that the mute silences at the source", () => {
    // A microphone played back comes out of the speakers and into itself.
    for (const source of CAPTURE_SOURCES) {
      const traits = traitsOf(source);
      expect({ source, both: traits.playsBack && traits.mutes === "source" }).toEqual({ source, both: false });
    }
  });

  it("does not give a page away for audio that did not come from it", () => {
    const mic = traitsOf("mic");
    expect(mic.exportSource).not.toBe("page");
    expect(mic.fileTitle).not.toBe("page");
    expect(mic.mediaClock).toBe(false);
  });

  it("marks a source that listens to the room while it is on", () => {
    expect(traitsOf("mic").liveMark).toBeTruthy();
  });

  it("starts every source on auto, and pins a count only when the user does", () => {
    for (const source of CAPTURE_SOURCES) {
      expect({ source, count: traitsOf(source).defaultSpeakerCount }).toEqual({ source, count: 0 });
    }
  });
});
