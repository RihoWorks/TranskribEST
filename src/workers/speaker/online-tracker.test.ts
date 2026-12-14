import { describe, expect, it } from "vitest";
import { OnlineSpeakerTracker } from "./online-tracker";

function unit(axis: number): Float32Array {
  const vector = new Float32Array(4);
  vector[axis] = 1;
  return vector;
}

describe("OnlineSpeakerTracker", () => {
  it("starts with speaker 1 and keeps a similar segment there", () => {
    const tracker = new OnlineSpeakerTracker();

    const first = tracker.attribute(unit(0), "ATTRIBUTE_SEGMENT", 0);
    const second = tracker.attribute(unit(0), "ATTRIBUTE_SEGMENT", 0);

    expect(first.speaker.speakerId).toBe("speaker-1");
    expect(first.speakerChanged).toBe(false);
    expect(second.speaker.speakerId).toBe("speaker-1");
    expect(second.speakerChanged).toBe(false);
  });

  it("confirms a new speaker before switching away from the active one", () => {
    const tracker = new OnlineSpeakerTracker();

    tracker.attribute(unit(0), "ATTRIBUTE_SEGMENT", 0);
    const tentative = tracker.attribute(unit(2), "ATTRIBUTE_SEGMENT", 0);
    const confirmed = tracker.attribute(unit(2), "ATTRIBUTE_SEGMENT", 0);

    expect(tentative.speaker.speakerId).toBe("speaker-1");
    expect(tentative.speakerChanged).toBe(false);
    expect(confirmed.speaker.speakerId).toBe("speaker-2");
    expect(confirmed.speakerChanged).toBe(true);
  });

  it("confirms probe speaker switches after repeated evidence", () => {
    const tracker = new OnlineSpeakerTracker();

    tracker.attribute(unit(0), "ATTRIBUTE_SEGMENT", 0);
    const tentative = tracker.attribute(unit(2), "PROBE_SPEAKER", 0);
    const confirmed = tracker.attribute(unit(2), "PROBE_SPEAKER", 0);

    expect(tentative.speaker.speakerId).toBe("speaker-1");
    expect(tentative.speakerChanged).toBe(false);
    expect(confirmed.speaker.speakerId).toBe("speaker-2");
    expect(confirmed.speakerChanged).toBe(true);
  });

  it("respects a pinned one-speaker target", () => {
    const tracker = new OnlineSpeakerTracker();

    tracker.attribute(unit(0), "ATTRIBUTE_SEGMENT", 1);
    tracker.attribute(unit(2), "ATTRIBUTE_SEGMENT", 1);
    const decision = tracker.attribute(unit(2), "ATTRIBUTE_SEGMENT", 1);

    expect(decision.speaker.speakerId).toBe("speaker-1");
  });

  it("resets active and candidate state together", () => {
    const tracker = new OnlineSpeakerTracker();

    tracker.attribute(unit(0), "ATTRIBUTE_SEGMENT", 0);
    tracker.attribute(unit(2), "ATTRIBUTE_SEGMENT", 0);
    tracker.reset();

    expect(tracker.fallbackDecision().speaker.speakerId).toBe("speaker-1");
    expect(tracker.attribute(unit(2), "ATTRIBUTE_SEGMENT", 0).speaker.speakerId).toBe("speaker-1");
  });
});
