import { describe, expect, it } from "vitest";
import { clearDiartSpeakerNames, decideDiartAssignment, mergeNearestDiartSpeaker } from "./diart-assignment";
import type { DiartSpeaker } from "./types";

const reliable = {
  bestSimilarity: 0.2,
  speakerCount: 2,
  targetSpeakerCount: 0,
  committedSec: 0.5,
  embedSec: 1.5,
  cleanRatio: 0.8,
  blended: false
};

describe("decideDiartAssignment", () => {
  it("opens a speaker for distant, reliable evidence", () => {
    expect(decideDiartAssignment(reliable)).toBe("open");
  });

  it("assigns a blended embedding without opening or updating", () => {
    expect(decideDiartAssignment({ ...reliable, blended: true })).toBe("assign");
  });

  it("assigns short and low-clean evidence without learning it", () => {
    expect(decideDiartAssignment({ ...reliable, embedSec: 0.6 })).toBe("assign");
    expect(decideDiartAssignment({ ...reliable, cleanRatio: 0.3 })).toBe("assign");
    expect(decideDiartAssignment({ ...reliable, committedSec: 0 })).toBe("assign");
  });

  it("updates the nearest speaker when reliable evidence is close", () => {
    expect(decideDiartAssignment({ ...reliable, bestSimilarity: 0.6 })).toBe("update");
  });

  // The worker passes -Infinity when the registry is empty; nothing may seed it but trusted evidence.
  it("opens the first speaker only from reliable evidence", () => {
    const empty = { ...reliable, speakerCount: 0, bestSimilarity: -Infinity };
    expect(decideDiartAssignment(empty)).toBe("open");
    expect(decideDiartAssignment({ ...empty, targetSpeakerCount: 2 })).toBe("open");
    expect(decideDiartAssignment({ ...empty, blended: true })).toBe("assign");
    expect(decideDiartAssignment({ ...empty, cleanRatio: 0.3 })).toBe("assign");
  });

  it("updates rather than opening beyond a pinned speaker count", () => {
    expect(decideDiartAssignment({ ...reliable, targetSpeakerCount: 2 })).toBe("update");
  });
});

const speakerAt = (x: number, y: number, weight = 1, lastSeenMs = 0): DiartSpeaker => {
  const sum = Float32Array.from([x * weight, y * weight]);
  return { sum, centroid: Float32Array.from([x, y]), weight, lastSeenMs, members: [], cleanSec: weight, namedAtSec: 0 };
};

describe("clearDiartSpeakerNames", () => {
  it("drops live names without resetting accumulated speaker evidence", () => {
    const speaker = { ...speakerAt(1, 0, 4, 1200), name: "Jaan Tamm", namedAtSec: 3 };
    const centroid = speaker.centroid;

    clearDiartSpeakerNames([speaker]);

    expect(speaker.name).toBeUndefined();
    expect(speaker.centroid).toBe(centroid);
    expect(speaker.cleanSec).toBe(4);
    expect(speaker.namedAtSec).toBe(3);
  });
});

describe("mergeNearestDiartSpeaker", () => {
  // cos(0°, 30°) = 0.866, cos(0°, 60°) = 0.5
  const at = (degrees: number, weight = 1, lastSeenMs = 0) =>
    speakerAt(Math.cos((degrees * Math.PI) / 180), Math.sin((degrees * Math.PI) / 180), weight, lastSeenMs);

  it("folds a duplicate into the older id and pools both centroids", () => {
    const speakers = [at(0, 3, 100), at(90), at(30, 1, 500)];
    speakers[0].members = [0, 1];
    speakers[2].members = [2];
    expect(mergeNearestDiartSpeaker(speakers, 2, 0.75)).toEqual({ kept: 0, merged: 2 });
    expect(speakers[2].mergedInto).toBe(0);
    expect(speakers[0].weight).toBe(4);
    expect(speakers[0].lastSeenMs).toBe(500);
    expect(speakers[0].members).toEqual([0, 1, 2]);
    expect(speakers[2].members).toEqual([]);
    // Weighted three to one, the pooled centroid sits nearer the older voice.
    const angle = (Math.atan2(speakers[0].centroid[1], speakers[0].centroid[0]) * 180) / Math.PI;
    expect(angle).toBeGreaterThan(0);
    expect(angle).toBeLessThan(15);
  });

  it("keeps the older id when the older one is the one that moved", () => {
    const speakers = [at(30), at(0)];
    expect(mergeNearestDiartSpeaker(speakers, 0, 0.75)).toEqual({ kept: 0, merged: 1 });
  });

  it("leaves distinct voices apart", () => {
    const speakers = [at(0), at(60)];
    expect(mergeNearestDiartSpeaker(speakers, 1, 0.75)).toBeUndefined();
    expect(speakers[1].mergedInto).toBeUndefined();
  });

  it("never merges into an id that is already gone", () => {
    const speakers = [at(90), { ...at(0), mergedInto: 0 }, at(10)];
    expect(mergeNearestDiartSpeaker(speakers, 2, 0.75)).toBeUndefined();
  });

  // What a merge does to a name already on a chip. The speech pools either way.
  it("carries a name over to the id that survives", () => {
    const speakers = [at(0), { ...at(30), name: "Ants Rebane" }];
    mergeNearestDiartSpeaker(speakers, 1, 0.75);
    expect(speakers[0].name).toBe("Ants Rebane");
    expect(speakers[0].cleanSec).toBe(2);
  });

  it("keeps the surviving id's own name when both are named the same", () => {
    const speakers = [{ ...at(0), name: "Ants Rebane" }, { ...at(30), name: "Ants Rebane" }];
    mergeNearestDiartSpeaker(speakers, 1, 0.75);
    expect(speakers[0].name).toBe("Ants Rebane");
  });

  it("drops both names when the ids being joined disagree", () => {
    // One voice cannot be two people. Neither claim survives a contradiction, and the chip
    // goes back to its number until the pooled evidence earns a name again.
    const speakers = [{ ...at(0), name: "Ants Rebane" }, { ...at(30), name: "Mari Tamm" }];
    mergeNearestDiartSpeaker(speakers, 1, 0.75);
    expect(speakers[0].name).toBeUndefined();
  });
});
