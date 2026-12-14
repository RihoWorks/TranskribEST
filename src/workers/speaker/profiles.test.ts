import { describe, expect, it } from "vitest";
import type { StoredSpeakerProfile } from "../../types/messages/speaker";
import type { SpeakerProfile } from "../../voice/profile";
import { buildProfile, deserializeProfiles, longRunMembers, serializeProfiles, type ProfileSegment } from "./profiles";

function segment(startMs: number, committedSec: number, embedding: number[]): ProfileSegment {
  return { startMs, committedSec, embedding: Float32Array.from(embedding) };
}

describe("speaker profile storage codec", () => {
  it("round-trips identity metadata and converts centroids at the storage boundary", () => {
    const stored: StoredSpeakerProfile[] = [
      {
        id: "print-1",
        name: "Anna",
        identity: "anna",
        centroid: [0.25, 0.75],
        seconds: 42,
        lastHeardAt: 1234
      }
    ];

    const profiles = deserializeProfiles(stored);
    expect(profiles[0].centroid).toBeInstanceOf(Float32Array);
    expect(serializeProfiles(profiles)).toEqual(stored);
  });

  it("does not persist the worker-only ephemeral marker", () => {
    const profiles: SpeakerProfile[] = [
      {
        id: "print-1",
        centroid: Float32Array.from([1, 0]),
        seconds: 4,
        lastHeardAt: 1234,
        ephemeral: true
      }
    ];

    expect(serializeProfiles(profiles)).toEqual([
      { id: "print-1", centroid: [1, 0], seconds: 4, lastHeardAt: 1234 }
    ]);
  });
});

describe("longRunMembers", () => {
  it("sorts by recording time and keeps a run exactly at the threshold", () => {
    const segments = [
      segment(0, 1, [1, 0]),
      segment(3_000, 1, [0, 1]),
      segment(1_000, 1, [1, 0]),
      segment(2_000, 1, [1, 0])
    ];
    const labels = [1, 2, 1, 1];

    expect(longRunMembers(segments, (index) => labels[index], 3)).toEqual(new Set([0, 2, 3]));
  });

  it("does not combine runs separated by another speaker", () => {
    const segments = [
      segment(0, 1.5, [1, 0]),
      segment(1_000, 0.5, [0, 1]),
      segment(2_000, 1.5, [1, 0])
    ];
    const labels = [1, 2, 1];

    expect(longRunMembers(segments, (index) => labels[index], 2)).toEqual(new Set());
  });

  it("keeps every segment when the run filter is disabled", () => {
    const segments = [segment(0, 0.2, [1, 0]), segment(1_000, 0.2, [0, 1])];

    expect(longRunMembers(segments, (index) => index, 0)).toEqual(new Set([0, 1]));
  });
});

describe("buildProfile", () => {
  it("returns undefined when no segment contributes", () => {
    expect(buildProfile([segment(0, 1, [1, 0])], [])).toBeUndefined();
  });

  it("weights the centroid and coherence by committed speech", () => {
    const profile = buildProfile(
      [segment(0, 3, [1, 0]), segment(3_000, 1, [0, 1])],
      [0, 1]
    );

    expect(profile?.seconds).toBe(4);
    expect(profile?.centroid[0]).toBeCloseTo(3 / Math.sqrt(10));
    expect(profile?.centroid[1]).toBeCloseTo(1 / Math.sqrt(10));
    expect(profile?.coherence).toBeCloseTo(Math.sqrt(10) / 4);
  });

  it("gives zero-duration fragments a small vote without adding speech time", () => {
    const profile = buildProfile(
      [segment(0, 1, [1, 0]), segment(1_000, 0, [0, 1])],
      [0, 1]
    );

    expect(profile?.seconds).toBe(1);
    expect(profile?.centroid[1]).toBeGreaterThan(0);
  });
});
