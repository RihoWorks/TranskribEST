import { describe, expect, it } from "vitest";
import { cleanupFinalAssignments } from "./final-cleanup";

// Cleanup may move obvious outliers but must preserve conservative assignments, constraints
// and non-empty clusters.

const dim = 16;

// A unit vector along `axis`, pulled `spread` towards the next one. Different axes are
// orthogonal (cosine 0); `spread` makes segments of one voice differ slightly.
function voice(axis: number, spread = 0): Float32Array {
  const v = new Float32Array(dim);
  v[axis] = 1;
  v[(axis + 1) % dim] = spread;
  const norm = Math.hypot(...v);
  return v.map((x) => x / norm) as Float32Array;
}

// Long enough to clear FINAL_CLEANUP_MIN_TARGET_SECONDS as a target group.
const seg = (embedding: Float32Array, committedSec = 5) => ({ embedding, committedSec });

const labelCounts = (labels: number[]) => {
  const counts = new Map<number, number>();
  for (const label of labels) counts.set(label, (counts.get(label) ?? 0) + 1);
  return counts;
};

describe("cleanupFinalAssignments", () => {
  it("moves a segment sitting plainly in the wrong cluster", () => {
    // Index 0 is a voice-8 segment mislabelled into the voice-0 group. Its own group is
    // orthogonal to it, the other group is nearly identical.
    const segments = [
      seg(voice(8)),
      seg(voice(0)),
      seg(voice(0, 0.05)),
      seg(voice(8, 0.02)),
      seg(voice(8, 0.04))
    ];
    const labels = cleanupFinalAssignments([0, 0, 0, 1, 1], segments, new Set());
    expect(labels[0]).toBe(1);
    // And nobody else moved.
    expect(labels.slice(1)).toEqual([0, 0, 1, 1]);
  });

  it("leaves a segment that is merely a bit off", () => {
    // Close to its own group, so no margin: this is the marginal case the pass declines.
    const segments = [
      seg(voice(0, 0.3)),
      seg(voice(0)),
      seg(voice(0, 0.05)),
      seg(voice(8)),
      seg(voice(8, 0.02))
    ];
    expect(cleanupFinalAssignments([0, 0, 0, 1, 1], segments, new Set())).toEqual([0, 0, 0, 1, 1]);
  });

  it("never empties a cluster, even when both of its segments belong elsewhere", () => {
    // Both members genuinely qualify to leave group 0; the live-count guard must keep the
    // second one so the pinned cluster does not disappear.
    const segments = [
      seg(voice(0, 0.02)),
      seg(voice(8, 0.02)),
      seg(voice(0)),
      seg(voice(0, 0.01)),
      seg(voice(0, 0.03)),
      seg(voice(8)),
      seg(voice(8, 0.01)),
      seg(voice(8, 0.03))
    ];
    const labels = cleanupFinalAssignments([0, 0, 1, 1, 1, 2, 2, 2], segments, new Set());
    const counts = labelCounts(labels);

    // One of them left - so the pass really did run and really did want to move both.
    expect(labels[0] === 1 || labels[1] === 2).toBe(true);
    // And group 0 still exists.
    expect(counts.get(0)).toBe(1);
    expect(new Set(labels).size).toBe(3);
  });

  it("keeps the speaker count a pinned run was given", () => {
    // Four groups in, four groups out, whatever the pass decides to move.
    const segments = [
      seg(voice(0)),
      seg(voice(0, 0.05)),
      seg(voice(4)),
      seg(voice(4, 0.05)),
      seg(voice(8)),
      seg(voice(8, 0.05)),
      seg(voice(12)),
      seg(voice(12, 0.05))
    ];
    const before = [0, 0, 1, 1, 2, 2, 3, 3];
    expect(new Set(cleanupFinalAssignments(before, segments, new Set())).size).toBe(4);
  });

  it("will not move a segment in after its cannot-link partner arrived earlier in the pass", () => {
    // After index 0 moves, live membership must block overlapping index 1 from joining the
    // same target. Both otherwise pass the own-centroid gate.
    const segments = [
      seg(voice(8, 0.02)), // 0: stranded in group 0, wants group 2
      seg(voice(8, 0.04)), // 1: stranded in group 1, wants group 2, cannot link to 0
      seg(voice(0)), //       2
      seg(voice(0, 0.01)), // 3  } group 0's real voice
      seg(voice(0, 0.02)), // 4
      seg(voice(0, 0.03)), // 5  } group 1's real voice
      seg(voice(8)), //       6
      seg(voice(8, 0.01)), // 7  } group 2
      seg(voice(8, 0.03)) //  8
    ];
    const labels = cleanupFinalAssignments([0, 1, 0, 0, 1, 1, 2, 2, 2], segments, new Set(["0:1"]));
    expect(labels[0]).toBe(2);
    expect(labels[1]).not.toBe(2);
  });

  it("will not move a segment into a group it cannot link to", () => {
    // Same setup as the first case, but index 0 overlapped in time with index 3, so they
    // cannot be the same person however similar the vectors are.
    const segments = [
      seg(voice(8)),
      seg(voice(0)),
      seg(voice(0, 0.05)),
      seg(voice(8, 0.02)),
      seg(voice(8, 0.04))
    ];
    const labels = cleanupFinalAssignments([0, 0, 0, 1, 1], segments, new Set(["0:3"]));
    expect(labels[0]).toBe(0);
  });

  it("ignores a target group with too little speech to be a speaker", () => {
    // The obvious home for index 0 holds under FINAL_CLEANUP_MIN_TARGET_SECONDS of speech.
    const segments = [
      seg(voice(8)),
      seg(voice(0)),
      seg(voice(0, 0.05)),
      seg(voice(8, 0.02), 0.3),
      seg(voice(8, 0.04), 0.3)
    ];
    expect(cleanupFinalAssignments([0, 0, 0, 1, 1], segments, new Set())[0]).toBe(0);
  });

  it("returns the input untouched when there is nothing it could reason about", () => {
    const two = [seg(voice(0)), seg(voice(8))];
    expect(cleanupFinalAssignments([0, 1], two, new Set())).toEqual([0, 1]);
    // Mismatched lengths are a caller bug; hand the labels back rather than guess.
    expect(cleanupFinalAssignments([0, 1], [seg(voice(0))], new Set())).toEqual([0, 1]);
  });
});
