import { describe, expect, it } from "vitest";
import { clusterByKmeans } from "./kmeans";

// This clusterer exists for one promise the others cannot make: the user said how many
// speakers there are, and the answer has to have that many. So most of these check the
// count as hard as the grouping, including the cases where the pool argues against it.

const dim = 16;

// A unit vector along `axis`, pulled `spread` towards the next one. Two voices on different
// axes are orthogonal; `spread` makes segments of one voice differ from each other.
function voice(axis: number, spread = 0): Float32Array {
  const v = new Float32Array(dim);
  v[axis] = 1;
  v[(axis + 1) % dim] = spread;
  const norm = Math.hypot(...v);
  return v.map((x) => x / norm) as Float32Array;
}

function segmentsOf(vectors: Float32Array[], seconds = 1) {
  return vectors.map((embedding) => ({ embedding, committedSec: seconds }));
}

// Six segments, three each from two well-separated voices.
const twoVoices = segmentsOf([
  voice(0),
  voice(0, 0.05),
  voice(0, -0.05),
  voice(8),
  voice(8, 0.05),
  voice(8, -0.05)
]);

const sameGroup = (labels: number[], a: number, b: number) => labels[a] === labels[b];

describe("clusterByKmeans", () => {
  it("separates two voices when asked for two", () => {
    const labels = clusterByKmeans(twoVoices, 2, new Set());
    expect(new Set(labels).size).toBe(2);
    expect(sameGroup(labels, 0, 1)).toBe(true);
    expect(sameGroup(labels, 0, 2)).toBe(true);
    expect(sameGroup(labels, 3, 4)).toBe(true);
    expect(sameGroup(labels, 0, 3)).toBe(false);
  });

  it("returns the count it was given even when the pool holds fewer voices", () => {
    // One voice, asked for three. Splitting a speaker is the wrong answer to a question
    // nobody asked - but the user DID ask, and three rows they can merge beats a silent
    // override. Over-split rather than over-merge, the same lean as everywhere else here.
    const one = segmentsOf([voice(0), voice(0, 0.05), voice(0, 0.1), voice(0, 0.15), voice(0, 0.2), voice(0, 0.25)]);
    const labels = clusterByKmeans(one, 3, new Set());
    expect(new Set(labels).size).toBe(3);
  });

  it("does not invent clusters it has no segments for", () => {
    const two = segmentsOf([voice(0), voice(8)]);
    expect(new Set(clusterByKmeans(two, 5, new Set())).size).toBeLessThanOrEqual(2);
  });

  it("is deterministic - the same pool and count give the same grouping", () => {
    const first = clusterByKmeans(twoVoices, 2, new Set());
    const second = clusterByKmeans(twoVoices, 2, new Set());
    expect(second).toEqual(first);
  });

  it("keeps a cannot-link pair apart that it would otherwise merge", () => {
    // Two segments of ONE voice, so nothing in the embeddings separates them - only the
    // constraint does. Without it both land together; with it they cannot.
    const overlapping = segmentsOf([voice(0), voice(0, 0.02), voice(8), voice(8, 0.02)]);
    expect(sameGroup(clusterByKmeans(overlapping, 2, new Set()), 0, 1)).toBe(true);

    const labels = clusterByKmeans(overlapping, 2, new Set(["0:1"]));
    expect(sameGroup(labels, 0, 1)).toBe(false);
  });

  it("still answers when every cluster is forbidden", () => {
    // Three mutually exclusive segments and room for two. One constraint has to give; the
    // alternative is refusing to label a segment, which a pinned count cannot do.
    const three = segmentsOf([voice(0), voice(0, 0.02), voice(0, 0.04)]);
    const labels = clusterByKmeans(three, 2, new Set(["0:1", "0:2", "1:2"]));
    expect(labels).toHaveLength(3);
    expect(labels.every((label) => label >= 0)).toBe(true);
  });

  it("weights a centroid by speech, not by segment count", () => {
    // Four brief segments off to one side and one long one on the other. Weighted, the long
    // segment holds its own cluster; counted, it would be pulled in with the rest.
    const weighted = [
      { embedding: voice(0), committedSec: 0.2 },
      { embedding: voice(0, 0.05), committedSec: 0.2 },
      { embedding: voice(0, 0.1), committedSec: 0.2 },
      { embedding: voice(0, 0.15), committedSec: 0.2 },
      { embedding: voice(8), committedSec: 30 }
    ];
    const labels = clusterByKmeans(weighted, 2, new Set());
    expect(sameGroup(labels, 4, 0)).toBe(false);
  });

  it("handles the degenerate pools without throwing", () => {
    expect(clusterByKmeans([], 3, new Set())).toEqual([]);
    expect(clusterByKmeans(segmentsOf([voice(0)]), 3, new Set())).toEqual([0]);
    expect(clusterByKmeans(twoVoices, 1, new Set())).toEqual([0, 0, 0, 0, 0, 0]);
  });
});
