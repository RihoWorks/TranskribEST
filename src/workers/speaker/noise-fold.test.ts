import { describe, expect, it } from "vitest";
import { foldNoiseIntoClusters } from "./noise-fold";

// The fold's whole job is to say no sometimes. It shipped saying yes to everything - it
// computed a best similarity and compared it to nothing - so these check the refusal as
// much as the placement.

const dim = 8;

// A unit vector along `axis`, pulled `spread` towards the next one. Cosine between
// voice(a) and voice(a, s) is 1/sqrt(1+s^2); different axes are orthogonal, cosine 0.
function voice(axis: number, spread = 0): Float32Array {
  const v = new Float32Array(dim);
  v[axis] = 1;
  v[(axis + 1) % dim] = spread;
  const norm = Math.hypot(...v);
  return v.map((x) => x / norm) as Float32Array;
}

const weightsFor = (n: number) => Array.from({ length: n }, () => 1);

describe("foldNoiseIntoClusters", () => {
  it("places a segment that sits inside a cluster", () => {
    const vectors = [voice(0), voice(0), voice(0, 0.1)];
    const result = foldNoiseIntoClusters([0, 0, -1], vectors, weightsFor(3), 0.3);
    expect(result.labels).toEqual([0, 0, 0]);
    expect(result.folded).toBe(1);
    expect(result.unplaced).toBe(0);
  });

  it("leaves a segment that belongs to neither cluster", () => {
    // Orthogonal to both, so cosine 0 against either centroid.
    const vectors = [voice(0), voice(0), voice(2), voice(2), voice(5)];
    const result = foldNoiseIntoClusters([0, 0, 1, 1, -1], vectors, weightsFor(5), 0.3);
    expect(result.labels[4]).toBeLessThan(0);
    expect(result.unplaced).toBe(1);
  });

  it("without a floor it would take that same segment - which was the bug", () => {
    const vectors = [voice(0), voice(0), voice(2), voice(2), voice(5)];
    const result = foldNoiseIntoClusters([0, 0, 1, 1, -1], vectors, weightsFor(5), -1);
    expect(result.labels[4]).toBeGreaterThanOrEqual(0);
    expect(result.unplaced).toBe(0);
  });

  it("picks the nearer of two clusters", () => {
    const vectors = [voice(0), voice(0), voice(2), voice(2), voice(2, 0.2)];
    const result = foldNoiseIntoClusters([0, 0, 1, 1, -1], vectors, weightsFor(5), 0.3);
    expect(result.labels[4]).toBe(1);
  });

  it("weights a cluster's centroid by committed seconds", () => {
    // Two members of cluster 0, one along axis 0 and one along axis 2. The heavier one
    // decides where the centroid sits, and so decides whether the unplaced segment - which
    // is along axis 2 - reaches the floor.
    const vectors = [voice(0), voice(2), voice(2)];
    const light = foldNoiseIntoClusters([0, 0, -1], vectors, [10, 1, 1], 0.6);
    const heavy = foldNoiseIntoClusters([0, 0, -1], vectors, [1, 10, 1], 0.6);
    expect(light.unplaced).toBe(1);
    expect(heavy.folded).toBe(1);
  });

  it("places nothing when no segment was clustered at all", () => {
    // No centroid to fold towards. Everything stays unplaced rather than one noise segment
    // becoming the seed of a cluster nobody found.
    const vectors = [voice(0), voice(1), voice(2)];
    const result = foldNoiseIntoClusters([-1, -1, -1], vectors, weightsFor(3), 0.3);
    expect(result.labels).toEqual([-1, -1, -1]);
    expect(result.unplaced).toBe(3);
  });

  it("leaves already-placed labels alone", () => {
    const vectors = [voice(0), voice(2), voice(5)];
    const result = foldNoiseIntoClusters([0, 1, 2], vectors, weightsFor(3), 0.9);
    expect(result.labels).toEqual([0, 1, 2]);
    expect(result.folded).toBe(0);
    expect(result.unplaced).toBe(0);
  });
});
