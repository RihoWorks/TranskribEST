import { describe, expect, it } from "vitest";
import { seededRandom } from "../../voice/math";
import { hdbscan } from "./hdbscan";

function unit(values: number[]): Float32Array {
  const norm = Math.hypot(...values);
  return Float32Array.from(values, (value) => value / norm);
}

function sameCluster(labels: number[], first: number, second: number): boolean {
  return labels[first] >= 0 && labels[first] === labels[second];
}

const TWO_CLUSTERS_AND_NOISE = [
  unit([1, 0, 0.01]),
  unit([1, 0.02, 0]),
  unit([1, -0.02, 0]),
  unit([1, 0.01, 0.01]),
  unit([0, 1, 0.01]),
  unit([0.02, 1, 0]),
  unit([-0.02, 1, 0]),
  unit([0.01, 1, 0.01]),
  unit([0, 0, 1])
];

describe("hdbscan", () => {
  it("separates dense cosine clusters and leaves an isolated point as noise", () => {
    const result = hdbscan(TWO_CLUSTERS_AND_NOISE, 3, 3);

    expect(result.clusterCount).toBe(2);
    expect(result.noiseCount).toBe(1);
    expect(result.labels[8]).toBe(-1);
    for (let index = 1; index < 4; index += 1) {
      expect(sameCluster(result.labels, 0, index)).toBe(true);
      expect(sameCluster(result.labels, 4, index + 4)).toBe(true);
    }
    expect(sameCluster(result.labels, 0, 4)).toBe(false);
  });

  it("preserves the partition when input order is reversed", () => {
    const forward = hdbscan(TWO_CLUSTERS_AND_NOISE, 3, 3);
    const reversed = hdbscan([...TWO_CLUSTERS_AND_NOISE].reverse(), 3, 3);
    const last = TWO_CLUSTERS_AND_NOISE.length - 1;

    for (let first = 0; first <= last; first += 1) {
      expect(reversed.labels[last - first] < 0).toBe(forward.labels[first] < 0);
      for (let second = 0; second <= last; second += 1) {
        expect(sameCluster(reversed.labels, last - first, last - second)).toBe(
          sameCluster(forward.labels, first, second)
        );
      }
    }
  });

  it("handles empty and too-small pools", () => {
    expect(hdbscan([], 3, 3)).toEqual({ labels: [], clusterCount: 0, noiseCount: 0 });
    expect(hdbscan([unit([1, 0]), unit([0, 1])], 2, 2)).toEqual({
      labels: [0, 0],
      clusterCount: 1,
      noiseCount: 0
    });
  });

  // A pool large enough for the arithmetic to matter, pinned to its exact partition.
  //
  // The hand-made pool above is too easy: its clusters are far enough apart that nothing
  // short of a rewrite moves a point. The failure this guards against is smaller than that.
  // Accumulating the dot product into four partial sums instead of one measured 1.7x faster
  // and moved core distances by 1e-15, which was enough for two near-equal MST edges to swap
  // and for one pool to return 18 clusters where it had returned 17. No test saw it; running
  // both versions over whole recordings did. See docs/TUNING.md.
  //
  // So: a seeded pool, the shipped parameters, and the whole partition written down. Any
  // change to the summation order, the traversal or the tree work shows up here as a diff
  // rather than as a cluster count someone notices months later.
  //
  // These numbers are not arbitrary. Three overlapping groups at this spread leave a lot of
  // points near a decision boundary - a quarter of them end as noise - and this seed was
  // picked by searching for a pool the unrolled variant labels DIFFERENTLY. It does, by one
  // segment, so this test is known to catch the thing it was written for. A tidier pool with
  // three clean clusters does not: the first version of it passed under both variants.
  it("returns the same partition it did when this was written", () => {
    const random = seededRandom(20 * 2654435761);
    const dimensions = 16;
    const centres = Array.from({ length: 3 }, () => Array.from({ length: dimensions }, () => random() - 0.5));
    const points = Array.from({ length: 210 }, (_, index) => {
      const centre = centres[index % centres.length];
      return unit(centre.map((value) => value + (random() - 0.5) * 1.35));
    });

    const result = hdbscan(points, 10, 12);
    // One character per segment, in order: the cluster's letter, or "." for noise.
    const partition = result.labels.map((label) => (label < 0 ? "." : String.fromCharCode(65 + label))).join("");

    expect(partition).toBe(
      "...AB..B.AB..BBAB.A..AB..B.....B.AB.AB.AB.A..AA.....B.AB.AB.A...B.....B..B....A..A..A..A.....A..AB.AB.A......B.AB..B.ABAA..AB..B..B.A.....A...B.A..A.BA..AB..BBA.....A..AB.AB.AB..B..B....AB..B..B..B..B.A...B.AB."
    );
    expect(result.clusterCount).toBe(2);
    expect(result.noiseCount).toBe(partition.split("").filter((mark) => mark === ".").length);
  });

  // The split guard, on the shape it was written for: A talks a lot, B a little and sits near
  // A, C is somewhere else. HDBSCAN finds A and B as sibling clusters, and excess-of-mass then
  // selects their parent, because the parent is more stable than the two children together.
  // Seeded so the geometry is the same on every run; the seed was chosen as one where
  // unguarded EOM does merge A and B, which is what makes these assertions mean something.
  describe("split guard", () => {
    const random = seededRandom(2);
    const dimensions = 16;
    const a = Array.from({ length: dimensions }, () => random() - 0.5);
    const c = Array.from({ length: dimensions }, () => random() - 0.5);
    const b = a.map((value) => value + (random() - 0.5) * 0.6);
    const around = (centre: number[], count: number) =>
      Array.from({ length: count }, () => unit(centre.map((value) => value + (random() - 0.5) * 0.35)));
    const points = [...around(a, 80), ...around(b, 20), ...around(c, 60)];
    const A = [0, 80];
    const B = [80, 100];
    // Three seconds of speech behind each point: B holds a minute, A four.
    const weights = points.map(() => 3);
    const labelsOf = (labels: number[], [from, to]: number[]) => new Set(labels.slice(from, to).filter((l) => l >= 0));

    it("merges A and B without it - the failure it exists for", () => {
      const result = hdbscan(points, 10, 12);
      expect(result.clusterCount).toBe(2);
      const [la] = labelsOf(result.labels, A);
      const [lb] = labelsOf(result.labels, B);
      expect(la).toBe(lb);
    });

    it("keeps two children apart when both carry speech and they sound different", () => {
      const result = hdbscan(points, 10, 12, undefined, { weights, minSeconds: 30, maxSimilarity: 0.75 });
      expect(result.clusterCount).toBe(3);
      expect(result.splitsKept).toBe(1);
      const la = labelsOf(result.labels, A);
      const lb = labelsOf(result.labels, B);
      expect(la.size).toBe(1);
      expect(lb.size).toBe(1);
      expect([...la][0]).not.toBe([...lb][0]);
    });

    it("leaves the merge alone when the children sound like one person", () => {
      // No pair of centroids can be below -1: every split looks like the same voice.
      const result = hdbscan(points, 10, 12, undefined, { weights, minSeconds: 30, maxSimilarity: -1 });
      expect(result.clusterCount).toBe(2);
      expect(result.splitsKept).toBe(0);
    });

    it("leaves the merge alone when the smaller child has too little speech", () => {
      // B holds 60 s; asking for more means it is not a speaker worth keeping on its own.
      const result = hdbscan(points, 10, 12, undefined, { weights, minSeconds: 61, maxSimilarity: 0.75 });
      expect(result.clusterCount).toBe(2);
      expect(result.splitsKept).toBe(0);
    });
  });

  it("reports bounded, monotonic progress", () => {
    const progress: number[] = [];

    hdbscan(TWO_CLUSTERS_AND_NOISE, 3, 3, (fraction) => progress.push(fraction));

    expect(progress.length).toBeGreaterThan(0);
    expect(progress.every((fraction) => fraction >= 0 && fraction <= 1)).toBe(true);
    expect(progress.every((fraction, index) => index === 0 || fraction >= progress[index - 1])).toBe(true);
  });
});
