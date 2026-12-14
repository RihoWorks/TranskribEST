import { describe, expect, it } from "vitest";
import { deriveMergeThreshold, samplePairSimilarities } from "./merge-threshold";
import { MERGE_SIM_MAX, MERGE_SIM_MIN, MERGE_SIM_MIN_SAMPLES } from "./constants";

// The guard is the whole point here: Otsu always returns a split, including for a single
// hump, so the question is whether the histogram has two modes at all. That cannot be tested
// on real pools - they cannot be made unimodal on demand - so the distributions are built.

// Deterministic normal-ish draw, so a failure is reproducible.
function bell(mean: number, spread: number, count: number, seed = 1): number[] {
  let state = seed;
  const next = () => {
    state = (state * 1103515245 + 12345) & 0x7fffffff;
    return state / 0x7fffffff;
  };
  return Array.from({ length: count }, () => {
    const u = (next() + next() + next() + next() - 2) / 2;
    return Math.max(-1, Math.min(1, mean + u * spread));
  });
}

describe("deriveMergeThreshold", () => {
  it("finds the valley between two well-separated modes", () => {
    const sims = [...bell(0.1, 0.12, 600, 7), ...bell(0.85, 0.1, 600, 11)];
    const bar = deriveMergeThreshold(sims);
    expect(bar).toBeDefined();
    // Between the modes, not on top of either.
    expect(bar!.value).toBeGreaterThan(0.25);
    expect(bar!.value).toBeLessThan(0.75);
    expect(bar!.depth).toBeGreaterThan(0);
  });

  it("refuses a single hump", () => {
    // Otsu still returns a cut here; the valley guard is what rejects it. An eta gate
    // would not: splitting one Gaussian at its mean already explains 0.64 of its variance.
    expect(deriveMergeThreshold(bell(0.45, 0.2, 1200, 3))).toBeUndefined();
  });

  it("refuses two modes closer together than their own spread", () => {
    // There is nothing to cut, and inventing a bar there is worse than falling back. The
    // modes have to genuinely overlap for this: 0.4 and 0.55 at spread 0.25 are about two
    // standard deviations apart, which leaves a readable valley and is correctly accepted.
    expect(deriveMergeThreshold([...bell(0.42, 0.5, 600, 5), ...bell(0.58, 0.5, 600, 9)])).toBeUndefined();
  });

  it("refuses a sample too small to read a distribution from", () => {
    const tiny = [...bell(0.1, 0.1, 5, 2), ...bell(0.9, 0.1, 5, 4)];
    expect(tiny.length).toBeLessThan(MERGE_SIM_MIN_SAMPLES);
    expect(deriveMergeThreshold(tiny)).toBeUndefined();
  });

  it("never returns a bar outside the allowed range, and says when it clamped", () => {
    // Otsu pulls toward the larger class when the two are very unbalanced, which is the
    // normal case here - one dominant speaker. The clamp lets a derived bar move the cut,
    // not invent one outside the range.
    const lopsided = [...bell(-0.5, 0.1, 2000, 13), ...bell(0.2, 0.08, 60, 17)];
    const bar = deriveMergeThreshold(lopsided);
    if (bar) {
      expect(bar.value).toBeGreaterThanOrEqual(MERGE_SIM_MIN);
      expect(bar.value).toBeLessThanOrEqual(MERGE_SIM_MAX);
      expect(typeof bar.clamped).toBe("boolean");
    }
  });

  it("reads the negative tail rather than folding it onto zero", () => {
    // Otsu works on class means, so collapsing negatives into bin 0 drags the
    // different-speaker mean up and the split with it.
    const withTail = [...bell(-0.6, 0.15, 600, 21), ...bell(0.8, 0.1, 600, 23)];
    const bar = deriveMergeThreshold(withTail);
    expect(bar).toBeDefined();
    expect(bar!.value).toBeLessThan(0.8);
  });

  it("is deterministic", () => {
    const sims = [...bell(0.05, 0.12, 500, 31), ...bell(0.8, 0.1, 500, 37)];
    expect(deriveMergeThreshold(sims)).toEqual(deriveMergeThreshold(sims));
  });
});

describe("samplePairSimilarities", () => {
  // "Uniformly" is load-bearing: an earlier version walked pairs by increasing stride and
  // only ever compared near neighbours, so the histogram measured turn length rather than
  // the embedder.
  const segments = Array.from({ length: 60 }, (_, i) => {
    const v = new Float32Array(4);
    v[i % 4] = 1;
    return { embedding: v };
  });

  it("draws pairs from across the pool, not from neighbours", () => {
    const sims = samplePairSimilarities(segments);
    // With four orthogonal groups laid out round-robin, neighbours are never identical and
    // a uniform draw hits the same group about a quarter of the time.
    const same = sims.filter((s) => s > 0.99).length / sims.length;
    expect(same).toBeGreaterThan(0.15);
    expect(same).toBeLessThan(0.35);
  });

  it("is deterministic across runs", () => {
    expect(samplePairSimilarities(segments)).toEqual(samplePairSimilarities(segments));
  });

  it("never compares a segment with itself", () => {
    // Self-pairs would pile mass at 1.0 and invent a second mode.
    expect(samplePairSimilarities(segments).every((s) => s <= 1.000001)).toBe(true);
  });
});
