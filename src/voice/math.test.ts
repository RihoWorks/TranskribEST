import { describe, expect, it } from "vitest";
import { cosineSimilarity, displayConfidence, normalizeVector, seededRandom } from "./math";

describe("voice vector math", () => {
  it("normalizes a vector without changing its input", () => {
    const input = new Float32Array([3, 4]);

    const normalized = normalizeVector(input);

    expect([...input]).toEqual([3, 4]);
    expect([...normalized]).toEqual([0.6000000238418579, 0.800000011920929]);
    expect(Math.hypot(...normalized)).toBeCloseTo(1, 6);
  });

  it("leaves a zero vector finite", () => {
    const normalized = normalizeVector(new Float32Array(3));

    expect([...normalized]).toEqual([0, 0, 0]);
    expect([...normalized].every(Number.isFinite)).toBe(true);
  });

  it("uses the dot product as cosine similarity for unit vectors", () => {
    const x = new Float32Array([1, 0]);
    const y = new Float32Array([0, 1]);

    expect(cosineSimilarity(x, x)).toBe(1);
    expect(cosineSimilarity(x, y)).toBe(0);
    expect(cosineSimilarity(x, new Float32Array([-1, 0]))).toBe(-1);
  });

  // Vectors of different lengths are compared over their shared prefix, silently. Pinned
  // because it is a wrong answer with no error behind it: a 2-dim fallback embedding scored
  // against a 192-dim ECAPA vector returns a number that looks like a similarity. The
  // speaker worker is what prevents it, by discarding embeddings of length <= 2 before they
  // can reach a pool - see embedRun().
  it("compares only the shared prefix when the lengths differ", () => {
    const short = new Float32Array([1, 0]);
    const long = new Float32Array([1, 0, 0, 0]);
    const degenerate = new Float32Array([0.6, 0.8]);

    expect(cosineSimilarity(short, long)).toBe(1);
    // Nothing about the tail of `long` enters the answer, so a stranger can score high.
    expect(cosineSimilarity(degenerate, new Float32Array([0.6, 0.8, 0.9, -0.4]))).toBeCloseTo(1, 6);
  });

  it("maps similarity to a bounded display confidence", () => {
    expect(displayConfidence(-1)).toBe(0);
    expect(displayConfidence(0.2)).toBe(0);
    expect(displayConfidence(0.525)).toBeCloseTo(0.5);
    expect(displayConfidence(1)).toBe(0.99);
  });

  it("produces a deterministic seeded sequence", () => {
    const first = seededRandom(0x5eed);
    const second = seededRandom(0x5eed);
    const other = seededRandom(0x5eee);

    const expected = Array.from({ length: 5 }, () => first());
    expect(Array.from({ length: 5 }, () => second())).toEqual(expected);
    expect(Array.from({ length: 5 }, () => other())).not.toEqual(expected);
    expect(expected.every((value) => value >= 0 && value < 1)).toBe(true);
  });
});
