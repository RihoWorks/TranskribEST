import { describe, expect, it } from "vitest";
import { clusterLegacyEmbeddings, type LegacyEmbedding } from "./legacy-clustering";

function item(seq: number, values: number[]): LegacyEmbedding {
  return { seq, embedding: Float32Array.from(values) };
}

describe("clusterLegacyEmbeddings", () => {
  it("returns no assignments for an empty pool", () => {
    expect(clusterLegacyEmbeddings([], 0, [])).toEqual([]);
  });

  it("merges similar embeddings and numbers voices by first appearance", () => {
    const result = clusterLegacyEmbeddings(
      [item(20, [0, 1]), item(10, [1, 0]), item(30, [0.01, 0.99]), item(40, [0.99, 0.01])],
      0,
      []
    );
    const bySeq = new Map(result.map((assignment) => [assignment.seq, assignment.speakerId]));

    expect(bySeq.get(10)).toBe("speaker-1");
    expect(bySeq.get(40)).toBe("speaker-1");
    expect(bySeq.get(20)).toBe("speaker-2");
    expect(bySeq.get(30)).toBe("speaker-2");
  });

  it("honours a pinned count and gives an embeddingless line the nearest voice", () => {
    const result = clusterLegacyEmbeddings(
      [item(10, [1, 0]), item(20, [0.98, 0.02]), item(30, [0, 1])],
      2,
      [22]
    );
    const inherited = result.find((assignment) => assignment.seq === 22);

    expect(new Set(result.filter((assignment) => assignment.seq !== 22).map((assignment) => assignment.speakerId)).size).toBe(2);
    expect(inherited).toMatchObject({ speakerId: "speaker-1", speakerConfidence: -1 });
  });

  it("does not apply automatic small-cluster folding when the speaker count is pinned", () => {
    const result = clusterLegacyEmbeddings(
      [item(10, [1, 0]), item(20, [0.8, 0.6]), item(30, [0, 1])],
      3,
      []
    );

    expect(new Set(result.map((assignment) => assignment.speakerId)).size).toBe(3);
  });

  it("leaves a distinct small group separate in automatic mode", () => {
    const result = clusterLegacyEmbeddings(
      [
        item(10, [1, 0]),
        item(20, [1, 0]),
        item(30, [1, 0]),
        item(40, [1, 0]),
        item(50, [0, 1])
      ],
      0,
      []
    );

    expect(new Set(result.map((assignment) => assignment.speakerId)).size).toBe(2);
  });
});
