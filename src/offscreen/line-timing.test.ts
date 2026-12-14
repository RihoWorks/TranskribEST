import { describe, expect, it } from "vitest";
import { placeSegmentedLines } from "./line-timing";

describe("placeSegmentedLines", () => {
  it("shares an untimed batch by line word count", () => {
    const result = placeSegmentedLines(["üks kaks", "kolm"], undefined, 3_000, 0);

    expect(result.lines).toMatchObject([
      { atMs: 2_000, timingSource: "estimated", span: { start: 0, end: 2 / 3 } },
      { atMs: 3_000, timingSource: "estimated", span: { start: 2 / 3, end: 1 } }
    ]);
    expect(result.lastEmittedAtMs).toBe(3_000);
    expect(result.lastMeasuredEndMs).toBeUndefined();
  });

  it("keeps measured neighbours when one line has no word span", () => {
    const result = placeSegmentedLines(
      ["esimene", "teine"],
      [{ startMs: 100, endMs: 900 }, null],
      2_000,
      0
    );

    expect(result.lines[0]).toMatchObject({
      atMs: 900,
      timingSource: "word",
      span: { audioStartMs: 100, audioEndMs: 900 }
    });
    expect(result.lines[1]).toMatchObject({ atMs: 2_000, timingSource: "estimated" });
    expect(result.lastEmittedAtMs).toBe(2_000);
    expect(result.lastMeasuredEndMs).toBe(900);
  });

  it("rejects a span array that no longer matches the segmented lines", () => {
    const result = placeSegmentedLines(
      ["esimene", "teine"],
      [{ startMs: 100, endMs: 900 }],
      2_000,
      0
    );

    expect(result.lines.every((line) => line.timingSource === "estimated")).toBe(true);
    expect(result.lastMeasuredEndMs).toBeUndefined();
  });

  it("does not estimate backwards when the previous line ends after the batch", () => {
    const result = placeSegmentedLines(["üks", "kaks"], undefined, 1_000, 1_500);

    expect(result.lines.map((line) => line.atMs)).toEqual([1_000, 1_000]);
  });
});
