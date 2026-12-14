import { describe, expect, it } from "vitest";
import { speechSeconds } from "./model-registry";
import { EMBEDDING_VAD_WINDOW, TARGET_SAMPLE_RATE } from "./constants";

describe("speechSeconds", () => {
  it("uses raw duration when VAD is unavailable", () => {
    expect(speechSeconds(undefined, TARGET_SAMPLE_RATE * 2.5)).toBe(2.5);
  });

  it("counts only VAD windows kept as speech", () => {
    expect(speechSeconds([true, false, true, true], TARGET_SAMPLE_RATE * 10)).toBe(
      (3 * EMBEDDING_VAD_WINDOW) / TARGET_SAMPLE_RATE
    );
  });

  it("reports no speech for an empty or all-silent VAD mask", () => {
    expect(speechSeconds([], TARGET_SAMPLE_RATE)).toBe(0);
    expect(speechSeconds([false, false], TARGET_SAMPLE_RATE)).toBe(0);
  });
});
