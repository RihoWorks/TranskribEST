import { describe, expect, it } from "vitest";
import { PARAGRAPH_HARD_MS, PARAGRAPH_SOFT_MS, paragraphStarts, type ParagraphLine } from "./paragraphs";

// Consecutive lines of one speaker, `stepMs` apart, none finishing a sentence.
function monologue(count: number, stepMs: number, speakerId = "speaker-1"): ParagraphLine[] {
  return Array.from({ length: count }, (_, index) => ({
    atMs: index * stepMs,
    speakerId,
    text: "ja siis see"
  }));
}

describe("paragraphStarts", () => {
  it("opens a paragraph on the first line and on every speaker change", () => {
    const lines: ParagraphLine[] = [
      { atMs: 0, speakerId: "speaker-1" },
      { atMs: 3000, speakerId: "speaker-1" },
      { atMs: 6000, speakerId: "speaker-2" },
      { atMs: 9000, speakerId: "speaker-1" }
    ];
    expect(paragraphStarts(lines)).toEqual([true, false, true, true]);
  });

  it("keeps a short turn in one paragraph, sentence ends or not", () => {
    const lines = monologue(8, 4000).map((line) => ({ ...line, text: "nii see käib." }));
    expect(paragraphStarts(lines).filter(Boolean)).toHaveLength(1);
  });

  it("breaks a long turn after the first finished sentence past the soft length", () => {
    const lines = monologue(40, 4000);
    const sentenceEnd = Math.ceil(PARAGRAPH_SOFT_MS / 4000) + 5;
    lines[sentenceEnd - 1].text = "nii see käib.";
    expect(paragraphStarts(lines).indexOf(true, 1)).toBe(sentenceEnd);
  });

  it("ignores a sentence end that comes before the soft length", () => {
    const lines = monologue(8, 4000);
    lines[2].text = "nii see käib.";
    expect(paragraphStarts(lines).filter(Boolean)).toHaveLength(1);
  });

  it("accepts a closing quote or bracket after the sentence end", () => {
    const lines = monologue(40, 4000);
    const sentenceEnd = Math.ceil(PARAGRAPH_SOFT_MS / 4000) + 1;
    lines[sentenceEnd - 1].text = "ütles ta „jah?”";
    expect(paragraphStarts(lines).indexOf(true, 1)).toBe(sentenceEnd);
  });

  it("breaks at the hard length when no sentence ever ends", () => {
    const second = paragraphStarts(monologue(100, 4000)).indexOf(true, 1);
    expect(second * 4000).toBeGreaterThanOrEqual(PARAGRAPH_HARD_MS);
    expect(second * 4000).toBeLessThan(PARAGRAPH_HARD_MS + 4000);
  });

  it("falls back to the soft length when a line has no text", () => {
    const lines = monologue(40, 4000).map(({ atMs, speakerId }) => ({ atMs, speakerId }));
    const second = paragraphStarts(lines).indexOf(true, 1);
    expect(second * 4000).toBeGreaterThanOrEqual(PARAGRAPH_SOFT_MS);
    expect(second * 4000).toBeLessThan(PARAGRAPH_SOFT_MS + 4000);
  });

  it("opens a paragraph at a source marker even for the same speaker", () => {
    const lines = monologue(4, 3000);
    lines[2] = { ...lines[2], marker: "Uus allikas", atMs: 0 };
    expect(paragraphStarts(lines)).toEqual([true, false, true, false]);
  });

  it("measures the paragraph from its first timed line", () => {
    const lines: ParagraphLine[] = [{ speakerId: "speaker-1" }, ...monologue(20, 4000)];
    const starts = paragraphStarts(lines);
    expect(starts[0]).toBe(true);
    expect(starts[1]).toBe(false);
  });
});
