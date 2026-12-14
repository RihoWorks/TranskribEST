import { describe, expect, it } from "vitest";
import { srtCues, type SrtLine } from "./srt";

// Subtitle cues must move forward without overlap or a player may truncate the file.

function line(atMs: number, text: string, over: Partial<SrtLine> = {}): SrtLine {
  return { atMs, endMs: atMs + 2000, text, timingSource: "word", ...over };
}

function assertWellFormed(cues: ReturnType<typeof srtCues>) {
  for (const cue of cues) {
    expect(cue.endMs).toBeGreaterThan(cue.startMs);
  }
  for (let i = 1; i < cues.length; i += 1) {
    expect(cues[i].startMs).toBeGreaterThanOrEqual(cues[i - 1].endMs);
  }
}

describe("srtCues", () => {
  it("produces forward, non-overlapping cues from ordinary lines", () => {
    const cues = srtCues([line(1000, "üks"), line(4000, "kaks"), line(9000, "kolm")]);
    expect(cues).toHaveLength(3);
    assertWellFormed(cues);
  });

  it("holds the invariant when line starts arrive out of order", () => {
    // Measured line starts do invert occasionally - 2 of 7212 in the reference set.
    const cues = srtCues([line(4000, "teine"), line(1000, "esimene"), line(2500, "keskmine")]);
    expect(cues).toHaveLength(3);
    assertWellFormed(cues);
    expect(cues[0].text).toContain("esimene");
  });

  it("holds the invariant when two sources both start at zero", () => {
    // A transcript spanning two programmes. The cues cannot be right - two things happened
    // at 00:00:05 - but the FILE must still be structurally valid, because the panel offers
    // per-section export and a caller can always hand this the whole thing.
    const cues = srtCues([
      line(1000, "saade üks A"),
      line(5000, "saade üks B"),
      line(1000, "saade kaks A"),
      line(5000, "saade kaks B")
    ]);
    expect(cues).toHaveLength(4);
    assertWellFormed(cues);
  });

  it("skips lines with no position rather than guessing one", () => {
    // A subtitle guessed onto a timeline is worse than a missing one.
    const cues = srtCues([line(1000, "paigal"), { text: "hõljuv" }, line(5000, "ka paigal")]);
    expect(cues).toHaveLength(2);
    assertWellFormed(cues);
  });

  it("gives every cue a nonzero duration even when lines pile onto one instant", () => {
    const cues = srtCues([line(1000, "a", { endMs: 1000 }), line(1000, "b", { endMs: 1000 })]);
    expect(cues).toHaveLength(2);
    assertWellFormed(cues);
  });

  it("returns nothing for an empty transcript", () => {
    expect(srtCues([])).toHaveLength(0);
  });

  it("names a speaker on a change, not on every cue", () => {
    const cues = srtCues([
      line(1000, "esimene", { speakerLabel: "Mari" }),
      line(4000, "sama", { speakerLabel: "Mari" }),
      line(7000, "teine", { speakerLabel: "Jüri" })
    ]);
    expect(cues[0].text).toContain("Mari");
    expect(cues[1].text).not.toContain("Mari");
    expect(cues[2].text).toContain("Jüri");
  });
});
