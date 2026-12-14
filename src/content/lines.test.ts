import { describe, expect, it } from "vitest";
import {
  capitalizeFirst,
  joinFinalText,
  mergeConfidence,
  minSpokenMs,
  normalizeFinalTranscript,
  shouldJoinFinalLine,
  type JoinableLine
} from "./lines";

const line = (over: Partial<JoinableLine> = {}): JoinableLine => ({ text: "pooleli jäänud lause", ...over });

describe("shouldJoinFinalLine", () => {
  it("continues an unfinished sentence from the same speaker", () => {
    expect(shouldJoinFinalLine(line({ speakerId: "s1", atMs: 1000 }), "s1", 1500)).toBe(true);
  });

  it("never joins across a clock that went backwards", () => {
    // A new recording starts at zero, and its speaker-1 is not the last one's speaker-1.
    expect(shouldJoinFinalLine(line({ speakerId: "s1", atMs: 90_000 }), "s1", 1200)).toBe(false);
  });

  it("never joins across a speaker change", () => {
    // Joining here would put two people's words in one row, which no later correction can
    // separate: the row is the unit the speaker menu works on.
    expect(shouldJoinFinalLine(line({ speakerId: "s1", atMs: 1000 }), "s2", 1500)).toBe(false);
  });

  it("does not join after a sentence has ended", () => {
    for (const ending of [".", "!", "?"]) {
      expect(shouldJoinFinalLine(line({ text: `lause lõppes${ending}`, speakerId: "s1" }), "s1", 100)).toBe(false);
    }
  });

  it("does not join across a long gap, even mid-sentence", () => {
    // Three seconds of silence is not a pause in a sentence, whatever the punctuation says.
    // The gap is measured between the two starts, so 3500 here is a 2.5 s gap and joins.
    expect(shouldJoinFinalLine(line({ speakerId: "s1", atMs: 1000 }), "s1", 3500)).toBe(true);
    expect(shouldJoinFinalLine(line({ speakerId: "s1", atMs: 1000 }), "s1", 4500)).toBe(false);
  });

  it("joins when either side has no position to compare", () => {
    expect(shouldJoinFinalLine(line({ speakerId: "s1" }), "s1", 99_999)).toBe(true);
    expect(shouldJoinFinalLine(line({ speakerId: "s1", atMs: 1000 }), "s1", undefined)).toBe(true);
  });

  it("treats two unattributed lines as the same speaker", () => {
    expect(shouldJoinFinalLine(line({ speakerId: undefined }), undefined, 100)).toBe(true);
  });
});

describe("joinFinalText", () => {
  it("joins with a single space", () => {
    expect(joinFinalText("esimene pool", "teine pool")).toBe("esimene pool teine pool");
  });

  it("does not double the space when the first half already ends in one", () => {
    expect(joinFinalText("esimene pool ", "teine pool")).toBe("esimene pool teine pool");
  });

  it("leaves the continuation's casing alone", () => {
    // The join only happens mid-sentence, so the segmenter has already cased the second
    // half as a continuation. Capitalizing here would fight it.
    expect(joinFinalText("ta ütles", "et tuleb")).toBe("ta ütles et tuleb");
  });
});

describe("normalizeFinalTranscript", () => {
  it("collapses whitespace and trims", () => {
    expect(normalizeFinalTranscript("  kaks   sõna \n")).toBe("kaks sõna");
  });

  it("pulls punctuation back onto the word", () => {
    expect(normalizeFinalTranscript("sõna , teine .")).toBe("sõna, teine.");
  });

  it("collapses repeated punctuation", () => {
    expect(normalizeFinalTranscript("mis?? tõesti!!")).toBe("mis? tõesti!");
    expect(normalizeFinalTranscript("nii...")).toBe("nii.");
  });

  it("drops a comma that ran into a full stop", () => {
    expect(normalizeFinalTranscript("lõpp ,.")).toBe("lõpp.");
    expect(normalizeFinalTranscript("lõpp.,")).toBe("lõpp.");
  });

  it("drops leading punctuation left by a cut", () => {
    expect(normalizeFinalTranscript(", ja siis")).toBe("ja siis");
  });

  it("puts a space after punctuation that ran into the next word", () => {
    expect(normalizeFinalTranscript("üks,kaks")).toBe("üks, kaks");
  });

  it("returns empty for whitespace", () => {
    expect(normalizeFinalTranscript("   ")).toBe("");
  });
});

describe("minSpokenMs", () => {
  it("grows with the number of words", () => {
    expect(minSpokenMs("kaks sõna")).toBeGreaterThan(minSpokenMs("sõna"));
  });

  it("never returns zero, so a line always has a duration", () => {
    // A line has words, therefore it took time. A zero-width span is a failed measurement,
    // not a measurement of zero.
    expect(minSpokenMs("")).toBeGreaterThan(0);
    expect(minSpokenMs("   ")).toBeGreaterThan(0);
  });
});

describe("mergeConfidence", () => {
  it("takes the lower of the two", () => {
    expect(mergeConfidence(0.9, 0.4)).toBe(0.4);
  });

  it("falls back to whichever side has a number", () => {
    expect(mergeConfidence(undefined, 0.7)).toBe(0.7);
    expect(mergeConfidence(0.7, undefined)).toBe(0.7);
    expect(mergeConfidence(undefined, undefined)).toBeUndefined();
  });
});

describe("capitalizeFirst", () => {
  it("capitalizes without touching the rest", () => {
    expect(capitalizeFirst("õnne soovin")).toBe("Õnne soovin");
  });

  it("leaves an empty string alone", () => {
    expect(capitalizeFirst("")).toBe("");
  });
});
