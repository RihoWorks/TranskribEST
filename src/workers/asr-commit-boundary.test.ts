import { readFileSync } from "node:fs";
import path from "node:path";
import { runInNewContext } from "node:vm";
import { describe, expect, it } from "vitest";

// The ASR worker is a classic script loaded by importScripts, so it cannot be imported.
// Its commit-boundary logic is pure and sits between markers; this runs exactly that text,
// with the two constants it reads taken from the same file, so the test cannot drift from
// the code that ships.
const source = readFileSync(path.resolve(__dirname, "../../public/workers/sherpa-asr.worker.js"), "utf8").replace(
  /\r\n/g,
  "\n"
);
const block = source.match(/\/\/ --- commit boundary \(pure;[\s\S]*?\/\/ --- end commit boundary ---/)?.[0];
const constants = ["COMMIT_BOUNDARY_MAX_SHIFT_MS", "COMMIT_BOUNDARY_MAX_WORDS"].map(
  (name) => source.match(new RegExp(`const ${name} = [^;]+;`))?.[0]
);
if (!block || constants.some((line) => !line)) {
  throw new Error("commit-boundary block or its constants not found in sherpa-asr.worker.js");
}
const context: { realignedCommitIndex?: RealignedCommitIndex } = {};
runInNewContext(`${constants.join("\n")}\n${block}\nthis.realignedCommitIndex = realignedCommitIndex;`, context);
const realignedCommitIndex = context.realignedCommitIndex!;

type Timed = Array<{ text: string; startMs: number; endMs: number }>;
type RealignedCommitIndex = (
  words: string[],
  timed: Timed | undefined,
  anchor: { text: string; startMs: number } | undefined,
  fallback: number
) => number;

// Words at a steady 300 ms each from `startMs`, which is roughly Estonian speech rate.
function timeline(words: string[], startMs = 0): Timed {
  return words.map((text, index) => ({ text, startMs: startMs + index * 300, endMs: startMs + (index + 1) * 300 }));
}

// What the worker records after committing `words.slice(0, count)`: the last committed word.
function anchorAfter(words: string[], count: number, startMs = 0) {
  return { text: words[count - 1], startMs: startMs + (count - 1) * 300 };
}

describe("realignedCommitIndex", () => {
  const before = ["me", "räägime", "täna", "tehisintellektist", "ja", "selle", "mõjust"];
  // "täna" was the last word committed; the next line starts at "tehisintellektist".
  const anchor = anchorAfter(before, 3);

  it("stays where the count says when nothing was revised", () => {
    const words = [...before, "tööturule"];
    expect(realignedCommitIndex(words, timeline(words), anchor, 3)).toBe(3);
  });

  it("does not repeat the last committed word when the recognizer inserts one before it", () => {
    // The observed failure: a word appears earlier in the hypothesis, the count now points
    // at "täna" again, and "täna" opens the next line a second time.
    const words = ["no", "me", "räägime", "täna", "tehisintellektist", "ja", "selle"];
    const timed = timeline(words, -300);
    expect(realignedCommitIndex(words, timed, anchor, 3)).toBe(4);
    expect(words[4]).toBe("tehisintellektist");
  });

  it("does not skip a word when the recognizer removes one before it", () => {
    const words = ["räägime", "täna", "tehisintellektist", "ja", "selle"];
    const timed = timeline(words, 300);
    expect(realignedCommitIndex(words, timed, anchor, 3)).toBe(2);
    expect(words[2]).toBe("tehisintellektist");
  });

  it("is not moved by the tail's timestamps settling", () => {
    // What separates anchoring on the last COMMITTED word from anchoring on the first held
    // one. The streaming decoder has the least lookahead for the newest tokens, so their
    // times move between hypotheses; here the held word slides 400 ms later. Matched by
    // time alone, the old boundary (900 ms) is now nearer "täna" (600) than the held word
    // (1300), so "täna" would be emitted twice - the very repetition this exists to stop.
    // The committed word did not move, and the boundary follows it.
    const words = ["me", "räägime", "täna", "tehisintellektist", "ja"];
    const timed = [
      { text: "me", startMs: 0, endMs: 300 },
      { text: "räägime", startMs: 300, endMs: 600 },
      { text: "täna", startMs: 600, endMs: 900 },
      { text: "tehisintellektist", startMs: 1300, endMs: 1900 },
      { text: "ja", startMs: 1900, endMs: 2100 }
    ];
    expect(realignedCommitIndex(words, timed, anchor, 3)).toBe(3);
  });

  it("recognises the anchor through a change of case or a moved comma", () => {
    const words = ["no", "me", "räägime", "Täna,", "tehisintellektist", "ja"];
    expect(realignedCommitIndex(words, timeline(words, -300), anchor, 3)).toBe(4);
  });

  it("tells a repeated word apart by time", () => {
    // "et, et" - the same word twice, a word apart. Text alone would take the first.
    const said = ["ma", "arvan", "et", "et", "see", "on", "hea"];
    const repeatAnchor = anchorAfter(said, 4);
    expect(realignedCommitIndex(said, timeline(said), repeatAnchor, 4)).toBe(4);
  });

  it("falls back to the count when a repeated anchor shares one token's start time", () => {
    // timedWordsFor gives every word inside one token that token's time, so "et et" decoded
    // as one token is two words starting at the same instant. Time cannot tell them apart
    // and text cannot either. Taking the first would put the boundary between them and emit
    // the second "et" again - on a hypothesis that did not change at all.
    const words = ["ma", "arvan", "et", "et", "see", "on"];
    const timed = [
      { text: "ma", startMs: 0, endMs: 300 },
      { text: "arvan", startMs: 300, endMs: 600 },
      { text: "et", startMs: 600, endMs: 900 },
      { text: "et", startMs: 600, endMs: 900 },
      { text: "see", startMs: 900, endMs: 1200 },
      { text: "on", startMs: 1200, endMs: 1500 }
    ];
    // "ma arvan et et" was committed; the anchor is the second "et".
    const sharedAnchor = { text: "et", startMs: 600 };
    expect(realignedCommitIndex(words, timed, sharedAnchor, 4)).toBe(4);
  });

  it("falls back to the count when the anchor word itself was rewritten", () => {
    const words = ["me", "räägime", "tänagi", "tehisintellektist", "ja"];
    expect(realignedCommitIndex(words, timeline(words), anchor, 3)).toBe(3);
  });

  it("refuses a match too far from the count rather than dropping the words in between", () => {
    // The same word turns up again later. Taking it would silently skip everything
    // between the count and that match.
    const words = ["me", "räägime", "ja", "ja", "ja", "ja", "täna", "veel"];
    const timed = timeline(words, 0);
    const farAnchor = { text: "täna", startMs: timed[6].startMs };
    expect(realignedCommitIndex(words, timed, farAnchor, 3)).toBe(3);
  });

  it("refuses a match whose time moved too far to be the same word", () => {
    const words = ["me", "räägime", "täna", "tehisintellektist"];
    expect(realignedCommitIndex(words, timeline(words, 2000), anchor, 3)).toBe(3);
  });

  it("uses the count when timing is missing or incomplete", () => {
    const words = ["no", "me", "räägime", "täna", "tehisintellektist"];
    expect(realignedCommitIndex(words, undefined, anchor, 3)).toBe(3);
    expect(realignedCommitIndex(words, timeline(words).slice(1), anchor, 3)).toBe(3);
    expect(realignedCommitIndex(words, timeline(words), undefined, 3)).toBe(3);
  });
});
