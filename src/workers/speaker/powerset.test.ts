import { describe, expect, it } from "vitest";
import {
  activeFramesFromLogits,
  clipSpanToRange,
  collectLocalSpans,
  emptyChunkStats,
  groupIntoRuns,
  simultaneousPairs
} from "./powerset";
import { SEG_LOCAL_SPEAKERS, SEG_POOL_MAX_GAP_SECONDS, SEG_POWERSET, TARGET_SAMPLE_RATE } from "./constants";

// Logits for a run of frames, each naming one powerset class. Softmax over seven classes,
// so a large margin makes the named class effectively certain.
function logitsFor(classes: number[], margin = 12): Float32Array {
  const out = new Float32Array(classes.length * 7);
  classes.forEach((cls, frame) => {
    out[frame * 7 + cls] = margin;
  });
  return out;
}
const CLASS = { silence: 0, a: 1, b: 2, c: 3, ab: 4, ac: 5, bc: 6 };

describe("activeFramesFromLogits", () => {
  it("marks one speaker active for a single-speaker class", () => {
    const active = activeFramesFromLogits(logitsFor([CLASS.a, CLASS.a]), 2, emptyChunkStats());
    expect(active).toHaveLength(SEG_LOCAL_SPEAKERS);
    expect(active[0]).toEqual([true, true]);
    expect(active[1]).toEqual([false, false]);
  });

  it("marks both speakers active for an overlap class", () => {
    // The point of a powerset head: overlap is its own class, not two independent
    // decisions that happen to fire together.
    const active = activeFramesFromLogits(logitsFor([CLASS.ab]), 1, emptyChunkStats());
    expect(active[0][0]).toBe(true);
    expect(active[1][0]).toBe(true);
    expect(active[2][0]).toBe(false);
  });

  it("marks nobody active on silence", () => {
    const active = activeFramesFromLogits(logitsFor([CLASS.silence, CLASS.silence]), 2, emptyChunkStats());
    expect(active.every((frames) => frames.every((on) => !on))).toBe(true);
  });

  it("sums marginals across classes rather than taking the top one", () => {
    // A frame split between "A alone" and "A with B" is confidently A even though neither
    // class wins outright. Taking the argmax would call it silence.
    const out = new Float32Array(7);
    out[CLASS.a] = 3;
    out[CLASS.ab] = 3;
    const active = activeFramesFromLogits(out, 1, emptyChunkStats());
    expect(active[0][0]).toBe(true);
  });

  it("agrees with the powerset table on which speakers each class names", () => {
    for (const [cls, members] of SEG_POWERSET.entries()) {
      const active = activeFramesFromLogits(logitsFor([cls]), 1, emptyChunkStats());
      const on = active.map((frames) => frames[0]);
      expect(on.map((v, i) => (v ? i : -1)).filter((i) => i >= 0)).toEqual(members);
    }
  });
});

describe("simultaneousPairs", () => {
  it("reports a frame where two speakers overlap", () => {
    const active = activeFramesFromLogits(logitsFor([CLASS.a, CLASS.ab, CLASS.b]), 3, emptyChunkStats());
    const pairs = simultaneousPairs(active, 3);
    // Upper triangle only - the pair is recorded once, at [lower][higher], not mirrored.
    expect(pairs[0][1]).toBe(true);
    expect(pairs[1][0]).toBe(false);
  });

  it("reports nothing when speakers only take turns", () => {
    const active = activeFramesFromLogits(logitsFor([CLASS.a, CLASS.a, CLASS.b, CLASS.b]), 4, emptyChunkStats());
    const pairs = simultaneousPairs(active, 4);
    expect(pairs[0][1]).toBe(false);
  });
});

describe("collectLocalSpans", () => {
  const secondsPerFrame = 0.05;
  const windowSamples = 80_000;

  it("turns a run of active frames into one span", () => {
    // Long enough to clear SEG_MIN_TURN_SECONDS: shorter runs are dropped as noise, which
    // is the behaviour, not an accident of the fixture.
    const frames = [false, ...Array(8).fill(true), false];
    const spans = collectLocalSpans(frames, frames.length, secondsPerFrame, windowSamples, 0, 0);
    expect(spans).toHaveLength(1);
    expect(spans[0].startMs).toBeCloseTo(50, 0);
    expect(spans[0].endMs).toBeCloseTo(450, 0);
  });

  it("splits at a gap rather than bridging it", () => {
    const frames = [...Array(8).fill(true), ...Array(12).fill(false), ...Array(8).fill(true)];
    const spans = collectLocalSpans(frames, frames.length, secondsPerFrame, windowSamples, 0, 0);
    expect(spans.length).toBeGreaterThan(1);
  });

  it("carries the chunk offset into absolute time", () => {
    const frames = Array(8).fill(true);
    const spans = collectLocalSpans(frames, frames.length, secondsPerFrame, windowSamples, 0, 10_000);
    expect(spans[0].startMs).toBeGreaterThanOrEqual(10_000);
  });

  it("closes a span that is still active at the end of the window", () => {
    // The loop runs one past frameCount for exactly this: otherwise the last span is lost.
    const frames = [false, ...Array(8).fill(true)];
    const spans = collectLocalSpans(frames, frames.length, secondsPerFrame, windowSamples, 0, 0);
    expect(spans).toHaveLength(1);
    expect(spans[0].endMs).toBeGreaterThan(spans[0].startMs);
  });
});

describe("groupIntoRuns", () => {
  const span = (startMs: number, endMs: number): Parameters<typeof groupIntoRuns>[0][number] =>
    ({ startMs, endMs, startSample: (startMs / 1000) * TARGET_SAMPLE_RATE, endSample: (endMs / 1000) * TARGET_SAMPLE_RATE }) as never;

  it("pools spans separated by less than the gap", () => {
    const gapMs = SEG_POOL_MAX_GAP_SECONDS * 1000;
    const runs = groupIntoRuns([span(0, 500), span(500 + gapMs / 2, 1200)]);
    expect(runs).toHaveLength(1);
    expect(runs[0]).toHaveLength(2);
  });

  it("starts a new run across a longer gap, where somebody else spoke", () => {
    const gapMs = SEG_POOL_MAX_GAP_SECONDS * 1000;
    const runs = groupIntoRuns([span(0, 500), span(500 + gapMs * 2, 1200)]);
    expect(runs).toHaveLength(2);
  });

  it("returns nothing for no spans", () => {
    expect(groupIntoRuns([])).toEqual([]);
  });
});

describe("clipSpanToRange", () => {
  it("keeps the overlapping part", () => {
    expect(clipSpanToRange({ startMs: 100, endMs: 900 }, 300, 600)).toEqual({ startMs: 300, endMs: 600 });
  });

  it("returns nothing when the span falls outside the range", () => {
    expect(clipSpanToRange({ startMs: 100, endMs: 200 }, 300, 600)).toBeUndefined();
  });

  it("returns nothing for a zero-width overlap rather than an empty span", () => {
    expect(clipSpanToRange({ startMs: 100, endMs: 300 }, 300, 600)).toBeUndefined();
  });
});
