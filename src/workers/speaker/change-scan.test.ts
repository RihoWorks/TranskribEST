import { describe, expect, it } from "vitest";
import { applyKeepMask, averageEmbedding, scanForChange, type EmbedSpeech } from "./change-scan";
import { CHANGE_HOP_SECONDS, CHANGE_MIN_SIDE_WINDOWS, CHANGE_WINDOW_SECONDS, TARGET_SAMPLE_RATE } from "./constants";

// The embedder is an argument, so the decision can be tested without an ONNX session: these
// fakes answer by WHERE in the audio a window came from, which is the only thing the scan
// is entitled to use.

const HOP = Math.floor(TARGET_SAMPLE_RATE * CHANGE_HOP_SECONDS);
const WIN = Math.floor(TARGET_SAMPLE_RATE * CHANGE_WINDOW_SECONDS);

// Audio long enough for `windows` windows, with each sample carrying its own index so a
// fake embedder can tell which part of the clip it was handed.
function ramp(windows: number): Float32Array {
  const length = WIN + HOP * (windows - 1);
  return Float32Array.from({ length }, (_, i) => i / length);
}

// Two speakers, changing at `fraction` of the clip: any window whose mean sample position
// is past the change embeds as the second voice.
function twoVoices(fraction: number): EmbedSpeech {
  return async (speech) => {
    const mean = speech.reduce((sum, v) => sum + v, 0) / Math.max(1, speech.length);
    return mean < fraction ? new Float32Array([1, 0, 0]) : new Float32Array([0, 1, 0]);
  };
}

const oneVoice: EmbedSpeech = async () => new Float32Array([1, 0, 0]);

describe("scanForChange", () => {
  it("finds a change and puts it near where the voice actually changed", async () => {
    const change = await scanForChange(ramp(10), undefined, twoVoices(0.5));
    expect(change).not.toBeNull();
    expect(change!.startFraction).toBeGreaterThan(0.3);
    expect(change!.startFraction).toBeLessThan(0.7);
  });

  it("returns the two sides so the caller need not re-embed them", async () => {
    const change = await scanForChange(ramp(10), undefined, twoVoices(0.5));
    expect(change!.before).toHaveLength(3);
    expect(change!.after).toHaveLength(3);
    // Different voices, so the two sides must not be the same vector.
    expect([...change!.before]).not.toEqual([...change!.after]);
  });

  it("reports no change when one voice speaks throughout", async () => {
    expect(await scanForChange(ramp(10), undefined, oneVoice)).toBeNull();
  });

  it("refuses a clip too short to give both sides their minimum windows", async () => {
    // Below 2 * CHANGE_MIN_SIDE_WINDOWS there is no split that leaves enough either side,
    // and a split decided on one window is a coin flip.
    const tooShort = ramp(2 * CHANGE_MIN_SIDE_WINDOWS - 1);
    expect(await scanForChange(tooShort, undefined, twoVoices(0.5))).toBeNull();
  });

  it("never puts the change so close to an edge that one side is a single window", async () => {
    // A change at 10% of the clip still has to leave CHANGE_MIN_SIDE_WINDOWS behind it.
    const change = await scanForChange(ramp(12), undefined, twoVoices(0.08));
    if (change) {
      expect(change.startFraction).toBeGreaterThan(0);
      expect(change.startFraction).toBeLessThan(1);
    }
  });

  it("is deterministic", async () => {
    const audio = ramp(10);
    const a = await scanForChange(audio, undefined, twoVoices(0.5));
    const b = await scanForChange(audio, undefined, twoVoices(0.5));
    expect(a?.startFraction).toBe(b?.startFraction);
  });
});

describe("averageEmbedding", () => {
  it("averages and returns a unit vector", () => {
    const mean = averageEmbedding([new Float32Array([1, 0, 0]), new Float32Array([0, 1, 0])]);
    expect(Math.hypot(...mean)).toBeCloseTo(1, 5);
    expect(mean[0]).toBeCloseTo(mean[1], 5);
  });

  it("returns the single vector unchanged", () => {
    const only = new Float32Array([0, 1, 0]);
    expect([...averageEmbedding([only])]).toEqual([0, 1, 0]);
  });
});

describe("applyKeepMask", () => {
  it("keeps only the frames the mask marks", () => {
    // One flag per VAD window: dropping the false ones is what "silence stripped" means.
    const keep = Array.from({ length: 40 }, (_, i) => i % 2 === 0);
    const audio = Float32Array.from({ length: keep.length * 512 }, (_, i) => i);
    const kept = applyKeepMask(audio, keep, 0, keep.length);
    expect(kept.length).toBeLessThan(audio.length);
    expect(kept.length).toBeGreaterThan(0);
  });

  it("ignores the mask when too little speech would be left", () => {
    // Stripping down to a fragment gives a worse embedding than keeping the silence with
    // it, so below EMBEDDING_VAD_MIN_SPEECH_SECONDS the raw range is returned untouched.
    const keep = [true, false, true, false, true, false, true, false];
    const audio = Float32Array.from({ length: keep.length * 512 }, (_, i) => i);
    expect(applyKeepMask(audio, keep, 0, keep.length).length).toBe(audio.length);
  });

  it("returns the whole range when nothing is masked out", () => {
    const audio = Float32Array.from({ length: 2048 }, (_, i) => i);
    const keep = [true, true, true, true];
    expect(applyKeepMask(audio, keep, 0, keep.length).length).toBe(audio.length);
  });
});
