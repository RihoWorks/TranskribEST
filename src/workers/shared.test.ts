import { describe, expect, it } from "vitest";
import { StreamingResampler } from "./shared";

const FRAME = 4096;

// `frames` capture frames of a sine at `rate`, as the worklet delivers them.
function* sineFrames(rate: number, frames: number, hz = 440) {
  for (let frame = 0; frame < frames; frame += 1) {
    const samples = new Float32Array(FRAME);
    for (let index = 0; index < FRAME; index += 1) {
      samples[index] = Math.sin((2 * Math.PI * hz * (frame * FRAME + index)) / rate);
    }
    yield samples;
  }
}

describe("StreamingResampler", () => {
  it.each([48_000, 44_100])("keeps pace with the exact clock at %i Hz over an hour", (rate) => {
    // An hour of frames, without an hour of samples: only the count is checked here.
    const resampler = new StreamingResampler(rate, 16_000);
    const frames = Math.round((3600 * rate) / FRAME);
    const empty = new Float32Array(FRAME);
    let produced = 0;
    for (let frame = 0; frame < frames; frame += 1) {
      produced += resampler.push(empty).length;
    }
    const exact = (frames * FRAME * 16_000) / rate;
    // Within one sample of the exact count, where rounding each frame lost 0.88 s at 48 kHz.
    expect(Math.abs(produced - exact)).toBeLessThanOrEqual(1);
  });

  it.each([48_000, 44_100])("joins frames without a seam at %i Hz", (rate) => {
    const resampler = new StreamingResampler(rate, 16_000);
    const output = Array.from(sineFrames(rate, 40)).flatMap((frame) => Array.from(resampler.push(frame)));
    // Every output sample is the sine at its own exact time, frame boundaries included.
    let worst = 0;
    output.forEach((value, index) => {
      worst = Math.max(worst, Math.abs(value - Math.sin((2 * Math.PI * 440 * index) / 16_000)));
    });
    expect(worst).toBeLessThan(0.01);
  });

  it("passes a stream already at the target rate through unchanged", () => {
    const frame = Float32Array.from([0.1, 0.2, 0.3]);
    const out = new StreamingResampler(16_000, 16_000).push(frame);
    expect(Array.from(out)).toEqual(Array.from(frame));
    expect(out).not.toBe(frame);
  });
});
