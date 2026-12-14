import { describe, expect, it } from "vitest";
import { RollingAudioBuffer } from "./rolling-audio-buffer";

describe("RollingAudioBuffer", () => {
  it("keeps overlap while advancing the commit clock only over new audio", () => {
    const buffer = new RollingAudioBuffer();
    buffer.append(Float32Array.from([0, 1, 2, 3, 4, 5]));

    const first = buffer.takeSubmission(false, 5, 1);
    expect([...first.audio]).toEqual([0, 1, 2, 3, 4, 5]);
    expect(first.chunkStartSample).toBe(0);
    expect(first.commitStartSample).toBe(0);
    expect(buffer.bufferedSamples).toBe(4);
    expect(buffer.unsubmittedSamples).toBe(0);

    buffer.append(Float32Array.from([6]));
    const second = buffer.takeSubmission(false, 5, 1);
    expect([...second.audio]).toEqual([2, 3, 4, 5, 6]);
    expect(second.chunkStartSample).toBe(2);
    expect(second.commitStartSample).toBe(6);
    expect(buffer.totalSamples).toBe(7);
  });

  it("drops overlap after the final submission", () => {
    const buffer = new RollingAudioBuffer();
    buffer.append(Float32Array.from([1, 2, 3]));

    const submission = buffer.takeSubmission(true, 5, 1);

    expect([...submission.audio]).toEqual([1, 2, 3]);
    expect(buffer.bufferedSamples).toBe(0);
    expect(buffer.unsubmittedSamples).toBe(0);
  });

  it("resets the cumulative clock for a new capture", () => {
    const buffer = new RollingAudioBuffer();
    buffer.append(Float32Array.from([1, 2]));
    buffer.takeSubmission(false, 5, 1);

    buffer.reset();

    expect(buffer.totalSamples).toBe(0);
    expect(buffer.bufferedSamples).toBe(0);
    expect(buffer.unsubmittedSamples).toBe(0);
  });
});
