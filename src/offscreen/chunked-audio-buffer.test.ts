import { describe, expect, it } from "vitest";
import { ChunkedAudioBuffer } from "./chunked-audio-buffer";

describe("ChunkedAudioBuffer", () => {
  it("reads contiguous audio without consuming it", () => {
    const buffer = new ChunkedAudioBuffer(10, 4);
    buffer.append(Float32Array.from([1, 2]), 4);
    buffer.append(Float32Array.from([3, 4]), 4);

    expect([...buffer.read()]).toEqual([1, 2, 3, 4]);
    expect([...buffer.read()]).toEqual([1, 2, 3, 4]);
    expect(buffer.samples).toBe(4);
  });

  it("returns and clears audio on take", () => {
    const buffer = new ChunkedAudioBuffer(10, 4);
    buffer.append(Float32Array.from([1, 2]), 4);

    expect([...buffer.take()]).toEqual([1, 2]);
    expect(buffer.samples).toBe(0);
    expect(buffer.read()).toHaveLength(0);
  });

  it("resets the sample count when audio is discarded", () => {
    const buffer = new ChunkedAudioBuffer(10, 4);
    buffer.append(Float32Array.from([1, 2, 3]), 4);

    buffer.clear();
    buffer.append(Float32Array.from([4, 5]), 4);

    expect(buffer.samples).toBe(2);
    expect([...buffer.read()]).toEqual([4, 5]);
  });

  it("drops whole oldest chunks to stay within its time window", () => {
    const buffer = new ChunkedAudioBuffer(1, 4);
    buffer.append(Float32Array.from([1, 2]), 4);
    buffer.append(Float32Array.from([3, 4]), 4);
    buffer.append(Float32Array.from([5, 6]), 4);

    expect([...buffer.read()]).toEqual([3, 4, 5, 6]);
    expect(buffer.samples).toBe(4);
  });

  it("keeps the newest chunk even when it alone exceeds the cap", () => {
    const buffer = new ChunkedAudioBuffer(0.5, 4);
    buffer.append(Float32Array.from([1, 2, 3]), 4);

    expect([...buffer.read()]).toEqual([1, 2, 3]);
  });

  it("copies only the requested range across chunks and clamps it to retained audio", () => {
    const buffer = new ChunkedAudioBuffer(1, 4);
    buffer.append(Float32Array.from([1, 2]), 4);
    buffer.append(Float32Array.from([3, 4]), 4);
    buffer.append(Float32Array.from([5, 6]), 4);

    expect([...buffer.read(1, 3)]).toEqual([4, 5]);
    expect([...buffer.read(-2, 2)]).toEqual([3, 4]);
    expect([...buffer.read(3, 6)]).toEqual([6]);
    expect(buffer.read(8, 10)).toHaveLength(0);
    expect(buffer.samples).toBe(4);
  });
});
