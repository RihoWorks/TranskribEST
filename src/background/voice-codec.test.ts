import { describe, expect, it } from "vitest";
import type { StoredSpeakerProfile } from "../types/messages/speaker";
import { cosineSimilarity, normalizeVector } from "../voice/math";
import { decodeVoiceStore, encodeVoiceStore } from "./voice-codec";

function profile(centroid: number[]): StoredSpeakerProfile {
  return {
    id: "print-1",
    name: "Anna",
    identity: "anna",
    centroid,
    seconds: 42,
    lastHeardAt: 1234
  };
}

describe("voice storage codec", () => {
  it("reads the legacy array and marks it for migration", () => {
    const legacy = [profile([0.25, 0.75])];

    expect(decodeVoiceStore(legacy)).toEqual({ profiles: legacy, needsMigration: true });
  });

  it("preserves metadata and introduces negligible cosine error", () => {
    const original = normalizeVector(Float32Array.from({ length: 192 }, (_, index) => Math.sin(index * 0.37)));
    const stored = profile([...original]);
    const decoded = decodeVoiceStore(encodeVoiceStore([stored]));

    expect(decoded.needsMigration).toBe(false);
    expect(decoded.profiles[0]).toMatchObject({
      id: stored.id,
      name: stored.name,
      identity: stored.identity,
      seconds: stored.seconds,
      lastHeardAt: stored.lastHeardAt
    });
    expect(cosineSimilarity(original, Float32Array.from(decoded.profiles[0].centroid))).toBeGreaterThan(0.9999);
  });

  it("does not accumulate error when the store is read and written again", () => {
    const centroid = [...normalizeVector(Float32Array.from({ length: 192 }, (_, index) => Math.sin(index * 0.23)))];
    const first = encodeVoiceStore([profile(centroid)]);
    const once = decodeVoiceStore(first).profiles;
    const second = encodeVoiceStore(once);

    // The quantized bytes are what a re-write has to reproduce, and they do, exactly. What
    // moves is `scale`, by the norm the decode restores - a few parts in ten thousand,
    // which re-quantizes to the same bytes. Comparing the two encodings whole would assert
    // that a float did not move rather than that the voice did not.
    expect(second.profiles[0].centroid.data).toBe(first.profiles[0].centroid.data);

    const twice = decodeVoiceStore(second).profiles;
    for (let index = 0; index < centroid.length; index += 1) {
      expect(twice[0].centroid[index]).toBeCloseTo(once[0].centroid[index], 12);
    }
    // And the comparison every threshold is made of does not move at any scale a threshold
    // can see. The bound is 1e-6 rather than an equality: these go through Float32Array on
    // the way to the worker, which costs more precision than the re-encoding does.
    expect(
      cosineSimilarity(Float32Array.from(once[0].centroid), Float32Array.from(twice[0].centroid))
    ).toBeGreaterThan(1 - 1e-6);
  });

  it("returns a unit vector, which is what a bare dot product needs", () => {
    // `cosineSimilarity` does not divide by the norms, and the naming, gallery and
    // coherence bars are all calibrated against unit vectors. Rounding each component
    // breaks that by a little, so the decode restores it.
    const centroid = [...normalizeVector(Float32Array.from({ length: 192 }, (_, index) => Math.sin(index * 0.11)))];
    const decoded = decodeVoiceStore(encodeVoiceStore([profile(centroid)])).profiles[0].centroid;

    let norm = 0;
    for (const value of decoded) {
      norm += value * value;
    }
    expect(Math.sqrt(norm)).toBeCloseTo(1, 12);
  });

  it("is substantially smaller than JSON float arrays", () => {
    const centroid = [...normalizeVector(Float32Array.from({ length: 192 }, (_, index) => Math.cos(index * 0.19)))];
    const profiles = Array.from({ length: 10 }, (_, index) => ({
      ...profile(centroid),
      id: `print-${index}`
    }));

    expect(JSON.stringify(encodeVoiceStore(profiles)).length).toBeLessThan(JSON.stringify(profiles).length / 5);
  });
});
