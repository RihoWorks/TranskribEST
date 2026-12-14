import { describe, expect, it } from "vitest";
import { printAgreement } from "./print-agreement";
import type { StoredSpeakerProfile } from "../types/messages/speaker";

// Print agreement may flag redundancy, not diversity that can represent another room.

function voice(axis: number, spread = 0): number[] {
  const v = [0, 0, 0, 0, 0, 0, 0, 0];
  v[axis] = 1;
  v[(axis + 1) % v.length] = spread;
  const norm = Math.hypot(...v);
  return v.map((x) => x / norm);
}

let counter = 0;
function print(centroid: number[]): StoredSpeakerProfile {
  counter += 1;
  return { id: `p${counter}`, centroid, seconds: 30, lastHeardAt: counter } as StoredSpeakerProfile;
}

describe("printAgreement", () => {
  it("says nothing about the only print a person has", () => {
    const only = print(voice(0));
    expect(printAgreement(only, [only])).toEqual({});
  });

  it("marks a print that a sibling already covers", () => {
    const original = print(voice(0));
    const copy = print(voice(0, 0.01));
    const result = printAgreement(copy, [original, copy]);
    expect(result.duplicate).toBe(true);
    expect(result.agreement).toBeGreaterThan(0.99);
  });

  it("does NOT mark a print that covers something the others do not", () => {
    // The film-club case: one print far from a gallery of studio recordings. It is the most
    // valuable print there, and a warning on it would be an invitation to delete it.
    const studio = [print(voice(0)), print(voice(0, 0.05)), print(voice(0, 0.1))];
    const elsewhere = print(voice(4));
    const result = printAgreement(elsewhere, [...studio, elsewhere]);
    expect(result.duplicate).toBeUndefined();
    expect(result.agreement).toBeLessThan(0.5);
  });

  it("answers about the nearest sibling, not the person as a whole", () => {
    // Two copies plus two unrelated prints. Against a combined vector the copies would be
    // dragged down and stop being marked; against the nearest sibling they do not move.
    const twin = print(voice(0));
    const copy = print(voice(0, 0.01));
    const others = [print(voice(3)), print(voice(6))];
    expect(printAgreement(copy, [twin, copy, ...others]).duplicate).toBe(true);
  });

  it("does not change its answer when unrelated prints arrive", () => {
    const twin = print(voice(0));
    const copy = print(voice(0, 0.01));
    const alone = printAgreement(copy, [twin, copy]).agreement;
    const crowded = printAgreement(copy, [twin, copy, print(voice(2)), print(voice(5)), print(voice(7))]).agreement;
    expect(crowded).toBeCloseTo(alone!, 10);
  });

  it("ignores a sibling of a different dimension rather than scoring it", () => {
    // Stores written by older builds are read back as they were. A shorter centroid is not
    // comparable, and treating it as one would produce a number out of nothing.
    const mine = print(voice(0));
    const foreign = { ...print([1, 0]), id: "old" };
    expect(printAgreement(mine, [mine, foreign])).toEqual({});
  });
});
