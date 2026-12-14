import { describe, expect, it } from "vitest";
import { prunePrints } from "./gallery";

// A full identity should discard redundant prints before diverse acoustic conditions.

const dim = 8;

function voice(axis: number, spread = 0): Float32Array {
  const v = new Float32Array(dim);
  v[axis] = 1;
  v[(axis + 1) % dim] = spread;
  const norm = Math.hypot(...v);
  return v.map((x) => x / norm) as Float32Array;
}

const print = (id: string, centroid: Float32Array, lastHeardAt: number, seconds = 60) => ({
  id,
  centroid,
  seconds,
  lastHeardAt
});

describe("prunePrints", () => {
  it("keeps everything while there is room", () => {
    const prints = [print("a", voice(0), 3), print("b", voice(1), 2)];
    expect(prunePrints(prints, 5)).toHaveLength(2);
  });

  it("drops a copy rather than the one print that covers something else", () => {
    // Three near-identical prints, newest first, and one genuinely different one that is
    // the OLDEST. Recency would keep the three copies.
    const prints = [
      print("copy-new", voice(0, 0.01), 300),
      print("copy-mid", voice(0, 0.02), 200),
      print("copy-old", voice(0, 0.03), 100),
      print("different", voice(4), 1)
    ];
    const kept = prunePrints(prints, 2).map((p) => p.id);
    expect(kept).toContain("copy-new");
    expect(kept).toContain("different");
  });

  it("always keeps the newest", () => {
    const prints = [
      print("newest", voice(0), 500),
      print("far-a", voice(3), 100),
      print("far-b", voice(6), 90)
    ];
    expect(prunePrints(prints, 2).map((p) => p.id)).toContain("newest");
  });

  it("spreads the kept prints out rather than clustering them", () => {
    // Two tight pairs. Keeping two should take one from each pair, not both of one.
    const prints = [
      print("a1", voice(0, 0.01), 400),
      print("a2", voice(0, 0.02), 300),
      print("b1", voice(4, 0.01), 200),
      print("b2", voice(4, 0.02), 100)
    ];
    const kept = prunePrints(prints, 2).map((p) => p.id);
    expect(kept).toContain("a1");
    expect(kept.some((id) => id.startsWith("b"))).toBe(true);
  });

  it("falls back to recency when every print is alike", () => {
    const prints = [
      print("new", voice(0, 0.01), 300),
      print("mid", voice(0, 0.011), 200),
      print("old", voice(0, 0.012), 100)
    ];
    expect(prunePrints(prints, 1).map((p) => p.id)).toEqual(["new"]);
  });

  it("returns the input when asked to keep nothing", () => {
    // Guards the caller rather than silently emptying somebody's gallery.
    const prints = [print("a", voice(0), 1)];
    expect(prunePrints(prints, 0)).toHaveLength(1);
  });
});
