import { describe, expect, it } from "vitest";

import { repairLineBoundaries } from "./line-boundaries";
import type { BoundaryLine } from "../../types/messages/segmenter";

/** Stands in for the wordlist gate: joins exactly the pairs it was told about. */
const joinsOnly =
  (...pairs: string[]) =>
  (first: string, second: string) =>
    pairs.includes(`${first}+${second}`) ? { token: first + second } : undefined;

const line = (seq: number, text: string, speakerId?: string): BoundaryLine => ({ seq, text, speakerId });

describe("repairLineBoundaries", () => {
  it("reports the join whole, so a consumer can place it or refuse it as a unit", () => {
    const lines = [line(1, "kaevandamiseks on vaja loa"), line(2, "taotlused")];

    const { joins } = repairLineBoundaries(lines, joinsOnly("loa+taotlused"));

    expect(joins).toEqual([
      { firstSeq: 1, secondSeq: 2, first: "loa", second: "taotlused", joined: "loataotlused" }
    ]);
  });

  it("takes only the head word of the second line, whatever follows it", () => {
    const lines = [line(1, "see on nõu"), line(2, "stama pidanud")];

    const { joins } = repairLineBoundaries(lines, joinsOnly("nõu+stama"));

    expect(joins).toHaveLength(1);
    expect(joins[0]).toMatchObject({ first: "nõu", second: "stama", joined: "nõustama" });
  });

  it("never looks at a boundary the punctuation already closed", () => {
    const lines = [line(1, "see on nõu."), line(2, "stama pidanud")];

    const { joins, examined } = repairLineBoundaries(lines, joinsOnly("nõu+stama"));

    // The gate would have joined it; the punctuation means it is never offered.
    expect(examined).toBe(0);
    expect(joins).toEqual([]);
  });

  it("refuses to give one word to two speakers", () => {
    const lines = [line(1, "see on nõu", "S1"), line(2, "stama pidanud", "S2")];

    const { joins, examined } = repairLineBoundaries(lines, joinsOnly("nõu+stama"));

    expect(examined).toBe(0);
    expect(joins).toEqual([]);
  });

  it("still runs when diarization produced no labels at all", () => {
    const lines = [line(1, "see on nõu"), line(2, "stama pidanud")];

    const { joins } = repairLineBoundaries(lines, joinsOnly("nõu+stama"));

    expect(joins).toHaveLength(1);
  });

  it("defers to the gate: an unvouched pair stays split", () => {
    const lines = [line(1, "uus arendus"), line(2, "partner tuli")];

    const { joins, examined } = repairLineBoundaries(lines, joinsOnly("nõu+stama"));

    expect(examined).toBe(1);
    expect(joins).toEqual([]);
  });

  it("carries a rewritten tail into the next boundary rather than comparing against stale text", () => {
    const lines = [line(1, "esimene lüh"), line(2, "idalt nõu"), line(3, "stama")];

    const { joins } = repairLineBoundaries(lines, joinsOnly("lüh+idalt", "nõu+stama"));

    expect(joins.map((join) => join.joined)).toEqual(["lühidalt", "nõustama"]);
    // The second join saw "nõu" as the tail of line 2 only because the first join had
    // already removed "idalt" from the front of it.
    expect(joins[1]).toMatchObject({ firstSeq: 2, secondSeq: 3, first: "nõu" });
  });

  it("reports nothing for a single line, which has no boundary", () => {
    expect(repairLineBoundaries([line(1, "üksik rida")], joinsOnly())).toEqual({ joins: [], examined: 0 });
  });
});
