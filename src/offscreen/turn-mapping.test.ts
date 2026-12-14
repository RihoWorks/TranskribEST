import { describe, expect, it } from "vitest";
import { mapTurnsToLines, type LineTiming, type SpeakerTurn } from "./turn-mapping";

// "The wrong name on that row" is the failure a reader actually meets, and this is where
// the row gets its name. Every case below is a decision with a right answer - which turn
// owns a line - not a tuned number.

function turn(startMs: number, endMs: number, id: string): SpeakerTurn {
  return { startMs, endMs, speakerId: id, speakerLabel: id.toUpperCase() };
}

function line(seq: number, startMs: number, endMs: number, over: Partial<LineTiming> = {}): LineTiming {
  return { seq, atMs: endMs, startMs, endMs, text: `rida ${seq}`, timingSource: "word", ...over };
}

describe("mapTurnsToLines", () => {
  it("gives a line to the turn it sits inside", () => {
    const { assignments } = mapTurnsToLines([turn(0, 10_000, "a")], [line(1, 2000, 4000)]);
    expect(assignments).toHaveLength(1);
    expect(assignments[0]).toMatchObject({ seq: 1, speakerId: "a" });
  });

  it("gives a straddling line to whoever holds most of it", () => {
    const turns = [turn(0, 5000, "a"), turn(5000, 10_000, "b")];
    // 1000 ms of A, 3000 ms of B.
    const { assignments, contested } = mapTurnsToLines(turns, [line(1, 4000, 8000)]);
    expect(assignments[0].speakerId).toBe("b");
    // Counted, because the majority rule had to choose inside one row.
    expect(contested).toBe(1);
  });

  it("never leaves a line unlabelled, even when no turn overlaps it", () => {
    // A row has text, therefore somebody said it. Leaving it unassigned means it keeps the
    // live online guess, which is the noisiest label in the pipeline: 15 unlabelled rows
    // once carried 9 of 13 one-line speaker flips.
    const turns = [turn(0, 1000, "a"), turn(20_000, 30_000, "b")];
    // A preceding line is needed to push the reach-back window past turn A - otherwise the
    // fallback covers the gap and the nearest-turn branch is never reached. Writing this
    // test wrong first is how that ordering became clear.
    const lines = [line(1, 0, 5000), line(2, 14_000, 15_000)];
    const { assignments } = mapTurnsToLines(turns, lines);
    expect(assignments).toHaveLength(2);
    // Neither span overlaps anything, so the nearest turn wins - B, and by 8 seconds.
    expect(assignments[1].speakerId).toBe("b");
    // Zero overlap, so the confidence says exactly that.
    expect(assignments[1].speakerConfidence).toBe(0);
  });

  it("works in spoken order, not emission order", () => {
    // Emission order may differ from spoken order; fallback windows must remain chronological.
    const turns = [turn(0, 5000, "a"), turn(5000, 10_000, "b")];
    const out = mapTurnsToLines(turns, [line(2, 6000, 8000), line(1, 1000, 3000)]);
    const bySeq = new Map(out.assignments.map((a) => [a.seq, a.speakerId]));
    expect(bySeq.get(1)).toBe("a");
    expect(bySeq.get(2)).toBe("b");
  });

  it("skips lines whose timing was estimated rather than measured", () => {
    const turns = [turn(0, 10_000, "a")];
    const { assignments } = mapTurnsToLines(turns, [line(1, 1000, 2000, { timingSource: "estimated" })]);
    expect(assignments).toHaveLength(0);
  });

  it("ignores lines that ended before the window under consideration", () => {
    // A rolling pass only relabels recent rows. The gate reads endMs, the same field the
    // overlap is measured on - gating on arrival could admit a row whose mapped interval
    // lies entirely inside the locked region.
    const turns = [turn(0, 20_000, "a")];
    const lines = [line(1, 1000, 2000), line(2, 15_000, 16_000)];
    const { assignments } = mapTurnsToLines(turns, lines, { minLineAtMs: 10_000 });
    expect(assignments.map((a) => a.seq)).toEqual([2]);
  });

  it("reaches back to the previous line when the tight span overlaps nothing", () => {
    // An accurate interval can land in the gap between two turns. Reaching back covers the
    // timeline without holes rather than leaving the row to its live label.
    const turns = [turn(0, 3000, "a"), turn(8000, 12_000, "b")];
    const lines = [line(1, 500, 2500), line(2, 4000, 5000)];
    const { assignments } = mapTurnsToLines(turns, lines);
    expect(assignments).toHaveLength(2);
    // Line 2 sits in the gap; reaching back to line 1's end finds A.
    expect(assignments[1].speakerId).toBe("a");
  });

  it("reports contested lines and the winner's share", () => {
    const turns = [turn(0, 5000, "a"), turn(5000, 10_000, "b")];
    const { contested, winnerShare } = mapTurnsToLines(turns, [line(1, 4000, 6000)]);
    expect(contested).toBe(1);
    // A 1000/1000 split: the winner took half.
    expect(winnerShare).toBeCloseTo(0.5, 2);
  });

  it("returns nothing when there are no turns to map onto", () => {
    expect(mapTurnsToLines([], [line(1, 0, 1000)])).toMatchObject({ assignments: [], contested: 0 });
  });

  it("reports a decision for switches and low-confidence rows", () => {
    const turns = [turn(0, 5000, "a"), turn(5000, 10_000, "b")];
    const seen: string[] = [];
    mapTurnsToLines(turns, [line(1, 1000, 2000), line(2, 6000, 7000)], {
      onDecision: (decision) => seen.push(decision.reason)
    });
    // The second line changes speaker, so it is reported; the first is unremarkable.
    expect(seen.some((reason) => reason.includes("switch"))).toBe(true);
  });
});
