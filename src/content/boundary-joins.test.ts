import { describe, expect, it } from "vitest";

import { applyBoundaryRepairs, applyLineBoundaryJoins } from "./boundary-joins";
import type { LineBoundaryJoin } from "../types/messages/segmenter";

const join = (
  firstSeq: number,
  secondSeq: number,
  first: string,
  second: string
): LineBoundaryJoin => ({ firstSeq, secondSeq, first, second, joined: first + second });

describe("applyLineBoundaryJoins", () => {
  it("moves the second row's head word up into the first", () => {
    const rows = [
      { seq: 1, text: "kaevandamiseks on vaja loa" },
      { seq: 2, text: "taotlused esitati" }
    ];

    expect(applyLineBoundaryJoins(rows, [join(1, 2, "loa", "taotlused")])).toHaveLength(1);
    expect(rows).toEqual([
      { seq: 1, text: "kaevandamiseks on vaja loataotlused" },
      { seq: 2, text: "esitati" }
    ]);
  });

  it("empties the second row when it held nothing but the moved word", () => {
    const rows = [
      { seq: 1, text: "vaja loa" },
      { seq: 2, text: "taotlused" }
    ];

    applyLineBoundaryJoins(rows, [join(1, 2, "loa", "taotlused")]);

    expect(rows[1].text).toBe("");
  });

  // Merged rows retain only the later sequence id, so joins must be found by content.
  it("joins inside a merged row, where the first half's seq no longer exists", () => {
    const rows = [{ seq: 2, text: "kaevandamiseks on vaja loa taotlused esitati" }];

    expect(applyLineBoundaryJoins(rows, [join(1, 2, "loa", "taotlused")])).toHaveLength(1);
    expect(rows).toEqual([{ seq: 2, text: "kaevandamiseks on vaja loataotlused esitati" }]);
  });

  // A row can cover three or more lines, so the join site is in the middle and its
  // position is not recoverable from the text alone. Either occurrence would be a guess.
  it("refuses a merged row that holds the pair twice rather than guessing", () => {
    const text = "loa taotlused olid vanad ja nüüd tuli loa taotlused esitada";
    const rows = [{ seq: 2, text }];

    expect(applyLineBoundaryJoins(rows, [join(1, 2, "loa", "taotlused")])).toHaveLength(0);
    expect(rows[0].text).toBe(text);
  });

  it("never replaces a merged row's whole text with one line's fragment", () => {
    const rows = [{ seq: 2, text: "esimene pool ja teine pool" }];

    // Nothing in this row matches the join, so it must be left exactly as it was.
    expect(applyLineBoundaryJoins(rows, [join(1, 2, "loa", "taotlused")])).toHaveLength(0);
    expect(rows[0].text).toBe("esimene pool ja teine pool");
  });

  it("refuses the whole join rather than taking a word with nowhere to put it", () => {
    const rows = [
      { seq: 1, text: "midagi hoopis muud" },
      { seq: 2, text: "taotlused esitati" }
    ];

    expect(applyLineBoundaryJoins(rows, [join(1, 2, "loa", "taotlused")])).toHaveLength(0);
    expect(rows[1].text).toBe("taotlused esitati");
  });

  it("skips a join whose second row is gone", () => {
    const rows = [{ seq: 1, text: "vaja loa" }];

    expect(applyLineBoundaryJoins(rows, [join(1, 2, "loa", "taotlused")])).toHaveLength(0);
    expect(rows[0].text).toBe("vaja loa");
  });

  it("applies several joins, counting only the ones that landed", () => {
    const rows = [
      { seq: 1, text: "esimene lüh" },
      { seq: 2, text: "idalt" },
      { seq: 3, text: "kolmas rida" },
      { seq: 4, text: "midagi muud" }
    ];

    const applied = applyLineBoundaryJoins(rows, [
      join(1, 2, "lüh", "idalt"),
      join(3, 4, "rida", "taotlused")
    ]);

    expect(applied).toHaveLength(1);
    expect(applied[0].joined).toBe("lühidalt");
    expect(rows[0].text).toBe("esimene lühidalt");
    expect(rows[3].text).toBe("midagi muud");
  });
});

describe("applyBoundaryRepairs", () => {
  it("drops rows emptied by an applied join", () => {
    const rows = [
      { seq: 1, text: "vaja loa", speakerLabel: "Kõneleja 1" },
      { seq: 2, text: "taotlused", speakerLabel: "Kõneleja 1" }
    ];

    const result = applyBoundaryRepairs(rows, [join(1, 2, "loa", "taotlused")], 7);

    expect(result.changed).toBe(true);
    expect(result.lines).toEqual([{ seq: 1, text: "vaja loataotlused", speakerLabel: "Kõneleja 1" }]);
    expect(result.diagnostics).toEqual({ examined: 7, joined: 1, examples: ["loataotlused"] });
  });

  it("moves a mark from an emptied row to the row its word went to", () => {
    const rows = [
      { seq: 1, text: "vaja loa", mark: { note: "kontrolli" } },
      { seq: 2, text: "taotlused", mark: { note: "nimi?" } }
    ];

    const result = applyBoundaryRepairs(rows, [join(1, 2, "loa", "taotlused")], 2);

    expect(result.lines).toEqual([{ seq: 1, text: "vaja loataotlused", mark: { note: "kontrolli / nimi?" } }]);
  });

  it("keeps a note-less mark from an emptied row", () => {
    const rows = [
      { seq: 1, text: "vaja loa" },
      { seq: 2, text: "taotlused", mark: {} }
    ];

    const result = applyBoundaryRepairs(rows, [join(1, 2, "loa", "taotlused")], 2);

    expect(result.lines).toEqual([{ seq: 1, text: "vaja loataotlused", mark: {} }]);
  });

  it("counts only joins that actually landed", () => {
    const rows = [
      { seq: 1, text: "esimene lüh" },
      { seq: 2, text: "idalt" },
      { seq: 3, text: "vale lõpp" },
      { seq: 4, text: "taotlused" }
    ];

    const result = applyBoundaryRepairs(
      rows,
      [join(1, 2, "lüh", "idalt"), join(3, 4, "loa", "taotlused")],
      12
    );

    expect(result.changed).toBe(true);
    expect(result.diagnostics).toEqual({ examined: 12, joined: 1, examples: ["lühidalt"] });
    expect(result.lines).toEqual([
      { seq: 1, text: "esimene lühidalt" },
      { seq: 3, text: "vale lõpp" },
      { seq: 4, text: "taotlused" }
    ]);
  });

  it("returns diagnostics without rewriting rows when no join applies", () => {
    const rows = [{ seq: 1, text: "midagi muud" }];

    const result = applyBoundaryRepairs(rows, [join(1, 2, "loa", "taotlused")], 3);

    expect(result.changed).toBe(false);
    expect(result.lines).toBe(rows);
    expect(result.diagnostics).toEqual({ examined: 3, joined: 0 });
  });
});
