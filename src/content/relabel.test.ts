import { describe, expect, it } from "vitest";
import { carryUserLabels, type Assignment, type LabelledLine } from "./relabel";

// Fresh final-pass store matches must outrank older store-supplied labels.

const line = (seq: number, speakerId: string): LabelledLine => ({ seq, speakerId });
const assign = (seq: number, speakerId: string, speakerLabel: string): Assignment => ({ seq, speakerId, speakerLabel });

describe("carryUserLabels", () => {
  it("carries a name the user typed onto the speaker their lines became", () => {
    const lines = [line(1, "speaker-3"), line(2, "speaker-3")];
    const assignments = [assign(1, "speaker-1", "Kõneleja 1"), assign(2, "speaker-1", "Kõneleja 1")];
    const carried = carryUserLabels(assignments, lines, (id) => (id === "speaker-3" ? "Mari" : undefined));
    expect(carried.get("speaker-1")).toBe("Mari");
  });

  it("does not carry a name the store supplied - the fresh pass keeps its own", () => {
    // The whole bug in one case: userNameOf answers for nothing, because the old label came
    // from the store rather than from the user. The caller then uses assignment.speakerLabel.
    const lines = [line(1, "speaker-3"), line(2, "speaker-3")];
    const assignments = [assign(1, "speaker-1", "Jaan Tamm"), assign(2, "speaker-1", "Jaan Tamm")];
    const carried = carryUserLabels(assignments, lines, () => undefined);
    expect(carried.has("speaker-1")).toBe(false);
  });

  it("lets a user name win a speaker a store name held most of", () => {
    // The live failure, reduced. Two thirds of the new speaker's lines carried a
    // store-supplied "Mari Mets" and one third a typed "Mari". A store name casts no
    // vote at all, so the majority it holds is worth nothing and the typed name is carried.
    const lines = [line(1, "speaker-3"), line(2, "speaker-4"), line(3, "speaker-4")];
    const assignments = [
      assign(1, "speaker-1", "Kõneleja 1"),
      assign(2, "speaker-1", "Kõneleja 1"),
      assign(3, "speaker-1", "Kõneleja 1")
    ];
    const typed: Record<string, string> = { "speaker-3": "Mari" };
    const carried = carryUserLabels(assignments, lines, (id) => typed[id]);
    expect(carried.get("speaker-1")).toBe("Mari");
  });

  it("picks the name most of the speaker's lines carried", () => {
    const lines = [line(1, "speaker-3"), line(2, "speaker-4"), line(3, "speaker-4")];
    const assignments = [
      assign(1, "speaker-1", "Kõneleja 1"),
      assign(2, "speaker-1", "Kõneleja 1"),
      assign(3, "speaker-1", "Kõneleja 1")
    ];
    const names: Record<string, string> = { "speaker-3": "Mari", "speaker-4": "Jaan" };
    const carried = carryUserLabels(assignments, lines, (id) => names[id]);
    expect(carried.get("speaker-1")).toBe("Jaan");
  });

  it("splits one old speaker across the two new ones its lines went to", () => {
    const lines = [line(1, "speaker-3"), line(2, "speaker-3")];
    const assignments = [assign(1, "speaker-1", "Kõneleja 1"), assign(2, "speaker-2", "Kõneleja 2")];
    const carried = carryUserLabels(assignments, lines, () => "Mari");
    expect(carried.get("speaker-1")).toBe("Mari");
    expect(carried.get("speaker-2")).toBe("Mari");
  });

  it("ignores lines the pass did not cover", () => {
    const lines = [line(1, "speaker-3"), line(9, "speaker-3")];
    const assignments = [assign(1, "speaker-1", "Kõneleja 1")];
    const carried = carryUserLabels(assignments, lines, () => "Mari");
    expect(carried.size).toBe(1);
    expect(carried.get("speaker-1")).toBe("Mari");
  });

  it("returns nothing when no line carried a user name", () => {
    const lines = [line(1, "speaker-3")];
    const assignments = [assign(1, "speaker-1", "Kõneleja 1")];
    expect(carryUserLabels(assignments, lines, () => undefined).size).toBe(0);
  });
});
