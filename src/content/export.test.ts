import { describe, expect, it } from "vitest";
import { fileTitle, jsonLine, jsonMarks, lineTxt, paragraphTxt } from "./export";

describe("paragraphTxt", () => {
  it("writes one block per paragraph under its first line's time and speaker", () => {
    const lines = [
      { ts: "00:01", text: "Tere.", speakerLabel: "Mari" },
      { ts: "00:03", text: "Täna räägime ilmast.", speakerLabel: "Mari" },
      { ts: "00:07", text: "Aitäh.", speakerLabel: "Jaan" }
    ];
    expect(paragraphTxt(lines, [true, false, true])).toBe("[00:01] Mari: Tere. Täna räägime ilmast.\n\n[00:07] Jaan: Aitäh.");
  });

  it("keeps a source marker in front of the paragraph it opens", () => {
    const lines = [
      { ts: "00:01", text: "Üks.", speakerLabel: "Mari" },
      { ts: "00:00", text: "Kaks.", speakerLabel: "Mari", marker: "Uus allikas" }
    ];
    expect(paragraphTxt(lines, [true, true])).toBe("[00:01] Mari: Üks.\n\n\n--- Uus allikas ---\n[00:00] Mari: Kaks.");
  });
});

describe("marks", () => {
  const lines = [
    { ts: "00:01", text: "Tere.", speakerLabel: "Mari", mark: { note: "nimi õige?" } },
    { ts: "00:03", text: "Täna räägime ilmast.", speakerLabel: "Mari", mark: {} },
    { ts: "00:07", text: "Aitäh.", speakerLabel: "Jaan" }
  ];

  it("writes each mark under its line", () => {
    expect(lineTxt(lines)).toBe(
      "[00:01] Mari: Tere.\n[⚑ 00:01] nimi õige?\n[00:03] Mari: Täna räägime ilmast.\n[⚑ 00:03]\n[00:07] Jaan: Aitäh."
    );
  });

  it("writes a paragraph's marks under the whole paragraph", () => {
    expect(paragraphTxt(lines, [true, false, true])).toBe(
      "[00:01] Mari: Tere. Täna räägime ilmast.\n[⚑ 00:01] nimi õige?\n[⚑ 00:03]\n\n[00:07] Jaan: Aitäh."
    );
  });

  it("lists marks for JSON by line index, and adds nothing when none are set", () => {
    expect(jsonMarks(lines)).toEqual({
      marks: [
        { line: 0, start: "00:01", speaker: "Mari", note: "nimi õige?" },
        { line: 1, start: "00:03", speaker: "Mari" }
      ]
    });
    expect(jsonMarks([lines[2]])).toEqual({});
  });
});

describe("jsonLine", () => {
  it("says how far into a standstill a line was said, and nothing for one said while playing", () => {
    expect(jsonLine({ ts: "02:30 +11 s", text: "Pausi ajal.", atMs: 150_000, pausedMs: 11_000, speakerLabel: "Mikrofon" })).toEqual({
      start: "02:30 +11 s",
      startMs: 150_000,
      pausedMs: 11_000,
      speaker: "Mikrofon",
      text: "Pausi ajal."
    });
    expect(jsonLine({ ts: "02:19", text: "Video räägib.", atMs: 139_000, speakerLabel: "Kõneleja 1" })).not.toHaveProperty("pausedMs");
  });
});

describe("fileTitle", () => {
  it("folds Estonian letters to ASCII", () => {
    expect(fileTitle("Õhtune jäätis ja šokolaad, Žürii ÜLE")).toBe("ohtune-jaatis-ja-sokolaad-zurii-ule");
  });

  it("drops the site name and YouTube's notification count", () => {
    expect(fileTitle("(3) Algorütm: tehisaru - YouTube")).toBe("algorutm-tehisaru");
    expect(fileTitle("Päevakaja | ERR arhiiv")).toBe("paevakaja");
  });

  it("keeps a dash that belongs to the title", () => {
    expect(fileTitle("Intervjuu - Mari Maasikas")).toBe("intervjuu-mari-maasikas");
  });

  it("cuts a long title at a word", () => {
    const slug = fileTitle("Kultuuriajaloolane räägib Tallinna vanalinna majade ajaloost ja inimestest");
    expect(slug).toBe("kultuuriajaloolane-raagib-tallinna");
    expect(slug.length).toBeLessThanOrEqual(40);
  });

  it("cuts a single overlong word at the limit", () => {
    expect(fileTitle("a".repeat(60))).toBe("a".repeat(40));
  });

  it("is empty when nothing usable is left", () => {
    expect(fileTitle(undefined)).toBe("");
    expect(fileTitle("   ")).toBe("");
    expect(fileTitle("YouTube")).toBe("youtube");
    expect(fileTitle("«» — !?")).toBe("");
  });
});
