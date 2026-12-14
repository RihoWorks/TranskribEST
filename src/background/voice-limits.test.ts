import { describe, expect, it } from "vitest";
import { MAX_PRINTS_PER_VOICE, VOICE_STORE_WARN_ABOVE, trimPrintsPerVoice, trimToVoiceLimit } from "./voice-limits";
import { GALLERY_MAX_PRINTS } from "../voice/constants";
import type { StoredSpeakerProfile } from "../types/messages/speaker";

// Cover independent per-person print and total-person limits. Fixture centroids differ so
// diversity-aware trimming cannot accidentally pass as simple recency trimming.

// A unit vector pointing mostly along `axis`, pulled `spread` towards the next one. Same
// shape as the gallery's own tests, so a case can be read across both files.
function voice(axis: number, spread = 0): number[] {
  const v = [0, 0, 0, 0, 0, 0, 0, 0];
  v[axis] = 1;
  v[(axis + 1) % v.length] = spread;
  const norm = Math.hypot(...v);
  return v.map((x) => x / norm);
}

let counter = 0;
function print(over: Partial<StoredSpeakerProfile> = {}): StoredSpeakerProfile {
  counter += 1;
  return {
    id: `p${counter}`,
    // Distinct by default. An identical centroid is a legitimate fixture only for the
    // degenerate case, and it must be asked for rather than inherited.
    centroid: voice(counter % 8, (counter % 5) / 10),
    seconds: 30,
    lastHeardAt: 1_000_000 + counter,
    ...over
  } as StoredSpeakerProfile;
}

// Everything under one identity is one person, whatever the ids say.
function person(name: string, prints: number, from = 0): StoredSpeakerProfile[] {
  const identity = `id-${name}`;
  return Array.from({ length: prints }, (_, i) =>
    print({ name, identity, lastHeardAt: from + i, seconds: 10 + i })
  );
}

describe("trimPrintsPerVoice", () => {
  it("keeps every print when nobody is over the cap", () => {
    const store = [...person("A", 2), ...person("B", 3)];
    expect(trimPrintsPerVoice(store)).toHaveLength(store.length);
  });

  it("caps each person independently, not the store as a whole", () => {
    const store = [...person("A", MAX_PRINTS_PER_VOICE + 3), ...person("B", 2)];
    const kept = trimPrintsPerVoice(store);
    const byName = (name: string) => kept.filter((p) => p.name === name);
    expect(byName("A")).toHaveLength(MAX_PRINTS_PER_VOICE);
    // B is untouched: one person going over must not cost anybody else a print.
    expect(byName("B")).toHaveLength(2);
  });

  it("falls back to dropping the oldest when every print is alike", () => {
    // Identical centroids on purpose: with nothing to choose between them, recency is the
    // only signal left and the newest survive.
    const store = person("A", MAX_PRINTS_PER_VOICE + 2, 100).map((p) => ({ ...p, centroid: voice(0) }));
    const kept = trimPrintsPerVoice(store).map((p) => p.lastHeardAt);
    expect(kept).toHaveLength(MAX_PRINTS_PER_VOICE);
    expect(kept).not.toContain(Math.min(...store.map((p) => p.lastHeardAt)));
  });

  it("keeps the old print covering a second room over a newer copy", () => {
    // The case the worker's prunePrints exists for, asked of the background. Copies are
    // newest; the print covering something else is the oldest. Recency would drop exactly
    // the one worth keeping, and did until 2026-08-22.
    const identity = "id-A";
    const copies = Array.from({ length: MAX_PRINTS_PER_VOICE }, (_, i) =>
      print({ name: "A", identity, centroid: voice(0, i / 100), lastHeardAt: 500 + i })
    );
    const different = print({ name: "A", identity, centroid: voice(4), lastHeardAt: 1 });
    const kept = trimPrintsPerVoice([...copies, different]).map((p) => p.id);
    expect(kept).toHaveLength(MAX_PRINTS_PER_VOICE);
    expect(kept).toContain(different.id);
  });

  it("uses the same per-person cap as the worker", () => {
    // Not a tautology as long as this reads the worker's constant: the two were separate
    // numbers, and one of them was raised alone.
    expect(MAX_PRINTS_PER_VOICE).toBe(GALLERY_MAX_PRINTS);
  });

  it("treats a profile with no identity as a person of its own", () => {
    // The first print of a new voice has no identity key yet - it IS the key. Grouping
    // those together would make every unlinked voice look like one enormous person.
    const loners = Array.from({ length: MAX_PRINTS_PER_VOICE + 4 }, () => print({ identity: undefined }));
    expect(trimPrintsPerVoice(loners)).toHaveLength(loners.length);
  });
});

describe("trimToVoiceLimit", () => {
  it("counts PEOPLE, not prints", () => {
    // A store with few people and many prints each has not reached the person limit.
    const people = Math.ceil(VOICE_STORE_WARN_ABOVE / MAX_PRINTS_PER_VOICE) + 1;
    const crowded = Array.from({ length: people }, (_, i) => person(`P${i}`, MAX_PRINTS_PER_VOICE)).flat();
    expect(people).toBeLessThan(VOICE_STORE_WARN_ABOVE);
    expect(crowded.length).toBeGreaterThan(VOICE_STORE_WARN_ABOVE);
    expect(trimToVoiceLimit(crowded)).toHaveLength(crowded.length);
  });

  it("keeps every named person, however many there are", () => {
    // Reaching the person cap refuses new identities rather than evicting named work.
    const many = Array.from({ length: VOICE_STORE_WARN_ABOVE + 5 }, (_, i) => person(`P${i}`, 2, i * 10)).flat();
    const kept = trimToVoiceLimit(many);
    expect(kept).toHaveLength(many.length);
    expect(new Set(kept.map((p) => p.identity ?? p.id)).size).toBe(VOICE_STORE_WARN_ABOVE + 5);
  });

  it("keeps the oldest person as readily as the newest", () => {
    const many = Array.from({ length: VOICE_STORE_WARN_ABOVE + 3 }, (_, i) => person(`P${i}`, 1, i * 10)).flat();
    const kept = trimToVoiceLimit(many);
    expect(kept.some((p) => p.name === "P0")).toBe(true);
    expect(kept.some((p) => p.name === `P${VOICE_STORE_WARN_ABOVE + 2}`)).toBe(true);
  });

  it("still removes an identity with no name on it", () => {
    // Unreachable in the panel and never matched: only ever the residue of an older build,
    // and the one thing left that this may drop.
    const named = person("A", 2);
    const orphan = [print({ identity: "id-orphan", name: undefined }), print({ identity: "id-orphan", name: undefined })];
    const kept = trimToVoiceLimit([...named, ...orphan]);
    expect(kept).toHaveLength(2);
    expect(kept.every((p) => p.name === "A")).toBe(true);
  });
});
