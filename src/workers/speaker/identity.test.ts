import { describe, expect, it } from "vitest";
import { identifyClusters, nameRollingSpeaker, resolveRivalClaims, type LearnProposal } from "./identity";

// Resolve multiple clusters claiming one identity. Fixtures sit well beyond thresholds so
// tests assert policy rather than current tuning values.

const dim = 8;

// A unit vector pointing mostly along `axis`, pulled `spread` towards a second axis. Two
// vectors built with the same axis and nearby spreads are close; different axes are far.
function voice(axis: number, spread = 0): Float32Array {
  const v = new Float32Array(dim);
  v[axis] = 1;
  v[(axis + 1) % dim] = spread;
  const norm = Math.hypot(...v);
  return v.map((x) => x / norm) as Float32Array;
}

function proposal(centroid: Float32Array, similarity: number, seconds = 30): LearnProposal {
  return {
    group: 0,
    key: "person-1",
    name: "Person One",
    print: { centroid, seconds, coherence: 0.9 },
    agreement: 0.9,
    centroid,
    similarity
  };
}

describe("resolveRivalClaims", () => {
  it("learns from one voice the diarizer split in two", () => {
    // Two clusters that look far more like each other than like the stored voice: the
    // signature of one speaker cut up by conditions both halves share.
    const a = { ...proposal(voice(0, 0.05), 0.4), group: 1, print: { centroid: voice(0, 0.05), seconds: 20, coherence: 0.9 } };
    const b = { ...proposal(voice(0, 0.1), 0.42), group: 2, print: { centroid: voice(0, 0.1), seconds: 120, coherence: 0.9 } };
    const chosen = resolveRivalClaims([a, b]);
    expect(chosen).toBeDefined();
    // The fullest piece, by clean seconds - not the marginally better score. The two that
    // raised this question in the first place were separated in the third decimal.
    expect(chosen?.group).toBe(2);
  });

  it("refuses when the claimants do not resemble each other", () => {
    // Two genuinely different voices that both landed on one stored person. At least one
    // match is wrong and there is no way to tell which.
    const a = { ...proposal(voice(0), 0.5), group: 1 };
    const b = { ...proposal(voice(4), 0.5), group: 2 };
    expect(resolveRivalClaims([a, b])).toBeUndefined();
  });

  it("refuses when the claimants are no closer to each other than to the stored voice", () => {
    // Near-identical clusters, but the stored voice is nearer still than they are to each
    // other - so their resemblance says nothing, and the relative test is what catches it.
    const a = { ...proposal(voice(0, 0.3), 0.999), group: 1 };
    const b = { ...proposal(voice(0, 0.35), 0.999), group: 2 };
    expect(resolveRivalClaims([a, b])).toBeUndefined();
  });

  it("is not carried by a majority: one stranger among two halves still refuses", () => {
    // The weakest PAIR decides, not the average. Two halves of one speaker agreeing with
    // each other must not vouch for a third cluster that resembles neither.
    const a = { ...proposal(voice(0, 0.05), 0.4), group: 1 };
    const b = { ...proposal(voice(0, 0.1), 0.4), group: 2 };
    const stranger = { ...proposal(voice(4), 0.4), group: 3 };
    expect(resolveRivalClaims([a, b, stranger])).toBeUndefined();
  });

  it("returns nothing when the split is real but no piece is clean enough to learn from", () => {
    // A print of `undefined` means the cluster held too little clean single-voice speech.
    // Recognising the split is not the same as having something worth storing.
    const a = { ...proposal(voice(0, 0.05), 0.4), group: 1, print: undefined };
    const b = { ...proposal(voice(0, 0.1), 0.4), group: 2, print: undefined };
    expect(resolveRivalClaims([a, b])).toBeUndefined();
  });
});

// Near matches produce a suggestion for confirmation, never an automatic name.
describe("identifyClusters suggestions", () => {
  // One cluster, built from `count` copies of `centroid` so the cluster centroid IS that
  // vector and the cosine against a stored voice is exactly what the test intends.
  function poolOf(centroid: Float32Array, count = 40) {
    const segments = Array.from({ length: count }, () => ({ embedding: centroid, committedSec: 1 }));
    const startMs = Array.from({ length: count }, (_, i) => i * 1000);
    return { segments, groupOf: segments.map(() => 0), groups: [0], startMs };
  }

  // Cosine between voice(0) and voice(0, spread) is 1/sqrt(1+spread^2), so the spread picks
  // the similarity: 0.6 -> 0.857, 0.9 -> 0.743, 1.5 -> 0.555.
  const stored = (name: string) => [
    { id: "p1", name, centroid: voice(0), seconds: 120, lastHeardAt: 0 }
  ];

  it("suggests a name it will not apply, for a cluster just under the bar", () => {
    const { segments, groupOf, groups, startMs } = poolOf(voice(0, 0.9));
    const match = identifyClusters(segments, groupOf, groups, startMs, {
      known: stored("Ants Rebane")
    }).matches.get(0);
    expect(match?.name).toBeUndefined();
    expect(match?.suggestedName).toBe("Ants Rebane");
  });

  it("names a cluster over the bar, and does not also suggest", () => {
    const { segments, groupOf, groups, startMs } = poolOf(voice(0, 0.6));
    const match = identifyClusters(segments, groupOf, groups, startMs, {
      known: stored("Ants Rebane")
    }).matches.get(0);
    expect(match?.name).toBe("Ants Rebane");
    expect(match?.suggestedName).toBeUndefined();
  });

  it("says nothing about a cluster that is nowhere near", () => {
    const { segments, groupOf, groups, startMs } = poolOf(voice(0, 1.5));
    const match = identifyClusters(segments, groupOf, groups, startMs, {
      known: stored("Ants Rebane")
    }).matches.get(0);
    expect(match?.name).toBeUndefined();
    expect(match?.suggestedName).toBeUndefined();
  });

  // A blended segment may be folded into a cluster for labeling but must not enter its print.
  it("leaves a blended segment out of what gets stored", () => {
    const { segments, groupOf, groups, startMs } = poolOf(voice(0), 40);
    const blended = segments.map((segment, index) => ({ ...segment, blended: index >= 30 }));
    const clean = identifyClusters(segments, groupOf, groups, startMs, { known: [] }).known;
    const withBlend = identifyClusters(blended, groupOf, groups, startMs, { known: [] }).known;
    expect(clean).toHaveLength(1);
    expect(withBlend).toHaveLength(1);
    // Ten of the forty seconds were two people talking at once, so the print rests on
    // thirty. The cluster itself is unchanged - only what it is allowed to teach.
    expect(clean[0].seconds).toBeCloseTo(40, 5);
    expect(withBlend[0].seconds).toBeCloseTo(30, 5);
  });

  // The rolling path applies the naming bar and the coherence bar, and nothing else: no
  // suggestion, no storing, no offer. What it may put on a chip mid-capture is the question.
  describe("nameRollingSpeaker", () => {
    const members = (count: number) => Array.from({ length: count }, (_, i) => i);

    it("names an online id whose centroid is over the bar", () => {
      const { segments } = poolOf(voice(0, 0.6));
      expect(nameRollingSpeaker(segments, members(segments.length), stored("Ants Rebane"))?.name).toBe("Ants Rebane");
    });

    it("stays silent below the bar, where the final pass would only suggest", () => {
      // The same cluster the Stop pass offers as a question. A chip cannot ask one.
      const { segments } = poolOf(voice(0, 0.9));
      expect(nameRollingSpeaker(segments, members(segments.length), stored("Ants Rebane"))).toBeUndefined();
    });

    it("refuses an id that holds two voices, however well one of them matches", () => {
      // Half the segments are the stored voice, half a stranger. The centroid may still
      // clear the naming bar; naming it would put one name on both people's lines.
      const match = Array.from({ length: 20 }, () => ({ embedding: voice(0), committedSec: 1 }));
      const stranger = Array.from({ length: 20 }, () => ({ embedding: voice(4), committedSec: 1 }));
      const segments = [...match, ...stranger];
      expect(nameRollingSpeaker(segments, members(segments.length), stored("Ants Rebane"))).toBeUndefined();
    });

    it("has no name to show for a voice stored without one", () => {
      const { segments } = poolOf(voice(0, 0.6));
      const unnamed = [{ id: "p1", centroid: voice(0), seconds: 120, lastHeardAt: 0 }];
      expect(nameRollingSpeaker(segments, members(segments.length), unnamed)).toBeUndefined();
    });

    it("has nothing to say with an empty store", () => {
      const { segments } = poolOf(voice(0));
      expect(nameRollingSpeaker(segments, members(segments.length), [])).toBeUndefined();
    });
  });

  it("has nothing to suggest when the near voice has no name", () => {
    // An unnamed profile is one the user has never confirmed exists. There is no sentence
    // the panel could put it in.
    const { segments, groupOf, groups, startMs } = poolOf(voice(0, 0.9));
    const match = identifyClusters(segments, groupOf, groups, startMs, {
      known: [{ id: "p1", centroid: voice(0), seconds: 120, lastHeardAt: 0 }]
    }).matches.get(0);
    expect(match?.suggestedName).toBeUndefined();
  });
});
