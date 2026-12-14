import { describe, expect, it } from "vitest";

import { asksWhetherOneVoice, chooseClusterer, clusteringPath, demoteBlendsAndFold } from "./pool-clustering";
import { HDBSCAN_MAX_NOISE_FRACTION, HDBSCAN_MIN_POOL_SEGMENTS } from "./constants";

const unit = (...values: number[]) => {
  const vector = Float32Array.from(values);
  const length = Math.hypot(...values);
  return vector.map((value) => value / length);
};

describe("chooseClusterer", () => {
  it("sends an ordinary pool to hdbscan", () => {
    expect(chooseClusterer(2_866)).toBe("hdbscan");
  });

  // The bar is 0, so nothing is routed away from hdbscan; the linkage path stays for the
  // day a pool needs it again. A capture of 218 segments measured better on hdbscan than
  // on linkage - see docs/TUNING.md.
  it("leaves the shortest pools on hdbscan while the bar is off", () => {
    expect(HDBSCAN_MIN_POOL_SEGMENTS).toBe(0);
    expect(chooseClusterer(1)).toBe("hdbscan");
    expect(chooseClusterer(218)).toBe("hdbscan");
    expect(chooseClusterer(483)).toBe("hdbscan");
  });

  // The boundary itself, because the constant is the whole decision and an off-by-one here
  // would only show as one four-minute recording clustering differently.
  it("switches exactly at a bar that is set", () => {
    const bar = 600;
    expect(chooseClusterer(bar - 1, bar)).toBe("linkage");
    expect(chooseClusterer(bar, bar)).toBe("hdbscan");
  });
});

describe("asksWhetherOneVoice", () => {
  const over = Math.ceil(HDBSCAN_MAX_NOISE_FRACTION * 1000) + 10;

  it("asks when too much of the pool is unplaced", () => {
    expect(asksWhetherOneVoice({ noiseCount: over }, 1000)).toBe(true);
    expect(asksWhetherOneVoice({ noiseCount: over, splitsKept: 0 }, 1000)).toBe(true);
  });

  it("does not ask below the gate", () => {
    expect(asksWhetherOneVoice({ noiseCount: Math.floor(HDBSCAN_MAX_NOISE_FRACTION * 1000) }, 1000)).toBe(false);
  });

  // A 2.8-hour podcast went from 0.2% to 41% noise when the guard kept its two hosts apart.
  it("never asks once the split guard has found two voices", () => {
    expect(asksWhetherOneVoice({ noiseCount: 410, splitsKept: 1 }, 1000)).toBe(false);
    expect(asksWhetherOneVoice({ noiseCount: 1000, splitsKept: 2 }, 1000)).toBe(false);
  });
});

describe("clusteringPath", () => {
  it("names the short-pool route, whatever else is true of the run", () => {
    expect(clusteringPath({ clusterer: "linkage", soloRescue: false, projected: false })).toBe("short-pool-linkage");
    expect(clusteringPath({ clusterer: "linkage", soloRescue: true, projected: true })).toBe("short-pool-linkage");
  });

  it("names the solo rescue over the plain paths", () => {
    expect(clusteringPath({ clusterer: "hdbscan", soloRescue: true, projected: false })).toBe("hdbscan-solo-rescue");
    expect(clusteringPath({ clusterer: "hdbscan", soloRescue: true, projected: true })).toBe("hdbscan-solo-rescue");
  });

  it("distinguishes a projected run from a full-width one", () => {
    expect(clusteringPath({ clusterer: "hdbscan", soloRescue: false, projected: true })).toBe("hdbscan-pca");
    expect(clusteringPath({ clusterer: "hdbscan", soloRescue: false, projected: false })).toBe("hdbscan");
  });
});

describe("demoteBlendsAndFold", () => {
  // Two clusters far apart, and a blend sitting inside the first one.
  const vectors = [unit(1, 0), unit(1, 0.02), unit(0, 1), unit(0.02, 1), unit(1, 0.01)];
  const committedSec = [1, 1, 1, 1, 1];
  const base = { vectors, committedSec, blended: [false, false, false, false, false], noiseCount: 0, soloRescue: false };

  it("leaves a clean pool alone and does not fold what has nothing to fold", () => {
    const result = demoteBlendsAndFold({ ...base, labels: [0, 0, 1, 1, 0] });

    expect(result.labels).toEqual([0, 0, 1, 1, 0]);
    expect(result.blendsDemoted).toBe(0);
    expect(result.foldedIn).toBe(0);
  });

  // The case the short-pool route creates and the old branch could not reach: linkage places
  // every segment, so noiseCount is 0, and without the demotion counting as a reason to fold,
  // the blend would stay at -1 and become an unidentified speaker of its own.
  it("folds a demoted blend back even when the clusterer left no noise", () => {
    const result = demoteBlendsAndFold({
      ...base,
      labels: [0, 0, 1, 1, 0],
      blended: [false, false, false, false, true],
      noiseCount: 0
    });

    expect(result.blendsDemoted).toBe(1);
    expect(result.foldedIn).toBe(1);
    expect(result.labels[4]).toBe(0);
  });

  it("does not let a blend be a speaker in its own right", () => {
    const apart = [unit(1, 0), unit(1, 0.02), unit(0, 1), unit(0.02, 1), unit(1, 1)];
    const result = demoteBlendsAndFold({
      ...base,
      vectors: apart,
      labels: [0, 0, 1, 1, 2],
      blended: [false, false, false, false, true],
      noiseCount: 0
    });

    expect(result.blendsDemoted).toBe(1);
    expect(result.labels).not.toContain(2);
  });

  it("touches nothing when the pool was rescued as one voice", () => {
    const result = demoteBlendsAndFold({
      ...base,
      labels: [0, 0, 0, 0, 0],
      blended: [false, false, false, false, true],
      noiseCount: 900,
      soloRescue: true
    });

    expect(result.labels).toEqual([0, 0, 0, 0, 0]);
    expect(result.blendsDemoted).toBe(0);
    expect(result.foldedIn).toBe(0);
  });

  it("does not write back into the labels it was given", () => {
    const labels = [0, 0, 1, 1, 0];
    demoteBlendsAndFold({ ...base, labels, blended: [false, false, false, false, true] });

    expect(labels).toEqual([0, 0, 1, 1, 0]);
  });
});
