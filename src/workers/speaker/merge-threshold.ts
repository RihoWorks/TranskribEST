// Where to cut the pairwise-similarity distribution: the merge bar, derived per recording.
//
// Pure maths over a list of cosines, so it is testable on synthetic distributions - which
// is the only way to check the bimodality guard, since a real pool cannot be made unimodal
// on demand.

import {
  MERGE_SIM_BINS,
  MERGE_SIM_MAX,
  MERGE_SIM_MIN,
  MERGE_SIM_MIN_SAMPLES,
  MERGE_SIM_VALLEY_RATIO
} from "./constants";
import { cosineSimilarity, seededRandom } from "../../voice/math";

export type DerivedBar = { value: number; depth: number; clamped: boolean };

// Uniformly sample the full pair space. Neighbour-biased samples mostly compare adjacent
// same-speaker segments and mistake turn structure for voice separability. Two histogram
// modes permit a data-derived cut; one mode does not. See docs/TUNING.md.
export function samplePairSimilarities(segments: Array<{ embedding: Float32Array }>): number[] {
  const wanted = Math.min(4000, (segments.length * (segments.length - 1)) / 2);
  const random = seededRandom(0x5eed);
  const sims: number[] = [];
  while (sims.length < wanted) {
    const i = Math.floor(random() * segments.length);
    const j = Math.floor(random() * segments.length);
    if (i !== j) {
      sims.push(cosineSimilarity(segments[i].embedding, segments[j].embedding));
    }
  }
  return sims;
}

// Derive a per-run merge bar with Otsu's split over the full cosine range. Otsu always
// returns a split, so require a smoothed valley between two modes and clamp the result to the
// validated range. This lets the data move an existing decision boundary, not invent one.
function binIndexForSimilarity(sim: number): number {
  return Math.max(0, Math.min(MERGE_SIM_BINS - 1, Math.floor(((sim + 1) / 2) * MERGE_SIM_BINS)));
}

function similarityForBinEdge(bin: number): number {
  return -1 + (2 * (bin + 1)) / MERGE_SIM_BINS;
}

export function deriveMergeThreshold(sims: number[]): DerivedBar | undefined {
  if (sims.length < MERGE_SIM_MIN_SAMPLES) {
    return undefined;
  }
  const bins = new Array<number>(MERGE_SIM_BINS).fill(0);
  for (const sim of sims) {
    bins[binIndexForSimilarity(sim)] += 1;
  }
  const total = sims.length;
  let sumAll = 0;
  for (let i = 0; i < MERGE_SIM_BINS; i += 1) {
    sumAll += bins[i] * (i + 0.5);
  }

  let weightLow = 0;
  let sumLow = 0;
  let bestBin = -1;
  let bestBetween = -1;
  for (let i = 0; i < MERGE_SIM_BINS - 1; i += 1) {
    weightLow += bins[i];
    sumLow += bins[i] * (i + 0.5);
    const weightHigh = total - weightLow;
    if (weightLow === 0 || weightHigh === 0) {
      continue;
    }
    const meanLow = sumLow / weightLow;
    const meanHigh = (sumAll - sumLow) / weightHigh;
    const between = weightLow * weightHigh * (meanLow - meanHigh) * (meanLow - meanHigh);
    if (between > bestBetween) {
      bestBetween = between;
      bestBin = i;
    }
  }
  if (bestBin < 0) {
    return undefined;
  }

  // Is there actually a valley? Smooth, take the mode on each side of the split, and
  // measure the deepest point between them against the shorter mode.
  const smoothed = bins.map((_, i) => (bins[Math.max(0, i - 1)] + bins[i] + bins[Math.min(MERGE_SIM_BINS - 1, i + 1)]) / 3);
  let lowMode = 0;
  for (let i = 1; i <= bestBin; i += 1) {
    if (smoothed[i] > smoothed[lowMode]) {
      lowMode = i;
    }
  }
  let highMode = bestBin + 1;
  for (let i = bestBin + 2; i < MERGE_SIM_BINS; i += 1) {
    if (smoothed[i] > smoothed[highMode]) {
      highMode = i;
    }
  }
  let valley = Infinity;
  for (let i = lowMode; i <= highMode; i += 1) {
    valley = Math.min(valley, smoothed[i]);
  }
  const shorterMode = Math.min(smoothed[lowMode], smoothed[highMode]);
  if (shorterMode <= 0 || valley > MERGE_SIM_VALLEY_RATIO * shorterMode) {
    return undefined;
  }

  const raw = similarityForBinEdge(bestBin);
  const value = Math.min(MERGE_SIM_MAX, Math.max(MERGE_SIM_MIN, raw));
  return { value, depth: 1 - valley / shorterMode, clamped: value !== raw };
}
