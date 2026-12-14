// Shared HDBSCAN noise placement for production and regression baselines. Distant segments
// remain unplaced rather than inheriting an arbitrary cluster.

import { cosineSimilarity, normalizeVector } from "../../voice/math";
import { NOISE_FOLD_MIN_SIMILARITY } from "./constants";

export type FoldResult = {
  // One label per segment. Negative where nothing was near enough; the caller turns those
  // into the recording's unidentified speaker.
  labels: number[];
  // How many segments joined a cluster, and how many were left where they were. Reported
  // rather than derived, because "unplaced" is the number worth watching over time.
  folded: number;
  unplaced: number;
};

// Each unplaced segment joins the nearest cluster centroid, but only if it reaches
// `floor`. Centroids are weighted by committed seconds, the same weighting a stored print
// uses, so a cluster is represented by the speech it actually holds.
export function foldNoiseIntoClusters(
  labels: number[],
  vectors: Float32Array[],
  weights: number[],
  floor: number = NOISE_FOLD_MIN_SIMILARITY
): FoldResult {
  const out = [...labels];
  if (vectors.length === 0) {
    return { labels: out, folded: 0, unplaced: 0 };
  }
  const dimension = vectors[0].length;
  const sums = new Map<number, Float32Array>();
  for (let index = 0; index < out.length; index += 1) {
    const label = out[index];
    if (label < 0) {
      continue;
    }
    let sum = sums.get(label);
    if (!sum) {
      sum = new Float32Array(dimension);
      sums.set(label, sum);
    }
    const weight = Math.max(weights[index] ?? 0.5, 0.1);
    for (let d = 0; d < dimension; d += 1) {
      sum[d] += vectors[index][d] * weight;
    }
  }
  const keys = [...sums.keys()];
  // Nothing was placed at all, so there is nothing to fold towards. Every segment stays
  // unplaced rather than inventing a cluster out of the noise.
  if (keys.length === 0) {
    return { labels: out, folded: 0, unplaced: out.length };
  }
  const centroids = keys.map((key) => normalizeVector(sums.get(key)!.slice()));
  let folded = 0;
  let unplaced = 0;
  for (let index = 0; index < out.length; index += 1) {
    if (out[index] >= 0) {
      continue;
    }
    let best = 0;
    let bestSimilarity = -Infinity;
    for (let c = 0; c < centroids.length; c += 1) {
      const similarity = cosineSimilarity(vectors[index], centroids[c]);
      if (similarity > bestSimilarity) {
        bestSimilarity = similarity;
        best = c;
      }
    }
    if (bestSimilarity >= floor) {
      out[index] = keys[best];
      folded += 1;
    } else {
      unplaced += 1;
    }
  }
  return { labels: out, folded, unplaced };
}
