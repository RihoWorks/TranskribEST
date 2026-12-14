// Pure Stop-time clustering decisions, separated from the stateful worker so branch choice,
// diagnostics and noise handling can be tested directly.

import { HDBSCAN_MAX_NOISE_FRACTION, HDBSCAN_MIN_POOL_SEGMENTS } from "./constants";
import { foldNoiseIntoClusters } from "./noise-fold";
import type { DiarizationDiagnostics } from "../../types/messages/speaker";

// Which clusterer a pool of this size gets. The bar is currently 0, so every pool goes to
// hdbscan: size did not predict which short pools HDBSCAN handles well. See
// HDBSCAN_MIN_POOL_SEGMENTS. `bar` is a parameter so the boundary itself is testable while
// the shipped value disables it.
export function chooseClusterer(segmentCount: number, bar: number = HDBSCAN_MIN_POOL_SEGMENTS): "linkage" | "hdbscan" {
  return segmentCount < bar ? "linkage" : "hdbscan";
}

// Whether a pool HDBSCAN left mostly unplaced should be asked if it is one voice. Not
// when the split guard fired: it kept two children only because each held 30 s of speech
// and their voices differed, which already answers "no" - and keeping a split is itself
// what leaves the parent's points as noise, so without this the guard could push a pool
// over the gate and into the one-speaker collapse it exists to prevent.
export function asksWhetherOneVoice(result: { noiseCount: number; splitsKept?: number }, segmentCount: number): boolean {
  if ((result.splitsKept ?? 0) > 0) {
    return false;
  }
  return result.noiseCount / Math.max(1, segmentCount) > HDBSCAN_MAX_NOISE_FRACTION;
}

// What the export says produced these labels. Read when an old export has to be explained,
// so the four cases have to stay distinguishable.
export function clusteringPath(input: {
  clusterer: "linkage" | "hdbscan";
  soloRescue: boolean;
  projected: boolean;
}): DiarizationDiagnostics["path"] {
  if (input.clusterer === "linkage") {
    return "short-pool-linkage";
  }
  if (input.soloRescue) {
    return "hdbscan-solo-rescue";
  }
  return input.projected ? "hdbscan-pca" : "hdbscan";
}

export type FoldedLabels = {
  labels: number[];
  blendsDemoted: number;
  foldedIn: number;
  leftUnplaced: number;
};

// Remove blends before folding unplaced segments into nearby clusters. Blends may join a
// speaker but cannot form or pull a centroid. Skip both steps for a rescued one-voice pool.
// Folding still runs after blend demotion when the clusterer itself produced no noise.
export function demoteBlendsAndFold(input: {
  labels: number[];
  vectors: Float32Array[];
  committedSec: number[];
  blended: boolean[];
  noiseCount: number;
  soloRescue: boolean;
}): FoldedLabels {
  const labels = [...input.labels];
  if (input.soloRescue) {
    return { labels, blendsDemoted: 0, foldedIn: 0, leftUnplaced: 0 };
  }
  let blendsDemoted = 0;
  for (let index = 0; index < labels.length; index += 1) {
    if (labels[index] >= 0 && input.blended[index]) {
      labels[index] = -1;
      blendsDemoted += 1;
    }
  }
  if (input.noiseCount === 0 && blendsDemoted === 0) {
    return { labels, blendsDemoted, foldedIn: 0, leftUnplaced: 0 };
  }
  const fold = foldNoiseIntoClusters(labels, input.vectors, input.committedSec);
  return { labels: fold.labels, blendsDemoted, foldedIn: fold.folded, leftUnplaced: fold.unplaced };
}
