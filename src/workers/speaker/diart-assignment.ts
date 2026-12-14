import { cosineSimilarity, normalizeVector } from "../../voice/math";
import { DIART_DELTA_NEW, DIART_MIN_UPDATE_SECONDS, DIART_RHO_UPDATE } from "./constants";
import type { DiartSpeaker } from "./types";

export type DiartAssignmentDecision = "open" | "update" | "assign";

export function clearDiartSpeakerNames(speakers: DiartSpeaker[]): void {
  for (const speaker of speakers) {
    speaker.name = undefined;
  }
}

type DiartAssignmentEvidence = {
  bestSimilarity: number;
  speakerCount: number;
  targetSpeakerCount: number;
  committedSec: number;
  embedSec: number;
  cleanRatio: number;
  blended: boolean;
};

export function decideDiartAssignment(evidence: DiartAssignmentEvidence): DiartAssignmentDecision {
  const trusted =
    !evidence.blended &&
    evidence.cleanRatio >= DIART_RHO_UPDATE &&
    evidence.embedSec >= DIART_MIN_UPDATE_SECONDS &&
    evidence.committedSec > 0;

  if (!trusted) {
    return "assign";
  }

  const canOpen = evidence.targetSpeakerCount <= 0 || evidence.speakerCount < evidence.targetSpeakerCount;
  return canOpen && 1 - evidence.bestSimilarity > DIART_DELTA_NEW ? "open" : "update";
}

// Folds `index` into its nearest live neighbour when their centroids agree to at least
// `minSimilarity`. A single odd embedding can open an id that the same voice then keeps
// feeding, because a fresh centroid tracks the current room better than an older average.
// The older id survives, so labels already shown keep their number.
export function mergeNearestDiartSpeaker(
  speakers: DiartSpeaker[],
  index: number,
  minSimilarity: number
): { kept: number; merged: number } | undefined {
  let nearest = -1;
  let nearestSim = -Infinity;
  for (let other = 0; other < speakers.length; other += 1) {
    if (other === index || speakers[other].mergedInto !== undefined) {
      continue;
    }
    const sim = cosineSimilarity(speakers[index].centroid, speakers[other].centroid);
    if (sim > nearestSim) {
      nearestSim = sim;
      nearest = other;
    }
  }
  if (nearest < 0 || nearestSim < minSimilarity) {
    return undefined;
  }

  const kept = Math.min(index, nearest);
  const merged = Math.max(index, nearest);
  const into = speakers[kept];
  const from = speakers[merged];
  for (let dim = 0; dim < into.sum.length; dim += 1) {
    into.sum[dim] += from.sum[dim];
  }
  into.weight += from.weight;
  into.centroid = normalizeVector(into.sum.slice());
  into.lastSeenMs = Math.max(into.lastSeenMs, from.lastSeenMs);
  into.members.push(...from.members);
  from.members = [];
  // One voice, so the speech pools and the name comes with it. Two DIFFERENT names on the
  // ids being joined is a contradiction neither side can win: the chip goes back to its
  // number and earns a name again from the pooled evidence.
  into.cleanSec += from.cleanSec;
  if (from.name && !into.name) {
    into.name = from.name;
  } else if (from.name && into.name && from.name !== into.name) {
    into.name = undefined;
  }
  from.mergedInto = kept;
  return { kept, merged };
}
