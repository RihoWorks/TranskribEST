// Conservative cleanup for pinned-count and online-label fallback paths. Move only segments
// that clearly fit another allowed cluster; never create or split clusters.
import { cosineSimilarity, normalizeVector } from "../../voice/math";

// Speech a target group must already hold before it may take a segment - a group too small
// to be a speaker is not evidence of anything.
const FINAL_CLEANUP_MIN_TARGET_SECONDS = 4;
const FINAL_CLEANUP_MIN_BEST_SIM = 0.66;
const FINAL_CLEANUP_MIN_MARGIN = 0.22;
const FINAL_CLEANUP_MAX_OWN_SIM = 0.48;
const FINAL_CLEANUP_MAX_PASSES = 2;

type SegmentForCleanup = {
  embedding: Float32Array;
  committedSec: number;
};

type CleanupGroup = {
  members: number[];
  sum: Float32Array;
  centroid: Float32Array;
  weight: number;
};

/**
 * Reassigns obvious outliers between the groups a final pass produced.
 *
 * **No cluster is ever emptied.** A label that would lose its last segment keeps it, whatever
 * the similarities say. That is what makes a pinned speaker count a promise rather than an
 * upper bound: k-means was told exactly how many speakers the user said there are, and this
 * pass is not entitled to answer with fewer.
 */
export function cleanupFinalAssignments(
  groupOf: number[],
  segments: SegmentForCleanup[],
  cannotLink: Set<string>
): number[] {
  if (segments.length < 3 || groupOf.length !== segments.length) {
    return groupOf;
  }
  const labels = [...groupOf];
  let movedTotal = 0;
  // Keep geometry fixed for order-independent decisions, but update membership after each
  // move to preserve non-empty clusters and cannot-link constraints.
  const live = new Map<number, Set<number>>();
  for (let index = 0; index < labels.length; index += 1) {
    const members = live.get(labels[index]);
    if (members) {
      members.add(index);
    } else {
      live.set(labels[index], new Set([index]));
    }
  }

  for (let pass = 0; pass < FINAL_CLEANUP_MAX_PASSES; pass += 1) {
    const groups = cleanupGroups(labels, segments);
    let moved = 0;

    for (let index = 0; index < segments.length; index += 1) {
      const currentLabel = labels[index];
      const current = groups.get(currentLabel);
      // `members.length` is the pass-start size and gates whether there is an own-centroid
      // to compare against at all; the live set gates emptying.
      if (!current || current.members.length < 2 || (live.get(currentLabel)?.size ?? 0) < 2) {
        continue;
      }
      const ownCentroid = centroidWithoutSegment(current, segments[index]);
      if (!ownCentroid) {
        continue;
      }
      const ownSim = cosineSimilarity(segments[index].embedding, ownCentroid);
      let bestLabel: number | undefined;
      let bestSim = -Infinity;

      for (const [label, group] of groups) {
        if (label === currentLabel || group.weight < FINAL_CLEANUP_MIN_TARGET_SECONDS) {
          continue;
        }
        // Live membership, not group.members: a segment that already moved into this group
        // earlier in the same pass is not in the snapshot, and a cannot-link partner of it
        // would otherwise be waved through to join it.
        if (segmentCannotJoinGroup(index, live.get(label), cannotLink)) {
          continue;
        }
        const sim = cosineSimilarity(segments[index].embedding, group.centroid);
        if (sim > bestSim) {
          bestSim = sim;
          bestLabel = label;
        }
      }

      if (
        bestLabel === undefined ||
        bestSim < FINAL_CLEANUP_MIN_BEST_SIM ||
        bestSim - ownSim < FINAL_CLEANUP_MIN_MARGIN ||
        ownSim > FINAL_CLEANUP_MAX_OWN_SIM
      ) {
        continue;
      }
      live.get(currentLabel)?.delete(index);
      const target = live.get(bestLabel);
      if (target) {
        target.add(index);
      } else {
        live.set(bestLabel, new Set([index]));
      }
      labels[index] = bestLabel;
      moved += 1;
    }

    movedTotal += moved;
    if (moved === 0) {
      break;
    }
  }

  if (movedTotal > 0) {
    console.debug(`[TranskribEST][diar] final cleanup reassigned ${movedTotal} clear outlier segment(s)`);
  }
  return labels;
}

function cleanupGroups(labels: number[], segments: SegmentForCleanup[]): Map<number, CleanupGroup> {
  const groups = new Map<number, CleanupGroup>();
  for (let index = 0; index < labels.length; index += 1) {
    const segment = segments[index];
    const weight = Math.max(segment.committedSec, 0.1);
    let group = groups.get(labels[index]);
    if (!group) {
      group = {
        members: [],
        sum: new Float32Array(segment.embedding.length),
        centroid: new Float32Array(segment.embedding.length),
        weight: 0
      };
      groups.set(labels[index], group);
    }
    group.members.push(index);
    group.weight += weight;
    for (let dim = 0; dim < group.sum.length; dim += 1) {
      group.sum[dim] += segment.embedding[dim] * weight;
    }
  }
  for (const group of groups.values()) {
    group.centroid = normalizeVector(group.sum.slice());
  }
  return groups;
}

// A segment must not be compared against a centroid it is itself inside - it would look
// closer to its own group than it is, and the closer it sits the more it flatters itself.
function centroidWithoutSegment(
  group: { members: number[]; sum: Float32Array; weight: number },
  segment: SegmentForCleanup
): Float32Array | undefined {
  const weight = Math.max(segment.committedSec, 0.1);
  const remainingWeight = group.weight - weight;
  if (remainingWeight <= 0.1) {
    return undefined;
  }
  const sum = group.sum.slice();
  for (let dim = 0; dim < sum.length; dim += 1) {
    sum[dim] -= segment.embedding[dim] * weight;
  }
  return normalizeVector(sum);
}

function segmentCannotJoinGroup(
  segmentIndex: number,
  members: Iterable<number> | undefined,
  cannotLink: Set<string>
): boolean {
  if (cannotLink.size === 0 || !members) {
    return false;
  }
  for (const member of members) {
    const key = segmentIndex < member ? `${segmentIndex}:${member}` : `${member}:${segmentIndex}`;
    if (cannotLink.has(key)) {
      return true;
    }
  }
  return false;
}
