import {
  CLUSTER_MERGE_SIM,
  MICRO_CLUSTER_MERGE_SIM,
  MICRO_CLUSTER_SECONDS,
  OFFLINE_MIN_SPEAKER_SECONDS,
  ONLINE_MICRO_PHANTOM_MERGE_SIM,
  ONLINE_PHANTOM_MAX_SECONDS,
  ONLINE_PHANTOM_MERGE_SIM,
  ONLINE_PHANTOM_TARGET_MIN_SECONDS,
  SMALL_CLUSTER_MERGE_SIM
} from "./constants";
import { cosineSimilarity, normalizeVector } from "../../voice/math";
import type { OfflineGroup } from "./types";

type SegmentForClustering = {
  embedding: Float32Array;
  committedSec: number;
};

type DiartAssignmentSegment = SegmentForClustering & {
  onlineSpeaker: number;
};

export function groupDiartAssignments(
  segments: DiartAssignmentSegment[],
  phantomMerge: boolean,
  cannotLink: Set<string>
): number[] {
  if (!phantomMerge) {
    return segments.map((segment) => segment.onlineSpeaker);
  }

  const bySpeaker = new Map<number, OfflineGroup>();
  for (let index = 0; index < segments.length; index += 1) {
    const segment = segments[index];
    const weight = Math.max(segment.committedSec, 0.1);
    let group = bySpeaker.get(segment.onlineSpeaker);
    if (!group) {
      group = { members: [], sum: new Float32Array(segment.embedding.length), centroid: new Float32Array(segment.embedding.length), weight: 0 };
      bySpeaker.set(segment.onlineSpeaker, group);
    }
    group.members.push(index);
    group.weight += weight;
    for (let dim = 0; dim < group.sum.length; dim += 1) {
      group.sum[dim] += segment.embedding[dim] * weight;
    }
  }

  const groups = [...bySpeaker.values()];
  for (const group of groups) {
    group.centroid = normalizeVector(group.sum.slice());
  }

  const merged = mergeOnlinePhantomGroups(groups, cannotLink);
  if (merged > 0) {
    console.debug(`[TranskribEST][diar] merged ${merged} DIART phantom speaker(s) on final relabel`);
  }

  return labelsFromGroups(groups, segments.length);
}

// This quadratic fallback reports progress so the offscreen watchdog can distinguish work
// from a stalled pass. It is intended only for bounded pools.
export function clusterSegmentsToGroups(
  segments: SegmentForClustering[],
  k: number,
  cannotLink: Set<string> = new Set(),
  mergeSim: number = CLUSTER_MERGE_SIM,
  onProgress?: (fraction: number) => void
): number[] {
  const n = segments.length;
  if (n === 0) {
    return [];
  }
  // The pair loop is the bulk of it, so it gets the bulk of the bar.
  const PAIR_SHARE = 0.7;

  const groups: OfflineGroup[] = segments.map((segment, index) => {
    const weight = Math.max(segment.committedSec, 0.1);
    const sum = new Float32Array(segment.embedding.length);
    for (let i = 0; i < sum.length; i += 1) {
      sum[i] = segment.embedding[i] * weight;
    }
    return { members: [index], sum, centroid: normalizeVector(sum.slice()), weight };
  });
  const target = k > 0 ? Math.min(k, n) : 0;

  const linkSum: number[][] = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  const blocked: boolean[][] = Array.from({ length: n }, () => new Array<boolean>(n).fill(false));
  for (let a = 0; a < n; a += 1) {
    // Rows, not pairs: the inner loop shortens as `a` grows, so row a costs (n - a). The
    // fraction is therefore quadratic in a, which is what makes the bar move evenly.
    if (onProgress && (a & 0x3f) === 0) {
      const done = a * n - (a * (a + 1)) / 2;
      onProgress((done / ((n * (n - 1)) / 2)) * PAIR_SHARE);
    }
    for (let b = a + 1; b < n; b += 1) {
      const sim = cosineSimilarity(segments[a].embedding, segments[b].embedding);
      linkSum[a][b] = sim;
      linkSum[b][a] = sim;
      if (cannotLink.has(`${a}:${b}`)) {
        blocked[a][b] = true;
        blocked[b][a] = true;
      }
    }
  }

  let blockedMerges = 0;
  let merges = 0;
  while (groups.length > 1) {
    // Merges, not groups remaining: the loop stops when nothing is close enough any more,
    // so it usually ends long before one group is left and a bar drawn against that would
    // crawl and then jump. The count is only a heartbeat - what the watchdog needs is
    // evidence of life, not an accurate estimate.
    merges += 1;
    if (onProgress && (merges & 0x0f) === 0) {
      onProgress(PAIR_SHARE + (1 - PAIR_SHARE) * Math.min(1, merges / n));
    }
    let bestA = -1;
    let bestB = -1;
    let bestSim = -Infinity;
    let blockedBest = -Infinity;

    for (let a = 0; a < groups.length; a += 1) {
      for (let b = a + 1; b < groups.length; b += 1) {
        const sim = linkSum[a][b] / (groups[a].members.length * groups[b].members.length);
        if (blocked[a][b]) {
          blockedBest = Math.max(blockedBest, sim);
          continue;
        }
        if (sim > bestSim) {
          bestSim = sim;
          bestA = a;
          bestB = b;
        }
      }
    }

    if (blockedBest > bestSim && blockedBest >= mergeSim) {
      blockedMerges += 1;
    }
    if (bestA < 0 || bestB < 0 || (target > 0 ? groups.length <= target : bestSim < mergeSim)) {
      break;
    }

    for (let c = 0; c < groups.length; c += 1) {
      if (c === bestA || c === bestB) {
        continue;
      }
      linkSum[bestA][c] += linkSum[bestB][c];
      linkSum[c][bestA] = linkSum[bestA][c];
    }
    for (let c = 0; c < groups.length; c += 1) {
      if (c === bestA || c === bestB) {
        continue;
      }
      if (blocked[bestB][c]) {
        blocked[bestA][c] = true;
        blocked[c][bestA] = true;
      }
    }
    linkSum.splice(bestB, 1);
    for (const row of linkSum) {
      row.splice(bestB, 1);
    }
    blocked.splice(bestB, 1);
    for (const row of blocked) {
      row.splice(bestB, 1);
    }

    mergeOfflineGroups(groups[bestA], groups[bestB]);
    groups.splice(bestB, 1);
  }

  if (target === 0) {
    absorbBriefSegmentGroups(groups);
  }

  if (cannotLink.size > 0) {
    console.debug(
      `[TranskribEST][diar] clustering: ${n} segments -> ${groups.length} speakers, ` +
        `${cannotLink.size} cannot-link pairs blocked ${blockedMerges} merge(s) that would otherwise have been taken`
    );
  }

  return labelsFromGroups(groups, n);
}

function labelsFromGroups(groups: OfflineGroup[], length: number): number[] {
  const labels = new Array<number>(length).fill(0);
  groups.forEach((group, groupIndex) => {
    for (const member of group.members) {
      labels[member] = groupIndex;
    }
  });
  return labels;
}

function mergeOnlinePhantomGroups(groups: OfflineGroup[], cannotLink: Set<string>): number {
  let merged = 0;
  let changed = true;
  while (changed && groups.length > 1) {
    changed = false;
    for (let sourceIndex = groups.length - 1; sourceIndex >= 0; sourceIndex -= 1) {
      const source = groups[sourceIndex];
      if (source.weight >= ONLINE_PHANTOM_MAX_SECONDS) {
        continue;
      }
      const requiredSim = source.weight < MICRO_CLUSTER_SECONDS ? ONLINE_MICRO_PHANTOM_MERGE_SIM : ONLINE_PHANTOM_MERGE_SIM;
      let bestIndex = -1;
      let bestSim = -Infinity;
      for (let targetIndex = 0; targetIndex < groups.length; targetIndex += 1) {
        if (targetIndex === sourceIndex) {
          continue;
        }
        const target = groups[targetIndex];
        if (target.weight < ONLINE_PHANTOM_TARGET_MIN_SECONDS || target.weight < source.weight) {
          continue;
        }
        if (groupsCannotLink(source, target, cannotLink)) {
          continue;
        }
        const sim = cosineSimilarity(source.centroid, target.centroid);
        if (sim > bestSim) {
          bestSim = sim;
          bestIndex = targetIndex;
        }
      }
      if (bestIndex < 0 || bestSim < requiredSim) {
        continue;
      }
      mergeOfflineGroups(groups[bestIndex], source);
      groups.splice(sourceIndex, 1);
      merged += 1;
      changed = true;
    }
  }
  return merged;
}

function absorbBriefSegmentGroups(groups: OfflineGroup[]) {
  let merged = true;
  let absorbed = 0;
  while (merged && groups.length > 1) {
    merged = false;
    for (let sourceIndex = groups.length - 1; sourceIndex >= 0; sourceIndex -= 1) {
      if (groups[sourceIndex].weight >= OFFLINE_MIN_SPEAKER_SECONDS) {
        continue;
      }
      const source = groups[sourceIndex];
      const requiredSim = source.weight < MICRO_CLUSTER_SECONDS ? MICRO_CLUSTER_MERGE_SIM : SMALL_CLUSTER_MERGE_SIM;
      let bestIndex = -1;
      let bestSim = -Infinity;
      const strongestWeight = groups.reduce((max, group) => Math.max(max, group.weight), 0);
      for (let targetIndex = 0; targetIndex < groups.length; targetIndex += 1) {
        if (targetIndex === sourceIndex) {
          continue;
        }
        const target = groups[targetIndex];
        const targetIsEstablished = target.weight >= OFFLINE_MIN_SPEAKER_SECONDS || target.weight >= strongestWeight;
        if (!targetIsEstablished || target.weight < source.weight) {
          continue;
        }
        const sim = cosineSimilarity(source.centroid, target.centroid);
        if (sim > bestSim) {
          bestSim = sim;
          bestIndex = targetIndex;
        }
      }
      if (bestIndex < 0 || bestSim < requiredSim) {
        continue;
      }
      mergeOfflineGroups(groups[bestIndex], source);
      groups.splice(sourceIndex, 1);
      absorbed += 1;
      merged = true;
    }
  }
  if (absorbed > 0) {
    console.debug(`[TranskribEST][diar] absorbed ${absorbed} brief speaker cluster(s)`);
  }
}

function groupsCannotLink(a: OfflineGroup, b: OfflineGroup, cannotLink: Set<string>): boolean {
  if (cannotLink.size === 0) {
    return false;
  }
  for (const left of a.members) {
    for (const right of b.members) {
      const key = left < right ? `${left}:${right}` : `${right}:${left}`;
      if (cannotLink.has(key)) {
        return true;
      }
    }
  }
  return false;
}

function mergeOfflineGroups(target: OfflineGroup, source: OfflineGroup) {
  for (let index = 0; index < target.sum.length; index += 1) {
    target.sum[index] += source.sum[index];
  }
  target.centroid = normalizeVector(target.sum.slice());
  target.members = target.members.concat(source.members);
  target.weight += source.weight;
}
