import type { SpeakerAssignment } from "../../types/messages/common";
import { cosineSimilarity, displayConfidence, normalizeVector } from "../../voice/math";
import {
  CLUSTER_MERGE_SIM,
  OPENING_DOMINANT_MIN_MEMBERS,
  OPENING_FOLD_MIN_SIM,
  SMALL_CLUSTER_MERGE_SIM
} from "./constants";

export type LegacyEmbedding = { seq: number; embedding: Float32Array };

type Group = {
  members: number[];
  sum: Float32Array;
  centroid: Float32Array;
};

// Used only when the pyannote-derived Stop pass has no result. It sees the whole
// recording, but lacks the overlap constraints and density information of the primary path.
export function clusterLegacyEmbeddings(
  items: LegacyEmbedding[],
  targetSpeakerCount: number,
  embeddinglessSeqs: number[]
): SpeakerAssignment[] {
  if (items.length === 0) {
    return [];
  }

  const groups: Group[] = items.map((item, index) => ({
    members: [index],
    sum: item.embedding.slice(),
    centroid: item.embedding.slice()
  }));
  const targetGroups = targetSpeakerCount > 0 ? Math.min(targetSpeakerCount, groups.length) : 0;

  while (groups.length > 1) {
    const nearest = nearestGroups(groups);
    if (targetGroups > 0 ? groups.length <= targetGroups : nearest.similarity < CLUSTER_MERGE_SIM) {
      break;
    }
    mergeGroups(groups, nearest.first, nearest.second);
  }

  // These heuristics infer the automatic count; applying them after a pinned count
  // would merge below the number explicitly requested by the user.
  if (targetGroups === 0) {
    absorbSmallGroups(groups);
    foldOpeningOutlier(groups, items);
  }

  const earliestSeq = (group: Group) => Math.min(...group.members.map((index) => items[index].seq));
  groups.sort((first, second) => earliestSeq(first) - earliestSeq(second));

  const assignments: SpeakerAssignment[] = [];
  groups.forEach((group, index) => {
    const speakerId = `speaker-${index + 1}`;
    const speakerLabel = `Kõneleja ${index + 1}`;
    for (const memberIndex of group.members) {
      const confidence = displayConfidence(cosineSimilarity(items[memberIndex].embedding, group.centroid));
      assignments.push({ seq: items[memberIndex].seq, speakerId, speakerLabel, speakerConfidence: confidence });
    }
  });

  inheritNearestSpeakers(assignments, embeddinglessSeqs);
  return assignments;
}

function nearestGroups(groups: Group[]): { first: number; second: number; similarity: number } {
  let first = -1;
  let second = -1;
  let similarity = -Infinity;
  for (let a = 0; a < groups.length; a += 1) {
    for (let b = a + 1; b < groups.length; b += 1) {
      const candidate = cosineSimilarity(groups[a].centroid, groups[b].centroid);
      if (candidate > similarity) {
        similarity = candidate;
        first = a;
        second = b;
      }
    }
  }
  return { first, second, similarity };
}

function mergeGroups(groups: Group[], targetIndex: number, sourceIndex: number): void {
  const target = groups[targetIndex];
  const source = groups[sourceIndex];
  for (let index = 0; index < target.sum.length; index += 1) {
    target.sum[index] += source.sum[index];
  }
  target.centroid = normalizeVector(target.sum.slice());
  target.members = target.members.concat(source.members);
  groups.splice(sourceIndex, 1);
}

function absorbSmallGroups(groups: Group[]): void {
  let merged = true;
  while (merged && groups.length > 1) {
    merged = false;
    for (let sourceIndex = groups.length - 1; sourceIndex >= 0; sourceIndex -= 1) {
      const source = groups[sourceIndex];
      if (source.members.length > 3) {
        continue;
      }

      let bestIndex = -1;
      let bestSimilarity = -Infinity;
      for (let targetIndex = 0; targetIndex < groups.length; targetIndex += 1) {
        if (targetIndex === sourceIndex) {
          continue;
        }
        const similarity = cosineSimilarity(source.centroid, groups[targetIndex].centroid);
        if (similarity > bestSimilarity) {
          bestSimilarity = similarity;
          bestIndex = targetIndex;
        }
      }
      if (bestIndex < 0 || bestSimilarity < SMALL_CLUSTER_MERGE_SIM) {
        continue;
      }
      mergeGroups(groups, bestIndex, sourceIndex);
      merged = true;
    }
  }
}

function foldOpeningOutlier(groups: Group[], items: LegacyEmbedding[]): void {
  if (groups.length < 2) {
    return;
  }
  const earliestSeqOf = (group: Group) => Math.min(...group.members.map((index) => items[index].seq));
  let openerIndex = 0;
  for (let index = 1; index < groups.length; index += 1) {
    if (earliestSeqOf(groups[index]) < earliestSeqOf(groups[openerIndex])) {
      openerIndex = index;
    }
  }

  const opener = groups[openerIndex];
  if (opener.members.length > 1) {
    return;
  }

  let bestIndex = -1;
  let bestSimilarity = -Infinity;
  for (let index = 0; index < groups.length; index += 1) {
    if (index === openerIndex) {
      continue;
    }
    const similarity = cosineSimilarity(opener.centroid, groups[index].centroid);
    if (similarity > bestSimilarity) {
      bestSimilarity = similarity;
      bestIndex = index;
    }
  }
  if (
    bestIndex < 0 ||
    bestSimilarity < OPENING_FOLD_MIN_SIM ||
    groups[bestIndex].members.length < OPENING_DOMINANT_MIN_MEMBERS
  ) {
    return;
  }
  mergeGroups(groups, bestIndex, openerIndex);
}

function inheritNearestSpeakers(assignments: SpeakerAssignment[], embeddinglessSeqs: number[]): void {
  for (const seq of embeddinglessSeqs) {
    let nearest: SpeakerAssignment | undefined;
    let nearestDistance = Infinity;
    for (const assignment of assignments) {
      if (assignment.speakerConfidence < 0) {
        continue;
      }
      const distance = Math.abs(assignment.seq - seq);
      if (distance < nearestDistance) {
        nearestDistance = distance;
        nearest = assignment;
      }
    }
    if (nearest) {
      // Negative confidence keeps inherited labels out of the confidence display.
      assignments.push({
        seq,
        speakerId: nearest.speakerId,
        speakerLabel: nearest.speakerLabel,
        speakerConfidence: -1
      });
    }
  }
}
