// Stored voice prints use only sufficiently long uninterrupted runs. Short turn-taking
// segments belong in the transcript but often borrow neighbouring audio and must not become
// permanent evidence of a voice. Measurements are in docs/TUNING.md.

import { cosineSimilarity, normalizeVector } from "../../voice/math";
import type { StoredSpeakerProfile } from "../../types/messages/speaker";
import type { SpeakerProfile } from "../../voice/profile";

export function serializeProfiles(profiles: SpeakerProfile[]): StoredSpeakerProfile[] {
  return profiles.map((profile) => ({
    id: profile.id,
    ...(profile.name ? { name: profile.name } : {}),
    ...(profile.identity ? { identity: profile.identity } : {}),
    centroid: [...profile.centroid],
    seconds: profile.seconds,
    lastHeardAt: profile.lastHeardAt
  }));
}

export function deserializeProfiles(stored: StoredSpeakerProfile[]): SpeakerProfile[] {
  return stored.map((profile) => ({
    id: profile.id,
    ...(profile.name ? { name: profile.name } : {}),
    ...(profile.identity ? { identity: profile.identity } : {}),
    centroid: new Float32Array(profile.centroid),
    seconds: profile.seconds,
    lastHeardAt: profile.lastHeardAt
  }));
}

export type ProfileSegment = {
  embedding: Float32Array;
  committedSec: number;
  startMs: number;
};

export type BuiltProfile = {
  centroid: Float32Array;
  // Speech behind the print - the long-run speech, not the cluster's total. It is what the
  // print actually rests on, and it is what the panel shows.
  seconds: number;
  // Weighted mean cosine of the contributing segments to the centroid: one person, or two
  // averaged into a description of nobody.
  coherence: number;
};

// Segments inside an uninterrupted same-speaker run of at least `minRunSeconds`.
export function longRunMembers(
  segments: ProfileSegment[],
  labelOf: (index: number) => number,
  minRunSeconds: number
): Set<number> {
  const kept = new Set<number>();
  if (minRunSeconds <= 0) {
    for (let index = 0; index < segments.length; index += 1) {
      kept.add(index);
    }
    return kept;
  }
  const order = segments.map((_, index) => index).sort((a, b) => segments[a].startMs - segments[b].startMs);
  let run: number[] = [];
  let runLabel: number | undefined;
  const close = () => {
    if (run.length > 0) {
      let seconds = 0;
      for (const index of run) {
        seconds += segments[index].committedSec;
      }
      if (seconds >= minRunSeconds) {
        for (const index of run) {
          kept.add(index);
        }
      }
    }
    run = [];
  };
  for (const index of order) {
    const label = labelOf(index);
    if (label !== runLabel) {
      close();
      runLabel = label;
    }
    run.push(index);
  }
  close();
  return kept;
}

// The print itself. Returns undefined when nothing contributed, which the caller must read
// as "do not remember this voice" rather than as an empty profile.
// Takes less than a ProfileSegment: a print is a weighted centroid and its agreement with
// itself, and neither reads the clock. The rolling path has no start times to hand.
export function buildProfile(
  segments: Array<Pick<ProfileSegment, "embedding" | "committedSec">>,
  members: Iterable<number>
): BuiltProfile | undefined {
  const list = [...members];
  if (list.length === 0) {
    return undefined;
  }
  const sum = new Float32Array(segments[list[0]].embedding.length);
  let seconds = 0;
  for (const index of list) {
    const weight = Math.max(segments[index].committedSec, 0.1);
    seconds += segments[index].committedSec;
    const embedding = segments[index].embedding;
    for (let d = 0; d < sum.length; d += 1) {
      sum[d] += embedding[d] * weight;
    }
  }
  const centroid = normalizeVector(sum);
  let similarity = 0;
  let weightTotal = 0;
  for (const index of list) {
    const weight = Math.max(segments[index].committedSec, 0.1);
    similarity += cosineSimilarity(segments[index].embedding, centroid) * weight;
    weightTotal += weight;
  }
  return { centroid, seconds, coherence: weightTotal > 0 ? similarity / weightTotal : 0 };
}
