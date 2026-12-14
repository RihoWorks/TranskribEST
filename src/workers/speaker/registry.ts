// Time-ordered speaker assignment for pools too large for global HDBSCAN. Known profiles
// match directly; unmatched segments are clustered in a bounded sliding window and may
// create new profiles. The window preserves context while keeping work linear in recording
// length. Evaluation and rejected variants are in docs/TUNING.md.

import { hdbscan } from "./hdbscan";
import { cosineSimilarity, normalizeVector } from "../../voice/math";
import type { SpeakerProfile } from "../../voice/profile";

// A stored voice lives in src/voice, not here: the background writes and trims them too,
// and this module is only their busiest reader.
export type { SpeakerProfile } from "../../voice/profile";

export type RegistrySegment = {
  embedding: Float32Array;
  committedSec: number;
  startMs: number;
};

export type RegistryOptions = {
  threshold: number;
  bufferMs: number;
  clusterEveryMs: number;
  minClusterSize: number;
  minSamples: number;
  // Minimum speech needed before a buffered cluster earns a persistent identity.
  minProfileSeconds: number;
  // Low-coherence clusters may label this recording but remain ephemeral to keep blends
  // out of persistent voice memory.
  minCoherence: number;
  // The bar for the CENTROID match below, which `threshold` covers when absent. Separate
  // because the two are different comparisons on the same scale: `threshold` judges a half
  // second of audio against a stored voice, this judges tens of seconds of it, and only the
  // first has been measured at its value.
  centroidThreshold?: number;
  now: number;
};

export type RegistryResult = {
  // One profile index per segment. Never negative: everything is placed.
  labels: number[];
  profiles: SpeakerProfile[];
  // How many profiles this pass added to the ones it was given.
  created: number;
};

// Profiles stay frozen during assignment so one wrong match cannot make later wrong matches
// progressively easier. See docs/TUNING.md.
function matchProfile(profiles: SpeakerProfile[], vector: Float32Array): { index: number; similarity: number } {
  let index = -1;
  let similarity = -Infinity;
  for (let i = 0; i < profiles.length; i += 1) {
    const value = cosineSimilarity(vector, profiles[i].centroid);
    if (value > similarity) {
      similarity = value;
      index = i;
    }
  }
  return { index, similarity };
}

function weightedCentroid(segments: RegistrySegment[], members: number[]): Float32Array {
  const sum = new Float32Array(segments[members[0]].embedding.length);
  for (const member of members) {
    const weight = Math.max(segments[member].committedSec, 0.1);
    const embedding = segments[member].embedding;
    for (let d = 0; d < sum.length; d += 1) {
      sum[d] += embedding[d] * weight;
    }
  }
  return normalizeVector(sum);
}

// Weighted mean cosine of a group's members to their own centroid: how much this looks
// like one person rather than two averaged together.
function coherenceOf(segments: RegistrySegment[], members: number[], centroid: Float32Array): number {
  let sum = 0;
  let weight = 0;
  for (const member of members) {
    const w = Math.max(segments[member].committedSec, 0.1);
    sum += cosineSimilarity(segments[member].embedding, centroid) * w;
    weight += w;
  }
  return weight > 0 ? sum / weight : 0;
}

function secondsOf(segments: RegistrySegment[], members: number[]): number {
  let total = 0;
  for (const member of members) {
    total += segments[member].committedSec;
  }
  return total;
}

export function assignByRegistry(
  segments: RegistrySegment[],
  known: SpeakerProfile[],
  options: RegistryOptions
): RegistryResult {
  // Copied, not aliased: a pass must not mutate the store it was handed until its result
  // is accepted.
  const profiles: SpeakerProfile[] = known.map((profile) => ({
    ...profile,
    centroid: new Float32Array(profile.centroid)
  }));
  const startingProfiles = profiles.length;
  const labels = new Array<number>(segments.length).fill(-1);
  const order = segments.map((_, index) => index).sort((a, b) => segments[a].startMs - segments[b].startMs);

  // Segments nobody has recognised yet, with the time they arrived. They stay here - and
  // stay revisable - until they fall out of the window, which is what lets a second look
  // with more context overrule the first.
  let buffer: number[] = [];
  let lastRun: number | undefined;
  let created = 0;

  // Buffered segments may be reassigned on later flushes, so moving one must transfer its
  // accumulated speech time instead of counting it again.
  const place = (index: number, profileIndex: number) => {
    const previous = labels[index];
    if (previous === profileIndex) {
      return;
    }
    if (previous >= 0) {
      profiles[previous].seconds -= segments[index].committedSec;
    }
    labels[index] = profileIndex;
    profiles[profileIndex].seconds += segments[index].committedSec;
    profiles[profileIndex].lastHeardAt = options.now;
  };

  const startProfile = (centroid: Float32Array, seconds: number, storable = true): number => {
    profiles.push({
      id: `voice-${options.now.toString(36)}-${profiles.length}`,
      centroid,
      seconds,
      lastHeardAt: options.now,
      ...(storable ? {} : { ephemeral: true as const })
    });
    created += 1;
    return profiles.length - 1;
  };

  const flush = (nowMs: number, final: boolean) => {
    // HDBSCAN cannot read a density from fewer points than it samples over. A buffer that
    // thin is the ordinary case rather than an edge case: it holds only what the threshold
    // rejected, which is scattered leftovers and not a stretch of continuous speech.
    if (buffer.length >= options.minSamples) {
      const members = buffer;
      const result = hdbscan(
        members.map((index) => segments[index].embedding),
        options.minClusterSize,
        options.minSamples
      );
      const groups = new Map<number, number[]>();
      for (let i = 0; i < result.labels.length; i += 1) {
        const label = result.labels[i];
        if (label < 0) {
          continue;
        }
        const list = groups.get(label);
        if (list) {
          list.push(members[i]);
        } else {
          groups.set(label, [members[i]]);
        }
      }
      for (const group of groups.values()) {
        const centroid = weightedCentroid(segments, group);
        const seconds = secondsOf(segments, group);
        // A buffered centroid is stronger evidence than its rejected short segments. Match
        // it to stored centroids with the same threshold as final identity matching.
        const bar = options.centroidThreshold ?? options.threshold;
        let match = { index: -1, score: -Infinity };
        for (let i = 0; i < profiles.length; i += 1) {
          const score = cosineSimilarity(centroid, profiles[i].centroid);
          if (score > match.score) {
            match = { index: i, score };
          }
        }
        if (match.index >= 0 && match.score >= bar) {
          for (const index of group) {
            place(index, match.index);
          }
          continue;
        }
        if (seconds < options.minProfileSeconds) {
          // Too little speech to be worth a permanent identity. Leave these in the buffer:
          // if more of the same voice arrives they will clear the bar together, and if the
          // buffer ends without them they fall through to the nearest profile below.
          continue;
        }
        // One person, or two averaged into a description of nobody? The second still gets
        // to label this recording - see `ephemeral` - but never becomes a stored voice.
        const storable = coherenceOf(segments, group, centroid) >= options.minCoherence;
        const profileIndex = startProfile(centroid, 0, storable);
        for (const index of group) {
          place(index, profileIndex);
        }
      }
    }

    // Everything leaving the window has to go somewhere. Nearest profile, or - only when
    // there is not a single profile yet, which is the first seconds of a first recording -
    // it starts one.
    const evicted = final ? buffer : buffer.filter((index) => segments[index].startMs < nowMs - options.bufferMs);
    for (const index of evicted) {
      if (labels[index] >= 0) {
        continue;
      }
      const match = matchProfile(profiles, segments[index].embedding);
      if (match.index >= 0) {
        place(index, match.index);
      } else {
        place(index, startProfile(segments[index].embedding.slice(), 0));
      }
    }
    buffer = final ? [] : buffer.filter((index) => segments[index].startMs >= nowMs - options.bufferMs);
  };

  for (const index of order) {
    const segment = segments[index];
    const match = matchProfile(profiles, segment.embedding);
    if (match.index >= 0 && match.similarity >= options.threshold) {
      place(index, match.index);
      continue;
    }
    buffer.push(index);
    if (lastRun === undefined) {
      lastRun = segment.startMs;
    }
    if (segment.startMs - lastRun >= options.clusterEveryMs) {
      lastRun = segment.startMs;
      flush(segment.startMs, false);
    }
  }
  flush(order.length > 0 ? segments[order[order.length - 1]].startMs : 0, true);

  // Nothing may leave without an answer: a -1 here would reach the panel as speaker zero.
  for (let index = 0; index < labels.length; index += 1) {
    if (labels[index] < 0) {
      const match = matchProfile(profiles, segments[index].embedding);
      labels[index] = match.index >= 0 ? match.index : 0;
    }
  }

  return { labels, profiles, created: profiles.length - startingProfiles };
}
