// One person keeps separate prints from different recordings. Separate evidence can be
// audited, pruned and checked for internal agreement; matching combines it into one vector.
// See docs/TUNING.md.
import type { SpeakerProfile } from "./profile";
import { cosineSimilarity, normalizeVector } from "./math";

// Profiles the user merged share an `identity`; a profile that was never merged is its own
// identity. This is the key everything below groups by, and the N that the false-accept
// rate compounds over - people, not prints.
export function identityKey(profile: Pick<SpeakerProfile, "id" | "identity">): string {
  return profile.identity ?? profile.id;
}

export function groupByIdentity<T extends Pick<SpeakerProfile, "id" | "identity">>(profiles: T[]): Map<string, T[]> {
  const out = new Map<string, T[]>();
  for (const profile of profiles) {
    const key = identityKey(profile);
    const list = out.get(key);
    if (list) {
      list.push(profile);
    } else {
      out.set(key, [profile]);
    }
  }
  return out;
}

// A person's comparison vector is the speech-duration-weighted mean of their prints.
export function identityCentroid(prints: Array<Pick<SpeakerProfile, "centroid" | "seconds">>): Float32Array {
  if (prints.length === 1) {
    return prints[0].centroid;
  }
  const dimension = prints[0]?.centroid.length ?? 0;
  const sum = new Float32Array(dimension);
  for (const print of prints) {
    // The floor matters for a print built from a very short run: a zero weight would drop
    // it out of its own identity silently.
    const weight = Math.max(print.seconds, 0.1);
    for (let d = 0; d < dimension; d += 1) {
      sum[d] += print.centroid[d] * weight;
    }
  }
  return normalizeVector(sum);
}

// Keep the newest print, then choose farthest-first to preserve distinct recording
// conditions rather than redundant recent observations. Admission and coherence gates keep
// outliers from reaching this pruning step.
export function prunePrints<T extends Pick<SpeakerProfile, "centroid" | "seconds" | "lastHeardAt">>(
  prints: T[],
  keep: number
): T[] {
  if (prints.length <= keep || keep <= 0) {
    return prints;
  }
  const byRecency = [...prints].sort((a, b) => b.lastHeardAt - a.lastHeardAt || b.seconds - a.seconds);
  const kept = [byRecency[0]];
  const rest = byRecency.slice(1);
  while (kept.length < keep && rest.length > 0) {
    let pick = 0;
    let pickNearest = Infinity;
    for (let i = 0; i < rest.length; i += 1) {
      let nearest = -Infinity;
      for (const chosen of kept) {
        nearest = Math.max(nearest, cosineSimilarity(rest[i].centroid, chosen.centroid));
      }
      // Ties broken by the recency order `rest` is already in, so the result does not
      // depend on how the store happened to be serialised.
      if (nearest < pickNearest) {
        pickNearest = nearest;
        pick = i;
      }
    }
    kept.push(rest[pick]);
    rest.splice(pick, 1);
  }
  return kept;
}
