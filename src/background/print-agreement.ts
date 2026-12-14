// What the panel shows beside each stored voice print.
//
// Separate from background.ts for the same reason as voice-limits: that file registers
// chrome listeners at import time and cannot be imported from a test.

import type { StoredSpeakerProfile } from "../types/messages/speaker";
import { cosineSimilarity, normalizeVector } from "../voice/math";
import { GALLERY_DUPLICATE_SIMILARITY } from "../voice/constants";

export type PrintAgreement = { agreement?: number; duplicate?: boolean };

// Compare each print with its nearest sibling, matching the write-time duplicate rule.
// Only high agreement is actionable; low agreement may simply represent a useful different
// room or microphone and is not marked as an error.
export function printAgreement(print: StoredSpeakerProfile, family: StoredSpeakerProfile[]): PrintAgreement {
  if (print.centroid.length === 0) {
    return {};
  }
  const mine = normalizeVector(Float32Array.from(print.centroid));
  let nearest: number | undefined;
  for (const other of family) {
    if (other.id === print.id || other.centroid.length !== print.centroid.length) {
      continue;
    }
    const similarity = cosineSimilarity(mine, normalizeVector(Float32Array.from(other.centroid)));
    nearest = nearest === undefined ? similarity : Math.max(nearest, similarity);
  }
  if (nearest === undefined) {
    return {};
  }
  return nearest >= GALLERY_DUPLICATE_SIMILARITY ? { agreement: nearest, duplicate: true } : { agreement: nearest };
}
