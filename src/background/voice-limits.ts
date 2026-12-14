// How much the voice store holds, and what goes when it is full.
//
// Pure list surgery, separate from background.ts so it can be tested: that file registers
// chrome listeners at import time and cannot be imported from a test.

import type { StoredSpeakerProfile } from "../types/messages/speaker";
import { prunePrints } from "../voice/gallery";
import { GALLERY_MAX_PRINTS } from "../voice/constants";

// Warn when the gallery is larger than the identification validation covered. This is not a
// storage cap and never evicts user-named voices; the concern is false-accept probability as
// the number of candidate identities grows. See docs/TUNING.md.
export const VOICE_STORE_WARN_ABOVE = 200;

// Shared with the worker so every write path enforces the same per-person gallery policy.
export const MAX_PRINTS_PER_VOICE = GALLERY_MAX_PRINTS;

// Apply the per-person print cap at the storage boundary so automatic and user-named
// additions follow the same limit. The global trim below counts people, not prints.
export function trimPrintsPerVoice(profiles: StoredSpeakerProfile[]): StoredSpeakerProfile[] {
  const byIdentity = new Map<string, StoredSpeakerProfile[]>();
  for (const profile of profiles) {
    const key = profile.identity ?? profile.id;
    const list = byIdentity.get(key);
    if (list) {
      list.push(profile);
    } else {
      byIdentity.set(key, [profile]);
    }
  }
  const keep = new Set<string>();
  for (const prints of byIdentity.values()) {
    // Use the shared diversity-preserving policy. Stored centroids are widened from arrays
    // for the calculation and survivors are mapped back by id.
    const survivors = prunePrints(
      prints.map((profile) => ({ id: profile.id, centroid: Float32Array.from(profile.centroid), seconds: profile.seconds, lastHeardAt: profile.lastHeardAt })),
      MAX_PRINTS_PER_VOICE
    );
    for (const print of survivors) {
      keep.add(print.id);
    }
  }
  return profiles.filter((profile) => keep.has(profile.id));
}

// Drops nothing a user named, which in a healthy store is everything. What it still removes
// is an identity carrying no name at all: unreachable in the panel, never matched, and only
// ever the residue of an older build. The count is reported instead - see
// VOICE_STORE_WARN_ABOVE.
export function trimToVoiceLimit(profiles: StoredSpeakerProfile[]): StoredSpeakerProfile[] {
  const named = new Set<string>();
  for (const profile of profiles) {
    if (profile.name) {
      named.add(profile.identity ?? profile.id);
    }
  }
  return profiles.filter((profile) => named.has(profile.identity ?? profile.id));
}
