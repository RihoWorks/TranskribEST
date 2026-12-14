// Reconcile a Stop-time pass with user edits made while it ran. Store-side names, links and
// deletions win; pass-side measurements and pruning win; newly created unnamed prints become
// pending. `servedIds` distinguishes concurrent writes from items the pass removed.

import type { StoredSpeakerProfile } from "../types/messages/speaker";

export type ReconciledVoices = {
  keep: StoredSpeakerProfile[];
  pending: StoredSpeakerProfile[];
};

export function reconcileVoiceStore(
  stored: StoredSpeakerProfile[],
  wire: StoredSpeakerProfile[],
  servedIds: ReadonlySet<string>
): ReconciledVoices {
  const wireById = new Map(wire.map((profile) => [profile.id, profile]));
  const keep: StoredSpeakerProfile[] = [];
  const pending: StoredSpeakerProfile[] = [];

  for (const profile of stored) {
    const passed = wireById.get(profile.id);
    if (passed) {
      wireById.delete(profile.id);
      keep.push({
        ...passed,
        // The store's name and identity replace the wire's wholesale, absence included: a
        // print whose identity the panel cleared must not get the pass's stale link back.
        ...(profile.name ? { name: profile.name } : { name: undefined }),
        ...(profile.identity ? { identity: profile.identity } : { identity: undefined })
      });
    } else if (!servedIds.has(profile.id)) {
      keep.push(profile);
    }
    // Served and returned without: pruned by the pass.
  }

  for (const profile of wireById.values()) {
    if (servedIds.has(profile.id)) {
      continue;
    }
    if (profile.name) {
      keep.push(profile);
    } else {
      pending.push(profile);
    }
  }

  return { keep, pending };
}
