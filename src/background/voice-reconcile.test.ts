import { describe, expect, it } from "vitest";
import { reconcileVoiceStore } from "./voice-reconcile";
import type { StoredSpeakerProfile } from "../types/messages/speaker";

// Stop-time results must reconcile with concurrent renames, promotions and deletions rather
// than overwrite the newer store with their starting snapshot.

let counter = 0;
function print(over: Partial<StoredSpeakerProfile> = {}): StoredSpeakerProfile {
  counter += 1;
  return {
    id: `p${counter}`,
    centroid: [1, 0, 0],
    seconds: 30,
    lastHeardAt: 1_000_000 + counter,
    ...over
  } as StoredSpeakerProfile;
}

const served = (...profiles: StoredSpeakerProfile[]) => new Set(profiles.map((p) => p.id));

describe("reconcileVoiceStore", () => {
  it("keeps a rename made while the pass ran", () => {
    const stored = print({ name: "Kati Ilves" });
    // The pass returns the copy it loaded, under the old name.
    const wire = { ...stored, name: "Kõneleja 2" };
    const { keep } = reconcileVoiceStore([stored], [wire], served(stored));
    expect(keep).toHaveLength(1);
    expect(keep[0].name).toBe("Kati Ilves");
  });

  it("takes the pass's fresh seconds and lastHeardAt on a print both sides hold", () => {
    const stored = print({ name: "A", seconds: 40, lastHeardAt: 100 });
    const wire = { ...stored, seconds: 95, lastHeardAt: 2_000 };
    const { keep } = reconcileVoiceStore([stored], [wire], served(stored));
    expect(keep[0].seconds).toBe(95);
    expect(keep[0].lastHeardAt).toBe(2_000);
  });

  it("keeps an identity link made while the pass ran, and a cleared one cleared", () => {
    const linked = print({ name: "A", identity: "id-merged" });
    const cleared = print({ name: "B" });
    const wire = [
      { ...linked, identity: undefined },
      { ...cleared, identity: "id-stale" }
    ];
    const { keep } = reconcileVoiceStore([linked, cleared], wire, served(linked, cleared));
    expect(keep.find((p) => p.id === linked.id)?.identity).toBe("id-merged");
    expect(keep.find((p) => p.id === cleared.id)?.identity).toBeUndefined();
  });

  it("keeps a voice promoted into the store while the pass ran", () => {
    const old = print({ name: "A" });
    const promoted = print({ name: "B" });
    // The pass never saw `promoted`: it was pending at load time.
    const { keep } = reconcileVoiceStore([old, promoted], [old], served(old));
    expect(keep.map((p) => p.id).sort()).toEqual([old.id, promoted.id].sort());
  });

  it("lets the pass prune a print it was served", () => {
    const kept = print({ name: "A", identity: "id-a" });
    const pruned = print({ name: "A", identity: "id-a" });
    const { keep } = reconcileVoiceStore([kept, pruned], [kept], served(kept, pruned));
    expect(keep.map((p) => p.id)).toEqual([kept.id]);
  });

  it("keeps a voice deleted while the pass ran deleted", () => {
    const remaining = print({ name: "A" });
    const deleted = print({ name: "B" });
    // The store no longer holds `deleted`; the pass still does, because it was served it.
    const { keep, pending } = reconcileVoiceStore([remaining], [remaining, deleted], served(remaining, deleted));
    expect(keep.map((p) => p.id)).toEqual([remaining.id]);
    expect(pending).toHaveLength(0);
  });

  it("keeps a named print the pass created and parks an unnamed one as pending", () => {
    const old = print({ name: "A" });
    const learned = print({ name: "A", identity: old.id });
    const offer = print({ name: undefined });
    const { keep, pending } = reconcileVoiceStore([old], [old, learned, offer], served(old));
    expect(keep.map((p) => p.id).sort()).toEqual([old.id, learned.id].sort());
    expect(pending.map((p) => p.id)).toEqual([offer.id]);
  });

  it("degrades to the old keep-everything-stored shape when no served set survived", () => {
    // MV3 can evict the worker between load and save; an empty baseline must not turn
    // into mass deletion. Store-only profiles stay, wire-only named ones are admitted.
    const stored = print({ name: "A" });
    const learned = print({ name: "B" });
    const { keep } = reconcileVoiceStore([stored], [learned], new Set());
    expect(keep.map((p) => p.id).sort()).toEqual([stored.id, learned.id].sort());
  });
});
