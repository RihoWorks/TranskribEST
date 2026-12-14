import { describe, expect, it } from "vitest";
import type { TranscriptSnapshot } from "../types/messages/overlay";
import type { StoredSpeakerProfile } from "../types/messages/speaker";
import { TranscriptStore } from "./transcript-store";
import { decodeVoiceStore } from "./voice-codec";
import { VoiceStore } from "./voice-store";

class MemoryStorage {
  readonly values: Record<string, unknown>;
  failWrites = false;

  constructor(initial: Record<string, unknown> = {}) {
    this.values = { ...initial };
  }

  async get(keys?: string | string[]): Promise<Record<string, unknown>> {
    if (keys === undefined) {
      return { ...this.values };
    }
    const wanted = typeof keys === "string" ? [keys] : keys;
    return Object.fromEntries(wanted.filter((key) => key in this.values).map((key) => [key, this.values[key]]));
  }

  async set(items: Record<string, unknown>): Promise<void> {
    if (this.failWrites) {
      throw new Error("QUOTA_BYTES quota exceeded");
    }
    Object.assign(this.values, items);
  }

  async remove(keys: string | string[]): Promise<void> {
    for (const key of typeof keys === "string" ? [keys] : keys) {
      delete this.values[key];
    }
  }
}

function storage(initial: Record<string, unknown> = {}): MemoryStorage & chrome.storage.StorageArea {
  return new MemoryStorage(initial) as MemoryStorage & chrome.storage.StorageArea;
}

function snapshot(text: string): TranscriptSnapshot {
  return {
    lines: [{ ts: "00:01", text, clockMs: 1000 }],
    labels: [],
    custom: [],
    profileLinks: [],
    learnedLinks: [],
    offeredLinks: [],
    notRemembered: []
  };
}

function profile(id: string, name?: string, identity?: string, lastHeardAt = 1): StoredSpeakerProfile {
  return { id, name, identity, centroid: [1, 0], seconds: 10, lastHeardAt };
}

describe("TranscriptStore", () => {
  it("keeps transcripts separate by tab and removes empty ones", async () => {
    const session = storage();
    const store = new TranscriptStore(session);

    await store.save(1, snapshot("one"));
    await store.save(2, snapshot("two"));
    expect((await store.load(1))?.lines[0].text).toBe("one");
    expect((await store.load(2))?.lines[0].text).toBe("two");

    await store.save(1, { ...snapshot(""), lines: [] });
    expect(await store.load(1)).toBeUndefined();
    expect((await store.load(2))?.lines[0].text).toBe("two");

    await store.drop(2);
    expect(await store.load(2)).toBeUndefined();
  });

  it("keeps both tabs when they park at the same moment", async () => {
    const store = new TranscriptStore(storage());
    await Promise.all([store.save(1, snapshot("one")), store.save(2, snapshot("two"))]);
    expect((await store.load(1))?.lines[0].text).toBe("one");
    expect((await store.load(2))?.lines[0].text).toBe("two");
  });

  it("says when a transcript could not be parked, and leaves the other tabs alone", async () => {
    const session = storage();
    const store = new TranscriptStore(session);
    await store.save(2, snapshot("two"));
    session.failWrites = true;
    await expect(store.save(1, snapshot("one"))).rejects.toThrow("QUOTA_BYTES");
    expect((await store.load(2))?.lines[0].text).toBe("two");
  });
});

describe("VoiceStore", () => {
  it("groups prints by identity and promotes a named pending voice", async () => {
    const local = storage({
      rememberVoices: true,
      voiceProfiles: [profile("a1", "Anna", "anna", 1), profile("a2", "Anna", "anna", 2)]
    });
    const session = storage({ pendingVoiceProfiles: [profile("m1")] });
    const store = new VoiceStore(local, session);
    await store.ready;

    expect(store.state.storedVoices).toBe(1);
    expect(store.state.storedVoiceList[0]).toMatchObject({ id: "anna", name: "Anna", seconds: 20 });
    expect(store.state.storedVoiceList[0].prints.map((print) => print.id)).toEqual(["a2", "a1"]);

    expect(await store.name(["m1"], "Mari")).toBe(true);
    expect(store.state.storedVoices).toBe(2);
    expect((session.values.pendingVoiceProfiles as StoredSpeakerProfile[])).toEqual([]);
    expect(decodeVoiceStore(local.values.voiceProfiles).profiles).toEqual(
      expect.arrayContaining([expect.objectContaining({ id: "m1", name: "Mari", identity: "m1" })])
    );
  });

  it("migrates legacy profiles to the compact store during startup", async () => {
    const voices = [profile("a1", "Anna", "anna")];
    const local = storage({ rememberVoices: true, voiceProfiles: voices });
    const store = new VoiceStore(local, storage());

    await store.ready;

    expect(local.values.voiceProfiles).toMatchObject({ version: 2 });
    expect(decodeVoiceStore(local.values.voiceProfiles).profiles).toEqual(voices);
  });

  it("records which profiles were served to the recognizer", async () => {
    const voices = [profile("a1", "Anna", "anna")];
    const local = storage({ rememberVoices: true, voiceProfiles: voices });
    const session = storage();
    const store = new VoiceStore(local, session);

    expect(await store.loadForRecognition()).toEqual(voices);
    expect(session.values.servedVoiceProfileIds).toEqual(["a1"]);

    await store.setRemember(false);
    expect(await store.loadForRecognition()).toEqual([]);
    expect(session.values.servedVoiceProfileIds).toEqual([]);
  });

  it("keeps both changes when two arrive at once", async () => {
    const local = storage({
      rememberVoices: true,
      voiceProfiles: [profile("a1", "Anna", "anna"), profile("b1", "Berit", "berit")]
    });
    const store = new VoiceStore(local, storage());
    await store.ready;

    await Promise.all([store.link(["a1"], "first"), store.link(["b1"], "second")]);
    const profiles = decodeVoiceStore(local.values.voiceProfiles).profiles;
    expect(profiles.map((stored) => [stored.id, stored.identity])).toEqual([
      ["a1", "first"],
      ["b1", "second"]
    ]);
  });

  it("reports a failed profile write and leaves the previous store intact", async () => {
    const local = storage({ rememberVoices: true, voiceProfiles: [profile("a1", "Anna", "anna")] });
    const store = new VoiceStore(local, storage());
    await store.ready;
    const before = JSON.stringify(local.values.voiceProfiles);
    local.failWrites = true;

    await expect(store.link(["a1"], "someone-else")).rejects.toThrow("QUOTA_BYTES");
    expect(JSON.stringify(local.values.voiceProfiles)).toBe(before);
  });
});
