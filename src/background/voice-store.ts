import type { StoredSpeakerProfile, StoredVoiceSummary } from "../types/messages/speaker";
import { printAgreement } from "./print-agreement";
import { decodeVoiceStore, encodeVoiceStore } from "./voice-codec";
import { trimPrintsPerVoice, trimToVoiceLimit } from "./voice-limits";
import { reconcileVoiceStore } from "./voice-reconcile";
import { SerialQueue } from "./serial-queue";

const REMEMBER_VOICES_KEY = "rememberVoices";
const VOICE_PROFILES_KEY = "voiceProfiles";
const PENDING_VOICES_KEY = "pendingVoiceProfiles";
const SERVED_VOICE_IDS_KEY = "servedVoiceProfileIds";

export type VoiceMemoryState = {
  rememberVoices: boolean;
  storedVoices: number;
  storedVoiceList: StoredVoiceSummary[];
};

export class VoiceStore {
  private current: VoiceMemoryState = { rememberVoices: false, storedVoices: 0, storedVoiceList: [] };
  readonly ready: Promise<void>;
  // Every change reads the whole store and writes it back, so two at once - a rename in the
  // panel while the Stop pass saves - would each start from the same copy and the later
  // write would drop the other's change. They take turns instead.
  private readonly writes = new SerialQueue();

  constructor(
    private readonly local: chrome.storage.StorageArea,
    private readonly session: chrome.storage.StorageArea
  ) {
    this.ready = this.dropUnnamedProfiles().then(() => this.refresh());
  }

  get state(): Readonly<VoiceMemoryState> {
    return this.current;
  }

  async refresh(): Promise<void> {
    try {
      const stored = await this.local.get([REMEMBER_VOICES_KEY, VOICE_PROFILES_KEY]);
      const profiles = decodeVoiceStore(stored[VOICE_PROFILES_KEY]).profiles;
      const named = profiles.filter(
        (profile): profile is StoredSpeakerProfile & { name: string } => Boolean(profile.name)
      );
      // Several prints can belong to one person; the panel lists identities, not recordings.
      const byIdentity = new Map<string, Array<StoredSpeakerProfile & { name: string }>>();
      for (const profile of named) {
        const key = profile.identity ?? profile.id;
        const prints = byIdentity.get(key);
        if (prints) {
          prints.push(profile);
        } else {
          byIdentity.set(key, [profile]);
        }
      }

      const storedVoiceList = [...byIdentity]
        .map(([id, prints]) => ({
          id,
          name: prints[0].name,
          seconds: prints.reduce((sum, profile) => sum + profile.seconds, 0),
          prints: [...prints]
            .sort((a, b) => b.lastHeardAt - a.lastHeardAt || b.seconds - a.seconds)
            .map((profile) => ({
              id: profile.id,
              seconds: profile.seconds,
              lastHeardAt: profile.lastHeardAt,
              ...printAgreement(profile, prints)
            })),
          lastHeardAt: Math.max(...prints.map((profile) => profile.lastHeardAt))
        }))
        .sort((a, b) => b.lastHeardAt - a.lastHeardAt)
        .map(({ lastHeardAt: _ignored, ...voice }) => voice);

      this.current = {
        rememberVoices: stored[REMEMBER_VOICES_KEY] === true,
        storedVoices: byIdentity.size,
        storedVoiceList
      };
    } catch (error) {
      console.debug("[TranskribEST] voice memory state unreadable", error);
    }
  }

  async setRemember(remember: boolean): Promise<void> {
    return this.writes.run(() => this.setRememberNow(remember));
  }

  private async setRememberNow(remember: boolean): Promise<void> {
    this.current = { ...this.current, rememberVoices: remember };
    await this.local.set({ [REMEMBER_VOICES_KEY]: remember });
    await this.refresh();
  }

  async name(profileIds: string[], rawName: string): Promise<boolean> {
    return this.writes.run(() => this.nameNow(profileIds, rawName));
  }

  private async nameNow(profileIds: string[], rawName: string): Promise<boolean> {
    const name = rawName.trim();
    const before = this.current.storedVoiceList.find((voice) => voice.name === name);
    if (name) {
      await this.promotePending(profileIds, name);
      await this.nameStored(profileIds, name);
    } else {
      await this.removePending(profileIds);
      await this.forgetStored(new Set(profileIds));
    }
    await this.refresh();

    const after = this.current.storedVoiceList.find((voice) => voice.name === name);
    const landed =
      !name ||
      (after !== undefined &&
        (after.prints.some((print) => profileIds.includes(print.id)) ||
          before === undefined ||
          after.prints.length > before.prints.length));
    if (!landed) {
      console.warn(
        `[TranskribEST] "${name}" was not stored. Asked for ${profileIds.join(", ")}; ` +
          `store holds ${this.current.storedVoiceList.map((voice) => `${voice.name}(${voice.prints.length})`).join(", ") || "nothing"}.`
      );
    }
    return landed;
  }

  async link(profileIds: string[], identity: string | null): Promise<void> {
    return this.writes.run(() => this.linkNow(profileIds, identity));
  }

  private async linkNow(profileIds: string[], identity: string | null): Promise<void> {
    await this.editStored(profileIds, (profile) =>
      identity === null ? { ...profile, identity: undefined } : { ...profile, identity }
    );
    await this.refresh();
  }

  async save(profiles: StoredSpeakerProfile[]): Promise<void> {
    return this.writes.run(() => this.saveNow(profiles));
  }

  private async saveNow(profiles: StoredSpeakerProfile[]): Promise<void> {
    await this.refresh();
    if (!this.current.rememberVoices) {
      return;
    }
    const stored = await this.local.get(VOICE_PROFILES_KEY);
    const existing = decodeVoiceStore(stored[VOICE_PROFILES_KEY]).profiles;
    const servedStored = await this.session.get(SERVED_VOICE_IDS_KEY).catch(() => ({}) as Record<string, unknown>);
    const servedIds = new Set(
      Array.isArray(servedStored[SERVED_VOICE_IDS_KEY])
        ? (servedStored[SERVED_VOICE_IDS_KEY] as string[])
        : []
    );
    // The pass worked on the snapshot it was served. Reconcile it with user edits made
    // while the Stop-time pass was running instead of replacing the live store wholesale.
    const reconciled = reconcileVoiceStore(existing, profiles, servedIds);
    await this.writePending(reconciled.pending);
    await this.writeProfiles(trimToVoiceLimit(trimPrintsPerVoice(reconciled.keep)));
    await this.refresh();
  }

  async forgetAll(): Promise<void> {
    return this.writes.run(() => this.forgetAllNow());
  }

  private async forgetAllNow(): Promise<void> {
    await this.writePending([]);
    await this.local.remove(VOICE_PROFILES_KEY);
    await this.refresh();
  }

  async forget(profileIds: string[]): Promise<void> {
    return this.writes.run(() => this.forgetNow(profileIds));
  }

  private async forgetNow(profileIds: string[]): Promise<void> {
    await this.removePending(profileIds);
    await this.forgetStored(new Set(profileIds));
    await this.refresh();
  }

  async loadForRecognition(): Promise<StoredSpeakerProfile[]> {
    return this.writes.run(() => this.loadForRecognitionNow());
  }

  private async loadForRecognitionNow(): Promise<StoredSpeakerProfile[]> {
    await this.ready;
    const stored = await this.local.get([REMEMBER_VOICES_KEY, VOICE_PROFILES_KEY]);
    const profiles = stored[REMEMBER_VOICES_KEY] === true ? decodeVoiceStore(stored[VOICE_PROFILES_KEY]).profiles : [];
    await this.session
      // This baseline lets the later save distinguish a dropped print from one added
      // concurrently after the recognition pass started.
      .set({ [SERVED_VOICE_IDS_KEY]: profiles.map((profile) => profile.id) })
      .catch(() => undefined);
    return profiles;
  }

  private async readPending(): Promise<StoredSpeakerProfile[]> {
    try {
      const stored = await this.session.get(PENDING_VOICES_KEY);
      const pending = stored[PENDING_VOICES_KEY];
      return Array.isArray(pending) ? (pending as StoredSpeakerProfile[]) : [];
    } catch {
      return [];
    }
  }

  private async writePending(profiles: StoredSpeakerProfile[]): Promise<void> {
    try {
      await this.session.set({ [PENDING_VOICES_KEY]: profiles });
    } catch (error) {
      console.debug("[TranskribEST] pending voices could not be parked", error);
    }
  }

  private async removePending(profileIds: string[]): Promise<void> {
    const wanted = new Set(profileIds);
    await this.writePending((await this.readPending()).filter((profile) => !wanted.has(profile.id)));
  }

  private async dropUnnamedProfiles(): Promise<void> {
    try {
      const stored = await this.local.get(VOICE_PROFILES_KEY);
      const decoded = decodeVoiceStore(stored[VOICE_PROFILES_KEY]);
      const profiles = decoded.profiles;
      const named = profiles.filter((profile) => profile.name);
      if (named.length !== profiles.length) {
        console.warn(
          `[TranskribEST] dropped ${profiles.length - named.length} unnamed stored voices; ` +
            `${named.length} named voices kept.`
        );
      }
      if (decoded.needsMigration || named.length !== profiles.length) {
        await this.writeProfiles(named);
      }
    } catch (error) {
      console.debug("[TranskribEST] unnamed voices could not be cleaned up", error);
    }
  }

  private async promotePending(profileIds: string[], name: string): Promise<void> {
    const wanted = new Set(profileIds);
    const pending = await this.readPending();
    const moving = pending.filter((profile) => wanted.has(profile.id));
    if (moving.length === 0) {
      return;
    }
    try {
      const stored = await this.local.get([REMEMBER_VOICES_KEY, VOICE_PROFILES_KEY]);
      if (stored[REMEMBER_VOICES_KEY] !== true) {
        return;
      }
      const profiles = decodeVoiceStore(stored[VOICE_PROFILES_KEY]).profiles;
      const have = new Set(profiles.map((profile) => profile.id));
      const sameName = profiles.find((profile) => profile.name === name);
      const fresh = moving.filter((profile) => !have.has(profile.id));
      // A shared visible name denotes one identity even when its evidence comes from
      // several recordings or several pending speakers merged before naming.
      const identity = sameName ? (sameName.identity ?? sameName.id) : fresh[0]?.id;
      const admitted = fresh.map((profile) => ({ ...profile, name, ...(identity ? { identity } : {}) }));
      await this.writeProfiles(trimToVoiceLimit(trimPrintsPerVoice([...profiles, ...admitted])));
      await this.writePending(pending.filter((profile) => !wanted.has(profile.id)));
    } catch (error) {
      console.debug("[TranskribEST] voice could not be promoted", error);
      throw error;
    }
  }

  private async nameStored(profileIds: string[], name: string): Promise<void> {
    try {
      const stored = await this.local.get([REMEMBER_VOICES_KEY, VOICE_PROFILES_KEY]);
      if (stored[REMEMBER_VOICES_KEY] !== true) {
        return;
      }
      const profiles = decodeVoiceStore(stored[VOICE_PROFILES_KEY]).profiles;
      const wanted = new Set(profileIds);
      const moving = new Set(
        profiles.filter((profile) => wanted.has(profile.id)).map((profile) => profile.identity ?? profile.id)
      );
      if (moving.size === 0) {
        console.warn(
          `[TranskribEST] rename matched no stored profile. Asked for ${profileIds.join(", ")}; ` +
            `store holds ${profiles.map((profile) => profile.id).join(", ") || "nothing"}.`
        );
        return;
      }
      const host = profiles.find((profile) => profile.name === name && !moving.has(profile.identity ?? profile.id));
      const identity = host ? (host.identity ?? host.id) : undefined;
      const next = profiles.map((profile) =>
        moving.has(profile.identity ?? profile.id)
          ? { ...profile, name, ...(identity ? { identity } : {}) }
          : profile
      );
      await this.writeProfiles(trimToVoiceLimit(trimPrintsPerVoice(next)));
    } catch (error) {
      console.debug("[TranskribEST] voice could not be named", error);
      throw error;
    }
  }

  private async editStored(
    profileIds: string[],
    edit: (profile: StoredSpeakerProfile) => StoredSpeakerProfile
  ): Promise<void> {
    try {
      const stored = await this.local.get([REMEMBER_VOICES_KEY, VOICE_PROFILES_KEY]);
      if (stored[REMEMBER_VOICES_KEY] !== true) {
        return;
      }
      const profiles = decodeVoiceStore(stored[VOICE_PROFILES_KEY]).profiles;
      const wanted = new Set(profileIds);
      if (!profiles.some((profile) => wanted.has(profile.id))) {
        console.warn(
          `[TranskribEST] voice edit matched no stored profile. Asked for ${profileIds.join(", ")}; ` +
            `store holds ${profiles.map((profile) => profile.id).join(", ") || "nothing"}.`
        );
        return;
      }
      await this.writeProfiles(profiles.map((profile) => (wanted.has(profile.id) ? edit(profile) : profile)));
    } catch (error) {
      console.debug("[TranskribEST] voice profiles could not be edited", error);
      throw error;
    }
  }

  private async forgetStored(profileIds: Set<string>): Promise<void> {
    try {
      const stored = await this.local.get(VOICE_PROFILES_KEY);
      const profiles = decodeVoiceStore(stored[VOICE_PROFILES_KEY]).profiles;
      const kept = profiles.filter((profile) => !profileIds.has(profile.id));
      if (kept.length !== profiles.length) {
        await this.writeProfiles(kept);
      }
    } catch (error) {
      console.debug("[TranskribEST] voices could not be forgotten", error);
      throw error;
    }
  }

  private async writeProfiles(profiles: StoredSpeakerProfile[]): Promise<void> {
    try {
      await this.local.set({ [VOICE_PROFILES_KEY]: encodeVoiceStore(profiles) });
    } catch (error) {
      console.warn("[TranskribEST] voice profiles could not be stored", error);
      throw error;
    }
  }
}
