import type { TranscriptSnapshot } from "../types/messages/overlay";

// One key per tab, never one object holding every tab: with a shared object, two tabs
// parking at once read the same old copy and the later write drops the other tab's
// transcript - and a read that failed came back empty and wrote every other tab away.
const TRANSCRIPT_KEY_PREFIX = "transcript:";

function keyOf(tabId: number): string {
  return `${TRANSCRIPT_KEY_PREFIX}${tabId}`;
}

export class TranscriptStore {
  constructor(private readonly session: chrome.storage.StorageArea) {}

  async load(tabId: number): Promise<TranscriptSnapshot | undefined> {
    try {
      const key = keyOf(tabId);
      return (await this.session.get(key))[key] as TranscriptSnapshot | undefined;
    } catch (error) {
      console.debug("[TranskribEST] transcript unreadable", error);
      return undefined;
    }
  }

  // Rejects when the write fails, so the panel is told its transcript was not parked. The
  // panel keeps its own copy; what is lost is only recovery after a refresh.
  async save(tabId: number, snapshot: TranscriptSnapshot): Promise<void> {
    try {
      if (snapshot.lines.length === 0) {
        await this.session.remove(keyOf(tabId));
      } else {
        await this.session.set({ [keyOf(tabId)]: snapshot });
      }
    } catch (error) {
      console.warn("[TranskribEST] transcript could not be parked (it stays in the panel)", error);
      throw error;
    }
  }

  async drop(tabId: number): Promise<void> {
    await this.session.remove(keyOf(tabId));
  }
}
