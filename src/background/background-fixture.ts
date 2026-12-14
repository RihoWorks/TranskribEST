// Loads the real service worker (background.ts) over a stand-in for the Chrome APIs it
// uses: storage in memory, tabs that record what the panel was sent, and an offscreen
// document the test answers for - at once by default, or held, to see what waits on what.
// For the capture lifecycle and message routing, the part the unit tests cannot reach.
import { vi } from "vitest";
import type { BackgroundStatusResponse, ControlCommand, OffscreenCommand } from "../types/messages/control";
import type { OverlayMessage, RuntimeEvent } from "../types/messages/overlay";

class MemoryArea {
  readonly values: Record<string, unknown> = {};

  async get(keys?: string | string[] | null): Promise<Record<string, unknown>> {
    if (keys === undefined || keys === null) {
      return { ...this.values };
    }
    const wanted = typeof keys === "string" ? [keys] : keys;
    return Object.fromEntries(wanted.filter((key) => key in this.values).map((key) => [key, this.values[key]]));
  }

  async set(items: Record<string, unknown>): Promise<void> {
    Object.assign(this.values, structuredClone(items));
  }

  async remove(keys: string | string[]): Promise<void> {
    for (const key of typeof keys === "string" ? [keys] : keys) {
      delete this.values[key];
    }
  }
}

type Listener<T extends unknown[]> = (...args: T) => unknown;

export type FakeTab = { id: number; url: string; windowId: number; index: number; active?: boolean };

// An answer the test releases when it wants to.
export type Held = { command: OffscreenCommand; release(answer?: unknown): void };

export type Background = {
  session: MemoryArea;
  local: MemoryArea;
  // Every command the offscreen document received, in order.
  offscreen: OffscreenCommand[];
  offscreenTypes(): string[];
  // The id the background gave the most recent offscreen Start.
  captureId(): string;
  // Commands of these types wait for `held` to be released instead of answering at once.
  hold: Set<OffscreenCommand["type"]>;
  held: Held[];
  // The offscreen document's answer to a command that is not held.
  answer: (command: OffscreenCommand) => unknown;
  // What each tab's panel was sent.
  overlay(tabId: number): OverlayMessage[];
  windowsCreated: Array<{ url?: string; type?: string }>;
  // Each time the panel was injected: into which tab, and what the background's persisted
  // state said at that moment - what a panel starting up then would be told.
  injections: Array<{ tabId: number; state: Record<string, unknown> }>;
  // A command from a panel in `tabId`, or from the toolbar popup when absent.
  command(message: ControlCommand, tabId?: number): Promise<BackgroundStatusResponse>;
  // An event posted by the offscreen document.
  event(message: RuntimeEvent): Promise<void>;
  tabCaptureStatus(tabId: number, status: string): void;
  tabLoading(tabId: number): void;
  tabComplete(tabId: number): void;
  tabRemoved(tabId: number): void;
  settle(ms?: number): Promise<void>;
  until(check: () => boolean, ms?: number): Promise<void>;
};

export async function loadBackground(tabs: FakeTab[] = [{ id: 1, url: "https://example.test/loeng", windowId: 1, index: 0, active: true }]) {
  const session = new MemoryArea();
  const local = new MemoryArea();
  const offscreen: OffscreenCommand[] = [];
  const overlays = new Map<number, OverlayMessage[]>();
  const windowsCreated: Background["windowsCreated"] = [];
  const injections: Background["injections"] = [];
  const runtimeListeners: Array<Listener<[unknown, chrome.runtime.MessageSender, (response: unknown) => void]>> = [];
  const listeners = {
    statusChanged: [] as Array<Listener<[{ tabId: number; status: string }]>>,
    updated: [] as Array<Listener<[number, { status?: string }]>>,
    removed: [] as Array<Listener<[number]>>,
    clicked: [] as Array<Listener<[FakeTab]>>
  };
  let documentOpen = false;

  const background: Background = {
    session,
    local,
    offscreen,
    offscreenTypes: () => offscreen.map((command) => command.type.replace("TRANSCRIBE_OFFSCREEN_", "")),
    captureId: () => {
      const start = offscreen.filter((command) => command.type === "TRANSCRIBE_OFFSCREEN_START").at(-1);
      if (!start || start.type !== "TRANSCRIBE_OFFSCREEN_START") {
        throw new Error("No capture was started");
      }
      return start.captureId;
    },
    hold: new Set(),
    held: [],
    answer: () => ({ ok: true }),
    overlay: (tabId) => overlays.get(tabId) ?? [],
    windowsCreated,
    injections,
    command: (message, tabId) =>
      new Promise((resolve) => {
        const tab = tabs.find((candidate) => candidate.id === tabId);
        const sender = tab ? ({ tab } as unknown as chrome.runtime.MessageSender) : ({} as chrome.runtime.MessageSender);
        for (const listener of runtimeListeners) {
          if (listener(message, sender, resolve as (response: unknown) => void) === true) {
            return;
          }
        }
        resolve(undefined as unknown as BackgroundStatusResponse);
      }),
    event: async (message) => {
      for (const listener of runtimeListeners) {
        listener(message, {} as chrome.runtime.MessageSender, () => undefined);
      }
      await background.settle();
    },
    tabCaptureStatus: (tabId, status) => listeners.statusChanged.forEach((listener) => listener({ tabId, status })),
    tabLoading: (tabId) => listeners.updated.forEach((listener) => listener(tabId, { status: "loading" })),
    tabComplete: (tabId) => listeners.updated.forEach((listener) => listener(tabId, { status: "complete" })),
    tabRemoved: (tabId) => listeners.removed.forEach((listener) => listener(tabId)),
    settle: (ms = 20) => new Promise((resolve) => setTimeout(resolve, ms)),
    until: async (check, ms = 3000) => {
      const started = performance.now();
      while (!check()) {
        if (performance.now() - started > ms) {
          throw new Error("Timed out waiting");
        }
        await new Promise((resolve) => setTimeout(resolve, 5));
      }
    }
  };

  const toOffscreen = (command: OffscreenCommand): Promise<unknown> => {
    offscreen.push(command);
    if (!background.hold.has(command.type)) {
      return Promise.resolve(background.answer(command));
    }
    return new Promise((resolve) => {
      background.held.push({ command, release: (answer = background.answer(command)) => resolve(answer) });
    });
  };

  const findTab = (tabId: number) => {
    const tab = tabs.find((candidate) => candidate.id === tabId);
    if (!tab) {
      throw new Error(`No tab with id: ${tabId}`);
    }
    return { ...tab };
  };

  vi.stubGlobal("chrome", {
    storage: { session, local },
    runtime: {
      getURL: (path: string) => `chrome-extension://test/${path}`,
      getContexts: async () => (documentOpen ? [{}] : []),
      lastError: undefined,
      sendMessage: (message: { target?: string }) =>
        message.target === "offscreen" ? toOffscreen(message as OffscreenCommand) : Promise.resolve(undefined),
      onMessage: { addListener: (listener: (typeof runtimeListeners)[number]) => void runtimeListeners.push(listener) }
    },
    offscreen: {
      createDocument: async () => {
        documentOpen = true;
      }
    },
    tabCapture: {
      getMediaStreamId: (options: { targetTabId: number }, callback: (id: string) => void) =>
        callback(`stream-${options.targetTabId}`),
      onStatusChanged: { addListener: (listener: (typeof listeners.statusChanged)[number]) => void listeners.statusChanged.push(listener) }
    },
    scripting: {
      executeScript: async (options: { target: { tabId: number } }) => {
        injections.push({ tabId: options.target.tabId, state: { ...session.values } });
        return [];
      }
    },
    tabs: {
      get: async (tabId: number) => findTab(tabId),
      query: async () => tabs.filter((tab) => tab.active).map((tab) => ({ ...tab })),
      update: async () => undefined,
      create: async () => undefined,
      sendMessage: async (tabId: number, message: OverlayMessage) => {
        const list = overlays.get(tabId) ?? [];
        list.push(message);
        overlays.set(tabId, list);
      },
      onUpdated: { addListener: (listener: (typeof listeners.updated)[number]) => void listeners.updated.push(listener) },
      onRemoved: { addListener: (listener: (typeof listeners.removed)[number]) => void listeners.removed.push(listener) }
    },
    windows: {
      get: async () => ({ left: 0, top: 0, width: 1200, height: 800 }),
      create: async (options: { url?: string; type?: string }) => void windowsCreated.push(options),
      update: async () => undefined
    },
    action: {
      setBadgeText: async () => undefined,
      setBadgeBackgroundColor: async () => undefined,
      setTitle: async () => undefined,
      setPopup: async () => undefined,
      openPopup: async () => undefined,
      onClicked: { addListener: (listener: (typeof listeners.clicked)[number]) => void listeners.clicked.push(listener) }
    }
  });

  vi.resetModules();
  await import("../background");
  await background.settle();
  return background;
}

export function statusOf(messages: OverlayMessage[]) {
  return messages.filter(
    (message): message is Extract<OverlayMessage, { type: "TRANSCRIBE_OVERLAY_STATUS" }> => message.type === "TRANSCRIBE_OVERLAY_STATUS"
  );
}
