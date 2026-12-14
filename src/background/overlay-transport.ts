import type { OverlayMessage } from "../types/messages/overlay";

export class OverlayTransport {
  private readonly injections = new Map<number, Promise<void>>();

  constructor(
    private readonly scripting: typeof chrome.scripting,
    private readonly tabs: typeof chrome.tabs,
    private readonly scriptPath: string
  ) {}

  async ensure(tabId: number): Promise<void> {
    const running = this.injections.get(tabId);
    if (running) {
      return running;
    }
    // The overlay bundle contains its CSS, so one injected artifact cannot drift out of
    // step with a separately built stylesheet.
    const injection = this.scripting
      .executeScript({ target: { tabId }, files: [this.scriptPath] })
      .then(() => undefined)
      .finally(() => {
        this.injections.delete(tabId);
      });
    this.injections.set(tabId, injection);
    return injection;
  }

  async send(tabId: number, message: OverlayMessage): Promise<void> {
    try {
      await this.tabs.sendMessage(tabId, message);
    } catch (error) {
      console.warn("[TranskribEST] overlay message failed, reinjecting", error);
      await this.ensure(tabId);
      await this.tabs.sendMessage(tabId, message);
    }
  }

  forget(tabId: number): void {
    this.injections.delete(tabId);
  }
}
