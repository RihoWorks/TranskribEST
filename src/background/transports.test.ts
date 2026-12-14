import { describe, expect, it, vi } from "vitest";
import { OffscreenClient } from "./offscreen-client";
import { OverlayTransport } from "./overlay-transport";

describe("OverlayTransport", () => {
  it("shares an injection already in progress", async () => {
    let finish!: () => void;
    const injection = new Promise<void>((resolve) => {
      finish = resolve;
    });
    const executeScript = vi.fn(() => injection);
    const transport = new OverlayTransport(
      { executeScript } as unknown as typeof chrome.scripting,
      {} as typeof chrome.tabs,
      "assets/overlay.js"
    );

    const first = transport.ensure(7);
    const second = transport.ensure(7);
    expect(executeScript).toHaveBeenCalledTimes(1);
    finish();
    await Promise.all([first, second]);
  });

  it("reinjects once when the content script is missing", async () => {
    const sendMessage = vi.fn().mockRejectedValueOnce(new Error("no receiver")).mockResolvedValue(undefined);
    const executeScript = vi.fn().mockResolvedValue(undefined);
    const transport = new OverlayTransport(
      { executeScript } as unknown as typeof chrome.scripting,
      { sendMessage } as unknown as typeof chrome.tabs,
      "assets/overlay.js"
    );

    await transport.send(7, { target: "content", type: "TRANSCRIBE_OVERLAY_SHOW" });

    expect(executeScript).toHaveBeenCalledOnce();
    expect(sendMessage).toHaveBeenCalledTimes(2);
  });
});

describe("OffscreenClient", () => {
  it("shares creation of an offscreen document already in progress", async () => {
    let finish!: () => void;
    const creation = new Promise<void>((resolve) => {
      finish = resolve;
    });
    const createDocument = vi.fn(() => creation);
    const runtime = { getURL: (path: string) => `chrome-extension://test/${path}` } as typeof chrome.runtime;
    const client = new OffscreenClient(
      runtime,
      { createDocument } as unknown as typeof chrome.offscreen,
      undefined,
      "offscreen/offscreen.html"
    );

    const first = client.ensureDocument();
    const second = client.ensureDocument();
    expect(createDocument).toHaveBeenCalledTimes(1);
    finish();
    await Promise.all([first, second]);
  });
});
