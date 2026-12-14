// @vitest-environment jsdom
// A panel the user closed stays closed while this tab records nothing: coming back to the
// tab syncs its status, and a sync must repaint only a panel that is there, never build
// one (a step 4 change made it, by repainting the live line through ensureOverlay).
import { describe, expect, it } from "vitest";
import { loadPanel } from "./panel-fixture";

const host = () => document.getElementById("et-transcriber-host");

describe("a closed panel", () => {
  it("stays closed when the user comes back to the tab", async () => {
    const panel = await loadPanel();
    expect(host()).not.toBeNull();
    panel.byId<HTMLButtonElement>("et-transcriber-hide").click();
    await panel.settle();
    expect(host()).toBeNull();

    document.dispatchEvent(new Event("visibilitychange"));
    await panel.settle();
    expect(host()).toBeNull();
  });
});
