// @vitest-environment jsdom
import { describe, expect, it } from "vitest";
import { finalLine, freshBackground, loadPanel, rows } from "./panel-fixture";

describe("reinjecting the panel", () => {
  it("leaves one panel's listeners, however many times it is injected", async () => {
    const background = freshBackground();
    const first = await loadPanel(background);
    const once = first.listenerCounts();
    expect(once.runtime).toBe(1);

    let panel = first;
    for (let injection = 0; injection < 10; injection += 1) {
      panel = await loadPanel(background);
    }
    expect(panel.listenerCounts()).toEqual(once);

    // The newest one is the one still listening.
    panel.byId<HTMLButtonElement>("et-transcriber-start").click();
    await panel.settle();
    panel.send(finalLine("Viimane paneel kuuleb.", 1000, 1));
    await panel.settle();
    expect(rows(panel)).toEqual([["Kõneleja 1", "Viimane paneel kuuleb."]]);
  });
});
