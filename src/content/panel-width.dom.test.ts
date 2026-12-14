// @vitest-environment jsdom
import { beforeAll, describe, expect, it } from "vitest";
import { freshBackground, loadPanel, type Panel } from "./panel-fixture";

const WIDTH_KEY = "et-panel-width";

// jsdom does no layout, so the panel's CSS width rule is played here: the default 430 px
// is also the minimum, half the window the maximum.
beforeAll(() => {
  Element.prototype.setPointerCapture = () => undefined;
  const layout = HTMLElement.prototype.getBoundingClientRect;
  HTMLElement.prototype.getBoundingClientRect = function () {
    if (this.id !== "et-transcriber-overlay") {
      return layout.call(this);
    }
    const asked = Number.parseFloat(this.style.getPropertyValue("--et-width")) || 430;
    const width = Math.min(Math.max(430, asked), window.innerWidth / 2);
    return { width, height: 600, top: 0, left: window.innerWidth - width, right: window.innerWidth, bottom: 600, x: 0, y: 0, toJSON: () => ({}) };
  };
});

const container = (panel: Panel) => panel.byId("et-transcriber-overlay");
const width = (panel: Panel) => container(panel).getBoundingClientRect().width;
const handle = (panel: Panel) => {
  const element = panel.root.querySelector<HTMLElement>(".et-resize");
  if (!element) {
    throw new Error("No resize handle");
  }
  return element;
};

function pointer(type: string, clientX: number): MouseEvent {
  const event = new MouseEvent(type, { button: 0, clientX, bubbles: true });
  Object.defineProperty(event, "pointerId", { value: 1 });
  return event;
}

describe("the panel's width", () => {
  it("widens when its left edge is dragged left, within half the window, and is remembered", async () => {
    const background = freshBackground();
    const panel = await loadPanel(background);
    expect(width(panel)).toBe(430);

    handle(panel).dispatchEvent(pointer("pointerdown", 500));
    handle(panel).dispatchEvent(pointer("pointermove", 450));
    handle(panel).dispatchEvent(pointer("pointerup", 450));
    await panel.settle();
    expect(width(panel)).toBe(480);
    expect(background.stored[WIDTH_KEY]).toBe(480);

    // Past half the window, it stops there - and stores the limit, not the overshoot.
    handle(panel).dispatchEvent(pointer("pointerdown", 500));
    handle(panel).dispatchEvent(pointer("pointermove", 0));
    handle(panel).dispatchEvent(pointer("pointerup", 0));
    await panel.settle();
    expect(width(panel)).toBe(window.innerWidth / 2);
    expect(background.stored[WIDTH_KEY]).toBe(window.innerWidth / 2);

    const reloaded = await loadPanel(background);
    await reloaded.settle();
    expect(width(reloaded)).toBe(window.innerWidth / 2);
  });

  it("never goes below the default, and double-click puts the default back", async () => {
    const background = freshBackground({ stored: { [WIDTH_KEY]: 500 } });
    const panel = await loadPanel(background);
    await panel.settle();
    expect(width(panel)).toBe(500);

    handle(panel).dispatchEvent(pointer("pointerdown", 500));
    handle(panel).dispatchEvent(pointer("pointermove", 900));
    handle(panel).dispatchEvent(pointer("pointerup", 900));
    await panel.settle();
    expect(width(panel)).toBe(430);

    handle(panel).dispatchEvent(new MouseEvent("dblclick", { bubbles: true }));
    await panel.settle();
    expect(container(panel).style.getPropertyValue("--et-width")).toBe("");
    expect(WIDTH_KEY in background.stored).toBe(false);
  });

  it("steps by 20 px from the keyboard", async () => {
    const background = freshBackground();
    const panel = await loadPanel(background);
    for (let press = 0; press < 3; press += 1) {
      handle(panel).dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowLeft", bubbles: true }));
    }
    await panel.settle();
    expect(width(panel)).toBe(490);
    expect(background.stored[WIDTH_KEY]).toBe(490);
    handle(panel).dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true }));
    await panel.settle();
    expect(width(panel)).toBe(470);
  });
});
