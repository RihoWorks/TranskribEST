// Bookmarks: lines flagged to come back to. A row shows only that it is marked, with the
// flag at its end; the list above the transcript is where they are read, annotated, found
// again in the transcript and removed. The mark lives on the line itself, so it is parked,
// restored and exported with it (ARCHITECTURE.md, stage 2.5).
import type { TranscriptLine, TranscriptStore } from "./transcript-store";

// What bookmarks need from the panel.
export type MarksPanel = {
  // The list's box, and the transcript whose scrolling it must not disturb.
  box(): HTMLElement;
  transcript(): HTMLElement;
  // What has focus in the panel, so a note being typed is never overwritten.
  activeElement(): Element | null | undefined;
  // Where a line is on screen: its sentence in the paragraph view, else its row.
  locate(line: TranscriptLine): HTMLElement | undefined;
  // The line's row must be drawn again: its flag, or the note in its tooltip, changed.
  lineChanged(line: TranscriptLine): void;
  // The transcript changed without its rows: park it.
  park(): void;
};

// A transcript that was following the newest line keeps following it.
export function isNearBottom(el: HTMLElement): boolean {
  return el.scrollHeight - el.scrollTop - el.clientHeight < 60;
}

export function keepAtBottom(el: HTMLElement, nearBottom: boolean): void {
  if (nearBottom) {
    el.scrollTop = el.scrollHeight;
  }
}

export class Marks {
  private readonly items = new Map<TranscriptLine, HTMLDivElement>();
  private open = true;

  constructor(
    private readonly store: TranscriptStore,
    private readonly panel: MarksPanel
  ) {}

  // Lets go of every list entry, for a panel standing down.
  forget(): void {
    this.items.clear();
  }

  // The flag at the end of a row: adds a bookmark, or opens the one there.
  button(line: TranscriptLine): HTMLButtonElement {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "et-mark";
    button.textContent = "⚑";
    if (line.mark) {
      button.setAttribute("aria-label", "Järjehoidja");
      button.title = `${line.mark.note ? `Järjehoidja: „${line.mark.note}”` : "Järjehoidja"}. Klõpsa, et märkust muuta.`;
      button.addEventListener("click", () => this.focus(line));
    } else {
      button.setAttribute("aria-label", "Lisa järjehoidja");
      button.title = "Lisa sellele reale järjehoidja";
      button.addEventListener("click", () => this.mark(line));
    }
    return button;
  }

  mark(line: TranscriptLine): void {
    if (!line.mark) {
      line.mark = {};
      this.panel.lineChanged(line);
    }
    this.focus(line);
  }

  // Opens the list at this line's note.
  focus(line: TranscriptLine): void {
    this.open = true;
    this.render();
    const item = this.items.get(line);
    item?.scrollIntoView({ block: "nearest" });
    item?.querySelector<HTMLInputElement>(".et-mark-note")?.focus();
  }

  toggleOpen(): void {
    this.open = !this.open;
    this.render();
  }

  render(): void {
    const marked = this.store.lines.filter((line) => line.mark);
    const box = this.panel.box();
    // The list takes its height from the transcript. A transcript that was following the newest
    // line must keep following it, or the first mark during a capture stops the scrolling.
    const el = this.panel.transcript();
    const nearBottom = isNearBottom(el);
    const head = box.querySelector<HTMLButtonElement>(".et-marks-head");
    const list = box.querySelector<HTMLDivElement>(".et-marks-list");
    const wanted = new Set(marked);
    for (const line of [...this.items.keys()]) {
      if (!wanted.has(line)) {
        this.items.delete(line);
      }
    }
    box.hidden = marked.length === 0;
    if (!head || !list) {
      keepAtBottom(el, nearBottom);
      return;
    }
    head.textContent = `${this.open ? "▾" : "▸"} Järjehoidjad (${marked.length})`;
    head.setAttribute("aria-expanded", String(this.open));
    list.hidden = !this.open;
    const items = marked.map((line) => {
      let item = this.items.get(line);
      if (!item) {
        item = this.buildItem(line);
        this.items.set(line, item);
      }
      this.paintItem(item, line);
      return item;
    });
    // Re-insert only when the set or its order changed: moving a node blurs a note being typed.
    const current = Array.from(list.children);
    if (current.length !== items.length || current.some((node, index) => node !== items[index])) {
      list.replaceChildren(...items);
    }
    keepAtBottom(el, nearBottom);
  }

  private unmark(line: TranscriptLine): void {
    delete line.mark;
    this.panel.lineChanged(line);
    this.render();
  }

  // Scroll the transcript to a line and flash it, so it is found in a long lecture. In the
  // paragraph view the sentence itself, not its row: a two-minute paragraph is taller than
  // the transcript, and its last sentence would stay out of sight.
  private reveal(line: TranscriptLine): void {
    const target = this.panel.locate(line);
    if (!target) {
      return;
    }
    target.scrollIntoView({ block: "center", behavior: "smooth" });
    target.classList.remove("et-flash");
    // Restart the animation when the same line is picked twice in a row.
    void target.offsetWidth;
    target.classList.add("et-flash");
  }

  private buildItem(line: TranscriptLine): HTMLDivElement {
    const item = document.createElement("div");
    item.className = "et-mark-item";
    const time = document.createElement("button");
    time.type = "button";
    time.className = "et-mark-time";
    time.title = "Näita seda rida transkriptis.";
    time.addEventListener("click", () => this.reveal(line));
    const excerpt = document.createElement("span");
    excerpt.className = "et-mark-excerpt";
    excerpt.addEventListener("click", () => this.reveal(line));
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "et-mark-remove";
    remove.textContent = "×";
    remove.setAttribute("aria-label", "Eemalda järjehoidja");
    remove.title = "Eemalda järjehoidja";
    remove.addEventListener("click", () => this.unmark(line));
    const note = document.createElement("input");
    note.type = "text";
    note.className = "et-mark-note";
    note.placeholder = "märkus (valikuline)";
    note.maxLength = 500;
    note.addEventListener("input", () => {
      if (line.mark) {
        line.mark.note = note.value;
        this.panel.park();
      }
    });
    note.addEventListener("change", () => {
      if (!line.mark) {
        return;
      }
      const clean = note.value.replace(/\s+/g, " ").trim();
      line.mark = clean ? { note: clean } : {};
      note.value = clean;
      // The row's tooltip carries the note.
      this.panel.lineChanged(line);
    });
    note.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === "Escape") {
        event.preventDefault();
        note.blur();
      }
    });
    item.append(time, excerpt, remove, note);
    return item;
  }

  private paintItem(item: HTMLDivElement, line: TranscriptLine): void {
    const time = item.querySelector<HTMLButtonElement>(".et-mark-time");
    const excerpt = item.querySelector<HTMLSpanElement>(".et-mark-excerpt");
    const note = item.querySelector<HTMLInputElement>(".et-mark-note");
    if (time) {
      time.textContent = line.ts;
    }
    if (excerpt) {
      excerpt.textContent = `${line.speakerLabel ? `${line.speakerLabel}: ` : ""}${line.text}`;
      excerpt.title = excerpt.textContent;
    }
    // Never overwrite a note while it is being typed.
    if (note && this.panel.activeElement() !== note) {
      note.value = line.mark?.note ?? "";
    }
  }
}
