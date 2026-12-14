// The transcript drawn: a row per line, or a row per paragraph in the paragraph view, with
// its timestamp, speaker chip, confidence and bookmark flag, the dividers between shows, and
// editing a line's text in place. It draws from the TranscriptStore and keeps only the rows
// it drew; what a change means for the rest of the panel - the live line, the parked
// snapshot, the controls - is the panel's (ARCHITECTURE.md, stage 2.5).
import { UNIDENTIFIED_SPEAKER_ID } from "../types/messages/common";
import { paragraphStarts } from "./paragraphs";
import type { TranscriptLine, TranscriptStore } from "./transcript-store";
import { speakerNumber } from "./transcript-store";

// Below this cosine confidence the speaker attribution is shaky (near/under the
// new-speaker threshold), so the percentage is flagged in the UI.
const LOW_CONFIDENCE = 0.85;
// Per-speaker chip colors (by speaker number), distinct and legible on the dark
// panel. Wraps around past MAX_SPEAKERS.
const SPEAKER_COLORS = ["#5b9dff", "#4ade80", "#fbbf24", "#f472b6", "#a78bfa", "#22d3ee", "#fb923c", "#a3e635"];

export function speakerColor(speakerId?: string): string | undefined {
  const number = speakerNumber(speakerId);
  return number > 0 ? SPEAKER_COLORS[(number - 1) % SPEAKER_COLORS.length] : undefined;
}

// What drawing needs from the panel.
export type TranscriptViewPanel = {
  // The element the rows go into.
  container(): HTMLElement;
  // The paragraph view is on, and not stepped aside for text editing.
  grouped(): boolean;
  // Lines can be edited in place.
  editing(): boolean;
  // No capture is running: asked when an edit starts, not when the row was drawn.
  stopped(): boolean;
  canSeek(): boolean;
  seek(line: TranscriptLine): void;
  hideConfidence(): boolean;
  openSpeakerMenu(line: TranscriptLine, anchor: HTMLElement, paragraph?: TranscriptLine[]): void;
  // The bookmark flag at the end of a row, and opening a bookmark's note.
  markButton(line: TranscriptLine): HTMLElement;
  focusMark(line: TranscriptLine): void;
};

export class TranscriptView {
  // The row each line is drawn in. In the paragraph view every line of a paragraph maps to
  // the paragraph's one row.
  private readonly rows = new Map<TranscriptLine, HTMLDivElement>();
  // Each line's sentence in the paragraph view. Weak, and checked for being on screen before
  // use, so rows rebuilt or a view switched away leave nothing to clean up.
  private readonly sentences = new WeakMap<TranscriptLine, HTMLSpanElement>();

  constructor(
    private readonly store: TranscriptStore,
    private readonly panel: TranscriptViewPanel
  ) {}

  rowOf(line: TranscriptLine): HTMLDivElement | undefined {
    return this.rows.get(line);
  }

  // The line's own sentence while the paragraph view shows it.
  sentenceOf(line: TranscriptLine): HTMLSpanElement | undefined {
    const sentence = this.panel.grouped() ? this.sentences.get(line) : undefined;
    return sentence?.isConnected ? sentence : undefined;
  }

  // Lets go of every row, for a panel standing down.
  forget(): void {
    this.rows.clear();
  }

  // The newest line, drawn after the others - instead of the whole transcript rebuilt for
  // every arriving line, which made a capture quadratic in its own length. False when the
  // rows are not where they should be and the whole transcript has to be drawn.
  append(line: TranscriptLine, stopped: boolean): boolean {
    if (this.panel.grouped()) {
      return this.rerenderGroupedTail(this.store.lines.length - 1, stopped);
    }
    this.panel.container().append(...this.buildTranscriptNodes(line, stopped));
    return true;
  }

  // A line placed between others - said before a line already shown, as a microphone line
  // can be - drawn in its place. In the paragraph view the paragraphs are rebuilt from the
  // one before it on, since it may cut one in two. False when the whole transcript has to be
  // drawn.
  insert(line: TranscriptLine, index: number, stopped: boolean): boolean {
    if (this.panel.grouped()) {
      return index > 0 && this.rerenderGroupedTail(index - 1, stopped);
    }
    // The line after it has no divider: a line is never placed above one.
    const next = this.rows.get(this.store.lines[index + 1]);
    if (!next || next.parentElement !== this.panel.container()) {
      return false;
    }
    next.before(...this.buildTranscriptNodes(line, stopped));
    return true;
  }

  // These lines drawn again. False when a row is missing and the whole transcript has to be.
  refresh(lines: TranscriptLine[], stopped: boolean): boolean {
    if (this.panel.grouped()) {
      // A changed speaker can move paragraph boundaries, so the paragraphs are rebuilt from
      // the earliest changed line on rather than one row at a time.
      const wanted = new Set(lines);
      const from = this.store.lines.findIndex((line) => wanted.has(line));
      if (from < 0) {
        return false;
      }
      return this.rerenderGroupedTail(from, stopped);
    }
    for (const line of lines) {
      const current = this.rows.get(line);
      if (!current) {
        return false;
      }
      const replacement = this.buildTranscriptRow(line, stopped);
      this.rows.set(line, replacement);
      current.replaceWith(replacement);
    }
    return true;
  }

  // The whole transcript drawn again.
  render(stopped: boolean): void {
    this.rows.clear();
    const nodes = this.panel.grouped()
      ? this.buildGroupedNodes(0, paragraphStarts(this.store.lines), stopped)
      : this.store.lines.flatMap((line) => this.buildTranscriptNodes(line, stopped));
    this.panel.container().replaceChildren(...nodes);
  }

  private buildTranscriptRow(line: TranscriptLine, stopped: boolean): HTMLDivElement {
    const row = document.createElement("div");
    row.className = "et-line";

    const ts = this.buildTimestamp(line, stopped);

    const body = document.createElement("span");
    body.className = "et-text";
    body.textContent = line.text;
    if (stopped && this.panel.editing()) {
      body.classList.add("et-text-editable");
      body.tabIndex = 0;
      body.title = "Muuda teksti.";
      body.addEventListener("click", () => this.startInlineTextEdit(line, body));
      body.addEventListener("keydown", (event) => {
        // The row's own key only. The editor's Enter bubbles up here after it has closed the
        // editor, and would open it again at once.
        if (event.key === "Enter" && event.target === body) {
          event.preventDefault();
          this.startInlineTextEdit(line, body);
        }
      });
    }

    // Show provisional live labels, but wait until Stop to show confidence from final turns.
    const speaker = line.speakerId ? this.renderSpeakerButton(line, stopped) : undefined;
    const conf = stopped ? this.renderConfidence(line.speakerConfidence) : undefined;
    row.append(ts);
    if (speaker) {
      row.append(speaker);
    }
    if (conf) {
      row.append(conf);
    }
    row.append(body, this.panel.markButton(line));
    row.classList.toggle("et-marked", Boolean(line.mark));
    return row;
  }

  // One row for a paragraph: the first sentence's time and speaker, then every sentence in
  // its own span, so each still carries its own time and stays a unit for what comes later.
  private buildParagraphRow(lines: TranscriptLine[], stopped: boolean): HTMLDivElement {
    const first = lines[0];
    const row = document.createElement("div");
    row.className = "et-line et-para";
    row.append(this.buildTimestamp(first, stopped));
    const speaker = first.speakerId ? this.renderSpeakerButton(first, stopped, lines) : undefined;
    if (speaker) {
      row.append(speaker);
    }
    // The weakest sentence speaks for the paragraph: an average would hide the one line
    // that is doubtful, which is the one the flag is there to point at.
    const conf = stopped ? this.renderConfidence(lowestConfidence(lines)) : undefined;
    if (conf) {
      row.append(conf);
    }
    const body = document.createElement("span");
    body.className = "et-text";
    lines.forEach((line, index) => {
      if (index > 0) {
        body.append(" ");
      }
      const sentence = document.createElement("span");
      sentence.className = "et-sentence";
      sentence.textContent = line.text;
      sentence.title = line.ts;
      if (line.mark) {
        // A marked sentence opens its own note; the row's flag belongs to the last sentence.
        const mark = line.mark;
        sentence.classList.add("et-sentence-marked");
        sentence.title = `${line.ts} · ${mark.note ? `järjehoidja: „${mark.note}”` : "järjehoidja"}. Klõpsa, et märkust muuta.`;
        sentence.tabIndex = 0;
        sentence.addEventListener("click", () => this.panel.focusMark(line));
        sentence.addEventListener("keydown", (event) => {
          if (event.key === "Enter") {
            event.preventDefault();
            this.panel.focusMark(line);
          }
        });
      }
      this.sentences.set(line, sentence);
      body.append(sentence);
    });
    // One flag for the row, always for the last sentence: the one just heard while a capture
    // runs. A sentence further up is marked in the line view, where every line has its flag.
    const last = lines[lines.length - 1];
    row.append(body, this.panel.markButton(last));
    row.classList.toggle("et-marked", Boolean(last.mark));
    return row;
  }

  private buildTimestamp(line: TranscriptLine, stopped: boolean): HTMLSpanElement {
    const ts = document.createElement("span");
    ts.className = "et-ts";
    ts.textContent = line.ts;
    // Estimated timestamps remain clickable for verification and are marked as estimates.
    if (stopped && line.atMs !== undefined && this.panel.canSeek()) {
      ts.classList.add("et-ts-seek");
      if (line.timingSource !== "word") {
        ts.classList.add("et-ts-guessed");
      }
      ts.tabIndex = 0;
      ts.role = "button";
      ts.title = line.timingSource === "word" ? "Mine selle rea juurde." : "Mine selle rea juurde. Aeg on hinnanguline, mitte mõõdetud.";
      ts.addEventListener("click", () => this.panel.seek(line));
      ts.addEventListener("keydown", (event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          this.panel.seek(line);
        }
      });
    }
    return ts;
  }

  private buildTranscriptNodes(line: TranscriptLine, stopped: boolean): HTMLElement[] {
    const nodes: HTMLElement[] = [];
    if (line.marker) {
      nodes.push(buildDivider(line.marker));
    }
    const row = this.buildTranscriptRow(line, stopped);
    this.rows.set(line, row);
    nodes.push(row);
    return nodes;
  }

  // Paragraph rows for lines[from..]. `from` must open a paragraph; `starts` covers all of
  // the lines. Every line of a paragraph maps to its one row.
  private buildGroupedNodes(from: number, starts: readonly boolean[], stopped: boolean): HTMLElement[] {
    const all = this.store.lines;
    const nodes: HTMLElement[] = [];
    let index = from;
    while (index < all.length) {
      let end = index + 1;
      while (end < all.length && !starts[end]) {
        end += 1;
      }
      const lines = all.slice(index, end);
      if (lines[0].marker) {
        nodes.push(buildDivider(lines[0].marker));
      }
      const row = this.buildParagraphRow(lines, stopped);
      for (const line of lines) {
        this.rows.set(line, row);
      }
      nodes.push(row);
      index = end;
    }
    return nodes;
  }

  // Rebuilds the paragraph rows from the one holding lines[fromIndex] to the end. A new line
  // only touches the last paragraph and a rolling relabel only recent ones, so this stays the
  // size of the tail - never the whole transcript, which a lecture makes long. False when the
  // rows are not where they should be and the whole transcript has to be drawn.
  private rerenderGroupedTail(fromIndex: number, stopped: boolean): boolean {
    const all = this.store.lines;
    const el = this.panel.container();
    const starts = paragraphStarts(all);
    let from = Math.max(0, Math.min(fromIndex, all.length - 1));
    // Back to a line that opens a paragraph now AND opened its row before. A relabel can
    // split or join paragraphs, and an old row has to go whole, with everything after it.
    for (;;) {
      while (from > 0 && !starts[from]) {
        from -= 1;
      }
      const row = this.rows.get(all[from]);
      if (from > 0 && row && this.rows.get(all[from - 1]) === row) {
        from -= 1;
        continue;
      }
      break;
    }
    const firstRow = this.rows.get(all[from]);
    if (firstRow) {
      if (firstRow.parentElement !== el) {
        return false;
      }
      // The transcript holds only rows and dividers, in order: everything from here on goes.
      let node: ChildNode | null = all[from].marker && firstRow.previousSibling ? firstRow.previousSibling : firstRow;
      while (node) {
        const next: ChildNode | null = node.nextSibling;
        node.remove();
        node = next;
      }
    }
    for (let index = from; index < all.length; index += 1) {
      this.rows.delete(all[index]);
    }
    el.append(...this.buildGroupedNodes(from, starts, stopped));
    return true;
  }

  private startInlineTextEdit(line: TranscriptLine, body: HTMLElement) {
    if (!this.panel.editing() || !this.panel.stopped() || body.querySelector("textarea")) {
      return;
    }

    const original = line.text;
    const textarea = document.createElement("textarea");
    textarea.className = "et-text-editor";
    textarea.value = original;
    textarea.rows = Math.max(1, Math.min(8, Math.ceil(original.length / 42)));
    textarea.addEventListener("input", () => autosizeTextEditor(textarea));
    textarea.addEventListener("keydown", (event) => {
      if (event.key === "Escape") {
        event.preventDefault();
        finishInlineTextEdit(line, body, textarea, original);
      } else if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        finishInlineTextEdit(line, body, textarea);
      }
    });
    textarea.addEventListener("blur", () => finishInlineTextEdit(line, body, textarea));

    body.replaceChildren(textarea);
    body.classList.add("et-text-editing");
    textarea.focus();
    textarea.select();
    autosizeTextEditor(textarea);
  }

  // Live labels remain visible but are not editable until the Stop pass makes them final.
  // `paragraph` is set in the paragraph view: the chip heads those lines, so moving it
  // moves them all.
  private renderSpeakerButton(line: TranscriptLine, interactive: boolean, paragraph?: TranscriptLine[]): HTMLElement | undefined {
    if (!line.speakerId) {
      return undefined;
    }
    const speaker = document.createElement(interactive ? "button" : "span");
    speaker.className = interactive ? "et-speaker" : "et-speaker et-speaker-live";
    if (speaker instanceof HTMLButtonElement) {
      speaker.type = "button";
    }
    speaker.textContent = line.speakerLabel ?? "Kõneleja ?";
    const color = speakerColor(line.speakerId);
    if (color) {
      speaker.style.setProperty("--spk", color);
    }
    // A near match stays unnamed but is marked so the user can confirm it explicitly.
    if (line.speakerId === UNIDENTIFIED_SPEAKER_ID) {
      speaker.classList.add("et-speaker-unknown");
    }
    const suggested = this.store.suggestedNames.get(line.speakerId);
    if (suggested && !this.store.customLabels.has(line.speakerId)) {
      speaker.classList.add("et-speaker-suggested");
      speaker.textContent = `${line.speakerLabel ?? "Kõneleja ?"} ?`;
      speaker.title = `Sarnaneb salvestatud häälega: ${suggested}. Klõps: kinnita või jäta.`;
    } else {
      speaker.title = interactive
        ? "Klõps: ava kõneleja menüü."
        : "Esialgne oletus. Kõnelejad otsustatakse lõplikult Peata järel - siis saab neid ka muuta.";
    }
    if (interactive) {
      speaker.addEventListener("click", () => this.panel.openSpeakerMenu(line, speaker, paragraph));
    }
    return speaker;
  }

  // Cosine confidence flags uncertain assignments, but cannot detect a confidently wrong merge.
  private renderConfidence(confidence?: number): HTMLSpanElement | undefined {
    if (this.panel.hideConfidence()) {
      return undefined;
    }
    if (typeof confidence !== "number" || !Number.isFinite(confidence) || confidence <= 0) {
      return undefined;
    }
    const span = document.createElement("span");
    span.className = confidence < LOW_CONFIDENCE ? "et-conf et-conf-low" : "et-conf";
    span.textContent = `${Math.round(confidence * 100)}%`;
    span.title = "Diariseerimise kindlus: kui hästi see lõik sobis omistatud kõnelejaga.";
    return span;
  }
}

function lowestConfidence(lines: TranscriptLine[]): number | undefined {
  let lowest: number | undefined;
  for (const line of lines) {
    const value = line.speakerConfidence;
    if (typeof value === "number" && Number.isFinite(value) && value > 0 && (lowest === undefined || value < lowest)) {
      lowest = value;
    }
  }
  return lowest;
}

function buildDivider(marker: string): HTMLDivElement {
  const divider = document.createElement("div");
  divider.className = "et-divider";
  const label = document.createElement("span");
  label.textContent = marker;
  divider.append(label);
  // Source clocks cannot be compared across this boundary.
  divider.title = "Siit edasi tuleb tekst teisest allikast, nii et ajatemplid algavad uuesti nullist.";
  return divider;
}

// Editors already closed. Chrome blurs a focused element while taking it out of the page,
// so the blur of the editor Escape is closing arrives in the middle of that close - and,
// finding the editor still there, would save the text Escape has just thrown away.
const closedEditors = new WeakSet<HTMLTextAreaElement>();

function finishInlineTextEdit(line: TranscriptLine, body: HTMLElement, textarea: HTMLTextAreaElement, forcedText?: string) {
  if (closedEditors.has(textarea) || !body.contains(textarea)) {
    return;
  }
  closedEditors.add(textarea);
  const next = forcedText ?? textarea.value.replace(/\s+/g, " ").trim();
  line.text = next;
  body.textContent = next;
  body.classList.remove("et-text-editing");
}

function autosizeTextEditor(textarea: HTMLTextAreaElement) {
  textarea.style.height = "auto";
  textarea.style.height = `${textarea.scrollHeight}px`;
}
