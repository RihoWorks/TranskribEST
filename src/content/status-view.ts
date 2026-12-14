// The status line: the state in Estonian, then the hints beside it - the pipeline's notes,
// the speaker work, the microphone mark, the time base and the mute - and the bars under it
// for the Stop-time clustering and the microphone level. What goes into the line is decided
// by `statusHints` from what the panel knows; drawing it keeps its nodes, so a button on it
// survives the repaints that come with every partial (ARCHITECTURE.md, stage 2.5).
import type { StatusDetailPart } from "../types/messages/common";
import type { DiarizationProgress } from "../types/messages/speaker";

const STATUS_ET: Record<string, string> = {
  Idle: "Ootel",
  "Loading model": "Laen mudelit",
  Listening: "Kuulan",
  "Waiting for audio": "Ootan heli",
  Error: "Viga"
};

export function statusLabel(status: string): string {
  return STATUS_ET[status] ?? status;
}

// `alert` marks a hint that must not be missed - the microphone being on.
export type StatusHint = { text: string; active: boolean; alert?: boolean; segments?: StatusHintSegment[]; title?: string; onClick?: () => void };
type StatusHintSegment = { text: string; active: boolean };

// Only the pipeline's progress notes, which begin with what it is doing. A looser match -
// any mention of "kõneleja" - took the panel's own warnings for progress, and outside a
// capture, where progress has no pill, they vanished: "selles kõnelejas on rohkem kui üks
// hääl", the very message that must not fail silently. The offscreen document types its
// parts (`kind`), so this only reads untyped details.
const SPEAKER_WORK_RE = /^(tuvastan|täpsustan) (kõnelejaid|konelejaid)/i;
const PASSIVE_DETAIL_RE = /klasterdamata/i;
const isSpeakerWorkPart = (part: StatusDetailPart) => part.kind === "speaker-work" || (!part.kind && SPEAKER_WORK_RE.test(part.text));

// What the line says, from what the panel knows.
export type StatusInput = {
  running: boolean;
  detail?: string;
  detailParts?: StatusDetailPart[];
  // The capture's source: whether it has media time, and what "vaigista" silences.
  mediaClock: boolean;
  mutes: "playback" | "source";
  // Which time base the timestamps are on now.
  timeSource: "media" | "elapsed";
  monitorMuted: boolean;
  // Said while the microphone is being switched on or off.
  micPending?: string;
  toggleMonitorMuted(): void;
};

export function statusHints(input: StatusInput): StatusHint[] {
  // The microphone is marked by its own switch, red while it listens; the status line
  // does not say it again.
  const { running, monitorMuted } = input;
  const detailParts: StatusDetailPart[] =
    input.detailParts ?? splitStatusParts(input.detail).map((text) => ({ text, active: !PASSIVE_DETAIL_RE.test(text) }));
  const speakerWorkActive = detailParts.some((part) => part.active && isSpeakerWorkPart(part));
  return [
    ...(running ? [{ text: "tuvastan kõnelejaid", active: speakerWorkActive }] : []),
    // A microphone's model loading is said on its own live line.
    ...detailParts
      .filter((part) => !isSpeakerWorkPart(part) && part.kind !== "mic-loading")
      .map((part) => ({ text: part.text, active: part.active })),
    ...(running && input.micPending ? [{ text: input.micPending, active: true }] : []),
    ...(running
      ? [
          // Tell the user whether timestamps use media time or elapsed capture time.
          input.mediaClock
            ? {
                text: "aeg: meedia | algusest",
                active: true,
                segments: [
                  { text: "aeg:", active: true },
                  { text: " meedia", active: input.timeSource === "media" },
                  { text: " | ", active: false },
                  { text: "algusest", active: input.timeSource === "elapsed" }
                ]
              }
            : { text: "aeg: algusest", active: true },
          // The tab's playback, for the listener only. The microphone's mute is its switch.
          ...(input.mutes === "playback"
            ? [
                {
                  text: monitorMuted ? "vaigistatud" : "vaigista",
                  active: monitorMuted,
                  title: monitorMuted
                    ? "Taasta selle vahekaardi heli minu jaoks (transkribeerimine jätkub)"
                    : "Vaigista see vahekaart minu jaoks (transkribeerimine jätkub taustal)",
                  onClick: () => input.toggleMonitorMuted()
                }
              ]
            : [])
        ]
      : [])
  ];
}

function splitStatusParts(detail?: string): string[] {
  if (!detail) {
    return [];
  }
  return detail
    .split(/\s+[^\p{L}\p{N}\s:,.()/-]+\s+/u)
    .map((part) => part.trim())
    .filter(Boolean);
}

const DIAR_PHASE_ET: Record<DiarizationProgress["phase"], string> = {
  pca: "Valmistan kõnelejate analüüsi ette",
  cluster: "Täpsustan kõnelejaid"
};

export function paintDiarizationProgress(box: HTMLElement, progress: DiarizationProgress | undefined): void {
  box.hidden = progress === undefined;
  if (!progress) {
    return;
  }
  const percent = Math.round(progress.fraction * 100);
  const label = box.querySelector<HTMLDivElement>(".et-diar-progress-label");
  const fill = box.querySelector<HTMLDivElement>(".et-diar-progress-fill");
  if (label) {
    // The segment count is the reason it is taking this long, so it belongs next to the
    // percentage rather than in a log nobody has open.
    label.textContent = `${DIAR_PHASE_ET[progress.phase]} — ${percent}%${
      progress.segments > 0 ? ` (${progress.segments} lõiku)` : ""
    }`;
  }
  if (fill) {
    fill.style.width = `${percent}%`;
  }
}

// A level between 0 and 1. Only the bar moves; nothing else repaints for it.
export function paintMicLevel(meter: HTMLElement, level: number): void {
  const fill = meter.querySelector<HTMLDivElement>(".et-mic-level-fill");
  if (fill) {
    fill.style.width = `${Math.round(Math.min(1, Math.max(0, level)) * 100)}%`;
  }
}

// The status line repaints on every partial - about four times a second while somebody is
// talking. Rebuilding it each time destroyed the "vaigista" button between a mousedown and
// its mouseup, and a click needs both on the same element, so the button answered only when
// a repaint happened not to fall between them. The nodes are therefore kept and only their
// text, classes and titles are updated; a rebuild happens when the row's shape changes.
type RenderedHint = {
  item: HTMLElement;
  dot: HTMLSpanElement;
  content: HTMLSpanElement;
  segments: HTMLSpanElement[];
  // The handler is re-read on every click, so a stable listener can call the latest one.
  click: { run?: () => void };
};
type RenderedStatus = {
  signature: string;
  main: HTMLDivElement;
  mainDot: HTMLSpanElement;
  mainText: HTMLSpanElement;
  hints: RenderedHint[];
};
const renderedStatus = new WeakMap<HTMLDivElement, RenderedStatus>();

// What forces a rebuild rather than an update: the number of hints, whether each is a
// button, and how many segments it holds. Text and active state never do.
function statusSignature(hints: StatusHint[]): string {
  return hints.map((hint) => `${hint.onClick ? "b" : "s"}${hint.segments?.length ?? -1}`).join("|");
}

export function renderStatusIndicators(target: HTMLDivElement, label: string, hints: StatusHint[], primaryActive: boolean) {
  const signature = statusSignature(hints);
  let rendered = renderedStatus.get(target);
  if (!rendered || rendered.signature !== signature || rendered.main.parentElement !== target) {
    rendered = buildStatusIndicators(target, hints, signature);
  }

  rendered.main.className = primaryActive ? "et-status-main et-status-main-active" : "et-status-main";
  rendered.mainDot.className = primaryActive ? "et-status-dot et-status-dot-active" : "et-status-dot";
  rendered.mainText.textContent = label;

  hints.forEach((hint, index) => {
    const slot = rendered.hints[index];
    slot.item.className = `et-status-hint${hint.active ? " et-status-hint-active" : ""}${hint.alert ? " et-status-hint-alert" : ""}`;
    slot.item.title = hint.title ?? "";
    slot.dot.className = hint.active ? "et-status-dot et-status-dot-active" : "et-status-dot";
    slot.click.run = hint.onClick;
    if (hint.segments) {
      hint.segments.forEach((segment, at) => {
        const span = slot.segments[at];
        span.className = segment.active ? "et-status-segment et-status-segment-active" : "et-status-segment";
        span.textContent = segment.text;
      });
    } else {
      slot.content.textContent = hint.text;
    }
  });
}

function buildStatusIndicators(target: HTMLDivElement, hints: StatusHint[], signature: string): RenderedStatus {
  target.replaceChildren();
  const main = document.createElement("div");
  const mainDot = statusDot(false);
  const mainText = statusText("");
  main.append(mainDot, mainText);
  target.append(main);

  const rendered: RenderedStatus = { signature, main, mainDot, mainText, hints: [] };
  if (hints.length === 0) {
    renderedStatus.set(target, rendered);
    return rendered;
  }
  const list = document.createElement("div");
  list.className = "et-status-hints";
  for (const hint of hints) {
    const click: RenderedHint["click"] = {};
    let item: HTMLElement;
    if (hint.onClick) {
      const button = document.createElement("button");
      button.type = "button";
      button.addEventListener("click", () => click.run?.());
      item = button;
    } else {
      item = document.createElement("span");
    }
    const dot = statusDot(false);
    const content = statusContent(hint);
    item.append(dot, content);
    list.append(item);
    const segments = Array.from(content.children) as HTMLSpanElement[];
    rendered.hints.push({ item, dot, content, segments, click });
  }
  target.append(list);
  renderedStatus.set(target, rendered);
  return rendered;
}

function statusDot(active: boolean): HTMLSpanElement {
  const dot = document.createElement("span");
  dot.className = active ? "et-status-dot et-status-dot-active" : "et-status-dot";
  return dot;
}

function statusText(text: string): HTMLSpanElement {
  const span = document.createElement("span");
  span.textContent = text;
  return span;
}

function statusContent(hint: StatusHint): HTMLSpanElement {
  if (!hint.segments) {
    return statusText(hint.text);
  }
  const content = document.createElement("span");
  content.className = "et-status-content";
  for (const segment of hint.segments) {
    const span = document.createElement("span");
    span.className = segment.active ? "et-status-segment et-status-segment-active" : "et-status-segment";
    span.textContent = segment.text;
    content.append(span);
  }
  return content;
}
