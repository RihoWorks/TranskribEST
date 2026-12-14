import overlayCss from "./overlay.css?inline";
import { downloadTranscriptJson, downloadTranscriptSrt, downloadTranscriptTxt } from "./export";
import { paragraphStarts } from "./paragraphs";
import type { AsrTimingDiagnostics } from "../types/messages/asr";
import { UNIDENTIFIED_SPEAKER_ID } from "../types/messages/common";
import type { CaptureSource, SpeakerAssignment, StatusDetailPart } from "../types/messages/common";
import type { BackgroundStatusResponse, ControlCommand } from "../types/messages/control";
import type { OverlayMessage, TranscriptSnapshot } from "../types/messages/overlay";
import type { LineBoundaryJoin, TextRepairDiagnostics } from "../types/messages/segmenter";
import type { DiarizationDiagnostics, DiarizationProgress, StoredVoiceSummary } from "../types/messages/speaker";
import type { VadSpeechRegion, VadSummary } from "../types/messages/vad";
import type { BoundaryRepairDiagnostics } from "./boundary-joins";
import {
  paintRememberVoices as paintRememberVoiceButton,
  renderVoiceList as renderVoiceMemoryList,
  type VoicePanelActions,
  type VoicePanelState
} from "./voice-panel";
import { createSpeakerMenu, type SpeakerMenuActions, type SpeakerMenuState } from "./speaker-menu";
import { ClockBridge, currentLatency, formatElapsed, formatLatency, type CarriedClock } from "./clock";
import { DEFAULT_CAPTURE_SOURCE, isCaptureSource, traitsOf } from "../shared/capture-source";
import {
  defaultSpeakerLabel,
  markerStamp,
  TranscriptStore,
  type TranscriptLine,
  type TranscriptSection
} from "./transcript-store";
import { speakerColor, TranscriptView } from "./transcript-view";
import { isNearBottom, keepAtBottom, Marks } from "./marks";
import {
  paintDiarizationProgress as paintDiarizationBar,
  paintMicLevel as paintMicLevelBar,
  renderStatusIndicators,
  statusHints,
  statusLabel
} from "./status-view";

// Reinjection creates another module instance on the same page. Only the newest generation
// may own the shared DOM and listeners; older instances retire on their next event.
const GENERATION_KEY = "__transkribeerijaGeneration";
const generationScope = window as unknown as Record<string, number | undefined>;
const generation = (generationScope[GENERATION_KEY] ?? 0) + 1;
generationScope[GENERATION_KEY] = generation;
const isCurrentInstance = () => generationScope[GENERATION_KEY] === generation;
// Said by each new instance as it loads, so older ones stand down now - taking their
// listeners with them - rather than on whatever event reaches them next.
const SUPERSEDED_EVENT = "transkribeerija-superseded";
document.dispatchEvent(new CustomEvent(SUPERSEDED_EVENT));

const OVERLAY_HOST_ID = "et-transcriber-host";
// The speaker a microphone added to a tab capture gives its lines; see MICROPHONE_SPEAKER.
const MICROPHONE_SPEAKER_ID = "microphone";
const OVERLAY_ID = "et-transcriber-overlay";
const PANEL_ID = "et-transcriber-panel";
const STATUS_ID = "et-transcriber-status";
const TRANSCRIPT_ID = "et-transcriber-transcript";
const ORIGIN_ID = "et-transcriber-origin";
const LIVE_ID = "et-transcriber-live";
// The microphone's own live line, while it is a second channel of a tab capture.
const LIVE_MIC_ID = "et-transcriber-live-mic";
const LATENCY_ID = "et-transcriber-latency";
const START_ID = "et-transcriber-start";
const CLEAR_ID = "et-transcriber-clear";
const EDIT_TEXT_ID = "et-transcriber-edit-text";
const PARAGRAPH_VIEW_ID = "et-transcriber-paragraph-view";
const MARK_LAST_ID = "et-transcriber-mark-last";
const MARKS_ID = "et-transcriber-marks";
const DOWNLOAD_TXT_ID = "et-transcriber-download-txt";
const DOWNLOAD_SRT_ID = "et-transcriber-download-srt";
const DOWNLOAD_JSON_ID = "et-transcriber-download-json";
const EXPORT_GROUP_ID = "et-transcriber-export";
const EXPORT_SCOPE_ID = "et-transcriber-export-scope";
const DIAR_PROGRESS_ID = "et-transcriber-diar-progress";
const REMEMBER_VOICES_ID = "et-transcriber-remember-voices";
const VOICE_LIST_ID = "et-transcriber-voice-list";
const UNDO_MERGE_ID = "et-transcriber-undo-merge";
const FOCUS_TAB_ID = "et-transcriber-focus-tab";
const COLLAPSE_ID = "et-transcriber-collapse";
const HIDE_ID = "et-transcriber-hide";
const INFO_ID = "et-transcriber-info";
const SPEAKER_SELECT_ID = "et-transcriber-speakers";
const SOURCE_ID = "et-transcriber-source";
const MIC_LEVEL_ID = "et-transcriber-mic-level";
const PANEL_VERSION = "44";
let overlayHost: HTMLDivElement | undefined;
let overlayRoot: ShadowRoot | undefined;
const stopOverlayKeyboardPropagation = (event: Event) => event.stopPropagation();
type OverlayParts = {
  container: HTMLDivElement;
  status: HTMLDivElement;
  transcript: HTMLDivElement;
  live: HTMLDivElement;
  liveMic: HTMLDivElement;
  latency: HTMLDivElement;
  micLevel: HTMLSpanElement;
  start: HTMLButtonElement;
  clear: HTMLButtonElement;
  editText: HTMLButtonElement;
  paragraphView: HTMLButtonElement;
  markLast: HTMLButtonElement;
  marks: HTMLDivElement;
  downloadTxt: HTMLButtonElement;
  undoMerge: HTMLButtonElement;
  focusTab: HTMLButtonElement;
  hide: HTMLButtonElement;
  downloadSrt: HTMLButtonElement;
  downloadJson: HTMLButtonElement;
  exportGroup: HTMLDivElement;
  exportScope: HTMLSelectElement;
  diarProgress: HTMLDivElement;
  rememberVoices: HTMLButtonElement;
  voiceList: HTMLDivElement;
  origin: HTMLDivElement;
};
type OverlayTextMessage = Extract<OverlayMessage, { type: "TRANSCRIBE_OVERLAY_TEXT" }>;

// The lines, their speakers' names and voice links, and where the transcript came from.
const transcript = new TranscriptStore({
  toMediaMs: (audioMs) => audioToMediaMs(audioMs),
  bridgedSpan: (audioStartMs, audioEndMs) => bridgedSpan(audioStartMs, audioEndMs),
  pausedMsAt: (audioMs) => clockBridge.pausedMsAt(audioMs),
  speechEndAt: (ms) => measuredSpeechEndAt(ms),
  source: () => recordingSource,
  pageTitle: () => pageTitle(),
  host: () => location.host
});
// The transcript drawn.
const view: TranscriptView = new TranscriptView(transcript, {
  container: () => ensureOverlay().transcript,
  grouped: () => groupedView(),
  editing: () => textEditMode,
  stopped: () => isStopped(),
  canSeek: () => clockBridge.canSeek(),
  seek: (line) => seekToLine(line),
  hideConfidence: () => hideConfidence(),
  openSpeakerMenu: (line, anchor, paragraph) => toggleSpeakerMenu(line, anchor, paragraph),
  markButton: (line) => marks.button(line),
  focusMark: (line) => marks.focus(line)
});
// Bookmarks and their list.
const marks: Marks = new Marks(transcript, {
  box: () => ensureOverlay().marks,
  transcript: () => ensureOverlay().transcript,
  activeElement: () => overlayRoot?.activeElement,
  locate: (line) => view.sentenceOf(line) ?? view.rowOf(line),
  lineChanged: (line) => refreshTranscriptRows([line]),
  park: () => parkTranscript()
});
let textEditMode = false;
// One speaker's consecutive sentences shown as one paragraph. A view only: lines remain the
// unit of timing, speaker and editing, so switching back loses nothing. Remembered per
// browser, not per page.
let paragraphView = false;
const PARAGRAPH_VIEW_KEY = "et-view-paragraphs";
// The panel's width when the user has dragged it wider, in pixels. Absent means the default.
// The CSS keeps it between the default and half the window, so a stored width that no
// longer fits a smaller window is simply narrowed.
const PANEL_WIDTH_KEY = "et-panel-width";
const PANEL_WIDTH_STEP = 20;
// Editing works on single lines, so the paragraph view steps aside while it is on.
const groupedView = () => paragraphView && !textEditMode;
let collapsed = false;
const menuState: { speakerMenu?: HTMLDivElement; menuLine?: TranscriptLine } = {};
const statusState: {
  last: string;
  detail?: string;
  detailParts?: StatusDetailPart[];
  capturingElsewhere: boolean;
} = {
  last: "Idle",
  capturingElsewhere: false
};
// Dismissal persists while this tab is idle. An active capture always reopens the panel
// so transcription cannot continue invisibly.
let dismissed = false;
let visibilitySyncBound = false;
const diagnosticsState: {
  asrTiming?: AsrTimingDiagnostics;
  textRepair?: TextRepairDiagnostics;
  boundary?: BoundaryRepairDiagnostics;
  diarization?: DiarizationDiagnostics;
  diarizationProgress?: DiarizationProgress;
} = {};
// Speech stretches as the VAD measured them, on the offscreen audio clock. Collected for
// comparison against the line spans the pipeline actually ships; nothing reads them.
let vadRegions: VadSpeechRegion[] = [];
// Latest counters from the VAD. Compared against `vadRegions.length` in the export, this
// says whether a missing region was never produced or was lost on the way here.
let vadSummary: VadSummary | undefined;
// Mutes tab playback for the listener only; capture/transcription keep running
// in the background regardless (see setStatus's status-line hint).
let monitorMuted = false;
// Tab audio or the microphone for the NEXT capture. The background owns the choice; this
// mirrors its answers. Nothing about a capture already running or finished may read it -
// that is `recordingSource`.
let captureSource: CaptureSource = DEFAULT_CAPTURE_SOURCE;
// The source of the capture running now, or of the last one: fixed at Start, and what
// every decision during and after a capture asks (see shared/capture-source.ts).
let recordingSource: CaptureSource = DEFAULT_CAPTURE_SOURCE;
let activeCaptureId: string | undefined;
// The panel's own microphone mute, as the background last reported it.
let micMuted = false;
// The microphone switched on beside the tab: chosen before Start (joined right after it),
// or the running tab capture's own, as the background reports it. Never remembered past a
// capture - a microphone left on from last time is exactly the surprise this avoids.
let micWanted = false;
let micOn = false;
// Said while the microphone is being switched on or off.
let micPending: string | undefined;
// Cross-recording voice memory is opt-in because voice prints persist after audio is gone.
const voiceState = {
  rememberVoices: false,
  storedVoices: 0,
  storedVoiceList: [] as StoredVoiceSummary[],
  voiceListOpen: false,
  expandedVoice: undefined as string | undefined,
  forgetArmed: false,
  stopPending: false
};
// Which part of the transcript the export buttons act on. "all" until the user picks
// otherwise, and meaningless - so hidden - while there is only one part.
let exportScope: "all" | number = "all";

const clockBridge = new ClockBridge({
  isCurrentInstance,
  retireInstance,
  onReanchor: () => {
    transcript.forgetLineStarts();
    forgetLatency();
  },
  onProbe: () => updateLatencyDisplay()
});

// A superseded injection releases listeners without touching the new instance's DOM or
// overwriting its parked transcript with stale state.
let retired = false;
function retireInstance() {
  if (retired) {
    return;
  }
  retired = true;
  // What the page and the runtime hold on to. Left registered, each would keep this whole
  // instance alive for the life of the page, one more copy per reinjection.
  chrome.runtime.onMessage.removeListener(onRuntimeMessage);
  window.removeEventListener("beforeunload", onBeforeUnload);
  window.removeEventListener("pagehide", onPageHide);
  document.removeEventListener("visibilitychange", onVisibilityChange);
  document.removeEventListener(SUPERSEDED_EVENT, onSuperseded);
  closeSpeakerMenu();
  setClockProbe(false);
  if (saveTimer !== undefined) {
    window.clearTimeout(saveTimer);
    saveTimer = undefined;
  }
  // The listener the runtime holds is what makes this instance uncollectable, so the point
  // is to leave nothing large hanging off it.
  transcript.clear();
  // Keyed by the line objects above and holding their DOM rows, so emptying the list alone
  // frees neither.
  view.forget();
  marks.forget();
  vadRegions = [];
  voiceState.storedVoiceList = [];
  clockBridge.reset();
  diagnosticsState.asrTiming = undefined;
  diagnosticsState.textRepair = undefined;
  diagnosticsState.boundary = undefined;
  diagnosticsState.diarization = undefined;
  diagnosticsState.diarizationProgress = undefined;
  vadSummary = undefined;
  console.debug(`[TranskribEST] overlay instance ${generation} stood down for a newer one`);
}

// The transcript cut at its dividers; the export selector stays out of the way while there
// is only one.
function transcriptSections(): TranscriptSection[] {
  return transcript.sections();
}

function scopedLines(): TranscriptLine[] {
  const sections = transcriptSections();
  if (exportScope === "all" || sections.length < 2) {
    return transcript.lines;
  }
  return sections[exportScope]?.lines ?? transcript.lines;
}

// Park panel state in the background. Debouncing avoids a storage round trip per line;
// the live panel remains authoritative between writes.
let saveTimer: number | undefined;
function transcriptSnapshot(): TranscriptSnapshot {
  return { ...transcript.snapshot(), ...clockCarry(clockBridge.carry()) };
}

function clockCarry(carried: CarriedClock | undefined): { clockOffsetMs?: number } {
  return carried ? { clockOffsetMs: carried.offsetMs } : {};
}

function sendSnapshot(snapshot: TranscriptSnapshot) {
  void chrome.runtime
    .sendMessage({ target: "background", type: "TRANSCRIBE_SAVE_TRANSCRIPT", snapshot } satisfies ControlCommand)
    .catch(() => undefined);
}

function parkTranscript() {
  if (saveTimer !== undefined) {
    return;
  }
  saveTimer = window.setTimeout(() => {
    saveTimer = undefined;
    // Never let a superseded instance overwrite the live instance's snapshot.
    if (!isCurrentInstance()) {
      retireInstance();
      return;
    }
    sendSnapshot(transcriptSnapshot());
  }, 1000);
}

// Clearing bypasses the debounce so navigation cannot restore a deliberately deleted transcript.
function parkTranscriptNow() {
  if (saveTimer !== undefined) {
    window.clearTimeout(saveTimer);
    saveTimer = undefined;
  }
  sendSnapshot(transcriptSnapshot());
}

// Whether this panel itself has started a capture. A panel injected into an existing
// capture must still be allowed to restore its transcript.
let captureStartedHere = false;

// Called once, at injection: a freshly injected panel has no memory of its own, so it asks
// rather than starting empty and letting the user conclude the transcript was lost.
async function restoreTranscript() {
  const snapshot = (await chrome.runtime
    .sendMessage({ target: "background", type: "TRANSCRIBE_LOAD_TRANSCRIPT" } satisfies ControlCommand)
    .catch(() => undefined)) as TranscriptSnapshot | undefined;
  // Restore is asynchronous; a capture started meanwhile makes the parked state stale.
  if (!snapshot || snapshot.lines.length === 0 || transcript.lines.length > 0 || captureStartedHere) {
    return;
  }
  transcript.restore(snapshot);
  clockBridge.adoptCarried(snapshot.clockOffsetMs !== undefined ? { offsetMs: snapshot.clockOffsetMs } : undefined);
  // Refresh drain still belongs to the restored capture. Only an Idle -> active edge
  // starts a new section.
  renderTranscript();
  updateControls();
}

function renderOrigin(parts = ensureOverlay()) {
  const el = parts.origin;
  if (!transcript.origin || transcript.lines.length === 0) {
    el.hidden = true;
    el.textContent = "";
    return;
  }
  // A memo came from no page, so there is no page to have left.
  const elsewhere = transcript.origin.host !== undefined && transcript.origin.host !== location.host;
  el.hidden = false;
  el.classList.toggle("et-origin-elsewhere", elsewhere);
  const when = markerStamp(transcript.origin.at);
  const where = transcript.origin.title || transcript.origin.host || "";
  el.textContent = elsewhere ? `${where} · alates ${when} · oled nüüd mujal` : `${where} · alates ${when}`;
  el.title = elsewhere
    ? `See transkript on pärit lehelt ${transcript.origin.host} ja jäi alles, kui sa siia tulid. "Tühjenda" kustutab ta.`
    : `Transkripti esimene rida saabus kell ${when}.`;
}

function ensureOverlay(): OverlayParts {
  if (!overlayHost?.isConnected || !overlayRoot) {
    const connectedHost = document.getElementById(OVERLAY_HOST_ID);
    const superseded = overlayRoot && overlayHost && connectedHost && connectedHost !== overlayHost;
    if (superseded) {
      // An async callback from the retired generation may still finish after reinjection.
      // Let it paint only into its detached tree; it must not remove the newer host.
      retireInstance();
    } else {
      // A reinjected content script cannot reopen a closed root. Replace the previous
      // generation's host and recover visible state from the background snapshot.
      document.getElementById(OVERLAY_ID)?.remove();
      connectedHost?.remove();
      overlayHost = document.createElement("div");
      overlayHost.id = OVERLAY_HOST_ID;
      overlayHost.style.all = "initial";
      overlayRoot = overlayHost.attachShadow({ mode: "closed" });
      for (const type of ["keydown", "keyup", "keypress"]) {
        // Bubble phase preserves the input's own handlers and default editing, then keeps
        // the retargeted event away from host-page shortcuts such as YouTube's K and J.
        overlayRoot.addEventListener(type, stopOverlayKeyboardPropagation);
      }
      const style = document.createElement("style");
      style.textContent = overlayCss;
      overlayRoot.append(style);
      document.documentElement.append(overlayHost);
    }
  }
  const root = overlayRoot;
  if (!root) {
    throw new Error("TranskribEST shadow root was not created");
  }

  let container = root.getElementById(OVERLAY_ID) as HTMLDivElement | null;
  if (!(container instanceof HTMLDivElement)) {
    container = document.createElement("div");
    container.id = OVERLAY_ID;
    container.setAttribute("aria-live", "polite");
    root.append(container);
  }

  let panel = root.getElementById(PANEL_ID) as HTMLDivElement | null;
  // Rebuild markup owned by an older injection because its handlers close over stale state.
  if (
    !(panel instanceof HTMLDivElement) ||
    panel.dataset.version !== PANEL_VERSION ||
    panel.dataset.generation !== String(generation)
  ) {
    panel?.remove();
    panel = document.createElement("div");
    panel.id = PANEL_ID;
    panel.dataset.version = PANEL_VERSION;
    panel.dataset.generation = String(generation);
    panel.innerHTML = `
      <div class="et-resize" role="separator" aria-orientation="vertical" aria-label="Paneeli laius" tabindex="0"
        title="Lohista, et paneel laiemaks teha. Topeltklõps taastab tavalaiuse."></div>
      <div class="et-head">
        <strong>TranskribEST</strong>
        <div class="et-head-actions">
          <div class="et-window-actions">
            <button id="${INFO_ID}" type="button" aria-label="Mida see teeb" title="Mida see teeb: mudelid, litsentsid, privaatsus">?</button>
            <button id="${COLLAPSE_ID}" type="button" aria-label="Minimeeri">›</button>
            <button id="${HIDE_ID}" type="button" aria-label="Peida">×</button>
          </div>
          <div class="et-main-actions">
            <div id="${SOURCE_ID}" class="et-source" role="group" aria-label="Heliallikad">
              <button type="button" data-source="tab" aria-pressed="true" title="Transkribeeri selle vahekaardi heli">Vahekaart</button>
              <button type="button" data-source="mic" aria-pressed="false" title="Lisa oma mikrofon: koosolekul, või ilma vahekaardita memo jaoks">Mikrofon<span id="${MIC_LEVEL_ID}" class="et-mic-level" hidden aria-hidden="true"><span class="et-mic-level-fill"></span></span></button>
            </div>
            <select id="${SPEAKER_SELECT_ID}" class="et-model" title="Kõnelejate arv (aitab diariseerimist)">
              <option value="0">Kõnelejaid: auto</option>
              <option value="1">1 kõneleja</option>
              <option value="2">2 kõnelejat</option>
              <option value="3">3 kõnelejat</option>
              <option value="4">4 kõnelejat</option>
              <option value="5">5 kõnelejat</option>
              <option value="6">6 kõnelejat</option>
            </select>
            <button id="${REMEMBER_VOICES_ID}" type="button" class="et-remember-voices" aria-expanded="false">
              Hääli ei mäleta
            </button>
            <button id="${FOCUS_TAB_ID}" type="button" class="et-focus-tab" hidden>Ava see vahekaart</button>
            <button id="${START_ID}" type="button">Alusta</button>
          </div>
        </div>
      </div>
      <div id="${STATUS_ID}" class="et-status"></div>
      <div id="${VOICE_LIST_ID}" class="et-voice-list" hidden></div>
      <div id="${DIAR_PROGRESS_ID}" class="et-diar-progress" hidden>
        <div class="et-diar-progress-label"></div>
        <div class="et-diar-progress-track"><div class="et-diar-progress-fill"></div></div>
      </div>
      <div class="et-result-actions">
        <button id="${CLEAR_ID}" type="button">Tühjenda</button>
        <button id="${EDIT_TEXT_ID}" type="button" class="et-edit-text">Muuda teksti</button>
        <button id="${PARAGRAPH_VIEW_ID}" type="button" class="et-edit-text" hidden>Koonda read</button>
        <button id="${MARK_LAST_ID}" type="button" hidden title="Lisa järjehoidja viimasele ekraanil olevale reale">Lisa järjehoidja</button>
        <div id="${EXPORT_GROUP_ID}" class="et-export-group" hidden>
          <span class="et-export-label">Ekspordi:</span>
          <select id="${EXPORT_SCOPE_ID}" class="et-export-scope" hidden></select>
          <button id="${DOWNLOAD_TXT_ID}" type="button" disabled>TXT</button>
          <button id="${DOWNLOAD_SRT_ID}" type="button" disabled>SRT</button>
          <button id="${DOWNLOAD_JSON_ID}" type="button" disabled>JSON</button>
        </div>
        <button id="${UNDO_MERGE_ID}" type="button" class="et-undo-merge" hidden>Võta liitmine tagasi</button>
      </div>
      <div id="${ORIGIN_ID}" class="et-origin" hidden></div>
      <div id="${MARKS_ID}" class="et-marks" hidden>
        <button type="button" class="et-marks-head" aria-expanded="true"></button>
        <div class="et-marks-list"></div>
      </div>
      <div id="${TRANSCRIPT_ID}" class="et-transcript"></div>
      <div class="et-live-panel">
        <div class="et-live-meta">
          <div class="et-live-label">ASR</div>
          <div id="${LATENCY_ID}" class="et-latency"></div>
        </div>
        <div class="et-live-lines">
          <div id="${LIVE_ID}" class="et-live-output"></div>
          <div id="${LIVE_MIC_ID}" class="et-live-output et-live-mic" hidden title="Mikrofon"></div>
        </div>
      </div>
      <button class="et-edge" type="button" aria-label="Ava TranskribEST">TranskribEST</button>
    `;
    container.append(panel);

    panel.querySelector(`#${START_ID}`)?.addEventListener("click", () => sendPrimaryCommand());
    panel.querySelector(`#${CLEAR_ID}`)?.addEventListener("click", () => clearTranscript());
    panel.querySelector(`#${EDIT_TEXT_ID}`)?.addEventListener("click", () => toggleTextEditMode());
    panel.querySelector(`#${PARAGRAPH_VIEW_ID}`)?.addEventListener("click", () => setParagraphView(!paragraphView));
    panel.querySelector(`#${MARK_LAST_ID}`)?.addEventListener("click", () => {
      const last = transcript.lines.at(-1);
      if (last) {
        marks.mark(last);
      }
    });
    panel.querySelector(`#${MARKS_ID} .et-marks-head`)?.addEventListener("click", () => marks.toggleOpen());
    // The saved choice arrives after the first paint; a transcript restored in the meantime
    // is simply drawn again.
    void chrome.storage.local
      .get(PARAGRAPH_VIEW_KEY)
      .then((stored) => {
        if (stored[PARAGRAPH_VIEW_KEY] === true && !paragraphView) {
          paragraphView = true;
          renderTranscript();
        }
      })
      .catch(() => undefined);
    const resize = panel.querySelector<HTMLDivElement>(".et-resize");
    if (resize) {
      bindPanelResize(resize, container);
    }
    void chrome.storage.local
      .get(PANEL_WIDTH_KEY)
      .then((stored) => {
        const width = stored[PANEL_WIDTH_KEY];
        if (typeof width === "number" && Number.isFinite(width)) {
          setPanelWidth(container, width);
        }
      })
      .catch(() => undefined);
    panel.querySelector(`#${DOWNLOAD_TXT_ID}`)?.addEventListener("click", () => downloadTxt());
    panel.querySelector(`#${DOWNLOAD_SRT_ID}`)?.addEventListener("click", () => downloadSrt());
    panel.querySelector(`#${EXPORT_SCOPE_ID}`)?.addEventListener("change", (event) => {
      const value = (event.target as HTMLSelectElement).value;
      exportScope = value === "all" ? "all" : Number(value);
      updateControls();
    });
    panel.querySelector(`#${DOWNLOAD_JSON_ID}`)?.addEventListener("click", () => downloadJson());
    panel.querySelector(`#${UNDO_MERGE_ID}`)?.addEventListener("click", () => undoMerge());
    panel.querySelector(`#${REMEMBER_VOICES_ID}`)?.addEventListener("click", () => toggleVoiceList());
    // Open documentation in a full page; only the background may create tabs.
    panel.querySelector(`#${INFO_ID}`)?.addEventListener("click", () => {
      void chrome.runtime.sendMessage({ target: "background", type: "TRANSCRIBE_OPEN_INFO" } satisfies ControlCommand);
    });
    panel.querySelector(`#${FOCUS_TAB_ID}`)?.addEventListener("click", () => {
      void chrome.runtime.sendMessage({ target: "background", type: "TRANSCRIBE_FOCUS_CAPTURE_TAB" } satisfies ControlCommand);
    });
    // Non-capturing tabs do not receive capture status pushes, so refresh status when a tab
    // becomes visible. Bind once on `document` so panel rebuilds do not duplicate listeners.
    if (!visibilitySyncBound) {
      visibilitySyncBound = true;
      document.addEventListener("visibilitychange", onVisibilityChange);
    }
    panel.querySelector(`#${COLLAPSE_ID}`)?.addEventListener("click", () => setCollapsed(true));
    panel.querySelector(`#${HIDE_ID}`)?.addEventListener("click", () => {
      dismissed = true;
      overlayHost?.remove();
    });
    panel.querySelector(".et-edge")?.addEventListener("click", () => setCollapsed(false));
    panel.querySelectorAll<HTMLButtonElement>(`#${SOURCE_ID} button`).forEach((button) => {
      button.addEventListener("click", () => {
        const source = button.dataset.source;
        if (source === "tab") {
          void toggleTabSwitch();
        } else if (source === "mic") {
          void toggleMicSwitch();
        }
      });
    });
    panel.querySelector(`#${SPEAKER_SELECT_ID}`)?.addEventListener("change", (event) => {
      const value = Number.parseInt((event.target as HTMLSelectElement).value, 10);
      void setSpeakerCount(Number.isFinite(value) ? value : 0);
    });
  }

  container.classList.toggle("et-collapsed", collapsed);
  return {
    container,
    status: mustFind<HTMLDivElement>(STATUS_ID),
    transcript: mustFind<HTMLDivElement>(TRANSCRIPT_ID),
    live: mustFind<HTMLDivElement>(LIVE_ID),
    liveMic: mustFind<HTMLDivElement>(LIVE_MIC_ID),
    latency: mustFind<HTMLDivElement>(LATENCY_ID),
    micLevel: mustFind<HTMLSpanElement>(MIC_LEVEL_ID),
    start: mustFind<HTMLButtonElement>(START_ID),
    clear: mustFind<HTMLButtonElement>(CLEAR_ID),
    editText: mustFind<HTMLButtonElement>(EDIT_TEXT_ID),
    paragraphView: mustFind<HTMLButtonElement>(PARAGRAPH_VIEW_ID),
    markLast: mustFind<HTMLButtonElement>(MARK_LAST_ID),
    marks: mustFind<HTMLDivElement>(MARKS_ID),
    downloadTxt: mustFind<HTMLButtonElement>(DOWNLOAD_TXT_ID),
    downloadSrt: mustFind<HTMLButtonElement>(DOWNLOAD_SRT_ID),
    downloadJson: mustFind<HTMLButtonElement>(DOWNLOAD_JSON_ID),
    exportGroup: mustFind<HTMLDivElement>(EXPORT_GROUP_ID),
    exportScope: mustFind<HTMLSelectElement>(EXPORT_SCOPE_ID),
    diarProgress: mustFind<HTMLDivElement>(DIAR_PROGRESS_ID),
    rememberVoices: mustFind<HTMLButtonElement>(REMEMBER_VOICES_ID),
    voiceList: mustFind<HTMLDivElement>(VOICE_LIST_ID),
    origin: mustFind<HTMLDivElement>(ORIGIN_ID),
    undoMerge: mustFind<HTMLButtonElement>(UNDO_MERGE_ID),
    focusTab: mustFind<HTMLButtonElement>(FOCUS_TAB_ID),
    hide: mustFind<HTMLButtonElement>(HIDE_ID)
  };
}

function setPanelWidth(container: HTMLElement, width: number | undefined) {
  if (width === undefined) {
    container.style.removeProperty("--et-width");
  } else {
    container.style.setProperty("--et-width", `${Math.round(width)}px`);
  }
}

// Only what the user asked for is stored; the CSS decides what the window allows.
function savePanelWidth(container: HTMLElement) {
  const width = Math.round(container.getBoundingClientRect().width);
  void chrome.storage.local.set({ [PANEL_WIDTH_KEY]: width }).catch(() => undefined);
}

// The left edge widens the panel, the way a window edge does. It never goes below the
// default - collapsing is the way to make room - and double-click puts the default back.
function bindPanelResize(handle: HTMLElement, container: HTMLElement) {
  let drag: { pointerId: number; startX: number; startWidth: number } | undefined;
  handle.addEventListener("pointerdown", (event) => {
    if (event.button !== 0) {
      return;
    }
    event.preventDefault();
    handle.setPointerCapture(event.pointerId);
    drag = { pointerId: event.pointerId, startX: event.clientX, startWidth: container.getBoundingClientRect().width };
    container.classList.add("et-resizing");
  });
  handle.addEventListener("pointermove", (event) => {
    if (drag?.pointerId === event.pointerId) {
      // Anchored on the right, so moving left is wider.
      setPanelWidth(container, drag.startWidth + drag.startX - event.clientX);
    }
  });
  const finish = (event: PointerEvent) => {
    if (drag?.pointerId !== event.pointerId) {
      return;
    }
    drag = undefined;
    container.classList.remove("et-resizing");
    // Stored as it came out, so a drag past either limit keeps the limit, not the overshoot.
    setPanelWidth(container, container.getBoundingClientRect().width);
    savePanelWidth(container);
  };
  handle.addEventListener("pointerup", finish);
  handle.addEventListener("pointercancel", finish);
  handle.addEventListener("dblclick", () => {
    setPanelWidth(container, undefined);
    void chrome.storage.local.remove(PANEL_WIDTH_KEY).catch(() => undefined);
  });
  handle.addEventListener("keydown", (event) => {
    const step = event.key === "ArrowLeft" ? PANEL_WIDTH_STEP : event.key === "ArrowRight" ? -PANEL_WIDTH_STEP : 0;
    if (step === 0) {
      return;
    }
    event.preventDefault();
    setPanelWidth(container, container.getBoundingClientRect().width + step);
    setPanelWidth(container, container.getBoundingClientRect().width);
    savePanelWidth(container);
  });
}

function setCollapsed(next: boolean) {
  collapsed = next;
  const container = ensureOverlay().container;
  container.classList.toggle("et-collapsed", collapsed);
}

function mustFind<T extends HTMLElement>(id: string): T {
  const element = overlayRoot?.getElementById(id);
  if (!element) {
    throw new Error(`Missing TranskribEST element: ${id}`);
  }
  return element as T;
}

function sendPrimaryCommand() {
  const stopped = statusState.last === "Idle" || statusState.last === "Error";
  void sendCommand(stopped ? "TRANSCRIBE_START" : "TRANSCRIBE_STOP");
}

async function sendCommand(type: "TRANSCRIBE_START" | "TRANSCRIBE_STOP") {
  const parts = ensureOverlay();
  if (type === "TRANSCRIBE_START") {
    activeCaptureId = undefined;
    // The capture's source is fixed here, where it is started - not on the panel's
    // idle-to-running edge, which a panel injected mid-recording also crosses, with the
    // choice for the next recording in hand and the running one's source already synced.
    recordingSource = captureSource;
    setStatus("Loading model");
  } else {
    // Stop includes the offline diarization pass; keep a wait indicator until it resolves.
    setBusy("Lõpetan, täpsustan kõnelejaid…");
    voiceState.stopPending = true;
    renderVoiceList(parts);
  }
  parts.start.disabled = true;

  try {
    const response = (await chrome.runtime.sendMessage({ target: "background", type } satisfies ControlCommand)) as BackgroundStatusResponse;

    micOn = response.micOn ?? false;
    applySource(response.source, response.lastSource);
    applySpeakerCount(response.speakerCount);
    monitorMuted = response.monitorMuted;
    micMuted = response.micMuted ?? false;
    applyVoiceMemory(response.rememberVoices, response.storedVoices, response.storedVoiceList);
    setStatus(response.status, response.detail, response.capturingElsewhere ?? false, response.detailParts);
    applyMonitorMuted(response.monitorMuted);
    updateControls(parts);
    // A microphone chosen beside the tab joins right after the tab capture has started.
    const wanted = micWanted;
    micWanted = false;
    if (type === "TRANSCRIBE_START" && wanted && response.ok && traitsOf(recordingSource).opens === "tab-stream") {
      await setMicrophone(true);
    }
    paintSources();
  } finally {
    // Progress pushes may repaint status before Stop resolves. Unfreeze in `finally` so
    // failures cannot leave the voice list locked.
    voiceState.stopPending = false;
    renderVoiceList(parts);
  }
}

// Fetch the current status + speaker count so the panel reflects them on load.
async function syncStatus() {
  try {
    const response = (await chrome.runtime.sendMessage({
      target: "background",
      type: "TRANSCRIBE_GET_STATUS"
    } satisfies ControlCommand)) as BackgroundStatusResponse;
    activeCaptureId = response.captureId;
    micOn = response.micOn ?? false;
    applySource(response.source, response.lastSource);
    applySpeakerCount(response.speakerCount);
    monitorMuted = response.monitorMuted;
    micMuted = response.micMuted ?? false;
    applyVoiceMemory(response.rememberVoices, response.storedVoices, response.storedVoiceList);
    setStatus(response.status, response.detail, response.capturingElsewhere ?? false, response.detailParts);
    applyMonitorMuted(response.monitorMuted);
  } catch {
    // Background not ready yet; the panel keeps its defaults.
  }
}

async function setSpeakerCount(speakerCount: number) {
  const response = (await chrome.runtime.sendMessage({
    target: "background",
    type: "TRANSCRIBE_SET_SPEAKER_COUNT",
    speakerCount
  } satisfies ControlCommand)) as BackgroundStatusResponse;
  applySpeakerCount(response.speakerCount);
  setStatus(response.status, response.detail, response.capturingElsewhere ?? false, response.detailParts);

  // Stopped with a finished transcript: re-diarize it in place with the new count,
  // so the user sees the effect immediately without recording again. The new
  // labels arrive via TRANSCRIBE_OVERLAY_RELABEL and update the speaker chips.
  const stopped = response.status === "Idle" || response.status === "Error";
  // With the other source chosen, the count is for the next recording, not this transcript.
  const sameSource = (response.lastSource ?? response.source) === response.source;
  if (stopped && transcript.lines.length > 0 && sameSource) {
    setStatus(response.status, "Klasterdan kõnelejad uuesti…");
    try {
      await chrome.runtime.sendMessage({ target: "background", type: "TRANSCRIBE_RECLUSTER" } satisfies ControlCommand);
    } finally {
      setStatus(response.status, response.detail, response.capturingElsewhere ?? false, response.detailParts);
    }
  }
}

function isIdle(): boolean {
  return statusState.last === "Idle" || statusState.last === "Error";
}

// The Vahekaart switch. Off makes a memo, with the microphone on; never both off.
async function toggleTabSwitch() {
  if (!isIdle()) {
    return;
  }
  if (captureSource === "tab") {
    micWanted = false;
    await setCaptureSource("mic");
  } else {
    // Back to the tab, and the microphone off: a lecture after a memo is a lecture.
    micWanted = false;
    await setCaptureSource("tab");
  }
  paintSources();
}

// The Mikrofon switch. Before Start, whether the microphone is in the capture. Running, it
// brings the microphone into a tab capture the first time, and after that mutes and
// unmutes it - in a memo too. It never closes the device mid-capture: opening a microphone
// again can make a headset drop a meeting's own mute, and a quick "not now" should cost
// nothing. The device is let go at Stop.
async function toggleMicSwitch() {
  if (micPending) {
    return;
  }
  if (isIdle()) {
    // A memo has only the microphone: switching it off would leave nothing to record.
    if (captureSource === "tab") {
      micWanted = !micWanted;
    }
    paintSources();
    return;
  }
  const memo = traitsOf(recordingSource).opens === "microphone";
  if (memo || micOn) {
    await toggleMicMuted();
    paintSources();
    return;
  }
  await setMicrophone(true);
}

async function setMicrophone(on: boolean) {
  micPending = on ? "käivitan mikrofoni…" : "lülitan mikrofoni välja…";
  paintSources();
  paintStatus();
  let detail: string | undefined;
  try {
    const response = (await chrome.runtime.sendMessage({
      target: "background",
      type: "TRANSCRIBE_SET_MICROPHONE",
      on
    } satisfies ControlCommand)) as BackgroundStatusResponse;
    micOn = response.micOn ?? false;
    micMuted = response.micMuted ?? false;
    if (!response.ok) {
      detail = response.detail ?? (on ? "Mikrofoni ei õnnestunud sisse lülitada." : "Mikrofoni ei õnnestunud välja lülitada.");
    }
  } catch {
    detail = "Mikrofoni ei õnnestunud lülitada.";
  } finally {
    micPending = undefined;
  }
  paintSources();
  if (detail) {
    setStatus(statusState.last, detail);
  } else {
    paintStatus();
  }
}

// The switches from what the panel knows: the choice for the next capture while idle, the
// running capture's sources while one runs.
function paintSources() {
  const group = overlayRoot?.getElementById(SOURCE_ID);
  if (!group) {
    return;
  }
  const idle = isIdle();
  const tabOn = idle ? captureSource === "tab" : traitsOf(recordingSource).opens === "tab-stream";
  // Running, the microphone is in the capture when it is the memo or was switched in.
  const micIn = idle ? captureSource === "mic" || micWanted : !tabOn || micOn;
  const micPressed = micIn && (idle || !micMuted);
  group.querySelectorAll<HTMLButtonElement>("button").forEach((button) => {
    const isMic = button.dataset.source === "mic";
    const on = isMic ? micPressed : tabOn;
    button.classList.toggle("et-source-on", on);
    button.setAttribute("aria-pressed", String(on));
    // Muted is not off: the device stays open, and Chrome still shows it in use. Said by
    // the label's style and its title, so the switch keeps its width.
    const muted = isMic && !idle && micIn && micMuted;
    // Red while it listens: the switch is the microphone's mark, a source the user must
    // never be unsure is on.
    button.classList.toggle("et-source-live", isMic && !idle && micIn && !micMuted);
    button.classList.toggle("et-source-muted", muted);
    button.title = muted
      ? "Mikrofon on vaigistatud: öeldut ei transkribeerita. Chrome näitab teda kasutuses kuni Peata. Klõps: kuula uuesti."
      : isMic
        ? "Lisa oma mikrofon: koosolekul, või ilma vahekaardita memo jaoks"
        : "Transkribeeri selle vahekaardi heli";
    // Running, only the microphone can be switched: in, or muted and unmuted.
    button.disabled = idle ? false : !isMic || micPending !== undefined;
  });
  // The microphone's live line comes and goes with it - repainted in a panel that is
  // there, never built: a status sync on coming back to the tab ends here, and must not
  // reopen a panel the user closed.
  if (!dismissed && overlayHost?.isConnected) {
    paintLive();
  }
}

// Each source keeps its own speaker count, so switching brings that count back with it.
async function setCaptureSource(source: CaptureSource) {
  const stopped = statusState.last === "Idle" || statusState.last === "Error";
  if (!stopped || source === captureSource) {
    return;
  }
  try {
    const response = (await chrome.runtime.sendMessage({
      target: "background",
      type: "TRANSCRIBE_SET_SOURCE",
      source
    } satisfies ControlCommand)) as BackgroundStatusResponse;
    applySource(response.source, response.lastSource);
    applySpeakerCount(response.speakerCount);
  } catch {
    // Background not reachable; the choice stays as it was.
  }
}

// `lastSource` is the background's record of the capture fixed at Start, which a panel
// injected in the middle of one needs.
function applySource(source: CaptureSource | undefined, lastSource?: CaptureSource) {
  captureSource = isCaptureSource(source) ? source : DEFAULT_CAPTURE_SOURCE;
  const previousRecordingSource = recordingSource;
  recordingSource = isCaptureSource(lastSource) ? lastSource : captureSource;
  paintSources();
  paintStatus();
  if (previousRecordingSource !== recordingSource || speakerCountSetting === 1) {
    refreshConfidenceView();
  }
}

// The count the next or current pass is pinned to; 0 is auto.
let speakerCountSetting = 0;

function applySpeakerCount(speakerCount: number) {
  const select = overlayRoot?.getElementById(SPEAKER_SELECT_ID) as HTMLSelectElement | null;
  const value = String(speakerCount);
  if (select && select.value !== value) {
    select.value = value;
  }
  speakerCountSetting = speakerCount;
  refreshConfidenceView();
}

// Confidence chips come and go with a count of one, so the rows follow a change of it.
let confidenceHidden = false;
function refreshConfidenceView() {
  const hide = hideConfidence();
  if (hide !== confidenceHidden) {
    confidenceHidden = hide;
    if (transcript.lines.length > 0) {
      renderTranscript();
    }
  }
}

// Pinned to one speaker, every line is that speaker: a percentage would only measure how
// well a short line embedded, and a low one would read as a warning about nothing. The
// count shown is the chosen source's, so it speaks for this transcript only while that is
// the source it came from.
function hideConfidence(): boolean {
  return speakerCountSetting === 1 && captureSource === recordingSource;
}

function applyMonitorMuted(muted: boolean) {
  monitorMuted = muted;
  // Repaint the muted hint without replacing the current status detail.
  paintStatus();
}

function applyVoiceMemory(remember: boolean, stored: number, voices: StoredVoiceSummary[] = []) {
  voiceState.rememberVoices = remember;
  voiceState.storedVoices = stored;
  voiceState.storedVoiceList = voices;
  // Closed panels still receive state, but must not be rebuilt just to paint it.
  if (dismissed) {
    return;
  }
  const parts = ensureOverlay();
  voiceState.forgetArmed = false;
  paintRememberVoices(parts);
  renderVoiceList(parts);
}

function paintRememberVoices(parts = ensureOverlay()) {
  paintRememberVoiceButton(parts.rememberVoices, voicePanelState());
}

// Block voice deletion during the Stop pass: it may still label lines from the snapshot
// loaded at Stop, leaving transcript links to a profile deleted in the meantime.
function toggleVoiceList() {
  voiceState.voiceListOpen = !voiceState.voiceListOpen;
  voiceState.forgetArmed = false;
  const parts = ensureOverlay();
  paintRememberVoices(parts);
  renderVoiceList(parts);
}

function renderVoiceList(parts = ensureOverlay()) {
  if (voiceState.stopPending) {
    voiceState.forgetArmed = false;
  }
  renderVoiceMemoryList(parts.voiceList, voicePanelState(), voicePanelActions());
}

function voicePanelState(): VoicePanelState {
  return {
    rememberVoices: voiceState.rememberVoices,
    storedVoices: voiceState.storedVoices,
    storedVoiceList: voiceState.storedVoiceList,
    voiceListOpen: voiceState.voiceListOpen,
    expandedVoice: voiceState.expandedVoice,
    forgetArmed: voiceState.forgetArmed,
    stopPending: voiceState.stopPending
  };
}

function voicePanelActions(): VoicePanelActions {
  return {
    toggleRemember: () => void toggleRememberVoices(),
    setExpandedVoice: (voiceId) => {
      voiceState.expandedVoice = voiceId;
      renderVoiceList();
    },
    forgetVoice: (profileIds) => void forgetOneVoice(profileIds),
    forgetAll: () => void forgetVoices()
  };
}

async function forgetOneVoice(profileIds: string[]) {
  // The buttons are already disabled while the Stop pass runs; this is the guard for
  // anything that reaches here another way.
  if (voiceState.stopPending) {
    return;
  }
  const response = (await chrome.runtime.sendMessage({
    target: "background",
    type: "TRANSCRIBE_FORGET_VOICE",
    profileIds
  } satisfies ControlCommand)) as BackgroundStatusResponse;
  // This transcript's speakers may have pointed at the voice that just went.
  transcript.dropProfiles(profileIds);
  applyVoiceMemory(response.rememberVoices, response.storedVoices, response.storedVoiceList);
}

// Destructive and irreversible: require a second click to confirm clearing all voices.
async function forgetVoices() {
  if (voiceState.stopPending) {
    return;
  }
  if (!voiceState.forgetArmed) {
    voiceState.forgetArmed = true;
    renderVoiceList();
    // Disarms itself, so a stray click does not sit there waiting to be completed later.
    setTimeout(() => {
      if (voiceState.forgetArmed) {
        voiceState.forgetArmed = false;
        renderVoiceList();
      }
    }, 4000);
    return;
  }
  voiceState.forgetArmed = false;
  const response = (await chrome.runtime.sendMessage({
    target: "background",
    type: "TRANSCRIBE_FORGET_VOICES"
  } satisfies ControlCommand)) as BackgroundStatusResponse;
  transcript.profileLinks.clear();
  transcript.learnedLinks.clear();
  transcript.offeredLinks.clear();
  transcript.suggestedNames.clear();
  transcript.notRemembered.clear();
  voiceState.voiceListOpen = false;
  applyVoiceMemory(response.rememberVoices, response.storedVoices, response.storedVoiceList);
}

async function toggleRememberVoices() {
  // Explain identity mistakes when the user opts in; a tooltip alone is insufficient consent.
  const turningOn = !voiceState.rememberVoices;
  // Disabling memory stops reads and writes but preserves stored voices. Deletion is explicit.
  const response = (await chrome.runtime.sendMessage({
    target: "background",
    type: "TRANSCRIBE_SET_REMEMBER_VOICES",
    remember: !voiceState.rememberVoices
  } satisfies ControlCommand)) as BackgroundStatusResponse;
  applyVoiceMemory(response.rememberVoices, response.storedVoices, response.storedVoiceList);
  if (turningOn && response.rememberVoices) {
    setStatus(
      statusState.last,
      "Hääli mäletatakse nüüd salvestuste vahel. Sarnaste häälte või suure salve puhul võib üks inimene saada teise nime - kontrolli nimesid."
    );
  }
}

async function toggleMicMuted() {
  try {
    const response = (await chrome.runtime.sendMessage({
      target: "background",
      type: "TRANSCRIBE_SET_MIC_MUTED",
      muted: !micMuted
    } satisfies ControlCommand)) as BackgroundStatusResponse;
    micMuted = response.micMuted ?? false;
  } catch {
    // Not reachable: the state stays as last reported.
  }
  paintStatus();
}

// A level between 0 and 1, from the offscreen document a few times a second.
function paintMicLevel(level: number) {
  if (dismissed || !overlayRoot) {
    return;
  }
  paintMicLevelBar(ensureOverlay().micLevel, level);
}

async function toggleMonitorMuted() {
  const response = (await chrome.runtime.sendMessage({
    target: "background",
    type: "TRANSCRIBE_SET_MONITOR_MUTED",
    muted: !monitorMuted
  } satisfies ControlCommand)) as BackgroundStatusResponse;
  applyMonitorMuted(response.monitorMuted);
}

// Transient client-side wait indicator (spinner) for async round-trips that have
// no intermediate status push of their own, e.g. the Stop round-trip. Cleared by
// the next real setStatus() call.
function setBusy(text: string) {
  const parts = ensureOverlay();
  renderStatusIndicators(parts.status, text, [], true);
  parts.status.classList.add("et-busy");
}

// Repaints the status line from the last known status. Split out from setStatus so
// the time-source hint can refresh without a status push.
function paintStatus() {
  // Passive repaints must not reopen a panel the user dismissed.
  if (dismissed) {
    return;
  }
  const parts = ensureOverlay();
  const running = statusState.last !== "Idle" && statusState.last !== "Error";
  const traits = traitsOf(recordingSource);
  const hints = statusHints({
    running,
    detail: statusState.detail,
    detailParts: statusState.detailParts,
    mediaClock: traits.mediaClock,
    mutes: traits.mutes,
    // A media element alone is insufficient; timestamps are media-based only with a valid bridge.
    timeSource: currentTimeSource(),
    monitorMuted,
    micPending,
    toggleMonitorMuted: () => void toggleMonitorMuted()
  });
  renderStatusIndicators(parts.status, statusLabel(statusState.last), hints, running);
  const metering = running && (Boolean(traits.liveMark) || micOn);
  parts.micLevel.hidden = !metering;
  parts.micLevel.classList.toggle("et-mic-level-muted", micMuted);
  if (!metering || micMuted) {
    paintMicLevel(0);
  }
  paintDiarizationProgress(parts);
  updateLatencyDisplay(parts);
}

function paintDiarizationProgress(parts = ensureOverlay()) {
  paintDiarizationBar(parts.diarProgress, diagnosticsState.diarizationProgress);
}

function setDiarizationProgress(progress: DiarizationProgress) {
  // `done` covers finished, stalled and superseded alike: whatever the reason, nothing is
  // working any more and a bar left on screen would say otherwise.
  diagnosticsState.diarizationProgress = progress.done ? undefined : progress;
  if (dismissed) {
    return;
  }
  paintDiarizationProgress();
}

function setStatus(status: string, detail?: string, elsewhere = false, detailParts?: StatusDetailPart[]) {
  // A dismissed panel stays dismissed while this tab records nothing. The values are
  // still remembered, so whatever reopens it later opens it on the current state
  // rather than on "Idle" from whenever it was closed.
  if (dismissed) {
    if (status === "Idle" || status === "Error") {
      statusState.last = status;
      statusState.detail = detail;
      statusState.detailParts = detailParts;
      statusState.capturingElsewhere = elsewhere;
      return;
    }
    // This tab is capturing. Being told that outranks having been closed.
    dismissed = false;
  }
  const parts = ensureOverlay();
  parts.status.classList.remove("et-busy");
  // Speaker ids are recording-local. Reset identity state for a new capture while keeping
  // labels already rendered on retained lines.
  if ((statusState.last === "Idle" || statusState.last === "Error") && status !== "Idle" && status !== "Error") {
    // Any pending restore belongs to the previous page state.
    captureStartedHere = true;
    textEditMode = false;
    diagnosticsState.textRepair = undefined;
    diagnosticsState.boundary = undefined;
    const traits = traitsOf(recordingSource);
    transcript.beginCapture(traits.sectionLabel);
    // Nor the offset the page before a reload had: that belonged to another capture.
    clockBridge.dropCarried();
    // A source without media time must not inherit a bridge from a tab capture, which
    // would pin its lines to whatever video the page happens to hold.
    if (!traits.mediaClock) {
      clockBridge.reset();
    }
  }
  statusState.last = status;
  statusState.detail = detail;
  statusState.detailParts = detailParts;
  statusState.capturingElsewhere = elsewhere;
  paintStatus();
  setClockProbe(status !== "Idle" && status !== "Error" && traitsOf(recordingSource).mediaClock);
  // Speaker count and source are chosen while stopped; lock them once a run is under way.
  const locked = status !== "Idle" && status !== "Error";
  const speakerSelect = overlayRoot?.getElementById(SPEAKER_SELECT_ID) as HTMLSelectElement | null;
  if (speakerSelect) {
    speakerSelect.disabled = locked;
  }
  if (!locked) {
    micOn = false;
  }
  paintSources();
  updateControls(parts);
  // Speaker-confidence chips are gated on statusState.last (see renderTranscript) - make
  // sure a status change (e.g. Listening -> Idle) actually reveals/hides them
  // instead of waiting for the next unrelated transcript update.
  renderTranscript();
}

// Download only a finished transcript: enabled once stopped (Idle/Error) and
// there is something to save. The on-Stop re-cluster has run by then, so labels
// are final.
function updateControls(parts = ensureOverlay()) {
  const stopped = statusState.last === "Idle" || statusState.last === "Error";
  const busy = statusState.last === "Loading model";
  const hasTranscript = transcript.lines.length > 0;
  paintRememberVoices(parts);
  parts.start.textContent = stopped ? "Alusta" : "Peata";
  parts.start.disabled = busy || statusState.capturingElsewhere;
  parts.start.title = statusState.capturingElsewhere
    ? "Hõive käib teises vahekaardis. Peata see seal, enne kui siin alustad."
    : "";
  parts.start.classList.toggle("et-stop-action", !stopped);
  parts.hide.disabled = !stopped;
  parts.hide.title = stopped ? "Peida" : "Peata transkribeerimine enne paneeli sulgemist.";
  // Never blocked in the tab that owns the capture, which is what makes this the way out
  // of a stale lock as well as the ordinary one.
  parts.focusTab.hidden = !statusState.capturingElsewhere;
  parts.clear.hidden = !stopped;
  parts.editText.hidden = !stopped;
  parts.exportGroup.hidden = !stopped;
  parts.clear.disabled = !hasTranscript;
  parts.editText.disabled = !hasTranscript;
  // Both toggles here are named for what a click does, so neither carries aria-pressed: on
  // a label that changes, it reads as "Valmis, pressed".
  parts.editText.textContent = textEditMode ? "Valmis" : "Muuda teksti";
  parts.editText.classList.toggle("et-editing-on", textEditMode);
  // Unlike the other result actions this one works during a capture too: a lecture is
  // exactly what someone wants to follow as paragraphs.
  parts.paragraphView.hidden = !hasTranscript;
  parts.paragraphView.disabled = textEditMode;
  // No "on" styling either: the label already says which view this is not.
  parts.paragraphView.textContent = paragraphView ? "Näita ridadena" : "Koonda read";
  parts.paragraphView.title = textEditMode
    ? "Teksti muutmise ajal on read eraldi. Koondatud vaade tuleb tagasi, kui vajutad Valmis."
    : paragraphView
      ? "Näita iga lauset eraldi real."
      : "Näita sama kõneleja järjestikuseid lauseid ühe lõiguna. Ainult vaade: ajad, kõnelejad ja read jäävad samaks.";
  // During a capture only: afterwards every row has its own flag, and "the last line" is no
  // longer the one just heard.
  parts.markLast.hidden = stopped || !hasTranscript;
  // Only after a merge, and only while the transcript it describes is still on screen.
  const mergeUndo = transcript.mergeUndo;
  parts.undoMerge.hidden = !stopped || mergeUndo === undefined;
  parts.undoMerge.title = mergeUndo
    ? `Taasta ${mergeUndo.lines} rida kõnelejale ${mergeUndo.fromLabel ?? "eelmine kõneleja"}.`
    : "";
  // The transcript may hold more than one source, and then "export" has to be asked about
  // rather than assumed. Only rendered when that is actually the case.
  const sections = transcriptSections();
  const split = sections.length > 1;
  parts.exportScope.hidden = !split;
  if (split) {
    const want = exportScope === "all" ? "all" : String(exportScope);
    const options = ["all", ...sections.map((_, index) => String(index))];
    if (parts.exportScope.options.length !== options.length) {
      parts.exportScope.replaceChildren(
        ...options.map((value, index) => {
          const option = document.createElement("option");
          option.value = value;
          option.textContent =
            value === "all"
              ? `kogu transkript (${sections.length} osa)`
              : `${index}. osa · ${sections[index - 1].label}`;
          return option;
        })
      );
    }
    parts.exportScope.value = want;
  } else if (exportScope !== "all") {
    exportScope = "all";
  }
  parts.downloadTxt.disabled = !stopped || !hasTranscript;
  parts.downloadJson.disabled = !stopped || !hasTranscript;
  // SRT cannot represent multiple sources whose timelines each start at zero.
  const srtBlocked = split && exportScope === "all";
  parts.downloadSrt.disabled = !stopped || !hasTranscript || srtBlocked;
  // Elapsed capture time is not a valid subtitle timeline for media that started earlier.
  parts.downloadSrt.title =
    srtBlocked
      ? "Subtiitreid saab teha ühe osa kaupa: transkriptis on mitu allikat ja nende ajad algavad mõlemad nullist."
      : currentTimeSource() === "media"
      ? "Subtiitrid selle meediafaili ajateljel."
      : "Selles vahekaardis pole meediaklotsi, mille järgi aega arvestada - ajad käivad hõive algusest, mitte faili algusest.";
}

function appendFinal(message: OverlayTextMessage) {
  const accepted = transcript.acceptFinal(message);
  if (!accepted) {
    return;
  }
  if (accepted.joined) {
    refreshTranscriptRows([accepted.line]);
    return;
  }
  appendTranscriptRow(accepted.line, accepted.index);
}

function setLive(channel: CaptureSource, text: string, atMs?: number) {
  transcript.setLive(channel, text, atMs);
  paintStatus();
  paintLive();
}

// Update only the live lines; partials arrive too often to rebuild and persist the
// transcript. The capture's own channel has the first line - the tab's, or a memo's
// microphone - and a microphone added to a tab capture the second.
function paintLive(parts = ensureOverlay()) {
  const text = transcript.live(recordingSource).text;
  parts.live.textContent = text;
  parts.live.classList.toggle("et-live-empty", !text);
  const second = recordingSource === "tab" && (micOn || micPending !== undefined) && !isIdle();
  const micText = second ? transcript.live("mic").text : "";
  parts.liveMic.hidden = !second;
  // Before its first words, what the microphone is doing: being switched on, its model
  // loading, or listening - not an empty line under its label.
  const micLoading = statusState.detailParts?.some((part) => part.kind === "mic-loading") ?? false;
  parts.liveMic.textContent = micText || (micPending ?? (micLoading ? "laen mudelit…" : "kuulan…"));
  parts.liveMic.classList.toggle("et-live-empty", !micText);
  updateLatencyDisplay(parts);
}

function clearTranscript() {
  transcript.clear();
  textEditMode = false;
  clockBridge.dropCarried();
  transcript.forgetMergeUndo();
  forgetLatency();
  diagnosticsState.asrTiming = undefined;
  diagnosticsState.textRepair = undefined;
  diagnosticsState.boundary = undefined;
  diagnosticsState.diarization = undefined;
  vadRegions = [];
  vadSummary = undefined;
  renderTranscript();
  // After the render, not before: renderTranscript() schedules a debounced park of its own,
  // and this cancels that timer and writes the empty state through instead.
  parkTranscriptNow();
}

// Readable .txt: one "[time] Speaker: text" line per entry, with a small header - or, in
// the paragraph view, one block per paragraph, so the file reads the way the panel does.
// Uses the current labels, so renames and the final re-cluster are reflected.
function downloadTxt() {
  const lines = scopedLines();
  downloadTranscriptTxt(lines, exportSource(lines), exportTitle(lines), groupedView() ? paragraphStarts(lines) : undefined);
}

// Where the export says the words came from. A memo did not come from the page it was
// spoken over, and a shared file must not name whatever site happened to be open.
// The file name follows the same rule: a memo part is named "memo", not after the page
// the first recording came from.
function exportTitle(lines: readonly TranscriptLine[]): string | undefined {
  const titles = new Set(lines.map((line) => traitsOf(line.source ?? DEFAULT_CAPTURE_SOURCE).fileTitle));
  if (titles.has("page") || titles.size !== 1) {
    // Older snapshots have no pageTitle; their title was the page's.
    return transcript.origin?.pageTitle ?? transcript.origin?.title;
  }
  return [...titles][0];
}

function pageTitle(): string {
  return document.title.trim().slice(0, 80);
}

// Per line, not per transcript: a transcript can hold a tab recording and a memo after it,
// and exporting only the memo part must not name the page. Any line from the page makes it
// the page; otherwise the one word all the lines share.
function exportSource(lines: readonly TranscriptLine[]): string {
  const sources = new Set(lines.map((line) => traitsOf(line.source ?? DEFAULT_CAPTURE_SOURCE).exportSource));
  return sources.has("page") || sources.size !== 1 ? location.href : [...sources][0];
}

function downloadSrt() {
  const lines = scopedLines();
  downloadTranscriptSrt(lines, exportTitle(lines));
}

// Structured user export. Keep it useful for downstream tools, but do not expose
// internal routing/debug fields such as seq, speakerSource, or raw speaker ids.
function downloadJson() {
  const lines = scopedLines();
  downloadTranscriptJson({
    lines,
    sections: transcriptSections(),
    exportScope,
    source: exportSource(lines),
    title: exportTitle(lines),
    timeBase: currentTimeSource(),
    formatElapsed,
    diagnostics: {
      asrTiming: diagnosticsState.asrTiming,
      boundary: diagnosticsState.boundary,
      textRepair: diagnosticsState.textRepair,
      diarization: diagnosticsState.diarization,
      vadSummary,
      vadRegions: vadRegions.length,
      voicesLinked: transcript.profileLinks.size
    }
  });
}

// Returns the end of speech at or before `ms`. Undefined means VAD has no evidence yet,
// not that the interval is silent. Regions arrive ordered, so scan backwards.
function measuredSpeechEndAt(ms: number): number | undefined {
  for (let index = vadRegions.length - 1; index >= 0; index -= 1) {
    const region = vadRegions[index];
    if (region.startMs <= ms) {
      return region.endMs;
    }
  }
  return undefined;
}

function updateLatencyDisplay(parts = ensureOverlay()) {
  const latencyMs = statusState.last !== "Idle" && statusState.last !== "Error" ? currentLatencyMs() : undefined;
  // Phrase the value as distance behind speech; the tooltip carries the precise definition.
  parts.latency.textContent = latencyMs === undefined ? "" : `${formatLatency(latencyMs)} taga`;
  parts.latency.title =
    latencyMs === undefined ? "" : "Nii palju on transkript kõneldust maas - vanim veel väljastamata sõna öeldi nii ammu.";
  parts.latency.hidden = latencyMs === undefined;
}

let lastLatencyMs: number | undefined;
let latencyIdleSince: number | undefined;

function currentLatencyMs(): number | undefined {
  const result = currentLatency({
    clock: clockBridge,
    vadRegions,
    // The capture's own channel: the one the VAD regions and the media clock are of.
    outputUpToMs: [...transcript.lines].reverse().find((line) => line.channel === recordingSource)?.spokenEndMs,
    owedFromMs: transcript.live(recordingSource).owedFromMs,
    pendingLineStartMs: transcript.live(recordingSource).lineStart?.mediaMs,
    lastLatencyMs,
    latencyIdleSince
  });
  lastLatencyMs = result.lastLatencyMs;
  latencyIdleSince = result.latencyIdleSince;
  return result.latencyMs;
}

function forgetLatency() {
  lastLatencyMs = undefined;
  latencyIdleSince = undefined;
  // A seek moves the media timeline out from under it, and a clear leaves nothing owed.
  transcript.forgetOwed();
}

function setParagraphView(next: boolean) {
  paragraphView = next;
  void chrome.storage.local.set({ [PARAGRAPH_VIEW_KEY]: next }).catch(() => undefined);
  renderTranscript();
}

function isStopped(): boolean {
  return statusState.last === "Idle" || statusState.last === "Error";
}

// One row added, instead of the whole transcript rebuilt for every arriving line - which
// made a capture quadratic in its own length, in the page whose audio is being captured.
// Usually at the end; between two rows when the line was said before one already shown.
//
// The controls are refreshed only when stopped, on purpose: the two that read the line count
// (Clear and Muuda teksti) are hidden during a capture, so there is nothing to keep current
// while rows are arriving. The one exception is the first line, which is when the paragraph
// toggle - shown during a capture as well - has something to act on.
function appendTranscriptRow(line: TranscriptLine, index: number) {
  const parts = ensureOverlay();
  const el = parts.transcript;
  const nearBottom = isNearBottom(el);
  const stopped = isStopped();
  const drawn = index === transcript.lines.length - 1 ? view.append(line, stopped) : view.insert(line, index, stopped);
  if (!drawn) {
    renderTranscript();
  }
  paintLive(parts);
  renderOrigin(parts);
  parkTranscript();
  keepAtBottom(el, nearBottom);
  if (stopped || transcript.lines.length === 1) {
    updateControls(parts);
  }
}

function refreshTranscriptRows(lines: TranscriptLine[]) {
  const parts = ensureOverlay();
  const el = parts.transcript;
  const nearBottom = isNearBottom(el);
  const stopped = isStopped();
  if (!view.refresh(lines, stopped)) {
    renderTranscript();
    return;
  }
  paintLive(parts);
  parkTranscript();
  keepAtBottom(el, nearBottom);
  // A marked line's text, speaker or note may have changed under its entry in the list.
  if (lines.some((line) => line.mark)) {
    marks.render();
  }
  if (stopped) {
    updateControls(parts);
  }
}

function renderTranscript() {
  const parts = ensureOverlay();
  const el = parts.transcript;
  const nearBottom = isNearBottom(el);
  view.render(isStopped());

  paintLive(parts);
  renderOrigin(parts);
  parkTranscript();

  keepAtBottom(el, nearBottom);
  marks.render();
  updateControls(parts);
}

function toggleTextEditMode() {
  const stopped = statusState.last === "Idle" || statusState.last === "Error";
  textEditMode = stopped && transcript.lines.length > 0 ? !textEditMode : false;
  renderTranscript();
}

function toggleSpeakerMenu(line: TranscriptLine, anchor: HTMLElement, paragraph?: TranscriptLine[]) {
  if (menuState.speakerMenu && menuState.menuLine === line) {
    closeSpeakerMenu();
    return;
  }
  openSpeakerMenu(line, anchor, paragraph);
}

function openSpeakerMenu(line: TranscriptLine, anchor: HTMLElement, paragraph?: TranscriptLine[]) {
  closeSpeakerMenu();
  if (!line.speakerId) {
    return;
  }

  const moved = paragraph && paragraph.length > 1 ? paragraph : [line];
  const state = speakerMenuState(line, moved.length > 1 ? "lõik" : "rida");
  const menu = createSpeakerMenu(ensureOverlay().container, anchor, state, speakerMenuActions(line, moved));
  menuState.speakerMenu = menu;
  menuState.menuLine = line;
  overlayRoot?.addEventListener("mousedown", onDocumentMouseDown, true);
  document.addEventListener("mousedown", onDocumentMouseDown, true);
  document.addEventListener("keydown", onMenuKeydown, true);
}

function speakerMenuState(line: TranscriptLine, moveScope: SpeakerMenuState["moveScope"]): SpeakerMenuState {
  const speakerId = line.speakerId!;
  // "Mikrofon" is the microphone's channel, not one of the tab's speakers: its lines are not
  // moved or merged across that line, in either direction.
  const fromMicrophone = speakerId === MICROPHONE_SPEAKER_ID;
  const speakers = fromMicrophone
    ? []
    : transcript
        .speakers(speakerId)
        .filter((speaker) => speaker.speakerId !== MICROPHONE_SPEAKER_ID)
        .map((speaker) => ({
          ...speaker,
          color: speakerColor(speaker.speakerId)
        }));
  const mergeTargets = speakers
    .filter(
      (speaker) =>
        speaker.speakerId !== speakerId &&
        speaker.speakerId !== UNIDENTIFIED_SPEAKER_ID &&
        transcript.lines.some((row) => row.speakerId === speaker.speakerId)
    )
    .map((speaker) => ({ ...speaker, lineCount: transcript.lineCount(speaker.speakerId) }));

  return {
    line,
    unknownSpeakerId: UNIDENTIFIED_SPEAKER_ID,
    defaultLabel: defaultSpeakerLabel(speakerId),
    knownVoices: voiceState.storedVoiceList,
    speakers,
    mergeTargets,
    sourceLineCount: transcript.lineCount(speakerId),
    moveScope,
    storedName: transcript.profileLinks.has(speakerId) ? transcript.speakerLabels.get(speakerId) : undefined,
    offeredAvailable: transcript.offeredLinks.has(speakerId),
    suggestedName: transcript.suggestedNames.get(speakerId),
    customLabel: transcript.customLabels.has(speakerId)
  };
}

function speakerMenuActions(line: TranscriptLine, moved: TranscriptLine[]): SpeakerMenuActions {
  return {
    rename: applyRename,
    acceptOffered: (speakerId, name) => void acceptOfferedPrint(speakerId, name),
    confirmSuggested: (speakerId, name) => {
      transcript.suggestedNames.delete(speakerId);
      applyRename(speakerId, name);
      renderTranscript();
    },
    dismissSuggested: (speakerId) => {
      transcript.suggestedNames.delete(speakerId);
      renderTranscript();
    },
    rejectStored: (speakerId, name) => void rejectSpeakerIdentity(speakerId, name),
    assignLine: (speakerId) => {
      transcript.assignLines(moved, speakerId);
      renderTranscript();
    },
    mergeSpeakers: (intoId) => mergeSpeakers(line.speakerId!, intoId),
    close: closeSpeakerMenu
  };
}

function closeSpeakerMenu() {
  menuState.speakerMenu?.remove();
  menuState.speakerMenu = undefined;
  menuState.menuLine = undefined;
  overlayRoot?.removeEventListener("mousedown", onDocumentMouseDown, true);
  document.removeEventListener("mousedown", onDocumentMouseDown, true);
  document.removeEventListener("keydown", onMenuKeydown, true);
}

// Clicks on a chip are handled by its own toggle; anything else outside the menu
// closes it.
function onDocumentMouseDown(event: Event) {
  const target = event.target as HTMLElement | null;
  if (
    !menuState.speakerMenu ||
    target === overlayHost ||
    menuState.speakerMenu.contains(target) ||
    target?.closest(".et-speaker")
  ) {
    return;
  }
  closeSpeakerMenu();
}

function onMenuKeydown(event: KeyboardEvent) {
  if (event.key === "Escape") {
    closeSpeakerMenu();
  }
}

// Accept an offered print through the normal rename path, which already promotes pending
// voices and joins an existing identity with the same name.
async function acceptOfferedPrint(speakerId: string, name: string) {
  // Off the menu first, whatever happens below.
  const offered = transcript.takeOffered(speakerId);
  if (!offered) {
    return;
  }
  const response = (await chrome.runtime
    .sendMessage({ target: "background", type: "TRANSCRIBE_NAME_VOICE", profileIds: [offered], name } satisfies ControlCommand)
    .catch(() => undefined)) as BackgroundStatusResponse | undefined;
  if (response) {
    applyVoiceMemory(response.rememberVoices, response.storedVoices, response.storedVoiceList);
  }
  if (!response?.ok) {
    setStatus(statusState.last, `Seda häält ei õnnestunud ${name} juurde lisada. Salv jäi endiseks.`);
    return;
  }
  transcript.linkLearned(speakerId, offered);
  setStatus(statusState.last, `See hääl on nüüd ${name} juures. Järgmine salvestus tunneb ta selle järgi ka ära.`);
}

// Rejects a name the store put on a speaker: back to "Kõneleja N" here, and the store
// forgets what this recording taught it about that person.
async function rejectSpeakerIdentity(speakerId: string, name: string) {
  const learned = transcript.rejectIdentity(speakerId);
  renderTranscript();
  if (learned.length === 0) {
    // Nothing was written this time, so there is nothing to take back - the name came from
    // a print an earlier recording made. Said plainly rather than leaving the user to
    // wonder whether the store was cleaned up.
    setStatus(statusState.last, `Nimi võetud siit kõnelejalt. ${name} salves jäi puutumata - see salvestus ei lisanud talle midagi.`);
    return;
  }
  const response = (await chrome.runtime.sendMessage({
    target: "background",
    type: "TRANSCRIBE_FORGET_VOICE",
    profileIds: learned
  } satisfies ControlCommand)) as BackgroundStatusResponse | undefined;
  if (response) {
    applyVoiceMemory(response.rememberVoices, response.storedVoices, response.storedVoiceList);
  }
  setStatus(
    statusState.last,
    `Nimi võetud siit kõnelejalt, ja see, mida see salvestus ${name} kohta juurde õppis, on unustatud.`
  );
}

function applyRename(speakerId: string, name: string) {
  transcript.rename(speakerId, name);
  // Push it onto the stored voice too, so the name outlives this recording. A no-op when
  // cross-recording memory is off, or when this transcript did not come from the registry.
  const profileIds = transcript.profileLinks.get(speakerId);
  if (voiceState.rememberVoices && (!profileIds || profileIds.length === 0)) {
    // Loud on purpose. This is the failure that looks like nothing happening: the name
    // shows on screen, so the rename appears to work, and only the next recording reveals
    // that it was never attached to a voice.
    console.warn(
      `[TranskribEST] "${name}" was not stored: no voice profile is linked to ${speakerId}. ` +
        `Known links: ${[...transcript.profileLinks.keys()].join(", ") || "none"}. ` +
        `A rename can only be remembered after the speaker pass has run at Stop.`
    );
    // On screen too when we know why. A refusal to remember is a decision the extension
    // made about this speaker, and the user is entitled to it at the moment they typed the
    // name - not one recording later, when the name has quietly failed to come back.
    const reason = transcript.notRemembered.get(speakerId);
    setStatus(
      statusState.last,
      reason === "mixed"
        ? `"${name}" jääb siia transkripti, aga häält meelde ei jäeta: selles kõnelejas on rohkem kui üks hääl. Lahuta ta enne, kui tahad, et ta järgmisel korral ära tuntaks.`
        : reason === "short"
          ? `"${name}" jääb siia transkripti, aga häält meelde ei jäeta: kõnet on liiga vähe, et häälest kindel olla.`
          : // No recorded reason, which means the speaker pass has not attached a voice to
            // this speaker at all - most often because the recording has not been stopped
            // yet. Said out loud anyway: a silent failure here looks exactly like success
            // and only shows up a recording later, which is the worst way to learn it.
            `"${name}" jääb siia transkripti, aga häält meelde ei jäeta: sellel kõnelejal ei ole veel häält küljes. Hääled tuvastatakse Peata järel.`
    );
  }
  if (profileIds && profileIds.length > 0) {
    // Repaint from returned store state so the UI reflects what actually persisted.
    void chrome.runtime
      .sendMessage({ target: "background", type: "TRANSCRIBE_NAME_VOICE", profileIds, name } satisfies ControlCommand)
      .then((response: BackgroundStatusResponse | undefined) => {
        if (!response) {
          return;
        }
        applyVoiceMemory(response.rememberVoices, response.storedVoices, response.storedVoiceList);
        // Confirm persistence from the re-read store; profiles may disappear or memory may
        // be disabled between identification and rename.
        if (!response.ok) {
          setStatus(
            statusState.last,
            `"${name}" jääb siia transkripti, aga salve ei jõudnud. Kui tahad, et ta järgmisel korral ära tuntaks, proovi nimi uuesti peale panna.`
          );
        }
      })
      .catch(() => undefined);
  }
  renderTranscript();
}

function undoMerge() {
  const links = transcript.undoMerge();
  if (!links) {
    return;
  }
  links.forEach((link) => linkVoices(link.profileIds, link.identity));
  renderTranscript();
}

function mergeSpeakers(fromId: string, intoId: string) {
  const link = transcript.merge(fromId, intoId);
  if (!link) {
    return;
  }
  linkVoices(link.profileIds, link.identity);
  renderTranscript();
}

function linkVoices(profileIds: string[], identity: string | null) {
  if (profileIds.length === 0) {
    return;
  }
  void chrome.runtime.sendMessage({
    target: "background",
    type: "TRANSCRIBE_LINK_VOICES",
    profileIds,
    identity
  } satisfies ControlCommand);
}

// Apply the on-Stop global re-cluster: rewrite each line's speaker from its seq.
// Lines the model never embedded (no seq match) keep their live label.
/**
 * Apply the Stop-time boundary joins. Placement lives in boundary-joins.ts, which knows
 * that a panel row is not always one of the segmenter's lines - see the note there.
 *
 * Safe to rewrite text at all only because this arrives before editing opens: the panel
 * refuses edits while a capture is running, and this pass is part of finishing it.
 */
function latestCaptureId(): string | undefined {
  return transcript.latestCaptureId();
}

function applyBoundaryRepairs(joins: LineBoundaryJoin[], examined: number, captureId: string) {
  const result = transcript.applyBoundaryRepairs(joins, examined, captureId);
  if (!result) {
    return;
  }
  diagnosticsState.boundary = result.diagnostics;
  if (!result.changed) {
    return;
  }
  renderTranscript();
  parkTranscriptNow();
}

function relabelSpeakers(assignments: SpeakerAssignment[], captureId: string) {
  const changed = transcript.relabel(assignments, captureId);
  if (changed && changed.length > 0) {
    refreshTranscriptRows(changed);
  }
}

function setClockProbe(running: boolean) {
  clockBridge.setRunning(running);
}

function audioToMediaMs(audioMs?: number): number | undefined {
  return clockBridge.audioToMediaMs(audioMs);
}

function bridgedSpan(audioStartMs: number, audioEndMs: number): { start: number; end: number } | undefined {
  return clockBridge.bridgedSpan(audioStartMs, audioEndMs);
}

function currentTimeSource(): "media" | "elapsed" {
  return clockBridge.currentTimeSource();
}

function seekToLine(line: TranscriptLine) {
  if (line.atMs === undefined) {
    return;
  }
  clockBridge.seekToMs(line.atMs);
}


function handleOverlayMessage(message: OverlayMessage) {
  if (message.target !== "content") {
    return;
  }
  // A newer injection is live. Stand down rather than paint into a panel it owns - two
  // instances writing the same DOM is what made Minimeeri flicker. See the generation
  // counter at the top of this file.
  if (!isCurrentInstance()) {
    retireInstance();
    return;
  }

  if (message.type === "TRANSCRIBE_OVERLAY_SHOW") {
    // The toolbar icon is the one way back in, so it clears the dismissal.
    dismissed = false;
    ensureOverlay();
    return;
  }
  if (message.type === "TRANSCRIBE_OVERLAY_CAPTURE_STARTED") {
    activeCaptureId = message.captureId;
    return;
  }
  if (message.type === "TRANSCRIBE_OVERLAY_STATUS") {
    setStatus(message.status, message.detail, message.capturingElsewhere ?? false, message.detailParts);
    return;
  }
  if (message.type === "TRANSCRIBE_OVERLAY_TEXT") {
    if (message.captureId !== activeCaptureId) {
      return;
    }
    if (message.area === "final") {
      appendFinal(message);
    } else {
      setLive(message.channel, message.text, message.atMs);
    }
    return;
  }
  if (message.type === "TRANSCRIBE_OVERLAY_RELABEL") {
    relabelSpeakers(message.assignments, message.captureId);
    return;
  }
  if (message.type === "TRANSCRIBE_OVERLAY_RETEXT") {
    applyBoundaryRepairs(message.joins, message.examined, message.captureId);
    return;
  }
  if (message.type === "TRANSCRIBE_OVERLAY_ASR_TIMING_DIAGNOSTICS") {
    diagnosticsState.asrTiming = message.diagnostics;
    return;
  }
  if (message.type === "TRANSCRIBE_OVERLAY_TEXT_REPAIR_DIAGNOSTICS") {
    diagnosticsState.textRepair = message.diagnostics;
    return;
  }
  if (message.type === "TRANSCRIBE_OVERLAY_DIARIZATION_DIAGNOSTICS") {
    diagnosticsState.diarization = message.diagnostics;
    return;
  }
  if (message.type === "TRANSCRIBE_OVERLAY_VOICE_MEMORY") {
    applyVoiceMemory(message.rememberVoices, message.storedVoices, message.storedVoiceList);
    return;
  }
  if (message.type === "TRANSCRIBE_OVERLAY_PROFILE_MAP") {
    // The speaker maps below are the latest capture's: a map for any other would name its
    // speakers with another recording's voices.
    if (message.captureId !== latestCaptureId()) {
      return;
    }
    transcript.profileLinks.clear();
    transcript.learnedLinks.clear();
    transcript.offeredLinks.clear();
    transcript.suggestedNames.clear();
    transcript.notRemembered.clear();
    for (const entry of message.entries) {
      if (entry.suggestedName) {
        transcript.suggestedNames.set(entry.speakerId, entry.suggestedName);
      }
      if (entry.profileIds.length > 0) {
        transcript.profileLinks.set(entry.speakerId, entry.profileIds);
        if (entry.learnedIds?.length) {
          transcript.learnedLinks.set(entry.speakerId, entry.learnedIds);
        }
        if (entry.offeredId) {
          transcript.offeredLinks.set(entry.speakerId, entry.offeredId);
        }
      } else if (entry.notRemembered) {
        transcript.notRemembered.set(entry.speakerId, entry.notRemembered);
      }
      // A voice named in an earlier recording arrives already named. It counts as a label,
      // so the on-Stop re-cluster does not overwrite it with "Kõneleja N" - but NOT as a
      // user name, so a later pass of this same store may overrule it. See relabel.ts.
      if (entry.name) {
        transcript.speakerLabels.set(entry.speakerId, entry.name);
        transcript.customLabels.add(entry.speakerId);
      }
    }
    // Surface newly learned voices; recognition alone does not show that future matching improved.
    const learned = message.entries.filter((entry) => entry.learnedIds?.length && entry.name).map((entry) => entry.name!);
    if (learned.length > 0) {
      const who = [...new Set(learned)];
      setStatus(
        statusState.last,
        who.length === 1
          ? `Salve lisandus uus häälejälg: ${who[0]}.`
          : `Salve lisandus ${who.length} uut häälejälge: ${who.join(", ")}.`
      );
    }
    return;
  }
  if (message.type === "TRANSCRIBE_OVERLAY_DIARIZATION_PROGRESS") {
    setDiarizationProgress({
      phase: message.phase,
      fraction: message.fraction,
      segments: message.segments,
      done: message.done
    });
    return;
  }
  if (message.type === "TRANSCRIBE_OVERLAY_VAD_REGION") {
    // Convert each region on arrival because the audio-to-media offset may drift over time.
    const span = bridgedSpan(message.region.startMs, message.region.endMs);
    const startMs = span?.start ?? message.region.startMs;
    const endMs = span?.end ?? message.region.endMs;
    vadRegions.push({ startMs: Math.round(startMs), endMs: Math.round(endMs) });
    return;
  }
  if (message.type === "TRANSCRIBE_OVERLAY_MIC_LEVEL") {
    paintMicLevel(micMuted ? 0 : message.level);
    return;
  }

  if (message.type === "TRANSCRIBE_OVERLAY_VAD_SUMMARY") {
    vadSummary = message.summary;
    return;
  }
}

let overlayInitialized = false;
const messagesBeforeInitialization: OverlayMessage[] = [];

// The page-level listeners are named functions so that retireInstance can remove them.
// The document listener outlives the panel, so a retired injection must ignore it.
function onVisibilityChange() {
  if (!isCurrentInstance()) {
    retireInstance();
    return;
  }
  if (!document.hidden) {
    void syncStatus();
  }
}

function onSuperseded() {
  if (!isCurrentInstance()) {
    retireInstance();
  }
}
document.addEventListener(SUPERSEDED_EVENT, onSuperseded);

function onRuntimeMessage(message: OverlayMessage) {
  if (!overlayInitialized) {
    messagesBeforeInitialization.push(message);
    return;
  }
  handleOverlayMessage(message);
}
chrome.runtime.onMessage.addListener(onRuntimeMessage);

// A top-level navigation ends the capture: the background stops it so the transcript is
// finalized rather than left hanging on a page that no longer exists (see the onUpdated
// listener there). That makes a stray click on a link - or a closed tab - cost the rest of
// the recording, so ask first while this tab is the one capturing. Chrome supplies the
// wording; a same-page SPA route change never reaches this and never stopped the capture.
window.addEventListener("beforeunload", onBeforeUnload);
function onBeforeUnload(event: BeforeUnloadEvent) {
  if (!isCurrentInstance() || statusState.capturingElsewhere) {
    return;
  }
  if (statusState.last === "Idle" || statusState.last === "Error") {
    return;
  }
  event.preventDefault();
  // Older Chrome raises the dialog only for a set returnValue.
  event.returnValue = "";
}

// Carry visible state with `pagehide` because refresh may beat the debounced save. SPA
// navigation deliberately keeps the current capture alive.
window.addEventListener("pagehide", onPageHide);
function onPageHide() {
  if (!isCurrentInstance() || !overlayInitialized) {
    return;
  }
  const snapshot = transcriptSnapshot();
  void chrome.runtime
    .sendMessage({
      target: "background",
      type: "TRANSCRIBE_PAGE_LEAVING",
      snapshot
    } satisfies ControlCommand)
    .catch(() => undefined);
}

async function initializeOverlay() {
  ensureOverlay();
  // Deterministic order: restore the parked document first, then paint the final status.
  // Background does not release a navigation drain until the ready message below.
  await restoreTranscript();
  await syncStatus();
  // A panel always opens on the tab, with the microphone off: a memo recorded last time
  // must not make the next lecture a memo too.
  if (isIdle() && captureSource !== "tab") {
    await setCaptureSource("tab");
  }
  overlayInitialized = true;
  for (const message of messagesBeforeInitialization.splice(0)) {
    handleOverlayMessage(message);
  }
  await chrome.runtime
    .sendMessage({ target: "background", type: "TRANSCRIBE_OVERLAY_READY" } satisfies ControlCommand)
    .catch(() => undefined);
}

void initializeOverlay();
