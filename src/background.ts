import { OffscreenClient } from "./background/offscreen-client";
import { OverlayTransport } from "./background/overlay-transport";
import { SerialQueue } from "./background/serial-queue";
import { TranscriptStore } from "./background/transcript-store";
import { VoiceStore } from "./background/voice-store";
import { CAPTURE_SOURCES, DEFAULT_CAPTURE_SOURCE, isCaptureSource, traitsOf } from "./shared/capture-source";
import type { CaptureSource, StatusDetailPart, TranscriberStatus } from "./types/messages/common";
import type { BackgroundStatusResponse, ClockPingResponse, ControlCommand } from "./types/messages/control";
import type { OverlayMessage, RuntimeEvent } from "./types/messages/overlay";

// What the extension does, in the user's own language. Also where the CC-BY-4.0
// attribution the speaker model requires actually reaches somebody.
const INFO_PAGE_PATH = "info/info.html";
type ActiveTab = chrome.tabs.Tab & { id: number; url: string };

let activeTabId: number | undefined;
let currentStatus: TranscriberStatus = "Idle";
let currentDetail: string | undefined;
let currentDetailParts: StatusDetailPart[] | undefined;
// Tab audio or the microphone, picked in the panel while stopped. Kept in local storage
// as well, so the choice outlives the browser session like the panel's other settings.
let currentSource: CaptureSource = DEFAULT_CAPTURE_SOURCE;
// What the finished transcript was recorded from. A re-cluster after Stop uses this one's
// speaker count, never the count of a source picked since for the next recording: that
// would squeeze a six-speaker show into the microphone's one.
let lastCaptureSource: CaptureSource = DEFAULT_CAPTURE_SOURCE;
const SOURCE_KEY = "et-capture-source";
// Expected speaker count for diarization, per source; 0 = auto. Picked in the overlay
// while stopped, applied on next Start. Each source starts at its own default (see
// shared/capture-source.ts).
const speakerCounts = Object.fromEntries(
  CAPTURE_SOURCES.map((source) => [source, traitsOf(source).defaultSpeakerCount])
) as Record<CaptureSource, number>;
// The page the offscreen document cannot show: it has no way to ask for the microphone.
const MIC_PERMISSION_PAGE = "permission/microphone.html";
// Mutes tab playback for the listener only; capture/transcription keep running
// regardless. Toggleable live (not gated on Idle like model/speakerCount).
let currentMonitorMuted = false;
// The panel's own microphone mute. Per capture: every Start begins unmuted.
let currentMicMuted = false;
// The microphone is a channel of the tab capture running now. Off at every Start.
let micOn = false;
// Distinguishes an expected Stop teardown from an unexpected capture loss. The awaited
// drain keeps the service worker alive while this in-memory flag matters.
let stopping = false;
// Set while a Start runs. A Start that fails after opening the tab's stream lets it go
// again, and Chrome reports that as the capture stopping; the Start's own error says why,
// and must not be replaced by "stopped".
let starting = false;
// The capture now running, and the last one to finish. An event from the running one is
// always wanted. From the finished one, only what still describes it after Stop - the
// final pass's results, and the diagnostics tail the VAD and ASR are still draining - and
// only until the next Start, since line numbers restart with every capture. Never its
// text, level or end: those would change a panel that has moved on.
let runningCaptureId: string | undefined;
let finishedCaptureId: string | undefined;
const FINISHED_CAPTURE_EVENTS = new Set<RuntimeEvent["type"]>([
  "TRANSCRIBE_RELABEL",
  "TRANSCRIBE_RETEXT",
  "TRANSCRIBE_PROFILE_MAP",
  "TRANSCRIBE_DIARIZATION_PROGRESS",
  "TRANSCRIBE_DIARIZATION_DIAGNOSTICS",
  "TRANSCRIBE_VAD_REGION",
  "TRANSCRIBE_VAD_SUMMARY",
  "TRANSCRIBE_ASR_TIMING_DIAGNOSTICS",
  "TRANSCRIBE_TEXT_REPAIR_DIAGNOSTICS"
]);

function wantsCaptureEvent(type: RuntimeEvent["type"], captureId: string): boolean {
  if (captureId === runningCaptureId) {
    return true;
  }
  return captureId === finishedCaptureId && FINISHED_CAPTURE_EVENTS.has(type);
}
// The live line and the growing transcript each take only strictly-newer text.
let lastLiveSeq = 0;
let lastFinalSeq = 0;
const transcriptStore = new TranscriptStore(chrome.storage.session);
// Start, Stop and the settings that only apply while stopped take turns. A Start and a
// Stop - or two Starts, from the panel and the popup - interleaved would tear down and
// build up the same capture at once.
const lifecycle = new SerialQueue();

// A Stop that did not come from the user - the tab closed or navigated, the capture ended
// by itself - queued like theirs, and only if the capture it was meant for is still the
// one running when its turn comes: a Stop or a new Start may have run in between.
// The microphone add waiting in the lifecycle queue for its device, by capture. A Stop
// queues behind it, so it is cancelled first, past the queue: a device that takes seconds
// to open - a headset switching profiles - must not keep the capture running after Stop.
let addingMicFor: string | undefined;

function cancelMicrophoneAdd(): void {
  if (addingMicFor !== undefined) {
    void offscreen
      .send({ target: "offscreen", type: "TRANSCRIBE_OFFSCREEN_CANCEL_MIC", captureId: addingMicFor })
      .catch((error) => console.debug("[TranskribEST] microphone cancel skipped", error));
  }
}

function stopQueued(tabId: number, finalStatus: TranscriberStatus = "Idle", finalError?: string): Promise<void> {
  cancelMicrophoneAdd();
  return lifecycle.run(async () => {
    if (stopping || tabId !== activeTabId || currentStatus === "Idle" || currentStatus === "Error") {
      return;
    }
    await stopTranscription(finalStatus, finalError);
  });
}
const voiceStore = new VoiceStore(chrome.storage.local, chrome.storage.session);
const offscreen = new OffscreenClient(chrome.runtime, chrome.offscreen, chrome.tabCapture, "offscreen/offscreen.html");
const overlayTransport = new OverlayTransport(chrome.scripting, chrome.tabs, "assets/overlay.js");
void voiceStore.ready;

// Chrome evicts the MV3 service worker when idle (e.g. a long meeting pause),
// wiping module state - activeTabId included. Mirror session state into
// storage.session and rehydrate before handling any message so transcription
// survives a restart.
function persistState() {
  chrome.storage.session
    .set({
      activeTabId: activeTabId ?? null,
      currentStatus,
      currentDetail: currentDetail ?? null,
      currentSource,
      lastCaptureSource,
      speakerCounts,
      currentMonitorMuted,
      currentMicMuted,
      micOn,
      runningCaptureId: runningCaptureId ?? null,
      finishedCaptureId: finishedCaptureId ?? null,
      lastLiveSeq,
      lastFinalSeq
    })
    .catch(() => undefined);
}

let stateHydration: Promise<void> | undefined;
function hydrateState(): Promise<void> {
  if (!stateHydration) {
    stateHydration = (async () => {
      try {
        const stored = await chrome.storage.session.get([
          "activeTabId",
          "currentStatus",
          "currentDetail",
          "currentSource",
          "lastCaptureSource",
          "speakerCounts",
          "currentMonitorMuted",
          "currentMicMuted",
          "micOn",
          "runningCaptureId",
          "finishedCaptureId",
          "lastLiveSeq",
          "lastFinalSeq"
        ]);
        const counts = stored.speakerCounts as Partial<Record<CaptureSource, unknown>> | undefined;
        for (const source of CAPTURE_SOURCES) {
          const count = counts?.[source];
          if (typeof count === "number" && count >= 0) {
            speakerCounts[source] = count;
          }
        }
        // The session copy wins while the browser runs; after a restart, the local one.
        const local = await chrome.storage.local.get(SOURCE_KEY).catch(() => ({}) as Record<string, unknown>);
        const source = stored.currentSource ?? local[SOURCE_KEY];
        if (isCaptureSource(source)) {
          currentSource = source;
        }
        if (isCaptureSource(stored.lastCaptureSource)) {
          lastCaptureSource = stored.lastCaptureSource;
        }
        if (typeof stored.currentMonitorMuted === "boolean") {
          currentMonitorMuted = stored.currentMonitorMuted;
        }
        if (typeof stored.currentMicMuted === "boolean") {
          currentMicMuted = stored.currentMicMuted;
        }
        if (typeof stored.micOn === "boolean") {
          micOn = stored.micOn;
        }
        if (activeTabId === undefined && typeof stored.activeTabId === "number") {
          activeTabId = stored.activeTabId;
        }
        if (currentStatus === "Idle" && typeof stored.currentStatus === "string") {
          currentStatus = stored.currentStatus as TranscriberStatus;
          currentDetail = typeof stored.currentDetail === "string" ? stored.currentDetail : undefined;
        }
        if (runningCaptureId === undefined && typeof stored.runningCaptureId === "string") {
          runningCaptureId = stored.runningCaptureId;
        }
        if (finishedCaptureId === undefined && typeof stored.finishedCaptureId === "string") {
          finishedCaptureId = stored.finishedCaptureId;
        }
        if (typeof stored.lastLiveSeq === "number") {
          lastLiveSeq = stored.lastLiveSeq;
        }
        if (typeof stored.lastFinalSeq === "number") {
          lastFinalSeq = stored.lastFinalSeq;
        }
      } catch {
        // No persisted state / storage unavailable; run with in-memory defaults.
      }
    })();
  }
  return stateHydration;
}

// `detail` is the status line's suffix - an error message when the status is
// "Error", otherwise a hint (silent stream, model loading, diarization pass).
function setStatus(status: TranscriberStatus, detail?: string, detailParts?: StatusDetailPart[]) {
  currentStatus = status;
  currentDetail = detail;
  currentDetailParts = detailParts;
  console.info("[TranskribEST]", status, detail ?? "");
  persistState();
}

// The capture whose text the asking panel should take: the running one, in its own tab, or
// else the one that finished last, until the next Start. A Stop's last lines are that
// capture's, and after a reload mid-capture they reach the new panel only once the capture
// has stopped - the panel must still know them for its own. Text only ever goes to the
// capture's tab, so another tab being told an id takes nothing from it.
function statusCaptureId(askingTabId: number | undefined): { captureId?: string } {
  if (askingTabId !== undefined && askingTabId === activeTabId && runningCaptureId) {
    return { captureId: runningCaptureId };
  }
  return finishedCaptureId ? { captureId: finishedCaptureId } : {};
}

function statusResponse(ok = true, askingTabId?: number): BackgroundStatusResponse {
  const elsewhere = capturingElsewhereFor(askingTabId);
  const voiceMemory = voiceStore.state;
  return {
    ok,
    // A tab that is not the captured one is recording nothing, so it reads Idle rather
    // than the global status - and gets `capturingElsewhere` to explain why Start is
    // shut. See capturingElsewhereFor.
    status: elsewhere ? "Idle" : currentStatus,
    ...statusCaptureId(askingTabId),
    source: currentSource,
    lastSource: lastCaptureSource,
    speakerCount: speakerCounts[currentSource],
    monitorMuted: currentMonitorMuted,
    micMuted: currentMicMuted,
    micOn,
    rememberVoices: voiceMemory.rememberVoices,
    storedVoices: voiceMemory.storedVoices,
    storedVoiceList: voiceMemory.storedVoiceList,
    ...(elsewhere
      ? { detail: CAPTURE_ELSEWHERE_DETAIL, detailParts: [{ text: CAPTURE_ELSEWHERE_DETAIL, active: true }], capturingElsewhere: true }
      : currentDetail
        ? { detail: currentDetail, ...(currentDetailParts ? { detailParts: currentDetailParts } : {}) }
        : {})
  };
}

const CAPTURE_ELSEWHERE_DETAIL = "Hõive käib teises vahekaardis.";

// Whether a capture is running in some tab other than this one. Error is excluded on
// purpose: then no capture is running anywhere and the real error text is more use than
// a pointer to another tab.
function capturingElsewhereFor(tabId?: number): boolean {
  return (
    tabId !== undefined &&
    activeTabId !== undefined &&
    activeTabId !== tabId &&
    currentStatus !== "Idle" &&
    currentStatus !== "Error"
  );
}

// The escape hatch for a blocked Start. Also the way out of a stale lock: if the capture
// is actually dead but the persisted state still says otherwise, going to that tab and
// pressing Stop there clears it - Stop is never blocked in the tab that owns the capture.
async function focusCaptureTab(): Promise<void> {
  if (activeTabId === undefined) {
    return;
  }
  // Not swallowed silently: the manifest asks for activeTab rather than tabs, and if that
  // turns out not to reach another tab, the symptom is a button that does nothing at all.
  // A dead button with no trace is the worst version of this to debug.
  try {
    const tab = await chrome.tabs.get(activeTabId);
    if (typeof tab.id !== "number") {
      return;
    }
    await chrome.tabs.update(tab.id, { active: true });
    if (tab.windowId !== undefined) {
      await chrome.windows.update(tab.windowId, { focused: true });
    }
  } catch (error) {
    console.warn("[TranskribEST] could not focus the capturing tab", error);
  }
}

async function getActiveTab(command?: Extract<ControlCommand, { type: "TRANSCRIBE_START" }>): Promise<ActiveTab> {
  if (command?.tabId !== undefined) {
    const tab = await chrome.tabs.get(command.tabId);
    return validateCapturableTab(tab);
  }
  const [tab] = await chrome.tabs.query({ active: true, lastFocusedWindow: true });
  return validateCapturableTab(tab);
}

// A page the panel cannot open on. Its message is shown on the toolbar icon, since the
// panel - where every other error goes - is the thing that failed.
class UnavailablePageError extends Error {}

const ACTION_TITLE = "TranskribEST";
const UNAVAILABLE_POPUP = "popup/unavailable.html";
const UNSCRIPTABLE_DETAIL = "Sellel lehel ei lase Chrome laiendustel töötada. Ava transkribeerija tavalisel veebilehel.";
// Chrome refuses to let any extension script these, whatever its permissions.
const WEB_STORE_URL = /^https:\/\/(chromewebstore\.google\.com|chrome\.google\.com\/webstore)(\/|$)/;

function validateCapturableTab(tab: chrome.tabs.Tab | undefined): ActiveTab {
  if (!tab || typeof tab.id !== "number") {
    throw new Error("Aktiivset kaarti ei leitud.");
  }
  // Scheme only, no "//": chrome:// pages carry it, but about:blank and devtools: do
  // not, and requiring it let those through to fail later with a raw capture error.
  if (
    !tab.url ||
    /^(chrome|chrome-extension|chrome-untrusted|chrome-search|edge|about|devtools|view-source):/.test(tab.url) ||
    WEB_STORE_URL.test(tab.url)
  ) {
    throw new UnavailablePageError(
      "Ava transkribeerija tavalisel veebilehel, mitte laienduste, Chrome'i poe, DevToolsi ega muu Chrome'i lehe peal."
    );
  }
  return tab as ActiveTab;
}

// The reason goes on the icon of this tab: a badge, the tooltip, and a small popup where
// the browser can open one (action.openPopup, Chrome 127+; older ones keep the badge).
async function showUnavailable(tabId: number, reason: string): Promise<void> {
  await Promise.all([
    chrome.action.setBadgeText({ tabId, text: "!" }),
    chrome.action.setBadgeBackgroundColor({ tabId, color: "#c5221f" }),
    chrome.action.setTitle({ tabId, title: `${ACTION_TITLE}: ${reason}` })
  ]);
  if (typeof chrome.action.openPopup !== "function") {
    return;
  }
  // A popup set on a tab replaces onClicked for it, so it is set only for as long as it
  // takes to open and cleared at once: the next click must reach this handler again.
  try {
    await chrome.action.setPopup({ tabId, popup: `${UNAVAILABLE_POPUP}?reason=${encodeURIComponent(reason)}` });
    await chrome.action.openPopup();
  } catch (error) {
    console.debug("[TranskribEST] could not open the unavailable popup; the badge says it", error);
  } finally {
    await chrome.action.setPopup({ tabId, popup: "" });
  }
}

async function clearUnavailable(tabId: number): Promise<void> {
  await Promise.all([
    chrome.action.setBadgeText({ tabId, text: "" }),
    chrome.action.setTitle({ tabId, title: ACTION_TITLE })
  ]);
}

type NavigationFinalization = {
  messages: OverlayMessage[];
  loaded: boolean;
  ready: boolean;
  started: boolean;
  stop: Promise<void>;
  snapshot: Promise<void>;
};

// A refreshed document cannot receive the tail emitted by Stop. Keep those messages in
// order until the replacement overlay has restored the snapshot taken by pagehide.
const navigationFinalizations = new Map<number, NavigationFinalization>();

function navigationBuffer(tabId: number): NavigationFinalization {
  const existing = navigationFinalizations.get(tabId);
  if (existing) {
    return existing;
  }
  const navigation: NavigationFinalization = {
    messages: [],
    loaded: false,
    ready: false,
    started: false,
    stop: Promise.resolve(),
    snapshot: Promise.resolve()
  };
  navigationFinalizations.set(tabId, navigation);
  return navigation;
}

async function sendOverlayMessage(tabId: number, message: OverlayMessage) {
  const navigation = navigationFinalizations.get(tabId);
  if (navigation) {
    navigation.messages.push(message);
    return;
  }
  await overlayTransport.send(tabId, message);
}

function beginNavigationFinalization(tabId: number): NavigationFinalization | undefined {
  const navigation = navigationFinalizations.get(tabId);
  if (navigation?.started) {
    return navigation;
  }
  if (tabId !== activeTabId || currentStatus === "Idle" || currentStatus === "Error") {
    return undefined;
  }
  const activeNavigation = navigation ?? navigationBuffer(tabId);
  // Install the buffer before Stop: the offscreen drain starts emitting immediately.
  activeNavigation.started = true;
  activeNavigation.stop = stopQueued(tabId).catch((error) => {
    console.error("[TranskribEST] stop after navigation failed", error);
  });
  return activeNavigation;
}

async function openFinalizedNavigation(tabId: number) {
  const navigation = navigationFinalizations.get(tabId);
  if (!navigation?.started || !navigation.loaded) {
    return;
  }
  await Promise.all([navigation.stop, navigation.snapshot]);
  // executeScript finishing only means the module started. The content-side ready message
  // says its snapshot and status have both landed; messages stay buffered until then.
  await overlayTransport.ensure(tabId).catch((error) =>
    console.debug("[TranskribEST] overlay after navigation skipped", error)
  );
}

async function releaseFinalizedNavigation(tabId: number) {
  const navigation = navigationFinalizations.get(tabId);
  if (!navigation?.started || !navigation.loaded || !navigation.ready) {
    return;
  }
  await Promise.all([navigation.stop, navigation.snapshot]);
  navigationFinalizations.delete(tabId);
  for (const message of navigation.messages) {
    // After Stop, replay only durable transcript and final-pass results. Transient rolling
    // state can create a false capture boundary in the replacement overlay.
    if (
      message.type === "TRANSCRIBE_OVERLAY_SHOW" ||
      message.type === "TRANSCRIBE_OVERLAY_STATUS" ||
      message.type === "TRANSCRIBE_OVERLAY_DIARIZATION_PROGRESS" ||
      (message.type === "TRANSCRIBE_OVERLAY_TEXT" && message.area === "live")
    ) {
      continue;
    }
    await overlayTransport.send(tabId, message).catch((error) =>
      console.debug("[TranskribEST] buffered overlay message skipped", error)
    );
  }
}

async function sendOverlayStatus(
  tabId: number,
  status: TranscriberStatus,
  detail?: string,
  capturingElsewhere?: boolean,
  detailParts?: StatusDetailPart[]
) {
  await sendOverlayMessage(tabId, {
    target: "content",
    type: "TRANSCRIBE_OVERLAY_STATUS",
    status,
    detail,
    detailParts,
    capturingElsewhere
  });
}

async function startTranscription(command: Extract<ControlCommand, { type: "TRANSCRIBE_START" }>) {
  offscreen.assertCaptureAvailable();
  if (currentStatus !== "Idle") {
    await stopTranscription();
  }

  const tab = await getActiveTab(command);
  activeTabId = tab.id;
  lastLiveSeq = 0;
  lastFinalSeq = 0;
  currentMicMuted = false;
  micOn = false;
  // Fixed before the panel is injected again below. The new panel learns which source this
  // capture records from its first status answer, and nothing tells it later: answered in
  // between with the previous capture's source, a microphone capture after a tab one got
  // no meter, and its "vaigista" muted the tab's playback instead of the microphone.
  const source = currentSource;
  lastCaptureSource = source;
  // A new capture: the one before it may no longer be relabelled.
  const captureId = crypto.randomUUID();
  runningCaptureId = captureId;
  finishedCaptureId = undefined;
  persistState();

  setStatus("Loading model");
  await overlayTransport.ensure(tab.id);
  await sendOverlayMessage(tab.id, { target: "content", type: "TRANSCRIBE_OVERLAY_SHOW" });
  await sendOverlayMessage(tab.id, { target: "content", type: "TRANSCRIBE_OVERLAY_CAPTURE_STARTED", captureId });
  await sendOverlayStatus(tab.id, "Loading model", "Valmistan helihõivet ette…");
  await offscreen.ensureDocument();
  // Fetch the short-lived tab-capture stream id last, right before the offscreen
  // document consumes it. The microphone needs none: the document opens it itself.
  const streamId = traitsOf(source).opens === "tab-stream" ? await offscreen.getMediaStreamId(tab.id) : undefined;

  const response = (await offscreen.send({
    target: "offscreen",
    type: "TRANSCRIBE_OFFSCREEN_START",
    source,
    ...(streamId ? { streamId } : {}),
    tabId: tab.id,
    captureId,
    speakerCount: speakerCounts[source],
    monitorMuted: currentMonitorMuted
  })) as { ok?: boolean; error?: string; code?: string } | undefined;

  if (response?.ok === false) {
    if (response.code === "mic-permission") {
      await openMicPermissionPage(tab);
    }
    throw new Error(response.error ?? "Helihõive käivitamine ebaõnnestus.");
  }
}

// A small window over the browser, closer to a dialog than a page: a whole new tab for one
// question was confusing. Not the toolbar popup - Chrome shows no permission
// prompt there. The window closes itself once the answer is in.
const MIC_PERMISSION_WIDTH = 440;
const MIC_PERMISSION_HEIGHT = 300;

async function openMicPermissionPage(tab: ActiveTab): Promise<void> {
  const url = chrome.runtime.getURL(MIC_PERMISSION_PAGE);
  try {
    const parent = await chrome.windows.get(tab.windowId).catch(() => undefined);
    const centre = (start: number | undefined, size: number | undefined, own: number) =>
      start !== undefined && size !== undefined ? Math.max(0, Math.round(start + (size - own) / 2)) : undefined;
    await chrome.windows.create({
      url,
      type: "popup",
      width: MIC_PERMISSION_WIDTH,
      height: MIC_PERMISSION_HEIGHT,
      left: centre(parent?.left, parent?.width, MIC_PERMISSION_WIDTH),
      top: centre(parent?.top, parent?.height, MIC_PERMISSION_HEIGHT),
      focused: true
    });
  } catch (error) {
    // A tab still gets the question asked, if less gracefully.
    console.warn("[TranskribEST] could not open the microphone window, using a tab", error);
    await chrome.tabs.create({ url, index: tab.index + 1, openerTabId: tab.id }).catch(() => undefined);
  }
}

async function stopTranscription(finalStatus: TranscriberStatus = "Idle", finalError?: string) {
  const tabId = activeTabId;
  stopping = true;
  try {
    // Keep activeTabId/lastFinalSeq valid until the offscreen stop resolves: the
    // Stop drain flushes the last ASR/segmenter content as TRANSCRIBE_TEXT, and
    // the caption gate below would drop it if the tab were already cleared.
    try {
      await offscreen.send({ target: "offscreen", type: "TRANSCRIBE_OFFSCREEN_STOP" });
    } catch (error) {
      console.debug("[TranskribEST] offscreen stop skipped", error);
    }

    activeTabId = undefined;
    lastLiveSeq = 0;
    lastFinalSeq = 0;
    micOn = false;
    // Finished now: its final pass may still relabel it, nothing else of it is wanted.
    finishedCaptureId = runningCaptureId ?? finishedCaptureId;
    runningCaptureId = undefined;
    persistState();

    if (tabId !== undefined) {
      await sendOverlayStatus(tabId, finalStatus, finalError).catch((error) =>
        console.debug("[TranskribEST] overlay status skipped", error)
      );
    }

    setStatus(finalStatus, finalError);
  } finally {
    stopping = false;
  }
}

async function handlePopupCommand(message: ControlCommand, askingTabId?: number): Promise<BackgroundStatusResponse> {
  // MV3 evicts this worker after about 30 seconds idle; without this, the first reply
  // after a restart reports voice memory as off from the in-memory defaults.
  await voiceStore.ready;
  try {
    if (message.type === "TRANSCRIBE_GET_STATUS") {
      // Re-read rather than answer from the mirror: profiles are written by the offscreen,
      // which never tells this worker, so the count went stale the moment one was stored.
      await voiceStore.refresh();
      return statusResponse(true, askingTabId);
    }
    if (message.type === "TRANSCRIBE_SET_REMEMBER_VOICES") {
      // Switching off stops using and updating the store; it does not empty it. Deleting
      // every remembered voice is not something a single click on a toggle should do, and
      // forgetting has its own button for that reason.
      await voiceStore.setRemember(message.remember);
      if (activeTabId !== undefined) {
        try {
          await offscreen.send({ target: "offscreen", type: "TRANSCRIBE_OFFSCREEN_RELOAD_VOICES" });
        } catch (error) {
          // The setting is already stored; Start reloads it if no live document received this update.
          console.debug("[TranskribEST] live voice-memory refresh skipped", error);
        }
      }
      return statusResponse(true, askingTabId);
    }
    if (message.type === "TRANSCRIBE_NAME_VOICE") {
      const landed = await voiceStore.name(message.profileIds, message.name);
      return statusResponse(landed, askingTabId);
    }
    if (message.type === "TRANSCRIBE_LINK_VOICES") {
      await voiceStore.link(message.profileIds, message.identity);
      return statusResponse(true, askingTabId);
    }
    if (message.type === "TRANSCRIBE_SAVE_VOICES") {
      try {
        await voiceStore.save(message.profiles);
      } catch (error) {
        const detail = "Hääleprofiile ei saanud salvestada. Senine häälesalv jäi alles.";
        console.warn("[TranskribEST] voice profile save failed", error);
        if (activeTabId !== undefined) {
          await sendOverlayStatus(activeTabId, currentStatus, detail).catch(() => undefined);
        }
        return statusResponse(false, askingTabId);
      }
      const voiceMemory = voiceStore.state;
      if (voiceMemory.rememberVoices) {
        // Tell the panel, rather than waiting to be asked. This write is the one the user
        // did not initiate - it happens on Stop, minutes after the last click - so the
        // reply-only path never carried it.
        if (activeTabId !== undefined) {
          await sendOverlayMessage(activeTabId, {
            target: "content",
            type: "TRANSCRIBE_OVERLAY_VOICE_MEMORY",
            rememberVoices: voiceMemory.rememberVoices,
            storedVoices: voiceMemory.storedVoices,
            storedVoiceList: voiceMemory.storedVoiceList
          }).catch(() => undefined);
        }
      }
      return statusResponse(true, askingTabId);
    }
    if (message.type === "TRANSCRIBE_FORGET_VOICES") {
      await voiceStore.forgetAll();
      return statusResponse(true, askingTabId);
    }
    if (message.type === "TRANSCRIBE_FORGET_VOICE") {
      // One voice. A wrong voice print is not a reason to lose the right ones, which is
      // what the all-or-nothing button above cost on 2026-08-09.
      await voiceStore.forget(message.profileIds);
      return statusResponse(true, askingTabId);
    }
    if (message.type === "TRANSCRIBE_FOCUS_CAPTURE_TAB") {
      await focusCaptureTab();
      return statusResponse(true, askingTabId);
    }
    if (message.type === "TRANSCRIBE_START") {
      // Refuse rather than take over. The overlay shuts its own Start button, so this is
      // the belt for that pair of braces - a stale panel, or a message from anywhere else,
      // must not be able to end a capture the user cannot even see.
      return await lifecycle.run(async () => {
        if (capturingElsewhereFor(message.tabId)) {
          return statusResponse(false, askingTabId);
        }
        starting = true;
        try {
          await startTranscription(message);
        } catch (error) {
          // Set before this job ends, not by the caller afterwards: a Stop queued behind it
          // checks the status, and must find a failed Start already failed.
          // Nothing of a capture that never started is wanted.
          runningCaptureId = undefined;
          setStatus("Error", error instanceof Error ? error.message : String(error));
          throw error;
        } finally {
          starting = false;
        }
        return statusResponse();
      });
    }
    if (message.type === "TRANSCRIBE_SET_SPEAKER_COUNT") {
      return await lifecycle.run(async () => {
        // Only meaningful while stopped; the overlay disables the picker otherwise.
        if (currentStatus === "Idle" || currentStatus === "Error") {
          speakerCounts[currentSource] = Math.max(0, Math.floor(message.speakerCount));
          persistState();
        }
        return statusResponse();
      });
    }
    if (message.type === "TRANSCRIBE_SET_SOURCE") {
      return await lifecycle.run(async () => {
        // A running capture keeps the source it started with; the panel locks the choice too.
        if ((currentStatus === "Idle" || currentStatus === "Error") && isCaptureSource(message.source)) {
          currentSource = message.source;
          persistState();
          void chrome.storage.local.set({ [SOURCE_KEY]: currentSource }).catch(() => undefined);
        }
        return statusResponse(true, askingTabId);
      });
    }
    // The capture belongs to the tab it runs in. A panel elsewhere is shown it as running
    // elsewhere and offered the way there; it does not get to stop or mute it.
    if (
      (message.type === "TRANSCRIBE_STOP" ||
        message.type === "TRANSCRIBE_SET_MONITOR_MUTED" ||
        message.type === "TRANSCRIBE_SET_MIC_MUTED") &&
      capturingElsewhereFor(askingTabId)
    ) {
      return statusResponse(false, askingTabId);
    }
    if (message.type === "TRANSCRIBE_SET_MONITOR_MUTED") {
      currentMonitorMuted = message.muted;
      persistState();
      // Live-togglable regardless of status: a no-op if nothing is capturing yet
      // (the flag still applies to the next Start via TRANSCRIBE_OFFSCREEN_START).
      try {
        await offscreen.send({
          target: "offscreen",
          type: "TRANSCRIBE_OFFSCREEN_SET_MONITOR_MUTED",
          muted: currentMonitorMuted
        });
      } catch (error) {
        console.debug("[TranskribEST] monitor mute skipped (nothing capturing)", error);
      }
      return statusResponse();
    }
    if (message.type === "TRANSCRIBE_SET_MIC_MUTED") {
      currentMicMuted = message.muted;
      persistState();
      try {
        await offscreen.send({ target: "offscreen", type: "TRANSCRIBE_OFFSCREEN_SET_MIC_MUTED", muted: currentMicMuted });
      } catch (error) {
        console.debug("[TranskribEST] microphone mute skipped (nothing capturing)", error);
      }
      return statusResponse(true, askingTabId);
    }
    if (message.type === "TRANSCRIBE_SET_MICROPHONE") {
      // Serialized with Start and Stop: an add must not race the capture it joins.
      return await lifecycle.run(async () => {
        const tabId = activeTabId;
        const captureId = runningCaptureId;
        if (
          tabId === undefined ||
          captureId === undefined ||
          askingTabId !== tabId ||
          currentStatus === "Idle" ||
          currentStatus === "Error" ||
          traitsOf(lastCaptureSource).opens !== "tab-stream" ||
          message.on === micOn
        ) {
          return statusResponse(false, askingTabId);
        }
        addingMicFor = message.on ? captureId : undefined;
        const response = (await offscreen
          .send({
            target: "offscreen",
            type: message.on ? "TRANSCRIBE_OFFSCREEN_ADD_MIC" : "TRANSCRIBE_OFFSCREEN_REMOVE_MIC",
            captureId
          })
          .catch((error) => ({ ok: false, error: String(error) }))
          .finally(() => {
            addingMicFor = undefined;
          })) as { ok?: boolean; error?: string; code?: string } | undefined;
        if (response?.ok === false) {
          // The capture goes on; only the microphone did not join it. The first time, the
          // window that asks for the permission opens, as it does for a memo.
          if (response.code === "mic-permission") {
            const tab = await chrome.tabs.get(tabId).catch(() => undefined);
            if (tab?.id !== undefined) {
              await openMicPermissionPage({ id: tab.id, windowId: tab.windowId, index: tab.index } as ActiveTab);
            }
          }
          return { ...statusResponse(false, askingTabId), ...(response.error ? { detail: response.error } : {}) };
        }
        micOn = message.on;
        // A microphone that joins starts listening; a mute from before it is not carried.
        if (micOn) {
          currentMicMuted = false;
        }
        persistState();
        return statusResponse(true, askingTabId);
      });
    }
    if (message.type === "TRANSCRIBE_RECLUSTER") {
      // Re-diarize the finished transcript with the current count. The offscreen
      // still holds the session embeddings after Stop; if it's gone (no session),
      // this is a harmless no-op. The overlay only sends it while stopped.
      // Only while the chosen source is the one the transcript came from: with the other
      // one chosen, the count belongs to the next recording and leaves this one alone.
      return await lifecycle.run(async () => {
        if ((currentStatus === "Idle" || currentStatus === "Error") && currentSource === lastCaptureSource) {
          try {
            await offscreen.send({
              target: "offscreen",
              type: "TRANSCRIBE_OFFSCREEN_RECLUSTER",
              speakerCount: speakerCounts[lastCaptureSource]
            });
          } catch (error) {
            console.debug("[TranskribEST] recluster skipped", error);
          }
        }
        return statusResponse();
      });
    }
    if (message.type === "TRANSCRIBE_STOP") {
      cancelMicrophoneAdd();
      return await lifecycle.run(async () => {
        await stopTranscription();
        return statusResponse();
      });
    }
  } catch (error) {
    const messageText = error instanceof Error ? error.message : String(error);
    console.error("[TranskribEST]", error);
    setStatus("Error", messageText);
    return statusResponse(false);
  }
  return statusResponse(false);
}

async function handleRuntimeEvent(message: RuntimeEvent) {
  if ("captureId" in message && !wantsCaptureEvent(message.type, message.captureId)) {
    return;
  }
  if (message.type === "TRANSCRIBE_OFFSCREEN_STATUS") {
    setStatus(message.status, message.detail, message.detailParts);
    if (activeTabId !== undefined) {
      await sendOverlayStatus(activeTabId, message.status, message.detail, undefined, message.detailParts);
    }
    return;
  }

  if (message.type === "TRANSCRIBE_TEXT") {
    if (message.tabId !== activeTabId || !message.text.trim()) {
      return;
    }

    // live = in-progress line (replaced), final = a span appended to the
    // transcript. Each stream ignores anything not strictly newer.
    if (message.kind === "partial") {
      if (message.seq <= lastLiveSeq) {
        return;
      }
      lastLiveSeq = message.seq;
    } else {
      if (message.seq <= lastFinalSeq) {
        return;
      }
      lastFinalSeq = message.seq;
    }
    persistState();

    await sendOverlayMessage(message.tabId, {
      target: "content",
      type: "TRANSCRIBE_OVERLAY_TEXT",
      area: message.kind === "partial" ? "live" : "final",
      captureId: message.captureId,
      channel: message.channel,
      text: message.text,
      seq: message.seq,
      atMs: message.atMs,
      span: message.span,
      timingSource: message.timingSource,
      speakerId: message.speakerId,
      speakerLabel: message.speakerLabel,
      speakerConfidence: message.speakerConfidence
    });
    setStatus("Listening");
    return;
  }

  if (message.type === "TRANSCRIBE_RELABEL") {
    await sendOverlayMessage(message.tabId, {
      target: "content",
      type: "TRANSCRIBE_OVERLAY_RELABEL",
      captureId: message.captureId,
      assignments: message.assignments
    }).catch((error) => console.debug("[TranskribEST] relabel skipped", error));
    return;
  }

  if (message.type === "TRANSCRIBE_RETEXT") {
    await sendOverlayMessage(message.tabId, {
      target: "content",
      type: "TRANSCRIBE_OVERLAY_RETEXT",
      captureId: message.captureId,
      joins: message.joins,
      examined: message.examined
    }).catch((error) => console.debug("[TranskribEST] retext skipped", error));
    return;
  }

  if (message.type === "TRANSCRIBE_ASR_TIMING_DIAGNOSTICS") {
    await sendOverlayMessage(message.tabId, {
      target: "content",
      type: "TRANSCRIBE_OVERLAY_ASR_TIMING_DIAGNOSTICS",
      diagnostics: message.diagnostics
    }).catch((error) => console.debug("[TranskribEST] ASR timing diagnostics skipped", error));
    return;
  }

  if (message.type === "TRANSCRIBE_TEXT_REPAIR_DIAGNOSTICS") {
    await sendOverlayMessage(message.tabId, {
      target: "content",
      type: "TRANSCRIBE_OVERLAY_TEXT_REPAIR_DIAGNOSTICS",
      diagnostics: message.diagnostics
    }).catch((error) => console.debug("[TranskribEST] text repair diagnostics skipped", error));
    return;
  }

  if (message.type === "TRANSCRIBE_DIARIZATION_DIAGNOSTICS") {
    await sendOverlayMessage(message.tabId, {
      target: "content",
      type: "TRANSCRIBE_OVERLAY_DIARIZATION_DIAGNOSTICS",
      diagnostics: message.diagnostics
    }).catch((error) => console.debug("[TranskribEST] diarization diagnostics skipped", error));
    return;
  }

  if (message.type === "TRANSCRIBE_PROFILE_MAP") {
    await sendOverlayMessage(message.tabId, {
      target: "content",
      type: "TRANSCRIBE_OVERLAY_PROFILE_MAP",
      captureId: message.captureId,
      entries: message.entries
    }).catch((error) => console.debug("[TranskribEST] profile map skipped", error));
    return;
  }

  if (message.type === "TRANSCRIBE_DIARIZATION_PROGRESS") {
    await sendOverlayMessage(message.tabId, {
      target: "content",
      type: "TRANSCRIBE_OVERLAY_DIARIZATION_PROGRESS",
      phase: message.phase,
      fraction: message.fraction,
      segments: message.segments,
      done: message.done
    }).catch((error) => console.debug("[TranskribEST] diarization progress skipped", error));
    return;
  }

  if (message.type === "TRANSCRIBE_VAD_REGION") {
    await sendOverlayMessage(message.tabId, {
      target: "content",
      type: "TRANSCRIBE_OVERLAY_VAD_REGION",
      region: message.region
    }).catch((error) => console.debug("[TranskribEST] VAD region skipped", error));
    return;
  }

  if (message.type === "TRANSCRIBE_MIC_LEVEL") {
    // Straight through, never buffered: a level is stale a quarter of a second later, and
    // a navigation buffer replays what it holds.
    if (message.tabId === activeTabId && !navigationFinalizations.has(message.tabId)) {
      await overlayTransport
        .send(message.tabId, { target: "content", type: "TRANSCRIBE_OVERLAY_MIC_LEVEL", level: message.level })
        .catch(() => undefined);
    }
    return;
  }

  if (message.type === "TRANSCRIBE_VAD_SUMMARY") {
    await sendOverlayMessage(message.tabId, {
      target: "content",
      type: "TRANSCRIBE_OVERLAY_VAD_SUMMARY",
      summary: message.summary
    }).catch((error) => console.debug("[TranskribEST] VAD summary skipped", error));
    return;
  }

  if (message.type === "TRANSCRIBE_MIC_ENDED") {
    // Only the microphone ended; the capture it was part of goes on. An earlier capture's
    // report never gets here: wantsCaptureEvent passes the running capture's alone.
    if (message.tabId === activeTabId) {
      micOn = false;
      persistState();
      await sendOverlayStatus(message.tabId, currentStatus, message.error).catch(() => undefined);
    }
    return;
  }

  if (message.type === "TRANSCRIBE_CAPTURE_ENDED") {
    // Ignore the teardown that our own Stop causes; only an unexpected end is an error.
    if (!stopping && message.tabId === activeTabId) {
      await stopQueued(message.tabId, "Error", message.error ?? "Helihõive katkes ootamatult.");
    }
  }
}

chrome.runtime.onMessage.addListener((message: ControlCommand | RuntimeEvent, sender, sendResponse) => {
  if (message.target === "background" && message.type.startsWith("TRANSCRIBE_")) {
    // Transport diagnostics bypass hydration so storage latency is not part of the result.
    // Use the sender tab; a panel must not address another tab's transcript.
    if (message.type === "TRANSCRIBE_LOAD_TRANSCRIPT") {
      const tabId = sender.tab?.id;
      if (tabId === undefined) {
        sendResponse(undefined);
        return true;
      }
      transcriptStore
        .load(tabId)
        .then(sendResponse)
        .catch(() => sendResponse(undefined));
      return true;
    }
    if (message.type === "TRANSCRIBE_SAVE_TRANSCRIPT") {
      const tabId = sender.tab?.id;
      if (tabId === undefined) {
        sendResponse(false);
        return true;
      }
      transcriptStore
        .save(tabId, message.snapshot)
        .then(() => sendResponse(true))
        .catch(() => sendResponse(false));
      return true;
    }
    if (message.type === "TRANSCRIBE_PAGE_LEAVING") {
      const tabId = sender.tab?.id;
      if (tabId === undefined) {
        sendResponse(false);
        return true;
      }
      // Buffer before either async operation because the offscreen drain may arrive while
      // the exact pre-navigation snapshot is still being stored.
      const navigation = navigationBuffer(tabId);
      const saved = transcriptStore.save(tabId, message.snapshot);
      navigation.snapshot = Promise.all([navigation.snapshot, saved.catch(() => undefined)]).then(() => undefined);
      hydrateState()
        .then(() => {
          if (!beginNavigationFinalization(tabId)) {
            navigationFinalizations.delete(tabId);
          }
          return saved;
        })
        .then(() => sendResponse(true))
        .catch(() => sendResponse(false));
      return true;
    }
    if (message.type === "TRANSCRIBE_OVERLAY_READY") {
      const tabId = sender.tab?.id;
      if (tabId !== undefined) {
        const navigation = navigationFinalizations.get(tabId);
        if (navigation) {
          navigation.ready = true;
        }
        void releaseFinalizedNavigation(tabId);
      }
      sendResponse(undefined);
      return true;
    }
    if (message.type === "TRANSCRIBE_OPEN_INFO") {
      // A tab, not a popup: the page is meant to be read, kept open, and linked.
      void chrome.tabs.create({ url: chrome.runtime.getURL(INFO_PAGE_PATH) });
      sendResponse(undefined);
      return true;
    }

    if (message.type === "TRANSCRIBE_LOAD_VOICES") {
      // Answers with the voices themselves, so it cannot go through handlePopupCommand,
      // which always replies with a status.
      voiceStore
        .loadForRecognition()
        .then(sendResponse)
        .catch(() => sendResponse([]));
      return true;
    }

    if (message.type === "TRANSCRIBE_CLOCK_PING") {
      offscreen.send({ target: "offscreen", type: "TRANSCRIBE_OFFSCREEN_CLOCK_PING" })
        .then((response: ClockPingResponse) => sendResponse(response ?? {}))
        .catch(() => sendResponse({} satisfies ClockPingResponse));
      return true;
    }

    const command =
      message.type === "TRANSCRIBE_START" && message.tabId === undefined && sender.tab?.id !== undefined
        ? ({ ...message, tabId: sender.tab.id, tabUrl: sender.tab.url } satisfies ControlCommand)
        : message;

    if (
      command.type === "TRANSCRIBE_GET_STATUS" ||
      command.type === "TRANSCRIBE_START" ||
      command.type === "TRANSCRIBE_SET_SPEAKER_COUNT" ||
      command.type === "TRANSCRIBE_SET_SOURCE" ||
      command.type === "TRANSCRIBE_RECLUSTER" ||
      command.type === "TRANSCRIBE_SET_MONITOR_MUTED" ||
      command.type === "TRANSCRIBE_SET_MIC_MUTED" ||
      command.type === "TRANSCRIBE_SET_MICROPHONE" ||
      command.type === "TRANSCRIBE_SET_REMEMBER_VOICES" ||
      command.type === "TRANSCRIBE_FORGET_VOICES" ||
      command.type === "TRANSCRIBE_FORGET_VOICE" ||
      command.type === "TRANSCRIBE_NAME_VOICE" ||
      command.type === "TRANSCRIBE_SAVE_VOICES" ||
      command.type === "TRANSCRIBE_LINK_VOICES" ||
      command.type === "TRANSCRIBE_FOCUS_CAPTURE_TAB" ||
      command.type === "TRANSCRIBE_STOP"
    ) {
      const askingTabId = sender.tab?.id;
      hydrateState()
        .then(() => handlePopupCommand(command, askingTabId))
        .then(sendResponse)
        // Both steps catch their own failures, so this is nearly unreachable - but a
        // rejection that slipped through left sendResponse never called, and a panel
        // waiting forever on an answer. A failure answer is strictly better.
        .catch(() => sendResponse(statusResponse(false, askingTabId)));
      return true;
    }

    hydrateState()
      .then(() => handleRuntimeEvent(command))
      .catch((error) => {
        const messageText = error instanceof Error ? error.message : String(error);
        setStatus("Error", messageText);
      });
  }

  return false;
});

chrome.action.onClicked.addListener((tab) => {
  hydrateState()
    .then(async () => {
      let activeTab: ActiveTab;
      try {
        activeTab = validateCapturableTab(tab);
        await overlayTransport.ensure(activeTab.id);
      } catch (error) {
        // Until the panel is on the page, the panel cannot report why it is not. Any
        // injection failure means the same to the user as a page we rule out ourselves:
        // Chrome will not let an extension run here.
        if (typeof tab?.id === "number") {
          await showUnavailable(tab.id, error instanceof UnavailablePageError ? error.message : UNSCRIPTABLE_DETAIL);
          return;
        }
        throw error;
      }
      await clearUnavailable(activeTab.id);
      // Capture status is global, but transcript lines route only to the active tab.
      // Other tabs must show where capture is running rather than appear to be listening.
      // Only once the panel is in: a tab it could not open on must not become the one
      // capture reports to.
      const capturingElsewhere = capturingElsewhereFor(activeTab.id);
      activeTabId ??= activeTab.id;
      await sendOverlayMessage(activeTab.id, { target: "content", type: "TRANSCRIBE_OVERLAY_SHOW" });
      await (capturingElsewhere
        ? sendOverlayStatus(activeTab.id, "Idle", CAPTURE_ELSEWHERE_DETAIL, true)
        : sendOverlayStatus(activeTab.id, currentStatus, currentDetail, undefined, currentDetailParts));
    })
    .catch((error) => {
      const messageText = error instanceof Error ? error.message : String(error);
      setStatus("Error", messageText);
    });
});

chrome.tabs.onRemoved.addListener((tabId) => {
  // Closing the owner tab ends its transcript; refresh and navigation must preserve it.
  void transcriptStore.drop(tabId);
  navigationFinalizations.delete(tabId);
  overlayTransport.forget(tabId);
  if (tabId === activeTabId) {
    stopQueued(tabId).catch((error) => console.error("[TranskribEST] stop after tab close failed", error));
  }
});

chrome.tabs.onUpdated.addListener((tabId, changeInfo) => {
  if (changeInfo.status === "loading") {
    // Whatever the icon said about the page it was on is about a page that is gone.
    void clearUnavailable(tabId).catch(() => undefined);
    // Full top-level navigation or refresh. SPA route changes do not enter loading and do
    // not stop the capture. pagehide normally arrives first with the exact snapshot; this
    // is the fallback when the page disappears before its message reaches the worker.
    const navigation = navigationBuffer(tabId);
    navigation.loaded = false;
    navigation.ready = false;
    void hydrateState().then(() => {
      const activeNavigation = beginNavigationFinalization(tabId);
      if (!activeNavigation) {
        navigationFinalizations.delete(tabId);
        return;
      }
      if (activeNavigation.loaded) {
        void openFinalizedNavigation(tabId);
        void releaseFinalizedNavigation(tabId);
      }
    });
    return;
  }
  if (changeInfo.status === "complete") {
    const navigation = navigationFinalizations.get(tabId);
    if (navigation) {
      navigation.loaded = true;
      void openFinalizedNavigation(tabId);
      void releaseFinalizedNavigation(tabId);
    }
  }
});

chrome.tabCapture?.onStatusChanged?.addListener((info) => {
  // A user Stop stops the track, which itself fires "stopped" here - not an error.
  // Only report when the capture drops while we weren't already tearing it down.
  if (!stopping && !starting && info.tabId === activeTabId && (info.status === "stopped" || info.status === "error")) {
    stopQueued(info.tabId, "Error", `Helihõive: ${info.status}.`).catch((error) =>
      console.error("[TranskribEST] stop after capture status failed", error)
    );
  }
});
