// The offscreen document: the background's commands in, one capture at a time. It owns
// the workers, so they outlive any one capture, and it holds the latest capture - running,
// or finished and still open to a re-cluster until the next Start. Everything a capture
// does is CaptureSession's (ARCHITECTURE.md, stage 1.5).
import { DEFAULT_CAPTURE_SOURCE } from "../shared/capture-source";
import type { CaptureSource } from "../types/messages/common";
import type { ClockPingResponse, OffscreenCommand } from "../types/messages/control";
import { MicrophoneError } from "./capture-channel";
import { CaptureSession, type DocumentCounters } from "./capture-session";
import { WorkerPool } from "./worker-pool";

const SHERPA_ASR_WORKER_PATH = "workers/sherpa-asr.worker.js";

class CaptureCoordinator {
  // Created on first use and kept for the document's life; see WorkerPool.
  private readonly workers = new WorkerPool({
    // Classic worker: the sherpa-onnx WASM glue is loaded with importScripts.
    asr: () => new Worker(chrome.runtime.getURL(SHERPA_ASR_WORKER_PATH)),
    segmenter: () => new Worker(new URL("../workers/segmenter.worker.ts", import.meta.url), { type: "module" }),
    speaker: () => new Worker(new URL("../workers/speaker.worker.ts", import.meta.url), { type: "module" }),
    vad: () => new Worker(new URL("../workers/vad.worker.ts", import.meta.url), { type: "module" })
  });
  private sessionIds = 0;
  private readonly counters: DocumentCounters = { captionSeq: 0, requestId: 1 };
  // The latest capture, running or finished.
  private session: CaptureSession | undefined;

  async start(
    source: CaptureSource,
    streamId: string | undefined,
    tabId: number,
    captureId: string,
    speakerCount: number,
    monitorMuted: boolean
  ): Promise<void> {
    const previous = this.session;
    if (previous) {
      previous.retire();
      // The background stops a capture before starting the next; one still running here
      // is torn down without a drain, as it always was.
      if (previous.running) {
        await previous.abort();
      }
    }
    const session = new CaptureSession(this.workers, () => (this.sessionIds += 1), this.counters);
    this.session = session;
    await session.start(source, streamId, tabId, captureId, speakerCount, monitorMuted);
  }

  async stop(): Promise<void> {
    await this.session?.stop();
  }

  async recluster(speakerCount: number): Promise<void> {
    await this.session?.recluster(speakerCount);
  }

  async reloadVoices(): Promise<void> {
    await this.session?.reloadSpeakerProfiles();
  }

  setMicMuted(muted: boolean): void {
    this.session?.setMicMuted(muted);
  }

  async addMicrophone(captureId: string): Promise<void> {
    if (!this.session) {
      throw new Error("Hõive ei käi, mikrofoni pole millele lisada.");
    }
    await this.session.addMicrophone(captureId);
  }

  cancelMicrophone(captureId: string): void {
    this.session?.cancelMicrophone(captureId);
  }

  async removeMicrophone(captureId: string): Promise<void> {
    if (!this.session) {
      throw new Error("Hõives pole mikrofoni, mida välja lülitada.");
    }
    await this.session.removeMicrophone(captureId);
  }

  setMonitorMuted(muted: boolean): void {
    this.session?.setMonitorMuted(muted);
  }

  clockMs(): number | undefined {
    return this.session?.clockMs();
  }
}

const pipeline = new CaptureCoordinator();

chrome.runtime.onMessage.addListener((message: OffscreenCommand, _sender, sendResponse) => {
  if (message.target !== "offscreen") {
    return false;
  }

  if (message.type === "TRANSCRIBE_OFFSCREEN_START") {
    pipeline
      .start(
        message.source ?? DEFAULT_CAPTURE_SOURCE,
        message.streamId,
        message.tabId,
        message.captureId,
        message.speakerCount,
        message.monitorMuted
      )
      .then(() => sendResponse({ ok: true }))
      .catch((error) => {
        // The session has already reported it as its status.
        const messageText = error instanceof Error ? error.message : String(error);
        sendResponse({ ok: false, error: messageText, ...(error instanceof MicrophoneError ? { code: error.code } : {}) });
      });
    return true;
  }

  // Answered synchronously and first: anything awaited here would land in the number.
  if (message.type === "TRANSCRIBE_OFFSCREEN_CLOCK_PING") {
    sendResponse({ audioMs: pipeline.clockMs() } satisfies ClockPingResponse);
    return false;
  }

  if (message.type === "TRANSCRIBE_OFFSCREEN_SET_MIC_MUTED") {
    pipeline.setMicMuted(message.muted);
    sendResponse({ ok: true });
    return false;
  }

  if (message.type === "TRANSCRIBE_OFFSCREEN_ADD_MIC") {
    pipeline
      .addMicrophone(message.captureId)
      .then(() => sendResponse({ ok: true }))
      .catch((error) => {
        // The capture runs on; only the answer says the microphone did not join it.
        const messageText = error instanceof Error ? error.message : String(error);
        sendResponse({ ok: false, error: messageText, ...(error instanceof MicrophoneError ? { code: error.code } : {}) });
      });
    return true;
  }

  if (message.type === "TRANSCRIBE_OFFSCREEN_CANCEL_MIC") {
    pipeline.cancelMicrophone(message.captureId);
    sendResponse({ ok: true });
    return false;
  }

  if (message.type === "TRANSCRIBE_OFFSCREEN_REMOVE_MIC") {
    pipeline
      .removeMicrophone(message.captureId)
      .then(() => sendResponse({ ok: true }))
      .catch((error) => sendResponse({ ok: false, error: error instanceof Error ? error.message : String(error) }));
    return true;
  }

  if (message.type === "TRANSCRIBE_OFFSCREEN_SET_MONITOR_MUTED") {
    pipeline.setMonitorMuted(message.muted);
    sendResponse({ ok: true });
    return false;
  }

  if (message.type === "TRANSCRIBE_OFFSCREEN_RELOAD_VOICES") {
    pipeline
      .reloadVoices()
      .then(() => sendResponse({ ok: true }))
      .catch((error) => sendResponse({ ok: false, error: String(error) }));
    return true;
  }

  if (message.type === "TRANSCRIBE_OFFSCREEN_STOP") {
    pipeline
      .stop()
      .then(() => sendResponse({ ok: true }))
      .catch((error) => sendResponse({ ok: false, error: String(error) }));
    return true;
  }

  if (message.type === "TRANSCRIBE_OFFSCREEN_RECLUSTER") {
    pipeline
      .recluster(message.speakerCount)
      .then(() => sendResponse({ ok: true }))
      .catch((error) => sendResponse({ ok: false, error: String(error) }));
    return true;
  }

  return false;
});
