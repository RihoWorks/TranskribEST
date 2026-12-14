import type { AsrTimingDiagnostics, TimedWord } from "../types/messages/asr";
import { CaptureChannel, TARGET_SAMPLE_RATE, type ChannelFrame } from "./capture-channel";
import { SessionAudio } from "./session-audio";
import type { CaptureSource, LineSpan, SpeakerInfo, TimingSource, TranscriptKind } from "../types/messages/common";
import type { BackgroundStatusResponse, ControlCommand } from "../types/messages/control";
import type { RuntimeEvent } from "../types/messages/overlay";
import type { SegmenterCommand } from "../types/messages/segmenter";
import type { SpeakerCommand, SpeakerEvent, StoredSpeakerProfile } from "../types/messages/speaker";
import type { VadSpeechRegion, VadSummary } from "../types/messages/vad";
import { ChunkedAudioBuffer } from "./chunked-audio-buffer";
import { placeSegmentedLines } from "./line-timing";
import { OffscreenRuntimeTransport } from "./runtime-transport";
import { SerialRequestQueue } from "./serial-request-queue";
import { workerKey, type Lille, type WorkerPool } from "./worker-pool";
import { ChannelRecognizer, type AsrSegment } from "./channel-recognizer";
import {
  ChannelPipeline,
  DEFAULT_SPEAKER,
  MICROPHONE_SPEAKER,
  type PendingSegmenter,
  type SegmentedResult,
  type SegmenterRequestContext
} from "./channel-pipeline";
import { Diarization, type LineTime } from "./diarization";
import { CaptureStatus } from "./capture-status";
import { routeSpeakerBoundary, wordCount } from "./speaker-boundary";

const SILENCE_RMS_THRESHOLD = 0.004;
const SPEAKER_PROBE_SECONDS = 2.4;
// The speaker buffer includes silence, so cap it to the tail the worker can use.
const SPEAKER_AUDIO_MAX_SECONDS = 30;
const SPEAKER_PROBE_COOLDOWN_MS = 1000;
// Stop drain: flush the in-flight ASR hypothesis and segmenter buffer into the
// transcript before teardown, so nothing queued is lost. Each step is bounded so
// Stop can never hang: an ack/idle wait, and a poll interval for queue draining.
const DRAIN_STEP_TIMEOUT_MS = 4000;
const DRAIN_POLL_MS = 40;
// Before finalizing on Stop, keep feeding briefly so the last AudioWorklet frames
// (words spoken right before Stop) reach the ASR instead of being dropped.
const DRAIN_FEED_GRACE_MS = 300;
// Offline diarization during capture and at Stop; see Diarization.
const OFFLINE_RELABEL_ENABLED = true;
// When a speaker change lands inside a segment, a trailing fragment shorter than
// this is treated as a false mid-phrase split (a pause cut one phrase in two),
// not the new speaker's turn, and stays with the previous speaker.
const MIN_BOUNDARY_TAIL_WORDS = 3;
// This long with no non-silent frame usually means the tab is muted, paused, or
// DRM-protected (EME content comes through as silence). Say so, don't sit blank.
const SILENT_STREAM_GRACE_MS = 6000;
// How often the silent-stream watch looks. Coarse on purpose: the warning is about a
// six-second condition, so nobody can see a sub-second difference in when it appears.
const SILENT_STREAM_CHECK_INTERVAL_MS = 1000;
// SOFT_COMMIT keeps uncertain tail text live. If the speaker has really stopped and no
// new audio arrives, finalize that tail so it reaches the transcript instead of hanging.
const IDLE_ASR_FLUSH_AFTER_SILENCE_MS = 3000;
// Text can go missing between the recognizer and the panel, and every stage on the way is
// a queue. Each stage stamps itself on the audio clock; a stretch this long with nothing
// passing is recorded, so a hole names the stage it stopped at.
const STAGE_GAP_REPORT_MS = 4000;
const STAGE_GAP_LIMIT = 40;
// Recent timed ASR batches the arrival-lag report takes its median over.
const TIMED_LAG_WINDOW = 500;

// The one line to the background, shared by every capture and the coordinator.
export const transport = new OffscreenRuntimeTransport((message) => chrome.runtime.sendMessage(message));

type PendingSpeakerSegment = {
  requestId: number;
  sessionId: number;
  seq: number;
  text: string;
  final: boolean;
  atMs: number;
  audio: Float32Array;
  sampleRate: number;
  words?: TimedWord[];
  drain?: boolean;
};

// One capture, from its Start until the next Start: its channels (ChannelPipeline, each
// with its own recognizer and segmenter), the live attribution that names the speaker of
// each line, its diarization, and the lines themselves - kept after Stop for the final
// pass and a re-cluster. A new Start is a new session, so nothing of this one's state has
// to be zeroed for the next (ARCHITECTURE.md, stages 1.5 and 2).
// Line and request numbers, one series for the whole document rather than per capture.
// The panel keeps every capture's lines side by side and a relabel names lines by number,
// so a second capture starting again at 1 would relabel the first one's lines.
export type DocumentCounters = { captionSeq: number; requestId: number };

export class CaptureSession {
  // The capture's channels, each with its own audio, recognizer and segmenter. The first
  // keeps the capture's clock and is the one diarized; stage 2 adds a second.
  private channels: ChannelPipeline[] = [];
  // The capture's one AudioContext and clock, shared by its channels.
  private audio: SessionAudio | undefined;
  // A newer capture has started; see retire().
  private retired = false;
  // A microphone is being added: one at a time.
  private adding = false;
  // Stop has been pressed. Set at once, before the drain's grace period, so that nothing
  // joins a capture that is on its way out.
  private stopping = false;
  // Gives up the microphone add in flight, while it waits for its device.
  private cancelAdding: (() => void) | undefined;
  // The microphone being taken out; a Stop waits for it rather than draining it twice.
  private removing: Promise<void> | undefined;
  // The pool's speaker worker, set once this session has taken its lease. The per-channel
  // workers are the channels'.
  private speakerWorker: Worker | undefined;
  // The diarized channel's segmenter, for the final pass's boundary repair. Kept past Stop,
  // when the channels are gone: a final pass that outlives Stop still repairs with it.
  private repairSegmenter: Worker | undefined;
  private readonly speakerRequests = new SerialRequestQueue<PendingSpeakerSegment>((item) =>
    this.dispatchSpeakerSegment(item)
  );
  private sessionId = 0;

  constructor(
    // The document's workers; the session holds a lease on them, not the workers.
    private readonly workers: WorkerPool,
    // Session numbers only grow, across every capture the document runs.
    private readonly nextSessionId: () => number,
    private readonly counters: DocumentCounters
  ) {}

  // A capture is running: not stopped, not torn down.
  get running(): boolean {
    return this.tabId !== undefined;
  }

  // A newer capture has started. What this one still has in flight - a final pass
  // waiting on its watchdog - must not report into the new one's time.
  retire(): void {
    this.retired = true;
  }
  // This capture's status, by part; the status line is derived from it. See CaptureStatus.
  private readonly status = new CaptureStatus();
  // The line last sent, so an unchanged one is not sent again.
  private lastStatusLine: string | undefined;
  private captureGraphReady = false;
  private tabId: number | undefined;
  private captureStartedAt = 0;
  // When the last audible (non-silent) frame arrived, on the wall clock. What the
  // silent-stream watch measures against; pushed forward by handleAudio, reset on Start.
  private lastAudibleAt = 0;
  // Timing provenance, reported periodically: how far arrival ran behind the spoken
  // end, and how many batches came through with no word timing at all.
  private timedLags: number[] = [];
  private timedLagCount = 0;
  private untimedBatches = 0;
  private silentStreamTimer: ReturnType<typeof setInterval> | undefined;
  private readonly speakerAudio = new ChunkedAudioBuffer(SPEAKER_AUDIO_MAX_SECONDS, TARGET_SAMPLE_RATE);
  private speakerAudioReadMs = 0;
  private readonly speakerProbeAudio = new ChunkedAudioBuffer(SPEAKER_PROBE_SECONDS, TARGET_SAMPLE_RATE);
  private speakerProbeBusy = false;
  private lastSpeakerProbeAt = 0;
  private pendingBoundaryPreviousSpeaker: SpeakerInfo | undefined;
  // The rolling pass, the final pass and a re-cluster. Its state is per capture.
  private readonly diarization = new Diarization({
    speaker: () => this.speakerWorker,
    segmenter: () => this.repairSegmenter,
    sessionId: () => this.sessionId,
    capturing: () => this.tabId !== undefined,
    newerCaptureRunning: () => this.retired,
    tabId: () => this.lastCaptureTabId,
    captureId: () => this.captureId,
    clockMs: () => this.audioClockMs(),
    lines: () => this.lineTimes,
    nextRequestId: () => this.counters.requestId++,
    post: (event) => transport.post(event),
    speakerWorkStarted: (sessionId) => this.speakerWorkStarted(sessionId),
    reloadProfiles: () => this.reloadSpeakerProfiles()
  });
  // Capture-relative spoken intervals by line sequence, used to map offline turns back
  // onto transcript lines. Cleared on a fresh Start.
  private lineTimes: LineTime[] = [];
  // Count, first and last only: the report reads nothing else, and a list grew all session.
  private captureStalls = { count: 0, first: 0, last: 0 };
  // The tab whose transcript the last capture produced. Survives Stop (unlike
  // tabId) so an on-Stop re-cluster can relabel that transcript in place.
  private lastCaptureTabId: number | undefined;
  // Set while stop() drains the pipeline: no new audio is fed, and a resolver
  // waits for the ASR FLUSH ack.
  private draining = false;
  // The capture the background started last, stamped on every event about it. Kept after
  // Stop, like `lastCaptureTabId`, for the final pass and a re-cluster.
  private captureId = "";

  // All or nothing: a Start that fails half way - the microphone already open, the worklet
  // refusing to load - lets go of what it opened instead of leaving the device on until
  // the next Start.
  async start(
    source: CaptureSource,
    streamId: string | undefined,
    tabId: number,
    captureId: string,
    speakerCount: number,
    monitorMuted: boolean
  ) {
    try {
      await this.openCapture(source, streamId, tabId, captureId, speakerCount, monitorMuted);
    } catch (error) {
      await this.stopCapture();
      this.status.fail(error instanceof Error ? error.message : String(error));
      this.publishStatus();
      throw error;
    }
  }

  private async openCapture(
    source: CaptureSource,
    streamId: string | undefined,
    tabId: number,
    captureId: string,
    speakerCount: number,
    monitorMuted: boolean
  ) {
    await this.stopCapture();
    this.captureId = captureId;
    const pipeline = this.createChannel(source, 0);
    this.channels.push(pipeline);
    this.sessionId = this.nextSessionId();
    this.tabId = tabId;
    this.lastCaptureTabId = tabId;
    this.captureStartedAt = performance.now();
    // Fresh session: drop the previous capture's diarization and line times.
    this.diarization.reset();
    this.lineTimes = [];
    this.captureStalls = { count: 0, first: 0, last: 0 };
    this.captureGraphReady = false;
    this.publishStatus();

    this.leaseWorkers();
    this.channels.forEach((each) => this.startRecognizer(each));
    // The rolling pass names chips from this store too, so a capture starting in a worker
    // that outlived the previous one must not begin with that one's voices: between the two
    // the user may have renamed somebody, deleted a voice, or switched memory off entirely.
    await this.reloadSpeakerProfiles();

    const channel = pipeline.channel;
    await channel.openDevice(streamId);
    const audio = new SessionAudio();
    this.audio = audio;

    // Warm the models and reset any leftover context from a prior run.
    for (const each of this.channels) {
      each.recognizer?.start(this.sessionId);
      each.segmenter?.postMessage({ type: "INIT" } satisfies SegmenterCommand);
    }
    this.speakerWorker?.postMessage({ type: "INIT" } satisfies SpeakerCommand);
    this.speakerWorker?.postMessage({ type: "SET_SPEAKER_COUNT", speakerCount } satisfies SpeakerCommand);
    this.clearContexts();

    await audio.open();
    await channel.connect(audio, monitorMuted);
    // A silent tab means the page is not playing; a silent microphone means nobody is
    // talking, which is its normal state and nothing to warn about.
    if (channel.traits.warnsOnSilence) {
      this.startSilentStreamWatch();
    }
    this.captureGraphReady = true;
    this.finishLoadingWhenReady();
  }

  // The first channel keeps the capture's clock and is the one diarized.
  private get primary(): ChannelPipeline | undefined {
    return this.channels[0];
  }

  // A channel in the given worker slot, not yet part of the capture. Its recognizer comes
  // once the lease is taken.
  private createChannel(source: CaptureSource, slot: number, fixedSpeaker?: SpeakerInfo): ChannelPipeline {
    const pipeline: ChannelPipeline = new ChannelPipeline(
      slot,
      new CaptureChannel(source, {
        // While Stop drains, no new audio is fed, so the FLUSH finalizes a stable hypothesis
        // instead of chasing a moving one.
        accepts: () => Boolean(pipeline.recognizer) && !this.draining && !pipeline.closing,
        frame: (frame) => this.handleFrame(pipeline, frame),
        level: (level) => this.reportMicLevel(level),
        ended: (message) => (pipeline === this.primary || !this.channels.includes(pipeline) ? this.reportCaptureEnded(message) : this.microphoneEnded(pipeline, message))
      }),
      {
        stage: (name) => this.stage(name),
        segmented: (each, context, result) => this.placeLines(each, context, result),
        boundaryRepaired: (result) => this.diarization.handleBoundaryRepaired(result)
      },
      fixedSpeaker
    );
    return pipeline;
  }

  // The microphone added to this running capture as a second channel, with its own
  // recognizer and segmenter in worker slot 1. Its lines are MICROPHONE_SPEAKER's: they skip
  // speaker attribution, and its audio never reaches the diarization, whose timeline is the
  // first channel's. All or nothing, and nothing else is touched: whatever fails - the
  // permission, the device, the capture ending while the device opened - lets go of the
  // microphone and leaves the first channel running as it was (ARCHITECTURE.md, stage 2).
  async addMicrophone(captureId: string): Promise<void> {
    if (!this.running || this.stopping || this.retired || captureId !== this.captureId || !this.audio) {
      throw new Error("Hõive ei käi, mikrofoni pole millele lisada.");
    }
    if (this.adding || this.channels.some((each) => each.channel.source === "mic")) {
      throw new Error("Mikrofon on juba hõives.");
    }
    this.adding = true;
    const sessionId = this.sessionId;
    const pipeline = this.createChannel("mic", 1, MICROPHONE_SPEAKER);
    let cancelled = false;
    const cancel = new Promise<never>((_, reject) => {
      this.cancelAdding = () => {
        cancelled = true;
        reject(new Error("Peata katkestas mikrofoni lisamise."));
      };
    });
    const stillWanted = () => !cancelled && this.running && !this.stopping && !this.retired && this.sessionId === sessionId;
    let opening: Promise<void> | undefined;
    this.status.setMicLoading(true);
    this.publishStatus();
    try {
      this.leaseWorkers([...this.channels, pipeline]);
      this.startRecognizer(pipeline);
      pipeline.recognizer?.start(sessionId);
      pipeline.segmenter?.postMessage({ type: "INIT" } satisfies SegmenterCommand);
      pipeline.recognizer?.clear(sessionId);
      pipeline.segmenter?.postMessage({ type: "CLEAR_CONTEXT", sessionId } satisfies SegmenterCommand);
      // A permission window or a device waking can take seconds, and Stop may begin meanwhile.
      // A cancel does not wait for it: the add gives up at once, and a device that opens
      // later is closed as it opens.
      opening = pipeline.channel.openDevice(undefined);
      await Promise.race([opening, cancel]);
      if (!stillWanted() || !this.audio) {
        throw new Error("Hõive lõppes enne, kui mikrofon avanes.");
      }
      await pipeline.channel.connect(this.audio, false);
      if (!stillWanted()) {
        throw new Error("Hõive lõppes enne, kui mikrofon avanes.");
      }
      this.channels.push(pipeline);
    } catch (error) {
      this.status.setMicLoading(false);
      this.publishStatus();
      await pipeline.channel.release();
      // Still opening: released again once it has, so its stream is never left running.
      void opening?.then(
        () => pipeline.channel.release(),
        () => undefined
      );
      pipeline.recognizer?.reset();
      pipeline.clear();
      // Its workers are heard no more; the capture keeps the lease it had.
      if (this.running && this.sessionId === sessionId) {
        this.leaseWorkers(this.channels);
      }
      throw error;
    } finally {
      this.adding = false;
      this.cancelAdding = undefined;
    }
  }

  // Stop is coming for this capture: an add still waiting for its device gives up now
  // rather than hold Stop behind it. Nothing to do when none is waiting.
  cancelMicrophone(captureId: string): void {
    if (captureId === this.captureId) {
      this.cancelAdding?.();
    }
  }

  private startRecognizer(pipeline: ChannelPipeline): void {
    pipeline.recognizer = new ChannelRecognizer(
      this.workers.get("asr", pipeline.slot),
      this.workers.get("vad", pipeline.slot),
      {
        sessionId: () => this.sessionId,
        capturing: () => this.tabId !== undefined,
        draining: () => this.draining || pipeline.closing
      },
      {
        modelStatus: (detail) => this.postModelStatus("asr", detail),
        ready: () => {
          // The microphone added to a running capture: its own model, said on its own line.
          if (pipeline.slot === 1) {
            this.status.setMicLoading(false);
            this.publishStatus();
          }
          this.finishLoadingWhenReady();
        },
        failed: (error) => void this.failActiveCapture(error),
        partial: (text) => this.handleAsrPartial(pipeline, text),
        segment: (segment) => this.handleAsrSegment(pipeline, segment),
        timing: (diagnostics) => this.postAsrTiming(diagnostics),
        vadRegion: (region) => this.postVadDiagnostic({ type: "TRANSCRIBE_VAD_REGION", region }),
        vadSummary: (summary) => this.postVadDiagnostic({ type: "TRANSCRIBE_VAD_SUMMARY", summary })
      },
      { idleFlushAfterSilenceMs: IDLE_ASR_FLUSH_AFTER_SILENCE_MS, flushTimeoutMs: DRAIN_STEP_TIMEOUT_MS }
    );
  }

  async stop() {
    this.stopping = true;
    await this.removing?.catch(() => undefined);
    // Flush the in-flight ASR hypothesis and segmenter buffer into the
    // transcript before anything is torn down - never drop queued content.
    await this.drainPipeline();
    // Nothing is fed after the drain, so the microphone or tab is let go now rather than
    // after the final clustering, which on a long recording takes minutes: Stop should
    // turn Chrome's recording indicator off when it is pressed.
    await this.releaseMedia();
    // Submit the last rolling chunk before teardown, then relabel. Runs while
    // this.sessionId still matches the worker's (stopCapture bumps it), so the
    // final block of a finished show cannot stay pending.
    if (OFFLINE_RELABEL_ENABLED) {
      await this.diarization.finish();
    }
    await this.stopCapture();
  }

  // Lossless Stop: (1) finalize the ASR stream's last un-endpointed hypothesis,
  // (2) let it traverse speaker attribution + segmentation, (3) force-flush the
  // segmenter buffer's held/leftover words, (4) wait for everything to post.
  // Every wait is bounded, so Stop can't hang even if a worker stalls.
  private async drainPipeline() {
    if (!this.primary?.recognizer || this.tabId === undefined) {
      return;
    }
    // Keep feeding for one grace window so the last in-flight frames land,
    // then stop feeding and finalize a stable hypothesis.
    await new Promise((resolve) => setTimeout(resolve, DRAIN_FEED_GRACE_MS));
    this.draining = true;

    // 1. Finalize every channel's ASR stream and wait for the acks.
    await Promise.all(this.channels.map((each) => each.recognizer?.flush(this.sessionId) ?? Promise.resolve()));

    // 2. Let the flushed tail segments finish speaker attribution + segmentation.
    await this.waitForPipeline(
      () =>
        this.speakerRequests.idle &&
        this.channels.every((each) => each.idle)
    );

    // 3. Force-flush each segmenter's buffer (held sentence + any leftover clause).
    for (const each of this.channels) {
      if (each.segmenter) {
        const requestId = this.counters.requestId++;
        const seq = (this.counters.captionSeq += 1);
        each.flush(requestId, this.sessionId, seq, each.channel.clockMs());
      }
    }

    // 4. Wait until the flush results (and any residual) have posted.
    await this.waitForPipeline(() => this.channels.every((each) => each.settled));
  }

  // Resolve once `isIdle()` holds, polling on a short interval, but never wait
  // longer than the step timeout so Stop always completes.
  private waitForPipeline(isIdle: () => boolean): Promise<void> {
    return new Promise((resolve) => {
      const start = performance.now();
      const check = () => {
        if (isIdle() || performance.now() - start >= DRAIN_STEP_TIMEOUT_MS) {
          resolve();
          return;
        }
        setTimeout(check, DRAIN_POLL_MS);
      };
      check();
    });
  }

  // Re-diarize a stopped transcript with a new speaker count: re-cluster the
  // retained pool (no re-segmentation) and relabel the tab in place.
  async recluster(speakerCount: number) {
    await this.diarization.recluster(speakerCount);
  }

  // Mute/unmute tab playback for the listener only. capture/silentGain keeps
  // feeding the ASR pipeline through the same graph either way, so transcription
  // never stops - this only silences the monitorGain -> destination path.
  setMonitorMuted(muted: boolean) {
    this.channels.forEach((each) => each.channel.setMonitorMuted(muted));
  }

  // Takes the workers for this capture: from here until the next Start, what they say
  // comes to this pipeline's handlers, and nothing about an older session gets through.
  // The microphone taken out of the running capture again: its last words through its
  // recognizer and segmenter into the transcript, the device let go - Chrome's microphone
  // mark goes off - and its workers no longer heard. The rest of the capture goes on as it
  // was; the workers stay warm for the next time it is switched on.
  async removeMicrophone(captureId: string): Promise<void> {
    const pipeline = this.channels.find((each) => each !== this.primary && each.channel.source === "mic");
    if (!this.running || this.stopping || captureId !== this.captureId || !pipeline || this.adding || this.removing) {
      throw new Error("Hõives pole mikrofoni, mida välja lülitada.");
    }
    this.removing = this.closeChannel(pipeline);
    try {
      await this.removing;
    } finally {
      this.removing = undefined;
    }
  }

  // The added microphone went away by itself: taken out like a switch-off, and only that is
  // reported - the capture goes on without it.
  private microphoneEnded(pipeline: ChannelPipeline, message: string): void {
    const tabId = this.tabId;
    if (tabId === undefined || this.stopping || this.removing) {
      return;
    }
    this.removing = this.closeChannel(pipeline).finally(() => {
      this.removing = undefined;
    });
    transport.post({ target: "background", type: "TRANSCRIBE_MIC_ENDED", tabId, captureId: this.captureId, error: message } satisfies RuntimeEvent);
  }

  // One channel's own drain, as Stop drains them all: a grace window for the last frames,
  // the recognizer finalized, its segmenter flushed, every wait bounded.
  private async closeChannel(pipeline: ChannelPipeline): Promise<void> {
    const sessionId = this.sessionId;
    await new Promise((resolve) => setTimeout(resolve, DRAIN_FEED_GRACE_MS));
    pipeline.closing = true;
    await pipeline.recognizer?.flush(sessionId);
    await this.waitForPipeline(() => pipeline.idle);
    if (pipeline.segmenter) {
      const requestId = this.counters.requestId++;
      const seq = (this.counters.captionSeq += 1);
      pipeline.flush(requestId, sessionId, seq, pipeline.channel.clockMs());
    }
    await this.waitForPipeline(() => pipeline.settled);
    await pipeline.channel.release();
    this.channels = this.channels.filter((each) => each !== pipeline);
    this.status.setMicLoading(false);
    pipeline.recognizer?.reset();
    pipeline.clear();
    if (this.running && this.sessionId === sessionId) {
      this.leaseWorkers(this.channels);
    }
  }

  private leaseWorkers(channels: ChannelPipeline[] = this.channels) {
    const handlers: Lille["handlers"] = {
      speaker: { message: this.handleSpeakerMessage, error: this.handleSpeakerWorkerError }
    };
    // Each channel hears its own slot's ASR, VAD and segmenter.
    for (const each of channels) {
      handlers[workerKey("asr", each.slot)] = {
        message: (event) => each.recognizer?.handleAsrMessage(event),
        error: (event) => each.recognizer?.handleAsrError(event),
        messageError: () => each.recognizer?.handleAsrMessageError()
      };
      handlers[workerKey("segmenter", each.slot)] = { message: each.handleMessage, error: each.handleError };
      handlers[workerKey("vad", each.slot)] = {
        message: (event) => each.recognizer?.handleVadMessage(event),
        error: (event) => each.recognizer?.handleVadError(event)
      };
    }
    this.workers.lease({ base: this.sessionId, handlers });
    for (const each of channels) {
      each.segmenter = this.workers.get("segmenter", each.slot);
    }
    this.repairSegmenter = this.primary?.segmenter;
    this.speakerWorker = this.workers.get("speaker");
  }

  // Voice memory is persistent and opt-in. Reloaded at every Start and before the final
  // pass, because panel actions - and the memory switch itself - may have changed the store
  // since the worker last read it. A worker outlives a capture. Access it through background
  // messaging because the offscreen document has no storage API.
  async reloadSpeakerProfiles() {
    try {
      const profiles = (await chrome.runtime.sendMessage({
        target: "background",
        type: "TRANSCRIBE_LOAD_VOICES"
      } satisfies ControlCommand)) as StoredSpeakerProfile[] | undefined;
      this.speakerWorker?.postMessage({ type: "SET_SPEAKER_PROFILES", profiles: profiles ?? [] } satisfies SpeakerCommand);
    } catch (error) {
      console.warn("[TranskribEST] voice profiles could not be read", error);
    }
  }

  private async saveSpeakerProfiles(profiles: StoredSpeakerProfile[]) {
    try {
      const response = (await chrome.runtime.sendMessage({
        target: "background",
        type: "TRANSCRIBE_SAVE_VOICES",
        profiles
      } satisfies ControlCommand)) as BackgroundStatusResponse | undefined;
      if (response?.ok === false) {
        console.warn("[TranskribEST] voice profiles were rejected by storage");
      }
    } catch (error) {
      console.warn("[TranskribEST] voice profiles could not be saved", error);
    }
  }

  // Sends the status line derived from the parts, if it changed. Only while capturing -
  // or to report the error that ended the capture.
  private publishStatus() {
    if (this.tabId === undefined && !this.status.failed) {
      return;
    }
    const line = this.status.message();
    const key = JSON.stringify(line);
    if (key === this.lastStatusLine) {
      return;
    }
    this.lastStatusLine = key;
    transport.postStatus(this.captureId, line.status, line.detail, line.detailParts);
  }

  // "tuvastan kõnelejaid" beside the standing notes while a rolling pass runs.
  private speakerWorkStarted(sessionId: number): () => void {
    const done = this.status.speakerWorkStarted();
    this.publishStatus();
    return () => {
      done();
      if (sessionId === this.sessionId) {
        this.publishStatus();
      }
    };
  }

  // Poll because a paused or blocked stream emits no frames on which to detect silence.
  // Audible input clears the warning; Stop clears the timer.
  private startSilentStreamWatch() {
    this.lastAudibleAt = performance.now();
    this.silentStreamTimer = setInterval(() => {
      if (this.status.isSilent || this.tabId === undefined) {
        return;
      }
      if (performance.now() - this.lastAudibleAt >= SILENT_STREAM_GRACE_MS) {
        this.status.setSilent(true);
        // A parked context looks exactly like a silent tab from here: no audio arrives and
        // none is played. Cheap to rule out before blaming the page.
        void this.audio?.ensureRunning("while the stream was silent");
        this.publishStatus();
      }
    }, SILENT_STREAM_CHECK_INTERVAL_MS);
  }

  // Torn down without a drain: a Start arrived while this capture still ran.
  abort(): Promise<void> {
    return this.stopCapture();
  }

  private async stopCapture() {
    this.sessionId = this.nextSessionId();
    this.lastAudibleAt = 0;
    this.timedLags = [];
    this.timedLagCount = 0;
    this.untimedBatches = 0;
    this.captureGraphReady = false;
    this.channels.forEach((each) => each.recognizer?.reset());
    this.speakerRequests.clear();
    // The stage counters are stamped with the audio clock, which restarts with the counter
    // above. Left standing they would add the next capture's events to this one's, and its
    // first gap would be measured against a `lastMs` from a recording that has ended.
    this.stages.clear();
    this.speakerAudio.clear();
    this.speakerAudioReadMs = 0;
    this.speakerProbeAudio.clear();
    this.speakerProbeBusy = false;
    this.lastSpeakerProbeAt = 0;
    this.pendingBoundaryPreviousSpeaker = undefined;
    this.channels.forEach((each) => each.clear());
    this.draining = false;
    // Keep the speaker embeddings so a stopped transcript can still be re-diarized.
    this.clearContexts(false);
    await this.releaseMedia();
    // Its clock goes with it: the next capture's timeline starts at zero.
    this.channels = [];
    this.tabId = undefined;
  }

  // The devices and the audio graph. Safe to call twice, and on a graph that was only half
  // built. The channel stays, with its clock, for the final pass.
  private async releaseMedia() {
    if (this.silentStreamTimer !== undefined) {
      clearInterval(this.silentStreamTimer);
      this.silentStreamTimer = undefined;
    }
    await Promise.all(this.channels.map((each) => each.channel.release()));
    await this.audio?.close();
    this.audio = undefined;
  }

  private handleFrame(pipeline: ChannelPipeline, frame: ChannelFrame) {
    const { samples: mono, sampleRate, rms } = frame;
    // Speakers and the silent-stream watch are the first channel's; a microphone added to
    // it only hears and is heard.
    if (pipeline !== this.primary) {
      if (rms >= SILENCE_RMS_THRESHOLD) {
        pipeline.recognizer?.heardSound();
      }
      pipeline.recognizer?.feed(frame);
      return;
    }

    // Preserve contiguous audio and timing. The speaker worker applies VAD immediately
    // before embedding; dropping silence here would splice the waveform and shift splits.
    const speakerFrame = mono.slice();
    this.speakerAudio.append(speakerFrame, sampleRate);
    this.speakerProbeAudio.append(speakerFrame.slice(), sampleRate);

    // The gate still decides when there is something worth probing, and whether
    // the tab is producing audio at all - it just no longer edits the audio.
    if (rms >= SILENCE_RMS_THRESHOLD) {
      pipeline.recognizer?.heardSound();
      this.maybeProbeSpeaker(sampleRate);
      this.lastAudibleAt = performance.now();
      if (this.status.isSilent) {
        this.status.setSilent(false);
        this.publishStatus();
      }
    }

    // Rolling offline diarization. Silence is included so chunkStartMs stays
    // aligned with transcript elapsed time.
    if (OFFLINE_RELABEL_ENABLED) {
      this.diarization.append(frame.samples16k);
    }

    // Last: the ASR takes the frame's own buffer.
    pipeline.recognizer?.feed(frame);
  }

  private async failActiveCapture(error: string) {
    if (this.tabId === undefined) {
      return;
    }
    const detail = shorten(error);
    await this.stopCapture();
    this.status.fail(detail);
    this.publishStatus();
  }

  private finishLoadingWhenReady() {
    const recognizersReady = this.channels.length > 0 && this.channels.every((each) => each.recognizer?.ready);
    if (!this.status.isLoading || this.tabId === undefined || !recognizersReady || !this.captureGraphReady) {
      return;
    }
    this.status.running();
    this.publishStatus();
  }

  // clearSpeaker=false keeps the speaker worker's session embeddings alive past a
  // Stop, so the transcript can be re-diarized with a new speaker count without
  // recording again. A fresh Start clears them (clearSpeaker=true).
  private clearContexts(clearSpeaker = true) {
    for (const each of this.channels) {
      each.recognizer?.clear(this.sessionId);
      each.segmenter?.postMessage({ type: "CLEAR_CONTEXT", sessionId: this.sessionId } satisfies SegmenterCommand);
    }
    if (clearSpeaker) {
      this.speakerWorker?.postMessage({ type: "CLEAR_CONTEXT", sessionId: this.sessionId } satisfies SpeakerCommand);
    }
  }

  // Stage name -> how many passed, when the last one did, and the gaps between them.
  private readonly stages = new Map<string, { count: number; lastMs: number; gaps: Array<{ atMs: number; gapMs: number }> }>();

  private stage(name: string) {
    const at = this.audioClockMs();
    const seen = this.stages.get(name) ?? { count: 0, lastMs: at, gaps: [] };
    if (seen.count > 0 && at - seen.lastMs >= STAGE_GAP_REPORT_MS) {
      // The longest gaps, not the first ones. Keeping the first forty filled the list inside
      // ten minutes on a chatty stage and left the rest of the recording - where the holes
      // actually were - unrecorded.
      seen.gaps.push({ atMs: Math.round(seen.lastMs), gapMs: Math.round(at - seen.lastMs) });
      if (seen.gaps.length > STAGE_GAP_LIMIT) {
        let smallest = 0;
        for (let index = 1; index < seen.gaps.length; index += 1) {
          if (seen.gaps[index].gapMs < seen.gaps[smallest].gapMs) {
            smallest = index;
          }
        }
        seen.gaps.splice(smallest, 1);
      }
    }
    seen.count += 1;
    seen.lastMs = at;
    this.stages.set(name, seen);
  }

  private stageSummary() {
    const out: Record<string, { count: number; gaps: Array<{ atMs: number; gapMs: number }> }> = {};
    for (const [name, seen] of this.stages) {
      out[name] = {
        count: seen.count,
        gaps: seen.gaps.map((gap) => ({ ...gap })).sort((left, right) => left.atMs - right.atMs)
      };
    }
    return {
      ...out,
      queued: {
        speaker: this.speakerRequests.depth,
        segmenter: this.channels.reduce((sum, each) => sum + each.depth, 0)
      }
    };
  }

  // The other workers are not worth the capture. An error that escaped one - which never
  // got to post its own SPEAKER_ERROR or SEGMENTER_ERROR - fails the request it was on the
  // same way that message would, so its queue moves on instead of waiting for an answer
  // that is not coming: the line keeps a default speaker, or skips segmentation.
  private readonly handleSpeakerWorkerError = (event: ErrorEvent) => {
    event.preventDefault();
    const active = this.speakerRequests.active;
    this.handleSpeakerMessage(
      new MessageEvent("message", {
        data: {
          type: "SPEAKER_ERROR",
          requestId: active?.requestId ?? -1,
          sessionId: active?.sessionId ?? this.sessionId,
          error: event.message || "speaker worker error"
        } satisfies SpeakerEvent
      })
    );
    this.speakerProbeBusy = false;
  };

  private handleAsrPartial(pipeline: ChannelPipeline, text: string) {
    // Stamp partials too: the overlay anchors a batch's interval on the first partial that
    // opened it, and that anchor has to be on the same clock as the final's atMs or every
    // line comes out skewed by the clock offset. Each channel's partials anchor its own.
    this.stage("asrPartial");
    this.postText(pipeline, (this.counters.captionSeq += 1), "partial", text, this.audioClockMs());
  }

  private handleAsrSegment(pipeline: ChannelPipeline, message: AsrSegment) {
    this.stage("asrSegment");
    const atMs = pipeline.channel.clockMs();
    // A fixed speaker needs no attribution. An ordinary idle flush can reuse its last label.
    const drain = message.flushSource === "idle";
    if (pipeline.fixedSpeaker || (drain && !message.replaySpan)) {
      pipeline.enqueue({
        requestId: this.counters.requestId++,
        sessionId: this.sessionId,
        seq: (this.counters.captionSeq += 1),
        text: message.text,
        final: message.final,
        atMs,
        speaker: pipeline.lastSegmenterSpeaker,
        words: message.words,
        drain
      });
      return;
    }
    this.enqueueSpeakerSegment({
      requestId: this.counters.requestId++,
      sessionId: this.sessionId,
      seq: (this.counters.captionSeq += 1),
      text: message.text,
      final: message.final,
      // The ASR commits at a VAD-detected pause, so this is the audio position where the
      // segment's speech ended - the same clock the diarization turns are on.
      atMs,
      audio: this.readSpeakerAudio(atMs, message),
      sampleRate: this.speakerAudio.sampleRate,
      words: message.words,
      drain
    });
  }

  private readSpeakerAudio(atMs: number, message: AsrSegment): Float32Array {
    // An endpoint or a probe advances the live cursor, but a replay can need older frames.
    const span = message.replaySpan;
    // Without word times the window itself stands in for the words. Reading on to `atMs`
    // instead would take in whatever came after the switch, another speaker's voice if one
    // started there - the very mislabel this avoids. An utterance that went on past the window
    // is still labelled by its own first 3 s.
    const startMs = span ? message.words?.[0]?.startMs ?? span.startMs : this.speakerAudioReadMs;
    const endMs = span ? message.words?.at(-1)?.endMs ?? span.endMs : atMs;
    const buffer = this.speakerAudio;
    const sampleAt = (ms: number) => buffer.samples - Math.round(((atMs - ms) * buffer.sampleRate) / 1000);
    this.speakerAudioReadMs = Math.max(this.speakerAudioReadMs, Math.min(endMs, atMs));
    return buffer.read(sampleAt(startMs), sampleAt(endMs));
  }

  private postAsrTiming(diagnostics: AsrTimingDiagnostics) {
    if (this.tabId === undefined) {
      return;
    }
    transport.post({
      target: "background",
      type: "TRANSCRIBE_ASR_TIMING_DIAGNOSTICS",
      tabId: this.tabId,
      captureId: this.captureId,
      diagnostics: { ...diagnostics, stages: this.stageSummary() }
    } satisfies RuntimeEvent);
  }

  // Both VAD diagnostics, and the ones that matter most arrive during teardown - the VAD is
  // still draining its queued frames when Stop clears `tabId`. `lastCaptureTabId` outlives
  // the capture, so the tail is not silently dropped.
  private postVadDiagnostic(
    event:
      | { type: "TRANSCRIBE_VAD_REGION"; region: VadSpeechRegion }
      | { type: "TRANSCRIBE_VAD_SUMMARY"; summary: VadSummary }
  ) {
    const tabId = this.tabId ?? this.lastCaptureTabId;
    if (tabId === undefined) {
      return;
    }
    transport.post({ target: "background", tabId, captureId: this.captureId, ...event } satisfies RuntimeEvent);
  }

  private readonly handleSpeakerMessage = (event: MessageEvent<SpeakerEvent>) => {
    const message = event.data;
    if (this.diarization.handleSpeakerMessage(message)) {
      return;
    }

    if (message.type === "SPEAKER_MODEL_LOADING") {
      this.postModelStatus("speaker", "laen");
      return;
    }
    if (message.type === "SPEAKER_MODEL_READY") {
      this.postModelStatus("speaker", "valmis");
      return;
    }
    if (message.type === "SPEAKER_MODEL_BYPASSED") {
      this.postModelStatus("speaker", `vahele jäetud: ${shorten(message.error)}`);
      return;
    }
    if (message.type === "MODEL_DOWNLOAD_PROGRESS") {
      this.postModelStatus("speaker", `${message.label}: ${message.detail}`);
      return;
    }
    if (message.type === "SPEAKER_ATTRIBUTED") {
      this.stage("speakerOut");
      const active = this.speakerRequests.complete(message.requestId, message.sessionId);
      if (!active) {
        return;
      }
      if (active && message.sessionId === this.sessionId) {
        this.enqueueAttributedSegment(active, message);
      }
      this.speakerRequests.pump();
      return;
    }
    if (message.type === "SPEAKER_PROBED") {
      if (message.sessionId !== this.sessionId) {
        return;
      }
      this.speakerProbeBusy = false;
      if (message.speakerChanged) {
        this.pendingBoundaryPreviousSpeaker = message.previousSpeaker;
        this.speakerAudioReadMs = this.audioClockMs();
      }
      this.maybeProbeSpeaker(this.speakerAudio.sampleRate);
      return;
    }
    if (message.type === "CHECKPOINT_STATE") {
      this.status.setBacklog(message.pending);
      this.publishStatus();
      return;
    }
    if (message.type === "SPEAKER_PROFILES_UPDATED") {
      void this.saveSpeakerProfiles(message.profiles);
      return;
    }
    if (message.type === "SPEAKER_ERROR") {
      if (this.speakerProbeBusy && message.sessionId === this.sessionId && !this.speakerRequests.isActive(message.requestId, message.sessionId)) {
        this.speakerProbeBusy = false;
        this.maybeProbeSpeaker(this.speakerAudio.sampleRate);
        return;
      }
      const active = this.speakerRequests.complete(message.requestId, message.sessionId);
      if (!active) {
        return;
      }
      console.warn("[TranskribEST] speaker attribution failed", message.error);
      if (message.sessionId === this.sessionId) {
        this.enqueueSegmenter({
          requestId: active.requestId,
          sessionId: active.sessionId,
          seq: active.seq,
          text: active.text,
          atMs: active.atMs,
          final: active.final,
          speaker: DEFAULT_SPEAKER,
          words: active.words,
          drain: active.drain
        });
      }
      this.speakerRequests.pump();
    }
  };

  private maybeProbeSpeaker(sampleRate: number) {
    if (!this.speakerWorker || this.speakerProbeBusy) {
      return;
    }
    const now = performance.now();
    if (now - this.lastSpeakerProbeAt < SPEAKER_PROBE_COOLDOWN_MS) {
      return;
    }
    if (this.speakerProbeAudio.samples < sampleRate * SPEAKER_PROBE_SECONDS) {
      return;
    }

    const audio = this.speakerProbeAudio.read();
    if (audio.length === 0) {
      return;
    }
    this.speakerProbeBusy = true;
    this.lastSpeakerProbeAt = now;
    const requestId = this.counters.requestId++;
    this.speakerWorker.postMessage(
      { type: "PROBE_SPEAKER", requestId, sessionId: this.sessionId, audio, sampleRate } satisfies SpeakerCommand,
      [audio.buffer]
    );
  }

  private enqueueSpeakerSegment(item: PendingSpeakerSegment) {
    this.stage("speakerIn");
    this.speakerRequests.enqueue(item);
  }

  private dispatchSpeakerSegment(item: PendingSpeakerSegment): boolean {
    if (!this.speakerWorker) {
      this.enqueueSegmenter({
        requestId: item.requestId,
        sessionId: item.sessionId,
        seq: item.seq,
        text: item.text,
        atMs: item.atMs,
        final: item.final,
        speaker: DEFAULT_SPEAKER,
        words: item.words,
        drain: item.drain
      });
      return false;
    }
    this.speakerWorker.postMessage(
      {
        type: "ATTRIBUTE_SEGMENT",
        requestId: item.requestId,
        sessionId: item.sessionId,
        seq: item.seq,
        audio: item.audio,
        sampleRate: item.sampleRate
      } satisfies SpeakerCommand,
      [item.audio.buffer]
    );
    return true;
  }

  private enqueueAttributedSegment(
    segment: PendingSpeakerSegment,
    attribution: Extract<SpeakerEvent, { type: "SPEAKER_ATTRIBUTED" }>
  ) {
    const primarySpeaker: SpeakerInfo = {
      speakerId: attribution.speakerId,
      speakerLabel: attribution.speakerLabel,
      speakerConfidence: attribution.speakerConfidence
    };

    // A speaker change was detected inside this segment: split the text at the
    // change point and give the tail to the second speaker.
    const split = attribution.secondPart ? splitTextByFraction(segment.text, attribution.secondPart.startFraction) : undefined;
    if (attribution.secondPart && split) {
      // Cut the timed words at the same index, or neither half can be timed. Only when
      // the array still matches the text - a mismatch here would hand the second
      // speaker the first speaker's clock.
      const timed = segment.words?.length === wordCount(segment.text) ? segment.words : undefined;
      this.enqueueSegmenter({
        requestId: segment.requestId,
        sessionId: segment.sessionId,
        seq: segment.seq,
        text: split.first,
        final: true,
        atMs: segment.atMs,
        speaker: primarySpeaker,
        boundaryPreviousSpeaker: this.takeBoundaryPreviousSpeaker(attribution),
        words: timed?.slice(0, split.index)
      });
      this.enqueueSegmenter({
        requestId: this.counters.requestId++,
        sessionId: segment.sessionId,
        seq: (this.counters.captionSeq += 1),
        text: split.second,
        final: segment.final,
        atMs: segment.atMs,
        speaker: {
          speakerId: attribution.secondPart.speakerId,
          speakerLabel: attribution.secondPart.speakerLabel,
          speakerConfidence: attribution.secondPart.speakerConfidence
        },
        words: timed?.slice(split.index),
        drain: segment.drain
      });
      return;
    }

    this.enqueueSegmenter({
      requestId: segment.requestId,
      sessionId: segment.sessionId,
      seq: segment.seq,
      text: segment.text,
      final: segment.final,
      atMs: segment.atMs,
      speaker: primarySpeaker,
      boundaryPreviousSpeaker: this.takeBoundaryPreviousSpeaker(attribution),
      words: segment.words,
      drain: segment.drain
    });
  }

  private takeBoundaryPreviousSpeaker(attribution: Extract<SpeakerEvent, { type: "SPEAKER_ATTRIBUTED" }>): SpeakerInfo | undefined {
    if (attribution.speakerChanged) {
      this.pendingBoundaryPreviousSpeaker = undefined;
      return attribution.previousSpeaker;
    }
    if (!this.pendingBoundaryPreviousSpeaker) {
      return undefined;
    }
    if (this.pendingBoundaryPreviousSpeaker.speakerId === attribution.speakerId) {
      this.pendingBoundaryPreviousSpeaker = undefined;
      return undefined;
    }
    const speaker = this.pendingBoundaryPreviousSpeaker;
    this.pendingBoundaryPreviousSpeaker = undefined;
    return speaker;
  }

  // A channel's sentences: placed on its timeline after its previous line, and posted.
  private placeLines(pipeline: ChannelPipeline, context: SegmenterRequestContext, message: SegmentedResult) {
    if (message.sessionId !== this.sessionId || message.texts.length === 0) {
      return;
    }
    if (message.diagnostics && this.lastCaptureTabId !== undefined) {
      transport.post({
        target: "background",
        type: "TRANSCRIBE_TEXT_REPAIR_DIAGNOSTICS",
        tabId: this.lastCaptureTabId,
        captureId: this.captureId,
        diagnostics: message.diagnostics
      } satisfies RuntimeEvent);
    }
    // Use spoken sample time to match offline turns; wall time includes pipeline latency.
    const finishedAtMs = performance.now() - this.captureStartedAt;
    this.reportCaptureStall(finishedAtMs - context.atMs);
    const timing = placeSegmentedLines(message.texts, message.spans, context.atMs, pipeline.lastLineAtMs);
    this.reportTimingSource(
      timing.lastMeasuredEndMs === undefined ? undefined : context.atMs - timing.lastMeasuredEndMs
    );
    timing.lines.forEach((line, index) => {
      this.postFinalText(
        pipeline,
        line.text,
        line.atMs,
        context.speaker,
        index === 0 ? context.boundaryPreviousSpeaker : undefined,
        line.span,
        line.timingSource
      );
    });
    pipeline.lastLineAtMs = timing.lastEmittedAtMs;
  }

  // Attributed text goes to the diarized channel's segmenter.
  private enqueueSegmenter(item: PendingSegmenter) {
    this.primary?.enqueue(item);
  }

  // Diarization uses accepted-audio time. It intentionally stalls when the worklet emits
  // no input, keeping transcript and diarization clocks aligned.
  private audioClockMs(): number {
    return this.primary?.channel.clockMs() ?? 0;
  }

  // DIAGNOSTIC. The audio clock, for the overlay's clock ping. Undefined when nothing is
  // capturing - the counter reads 0 then, which is a position, not an absence, and would
  // otherwise look like a real answer.
  clockMs(): number | undefined {
    return this.primary?.channel.live ? this.audioClockMs() : undefined;
  }

  // Difference between batch arrival and the recognizer's last word time. Report missing
  // timings rather than silently substituting the estimate being measured.
  private reportTimingSource(lagMs: number | undefined) {
    if (lagMs === undefined) {
      this.untimedBatches += 1;
      if (this.untimedBatches === 1 || this.untimedBatches % 50 === 0) {
        console.debug(`[TranskribEST][time] ${this.untimedBatches} batch(es) with no word timing - estimating from arrival`);
      }
      return;
    }
    this.timedLagCount += 1;
    this.timedLags.push(lagMs);
    // The recent ones: a median over the whole session was re-sorted every 25 lines and
    // grew without end, and what it answers - is timing working now - is about the present.
    if (this.timedLags.length > TIMED_LAG_WINDOW) {
      this.timedLags.shift();
    }
    // The first one immediately: "no output" is not evidence that timing works, and a
    // capture short enough to test with never reaches the periodic report.
    if (this.timedLagCount !== 1 && this.timedLagCount % 25 !== 0) {
      return;
    }
    const sorted = [...this.timedLags].sort((a, b) => a - b);
    const median = sorted[Math.floor(sorted.length / 2)];
    console.debug(
      `[TranskribEST][time] ${this.timedLagCount} timed batches, ${this.untimedBatches} untimed; ` +
        `arrival ran ${(median / 1000).toFixed(2)}s behind the spoken end (median of the last ${sorted.length}), ` +
        `range ${(sorted[0] / 1000).toFixed(2)}..${(sorted[sorted.length - 1] / 1000).toFixed(2)}s`
    );
  }

  // Wall time minus audio time: how much real time produced no audio. Not pipeline
  // latency - an ad break shows up here in full - but it is the one number that
  // explains why a capture's timeline is shorter than the wall-clock session.
  private reportCaptureStall(stallMs: number) {
    const stalls = this.captureStalls;
    stalls.count += 1;
    stalls.first = stalls.count === 1 ? stallMs : stalls.first;
    stalls.last = stallMs;
    if (stalls.count % 25 !== 0) {
      return;
    }
    const { first, last } = stalls;
    console.debug(
      `[TranskribEST][diar] silent/undelivered capture time after ${stalls.count} lines: ` +
        `${(last / 1000).toFixed(1)}s total (was ${(first / 1000).toFixed(2)}s at the first line)`
    );
  }

  // A line or a partial from one channel, which the panel is told: it keeps a live line
  // and a previous line per channel.
  private postText(
    pipeline: ChannelPipeline,
    seq: number,
    kind: TranscriptKind,
    text: string,
    atMs?: number,
    speaker?: SpeakerInfo,
    span?: LineSpan,
    timingSource?: TimingSource
  ) {
    const tabId = this.tabId;
    if (tabId === undefined) {
      return;
    }
    // Store each line's own span for offline turn mapping. Boundary-split lines share
    // `atMs`, so using it would give the first line the second line's territory. Only the
    // diarized channel's: the final pass must never relabel a microphone line.
    if (kind === "final" && atMs !== undefined && pipeline === this.primary) {
      this.lineTimes.push({ seq, atMs, startMs: span?.audioStartMs, endMs: span?.audioEndMs ?? atMs, text, timingSource });
    }
    transport.post({
      target: "background",
      type: "TRANSCRIBE_TEXT",
      tabId,
      captureId: this.captureId,
      seq,
      kind,
      channel: pipeline.channel.source,
      span,
      timingSource,
      text,
      atMs,
      ...speaker
    } satisfies RuntimeEvent);
  }

  private postFinalText(
    pipeline: ChannelPipeline,
    text: string,
    atMs: number,
    speaker: SpeakerInfo,
    boundaryPreviousSpeaker?: SpeakerInfo,
    span?: LineSpan,
    timingSource?: TimingSource
  ) {
    // Every emitted row needs a fresh monotonic seq: one segmenter result can produce
    // several rows, and a held tail can arrive in a later result.
    for (const line of routeSpeakerBoundary(
      text,
      speaker,
      boundaryPreviousSpeaker,
      span,
      MIN_BOUNDARY_TAIL_WORDS
    )) {
      this.stage("lineOut");
      this.postText(pipeline, (this.counters.captionSeq += 1), "final", line.text, atMs, line.speaker, line.span, timingSource);
    }
  }

  // No "punkt" source: the segmenter loads no model and posts no MODEL_* events, so the
  // branch that composed a chip for it was dead for as long as it existed.
  private postModelStatus(source: "asr" | "speaker", detail: string) {
    this.status.model(source, detail);
    this.publishStatus();
  }

  // May arrive before the microphone is open; MicMute holds it until the track exists.
  setMicMuted(muted: boolean) {
    this.channels.forEach((each) => each.channel.setMicMuted(muted));
  }

  private reportMicLevel(level: number) {
    if (this.tabId === undefined) {
      return;
    }
    transport.post({ target: "background", type: "TRANSCRIBE_MIC_LEVEL", tabId: this.tabId, captureId: this.captureId, level } satisfies RuntimeEvent);
  }

  private reportCaptureEnded(error: string) {
    const tabId = this.tabId;
    if (tabId === undefined) {
      return;
    }
    transport.post({ target: "background", type: "TRANSCRIBE_CAPTURE_ENDED", tabId, captureId: this.captureId, error } satisfies RuntimeEvent);
  }
}

// Split a segment's words at a fraction (the detected change point). Proportional
// by word count - no per-word timing - so it's approximate but keeps each side
// non-empty. Returns undefined when there aren't two words to split.
function splitTextByFraction(text: string, fraction: number): { first: string; second: string; index: number } | undefined {
  const words = text.split(/\s+/).filter(Boolean);
  if (words.length < 2) {
    return undefined;
  }
  const index = Math.max(1, Math.min(words.length - 1, Math.round(fraction * words.length)));
  // The index is returned so a timed word array can be cut at exactly the same place.
  return { first: words.slice(0, index).join(" "), second: words.slice(index).join(" "), index };
}

function shorten(text: string): string {
  return text.length > 160 ? `${text.slice(0, 157)}...` : text;
}

