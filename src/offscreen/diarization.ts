// Who spoke when, worked out from the whole of a capture rather than line by line: the
// rolling pass during capture, the final pass at Stop, a re-cluster with a new speaker
// count after it, the online fallback when the offline pass finds nothing, and the
// boundary repair that runs once labels are settled. It maps the speaker worker's turns
// onto the capture's lines and posts the results. The live attribution of each new line
// stays with the capture; so do the lines themselves. (ARCHITECTURE.md, stage 1.5.)
import type { SpeakerAssignment, TimingSource } from "../types/messages/common";
import type { RuntimeEvent } from "../types/messages/overlay";
import type { LineBoundaryJoin, SegmenterCommand, SegmenterEvent } from "../types/messages/segmenter";
import type { DiarizationProgress, SpeakerCommand, SpeakerEvent } from "../types/messages/speaker";
import { TARGET_SAMPLE_RATE } from "./capture-channel";
import { RollingAudioBuffer } from "./rolling-audio-buffer";
import { mapTurnsToLines, type SpeakerTurn } from "./turn-mapping";

// Rolling offline diarization: DIART-style 5 s context updated every 0.5 s.
// If the speaker worker falls behind, the next submitted buffer can be longer
// than 5 s; the worker catches up by sliding 5 s windows through it.
// Must stay >= the worker's SEG_WINDOW_SAMPLES: it segments in fixed windows and
// produces none at all if handed a buffer shorter than one, which reads as
// diarization quietly doing nothing rather than as a failure.
const ROLLING_DIARIZATION_WINDOW_SECONDS = 5;
const ROLLING_DIARIZATION_STEP_SECONDS = 0.5;
const ROLLING_DIARIZATION_LOCK_DELAY_MS = 30_000;
const MIN_DIARIZATION_CHUNK_SECONDS = 1;
const FINAL_OFFLINE_RELABEL_ON_STOP = true;
// Watchdog for missing progress, not total runtime. Long passes may run while reporting.
const OFFLINE_DIARIZATION_STALL_MS = 60_000;
// Cap on how long Stop waits for the online re-cluster or the boundary pass before giving
// up, so Stop never hangs on them.
const FINALIZE_TIMEOUT_MS = 8000;
const DEBUG_DIAR_MAPPING = false;
const DEBUG_DIAR_MAPPING_NEARBY_MS = 2500;
const DEBUG_DIAR_MAPPING_TEXT = 90;

// A line as the capture keeps it for mapping turns onto: its own spoken interval.
export type LineTime = {
  seq: number;
  atMs: number;
  startMs?: number;
  // Where the line's speech ended. Equal to `atMs` unless the line carried measured
  // bounds - and a boundary split is the case where those two differ and it matters.
  endMs: number;
  text: string;
  timingSource?: TimingSource;
};

// What the diarization asks of the capture it works for.
export type DiarizationContext = {
  speaker(): Worker | undefined;
  segmenter(): Worker | undefined;
  sessionId(): number;
  // A capture is running: not stopped, not torn down.
  capturing(): boolean;
  // A newer capture has started since this one.
  newerCaptureRunning(): boolean;
  // The tab of the capture these lines came from. Survives Stop.
  tabId(): number | undefined;
  captureId(): string;
  clockMs(): number;
  lines(): LineTime[];
  nextRequestId(): number;
  post(event: RuntimeEvent): void;
  // Shows "tuvastan kõnelejaid" while a rolling pass runs; returns how to take it down.
  speakerWorkStarted(sessionId: number): () => void;
  // The final pass writes the voice store back, so it reads the store fresh first.
  reloadProfiles(): Promise<void>;
};

export class Diarization {
  // Rolling 16 kHz mono audio waiting to be diarized. The worker keeps the
  // resulting embeddings/turns; this side keeps only the current chunk.
  private readonly audio = new RollingAudioBuffer();
  private task: Promise<void> = Promise.resolve();
  private flushScheduled = false;
  private passRunning = false;
  private rerunRequested = false;
  private pendingFinalize: { requestId: number; resolve: (assignments: SpeakerAssignment[]) => void } | undefined;
  private pendingOfflineTurns:
    | { requestId: number; resolve: (turns: SpeakerTurn[]) => void; onProgress: () => void }
    | undefined;
  private readonly loggedMapping = new Set<string>();
  // Boundary repair rewrites text before editing opens; later re-clusters must not
  // overwrite user edits.
  private boundaryPassDone = false;
  private pendingBoundaryRepair?: { requestId: number; resolve: (answer: { joins: LineBoundaryJoin[]; examined: number }) => void };

  constructor(private readonly context: DiarizationContext) {}

  // A fresh capture: drop the previous one's rolling buffer and passes.
  reset(): void {
    this.audio.reset();
    this.task = Promise.resolve();
    this.flushScheduled = false;
    this.passRunning = false;
    this.rerunRequested = false;
    this.loggedMapping.clear();
    this.boundaryPassDone = false;
  }

  // One frame of 16 kHz audio. Silence is included so chunkStartMs stays aligned with
  // transcript elapsed time.
  append(samples16k: Float32Array): void {
    this.audio.append(samples16k);
    if (
      this.audio.unsubmittedSamples >= TARGET_SAMPLE_RATE * ROLLING_DIARIZATION_STEP_SECONDS &&
      this.audio.bufferedSamples >= TARGET_SAMPLE_RATE * ROLLING_DIARIZATION_WINDOW_SECONDS
    ) {
      this.scheduleRolling();
    }
  }

  // Stop: let a rolling pass in progress finish, submit the last chunk, and relabel the
  // whole capture. Runs before the capture's session number moves on, so the final
  // block of a finished show cannot stay pending.
  async finish(): Promise<void> {
    await this.task;
    await this.flushRolling(true);
  }

  // Re-diarize a stopped transcript with a new speaker count: re-cluster the retained
  // pool (no re-segmentation) and relabel the tab in place. A final-quality pass: pinned
  // counts use k-means, auto uses HDBSCAN.
  async recluster(speakerCount: number): Promise<void> {
    const speaker = this.context.speaker();
    if (!speaker || this.context.tabId() === undefined) {
      return;
    }
    speaker.postMessage({ type: "SET_SPEAKER_COUNT", speakerCount } satisfies SpeakerCommand);
    await this.relabelFromOfflinePool(0, this.context.sessionId(), true);
  }

  // The speaker worker's answers that belong to diarization. False for the others, which
  // are the live attribution's.
  handleSpeakerMessage(message: SpeakerEvent): boolean {
    if (message.type === "DIARIZATION_FINALIZED") {
      if (this.pendingFinalize?.requestId === message.requestId) {
        const resolve = this.pendingFinalize.resolve;
        this.pendingFinalize = undefined;
        resolve(message.assignments);
      }
      return true;
    }
    if (message.type === "OFFLINE_DIARIZATION_TURNS") {
      if (this.pendingOfflineTurns?.requestId === message.requestId) {
        const resolve = this.pendingOfflineTurns.resolve;
        this.pendingOfflineTurns = undefined;
        resolve(message.turns);
      }
      return true;
    }
    if (message.type === "SPEAKER_PROFILE_MAP") {
      const tabId = this.context.tabId();
      if (tabId !== undefined && !this.superseded(message.sessionId)) {
        this.context.post({
          target: "background",
          type: "TRANSCRIBE_PROFILE_MAP",
          tabId,
          captureId: this.context.captureId(),
          entries: message.entries
        });
      }
      return true;
    }
    if (message.type === "DIARIZATION_PROGRESS") {
      if (this.pendingOfflineTurns?.requestId !== message.requestId) {
        return true;
      }
      // Re-arm the stall watchdog first: the pass is demonstrably alive, whether or not
      // anyone is still listening at the other end.
      this.pendingOfflineTurns.onProgress();
      this.postProgress(message.sessionId, {
        phase: message.phase,
        fraction: message.fraction,
        segments: message.segments
      });
      return true;
    }
    if (message.type === "DIARIZATION_DIAGNOSTICS") {
      // Final-pass diagnostics run after teardown, so they go to the capture's tab unless
      // a newer capture has taken ownership.
      const tabId = this.context.tabId();
      if (tabId !== undefined && !this.superseded(message.sessionId)) {
        this.context.post({
          target: "background",
          type: "TRANSCRIBE_DIARIZATION_DIAGNOSTICS",
          tabId,
          captureId: this.context.captureId(),
          diagnostics: message.diagnostics
        });
      }
      return true;
    }
    return false;
  }

  handleBoundaryRepaired(message: Extract<SegmenterEvent, { type: "LINE_BOUNDARIES_REPAIRED" }>): void {
    const pending = this.pendingBoundaryRepair;
    if (!pending || pending.requestId !== message.requestId) {
      return;
    }
    this.pendingBoundaryRepair = undefined;
    console.debug(`[TranskribEST] line boundaries: ${message.joins.length} joined of ${message.examined} examined`);
    pending.resolve({ joins: message.joins, examined: message.examined });
  }

  // A newer capture is running than the one this answer was about: a later session of
  // this capture's own, or another capture altogether.
  private superseded(sessionId: number): boolean {
    return sessionId !== this.context.sessionId() && (this.context.capturing() || this.context.newerCaptureRunning());
  }

  private scheduleRolling(): void {
    if (this.passRunning) {
      this.rerunRequested = true;
      return;
    }
    if (this.flushScheduled) {
      return;
    }
    this.flushScheduled = true;
    this.task = this.runRollingLoop().catch((error) => console.warn("[TranskribEST][diar] rolling diarization failed", error));
  }

  private async runRollingLoop(): Promise<void> {
    this.passRunning = true;
    try {
      do {
        this.rerunRequested = false;
        await this.flushRolling(false);
      } while (
        this.rerunRequested &&
        this.audio.unsubmittedSamples >= TARGET_SAMPLE_RATE * ROLLING_DIARIZATION_STEP_SECONDS &&
        this.audio.bufferedSamples >= TARGET_SAMPLE_RATE * ROLLING_DIARIZATION_WINDOW_SECONDS
      );
    } finally {
      this.passRunning = false;
    }
  }

  // Submit accumulated audio to the worker, then relabel recent/unlocked rows.
  // final=true is used on Stop so the last partial chunk of the show is still
  // diarized before teardown.
  private async flushRolling(final: boolean): Promise<void> {
    const sessionId = this.context.sessionId();
    const minNewSamples = TARGET_SAMPLE_RATE * (final ? MIN_DIARIZATION_CHUNK_SECONDS : ROLLING_DIARIZATION_STEP_SECONDS);
    const minWindowSamples = TARGET_SAMPLE_RATE * (final ? MIN_DIARIZATION_CHUNK_SECONDS : ROLLING_DIARIZATION_WINDOW_SECONDS);
    this.flushScheduled = false;

    if (this.audio.unsubmittedSamples >= minNewSamples && this.audio.bufferedSamples >= minWindowSamples) {
      this.submitChunk(sessionId, minNewSamples, final);
    } else if (!final) {
      return;
    }

    if (final && !FINAL_OFFLINE_RELABEL_ON_STOP) {
      return;
    }

    // Line times and diarization turns are both on the audio clock; the wall clock can
    // diverge during buffering, ad breaks or paused playback.
    const lockBeforeMs = final ? 0 : Math.max(0, this.context.clockMs() - ROLLING_DIARIZATION_LOCK_DELAY_MS);
    // Add rolling-diarization activity without replacing standing warnings or backlog state.
    const announced = !final && this.context.capturing() && sessionId === this.context.sessionId();
    const done = announced ? this.context.speakerWorkStarted(sessionId) : undefined;
    try {
      await this.relabelFromOfflinePool(lockBeforeMs, sessionId, final);
    } finally {
      done?.();
    }
  }

  private submitChunk(sessionId: number, minNewSamples: number, final: boolean): void {
    const speaker = this.context.speaker();
    if (!speaker || this.audio.unsubmittedSamples < minNewSamples) {
      return;
    }
    const windowSamples = TARGET_SAMPLE_RATE * ROLLING_DIARIZATION_WINDOW_SECONDS;
    const stepSamples = TARGET_SAMPLE_RATE * ROLLING_DIARIZATION_STEP_SECONDS;
    const submission = this.audio.takeSubmission(final, windowSamples, stepSamples);
    const { audio, chunkStartSample, commitStartSample } = submission;
    const chunkStartMs = (chunkStartSample / TARGET_SAMPLE_RATE) * 1000;
    const commitStartMs = (commitStartSample / TARGET_SAMPLE_RATE) * 1000;
    if (!final && audio.length > windowSamples * 2) {
      console.debug(
        `[TranskribEST][diar] rolling diarization is behind: submitting ${(audio.length / TARGET_SAMPLE_RATE).toFixed(1)}s ` +
          `buffer for ${((this.audio.totalSamples - commitStartSample) / TARGET_SAMPLE_RATE).toFixed(1)}s of new audio`
      );
    }
    speaker.postMessage({ type: "DIARIZE_CHUNK", sessionId, audio, chunkStartMs, commitStartMs } satisfies SpeakerCommand, [
      audio.buffer
    ]);
  }

  // Run offline diarization clustering over the retained worker pool and push the
  // resulting labels to the transcript's tab. minLineAtMs implements row locking:
  // older rows are considered settled and are not relabeled on rolling passes.
  private async relabelFromOfflinePool(minLineAtMs: number, expectedSessionId: number, final: boolean): Promise<void> {
    const tabId = this.context.tabId();
    if (tabId === undefined) {
      return;
    }
    const assignments = await this.finalizeOffline(minLineAtMs, expectedSessionId, final);
    if (this.superseded(expectedSessionId)) {
      return;
    }
    // Count lines left on weaker live labels when the offline pass has no assignment.
    const eligibleLines = this.context.lines().filter((line) => line.endMs >= minLineAtMs).length;
    const uncovered = eligibleLines - assignments.length;
    if (uncovered > 0) {
      console.debug(`[TranskribEST] ${uncovered}/${eligibleLines} recent lines kept their live speaker label`);
    }
    if (assignments.length > 0) {
      this.context.post({ target: "background", type: "TRANSCRIBE_RELABEL", tabId, captureId: this.context.captureId(), assignments });
    } else if (minLineAtMs === 0) {
      // pyannote produced nothing (model missing / no speech) - fall back to the
      // online ECAPA re-cluster so we still relabel something.
      await this.finalizeOnline();
    }
    // Boundary repair can still help when diarization produced no assignments; no speaker
    // label is not evidence of a speaker change.
    if (final) {
      await this.repairLineBoundaries(tabId, assignments, expectedSessionId);
    }
  }

  // Fallback when offline diarization returns no assignments. Re-cluster online ECAPA
  // embeddings with a timeout instead of leaving provisional labels unchanged.
  private async finalizeOnline(): Promise<void> {
    const speaker = this.context.speaker();
    // Only while the capture still runs: this is the Stop pass, before teardown.
    if (!speaker || !this.context.capturing()) {
      return;
    }
    const tabId = this.context.tabId();
    if (tabId === undefined) {
      return;
    }
    const requestId = this.context.nextRequestId();
    const assignments = await new Promise<SpeakerAssignment[]>((resolve) => {
      const timer = setTimeout(() => {
        this.pendingFinalize = undefined;
        resolve([]);
      }, FINALIZE_TIMEOUT_MS);
      this.pendingFinalize = {
        requestId,
        resolve: (value) => {
          clearTimeout(timer);
          resolve(value);
        }
      };
      speaker.postMessage({ type: "FINALIZE_DIARIZATION", requestId, sessionId: this.context.sessionId() } satisfies SpeakerCommand);
    });

    if (assignments.length > 0) {
      this.context.post({ target: "background", type: "TRANSCRIBE_RELABEL", tabId, captureId: this.context.captureId(), assignments });
    }
  }

  // Run the word-boundary repair once more with neighbouring lines visible, after speaker
  // labels are final enough to reject joins across people.
  private async repairLineBoundaries(tabId: number, assignments: SpeakerAssignment[], expectedSessionId: number): Promise<void> {
    const segmenter = this.context.segmenter();
    const lineTimes = this.context.lines();
    if (this.boundaryPassDone || !segmenter || lineTimes.length < 2) {
      return;
    }
    this.boundaryPassDone = true;
    const speakerBySeq = new Map(assignments.map((assignment) => [assignment.seq, assignment.speakerId]));
    const lines = lineTimes.map((line) => ({
      seq: line.seq,
      text: line.text,
      speakerId: speakerBySeq.get(line.seq)
    }));

    const requestId = this.context.nextRequestId();
    const answer = await new Promise<{ joins: LineBoundaryJoin[]; examined: number }>((resolve) => {
      const timer = self.setTimeout(() => {
        this.pendingBoundaryRepair = undefined;
        console.warn("[TranskribEST] line boundary pass timed out - text left as decoded");
        resolve({ joins: [], examined: 0 });
      }, FINALIZE_TIMEOUT_MS);
      this.pendingBoundaryRepair = {
        requestId,
        resolve: (value) => {
          clearTimeout(timer);
          resolve(value);
        }
      };
      segmenter.postMessage({
        type: "REPAIR_LINE_BOUNDARIES",
        requestId,
        sessionId: expectedSessionId,
        lines
      } satisfies SegmenterCommand);
    });

    const { joins, examined } = answer;
    // Export diagnostics even when nothing joined; release builds strip debug logs.
    if (expectedSessionId !== this.context.sessionId()) {
      return;
    }
    // Keep this document's copy current too, so a later re-cluster does not re-emit stale text.
    const bySeq = new Map(this.context.lines().map((line) => [line.seq, line]));
    for (const join of joins) {
      const first = bySeq.get(join.firstSeq);
      const second = bySeq.get(join.secondSeq);
      if (!first || !second) {
        continue;
      }
      first.text = `${first.text.trimEnd().slice(0, -join.first.length)}${join.joined}`;
      second.text = second.text.trimStart().slice(join.second.length).trimStart();
    }
    this.context.post({ target: "background", type: "TRANSCRIBE_RETEXT", tabId, captureId: this.context.captureId(), joins, examined });
  }

  private async finalizeOffline(minLineAtMs: number, expectedSessionId: number, final: boolean): Promise<SpeakerAssignment[]> {
    const speaker = this.context.speaker();
    if (!speaker) {
      return [];
    }
    const requestId = this.context.nextRequestId();
    const startedAt = performance.now();
    // The rolling pass reads the store as loaded at Start; the final pass is the one whose
    // result is written back, so its copy is refreshed again here - the panel's own renames
    // and merges happen between the two.
    if (final) {
      await this.context.reloadProfiles();
    }
    const turns = await new Promise<SpeakerTurn[]>((resolve) => {
      // Reset the watchdog on progress; total runtime is intentionally unbounded.
      let timer = 0;
      // Only the final pass is slow enough to report, so only it needs taking down again.
      // Rolling passes run every few seconds throughout the capture and would otherwise
      // each post a clear for an indicator that was never shown.
      let reported = false;
      const arm = () => {
        clearTimeout(timer);
        timer = self.setTimeout(() => {
          this.pendingOfflineTurns = undefined;
          console.warn(
            `[TranskribEST][diar] offline diarization STALLED - no progress for ${OFFLINE_DIARIZATION_STALL_MS}ms ` +
              `(${(this.audio.totalSamples / TARGET_SAMPLE_RATE / 60).toFixed(1)} min seen) - keeping live labels`
          );
          if (reported) {
            this.postProgress(expectedSessionId, { phase: "cluster", fraction: 0, segments: 0, done: true });
          }
          resolve([]);
        }, OFFLINE_DIARIZATION_STALL_MS);
      };
      arm();
      this.pendingOfflineTurns = {
        requestId,
        onProgress: () => {
          reported = true;
          arm();
        },
        resolve: (value) => {
          clearTimeout(timer);
          if (reported) {
            this.postProgress(expectedSessionId, { phase: "cluster", fraction: 1, segments: 0, done: true });
          }
          resolve(value);
        }
      };
      speaker.postMessage({
        type: "FINALIZE_OFFLINE_DIARIZATION",
        requestId,
        sessionId: expectedSessionId,
        // Global clustering is quadratic in the pool and the pool grows all session,
        // so it is a Stop-time job. A rolling pass only needs provisional labels for
        // recent lines, and the final pass overwrites every one of them anyway.
        globalCluster: minLineAtMs === 0,
        phantomMerge: minLineAtMs === 0,
        // Not the same question as globalCluster, which only asks "are any rows
        // locked" - and none are for the first ROLLING_DIARIZATION_LOCK_DELAY_MS of
        // every capture, so it reads true on ordinary rolling passes at the start.
        final
      } satisfies SpeakerCommand);
    });
    const lines = this.context.lines();
    const { assignments, contested, winnerShare } = mapTurnsToLines(turns, lines, {
      minLineAtMs,
      // Logging stays here: it needs a dedup set, the debug constants and a console, none
      // of which belong in a decision that is otherwise a function of its arguments.
      onDecision: (decision) =>
        this.logMapping(
          decision.line,
          decision.spanStart,
          decision.spanEnd,
          decision.overlapById,
          decision.best,
          decision.confidence,
          decision.turns,
          decision.reason
        )
    });
    if (contested > 0) {
      console.debug(
        `[TranskribEST][diar] ${contested}/${assignments.length} lines had more than one candidate speaker, ` +
          `winner took ${((winnerShare / contested) * 100).toFixed(0)}% of the overlap on average`
      );
    }
    console.debug(
      `[TranskribEST][diar] offline pass: ${turns.length} turns in ${((performance.now() - startedAt) / 1000).toFixed(1)}s ` +
        `-> ${assignments.length}/${lines.filter((line) => line.endMs >= minLineAtMs).length} recent lines assigned`
    );
    return assignments;
  }

  // To the capture's tab because the final pass runs after teardown. A done progress
  // clears the indicator when the pass stops.
  private postProgress(sessionId: number, progress: DiarizationProgress): void {
    const tabId = this.context.tabId();
    if (tabId === undefined || this.superseded(sessionId)) {
      return;
    }
    this.context.post({
      target: "background",
      type: "TRANSCRIBE_DIARIZATION_PROGRESS",
      tabId,
      captureId: this.context.captureId(),
      ...progress
    });
  }

  // Prefer each line's spoken interval. Falling back to the previous line's end includes
  // intervening silence and can contaminate speaker overlap.
  private logMapping(
    line: { seq: number; atMs: number; startMs?: number; text: string },
    spanStart: number,
    spanEnd: number,
    overlapById: Map<string, { ms: number; label: string }>,
    best: { id: string; ms: number; label: string } | undefined,
    confidence: number,
    turns: SpeakerTurn[],
    reason: string
  ): void {
    if (!DEBUG_DIAR_MAPPING) {
      return;
    }
    const key = `${line.seq}:${Math.round(spanStart)}:${Math.round(spanEnd)}:${best?.id ?? "none"}:${reason}`;
    if (this.loggedMapping.has(key)) {
      return;
    }
    this.loggedMapping.add(key);
    const overlaps =
      overlapById.size > 0
        ? [...overlapById.entries()]
            .sort((a, b) => b[1].ms - a[1].ms)
            .map(([id, value]) => `${id} ${(value.ms / 1000).toFixed(2)}s`)
            .join(", ")
        : "none";
    const nearby = turns
      .filter((turn) => turn.endMs >= spanStart - DEBUG_DIAR_MAPPING_NEARBY_MS && turn.startMs <= spanEnd + DEBUG_DIAR_MAPPING_NEARBY_MS)
      .slice(0, 12)
      .map((turn) => `${formatSeconds(turn.startMs)}-${formatSeconds(turn.endMs)} ${turn.speakerId}`)
      .join(" | ");
    const text = line.text.replace(/\s+/g, " ").slice(0, DEBUG_DIAR_MAPPING_TEXT);
    console.debug(
      `[TranskribEST][diar-map] ${reason} seq=${line.seq} line=${formatSeconds(spanStart)}-${formatSeconds(spanEnd)} ` +
        `winner=${best?.id ?? "none"} conf=${Math.round(confidence * 100)}% overlaps=[${overlaps}] ` +
        `turns=[${nearby || "none"}] "${text}"`
    );
  }
}

function formatSeconds(ms: number): string {
  return `${(ms / 1000).toFixed(3)}s`;
}
