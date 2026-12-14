import type { ClockPingResponse, ControlCommand } from "../types/messages/control";

const CLOCK_PROBE_INTERVAL_MS = 1000;
const CLOCK_BRIDGE_WINDOW = 15;
const SEEK_PREROLL_MS = 450;
const DEBUG_CLOCK_BRIDGE = false;
const LATENCY_IDLE_HOLD_MS = 600;
// Chosen between sub-second probe jitter and the multi-second offset of a new media timeline.
const TIMELINE_BREAK_MS = 3_000;
// How much audio the offsets are kept for. It has to outlast the longest the ASR can hold
// speech back before emitting it, because a line is converted with the offset of the moment
// its audio was captured - and a backlog of minutes has happened.
const TIMELINE_HISTORY_MS = 10 * 60 * 1000;
// How far the media clock may disagree with wall time across one ping before the probe is
// read as having straddled a jump and thrown away.
const PROBE_CLOCK_JUMP_MS = 1_000;

export type TimeSource = "media" | "elapsed";

export type ClockBridgeOptions = {
  isCurrentInstance: () => boolean;
  retireInstance: () => void;
  onReanchor: () => void;
  onProbe: () => void;
};

// `playing` false: the media stood still - paused or ended - when the probe read it.
type ClockSample = { mediaMs: number; audioMs: number; playing?: boolean };
type TimelineSegment = { fromAudioMs: number; forced: boolean; samples: ClockSample[] };
// Audio captured while the media stood at `mediaMs`. `untilAudioMs` is Infinity while it
// still stands.
type Standstill = { fromAudioMs: number; untilAudioMs: number; mediaMs: number; lastAudioMs: number };
// A media clock that moved less than this between two standing probes did not move.
const STANDSTILL_MOVE_MS = 500;

// Historical audio-to-media offsets. Delayed ASR output must use the offset from when its
// audio was captured, never one from after a seek or source change. Samples are segmented at
// timeline breaks and lookups use a local median without crossing those breaks.
export class OffsetTimeline {
  private segments: TimelineSegment[] = [];
  private breakPending = false;
  // While the media stands its clock does not move and the audio clock does, so there is
  // no offset: those probes are kept apart from the segments, which they would only bend.
  private standstills: Standstill[] = [];
  private lastPlaying: ClockSample | undefined;

  clear(): void {
    this.segments = [];
    this.breakPending = false;
    this.standstills = [];
    this.lastPlaying = undefined;
  }

  // The point the media stood at when this audio was captured, and how long it had stood
  // by then; undefined for audio captured while it played.
  standstillAt(audioMs: number): { mediaMs: number; pausedMs: number } | undefined {
    const still = this.standstills.find((each) => each.fromAudioMs <= audioMs && audioMs < each.untilAudioMs);
    return still ? { mediaMs: still.mediaMs, pausedMs: audioMs - still.fromAudioMs } : undefined;
  }

  private addStanding(sample: ClockSample): void {
    const open = this.standstills.at(-1)?.untilAudioMs === Infinity ? this.standstills.at(-1) : undefined;
    if (open && Math.abs(sample.mediaMs - open.mediaMs) <= STANDSTILL_MOVE_MS) {
      open.lastAudioMs = sample.audioMs;
      return;
    }
    let fromAudioMs: number;
    if (open) {
      // Sought while paused: the new point from halfway between the two probes.
      open.untilAudioMs = (open.lastAudioMs + sample.audioMs) / 2;
      fromAudioMs = open.untilAudioMs;
    } else {
      // It stopped where the last playing probe would have reached the point it stands at.
      const playing = this.lastPlaying;
      fromAudioMs = playing
        ? Math.min(Math.max(playing.audioMs + (sample.mediaMs - playing.mediaMs), playing.audioMs), sample.audioMs)
        : sample.audioMs;
    }
    this.standstills.push({ fromAudioMs, untilAudioMs: Infinity, mediaMs: sample.mediaMs, lastAudioMs: sample.audioMs });
  }

  // The page reported a clock break (a seek, a rate change), so the next probe starts a new
  // segment whatever its offset. Until it arrives there is no current offset - which is what
  // the latency readout expects - but audio captured before the break still converts.
  breakNext(): void {
    if (this.segments.length > 0) {
      this.breakPending = true;
    }
  }

  add(sample: ClockSample): void {
    if (sample.playing === false) {
      this.addStanding(sample);
      return;
    }
    // Playing again after a standstill: it started where the media it has played since
    // began. What comes after is a new segment from there, whatever its offset.
    let resumedAtMs: number | undefined;
    const open = this.standstills.at(-1);
    if (open && open.untilAudioMs === Infinity) {
      open.untilAudioMs = Math.min(Math.max(sample.audioMs - (sample.mediaMs - open.mediaMs), open.lastAudioMs), sample.audioMs);
      resumedAtMs = open.untilAudioMs;
    }
    this.lastPlaying = sample;
    const current = this.segments.at(-1);
    const last = current?.samples.at(-1);
    const forced = this.breakPending || resumedAtMs !== undefined;
    this.breakPending = false;
    if (!current || !last) {
      this.segments.push({ fromAudioMs: -Infinity, forced, samples: [sample] });
      return;
    }
    const offset = sample.audioMs - sample.mediaMs;
    if (!forced && Math.abs(offset - (last.audioMs - last.mediaMs)) <= TIMELINE_BREAK_MS) {
      current.samples.push(sample);
    } else if (!forced && this.isStrayProbe(current, offset)) {
      // One probe that disagreed and the next that agrees with what came before: the ping was
      // slow, the timeline did not move. Drop the stray rather than keep a one-probe segment
      // that would hand its error to a second of audio and to the latency readout.
      this.segments.pop();
      this.segments[this.segments.length - 1].samples.push(sample);
    } else {
      // The jump happened somewhere between the two probes; the midpoint is the best guess
      // and is at most half a probe interval wrong. After a standstill it is known better.
      this.segments.push({ fromAudioMs: resumedAtMs ?? (last.audioMs + sample.audioMs) / 2, forced, samples: [sample] });
    }
    this.trim(sample.audioMs);
  }

  currentOffsetMs(): number | undefined {
    const current = this.segments.at(-1);
    if (this.breakPending || !current) {
      return undefined;
    }
    return windowOffset(current.samples, current.samples.length - 1);
  }

  offsetAtAudioMs(audioMs: number): number | undefined {
    const last = this.segments.at(-1)?.samples.at(-1);
    if (!last) {
      return undefined;
    }
    // After a reported break and before the probe that follows it, audio newer than the last
    // probe may already belong to the new timeline, and nothing says which.
    if (this.breakPending && audioMs > last.audioMs) {
      return undefined;
    }
    let segment = this.segments[0];
    for (const candidate of this.segments) {
      if (candidate.fromAudioMs > audioMs) {
        break;
      }
      segment = candidate;
    }
    return windowOffset(segment.samples, nearestIndex(segment.samples, audioMs));
  }

  private isStrayProbe(current: TimelineSegment, offset: number): boolean {
    const previous = this.segments.at(-2);
    if (current.forced || current.samples.length !== 1 || !previous) {
      return false;
    }
    const before = windowOffset(previous.samples, previous.samples.length - 1);
    return Math.abs(offset - before) <= TIMELINE_BREAK_MS;
  }

  private trim(latestAudioMs: number): void {
    const cutoff = latestAudioMs - TIMELINE_HISTORY_MS;
    const oldest = this.segments[0]?.samples[0];
    if (!oldest || oldest.audioMs >= cutoff) {
      return;
    }
    for (const segment of this.segments) {
      const keepFrom = segment.samples.findIndex((sample) => sample.audioMs >= cutoff);
      segment.samples = keepFrom < 0 ? [] : segment.samples.slice(keepFrom);
    }
    this.segments = this.segments.filter((segment) => segment.samples.length > 0);
    this.standstills = this.standstills.filter((still) => still.untilAudioMs >= cutoff);
    // Audio older than the history maps onto the oldest segment kept: a best effort for
    // something that should not happen, rather than no answer at all.
    if (this.segments.length > 0) {
      this.segments[0].fromAudioMs = -Infinity;
    }
  }
}

// Reject probes spanning a media-clock jump. The tolerance accepts coarse clocks while
// remaining below changes that would disturb the offset median.
export function clockProbeJumped(beforeSeconds: number, afterSeconds: number, elapsedMs: number): boolean {
  return Math.abs((afterSeconds - beforeSeconds) * 1000 - elapsedMs) > PROBE_CLOCK_JUMP_MS;
}

// Median offset over a CLOCK_BRIDGE_WINDOW of probes containing `centre`: centred on it where
// there is room, the trailing window when `centre` is the newest probe - which is exactly the
// window the bridge used before it kept any history.
function windowOffset(samples: ClockSample[], centre: number): number {
  const start = Math.max(0, Math.min(centre - (CLOCK_BRIDGE_WINDOW >> 1), samples.length - CLOCK_BRIDGE_WINDOW));
  return median(samples.slice(start, start + CLOCK_BRIDGE_WINDOW).map((sample) => sample.audioMs - sample.mediaMs));
}

// Samples within a segment are in audio order: the audio clock only moves forward.
function nearestIndex(samples: ClockSample[], audioMs: number): number {
  let low = 0;
  let high = samples.length - 1;
  while (low < high) {
    const mid = (low + high) >> 1;
    if (samples[mid].audioMs < audioMs) {
      low = mid + 1;
    } else {
      high = mid;
    }
  }
  if (low > 0 && audioMs - samples[low - 1].audioMs <= samples[low].audioMs - audioMs) {
    return low - 1;
  }
  return low;
}

// The audio-to-media offset a panel had when its page went away, parked with the
// transcript. The Stop that a reload triggers finishes after the old page is gone, and its
// last lines reach the new panel, which has never probed the clock: without this they
// were placed on the capture's elapsed time, a jump back from the media time before them
// that also read as the page starting new media.
export type CarriedClock = { offsetMs: number };

export class ClockBridge {
  private timer: number | undefined;
  private timeline = new OffsetTimeline();
  private lastGoodOffsetMs: number | undefined;
  // From the page before a reload; used only where this panel has no offset of its own,
  // and only until a capture starts here.
  private carried: CarriedClock | undefined;
  // Counts reported clock breaks, so a probe can tell whether one happened while it waited.
  private breaks = 0;
  private misses = 0;
  private explained = false;
  private lastClockElement: HTMLMediaElement | undefined;

  constructor(private readonly options: ClockBridgeOptions) {}

  setRunning(running: boolean): void {
    if (running === (this.timer !== undefined)) {
      return;
    }
    if (!running) {
      this.stop();
      return;
    }
    this.timeline.clear();
    this.lastGoodOffsetMs = undefined;
    this.carried = undefined;
    this.lastClockElement = undefined;
    this.misses = 0;
    this.explained = false;
    this.watchMediaClockBreaks(true);
    void this.probe();
    this.timer = setInterval(() => {
      if (!this.options.isCurrentInstance()) {
        this.options.retireInstance();
        return;
      }
      void this.probe();
    }, CLOCK_PROBE_INTERVAL_MS) as unknown as number;
  }

  reset(): void {
    this.timeline.clear();
    this.lastGoodOffsetMs = undefined;
    this.carried = undefined;
    this.lastClockElement = undefined;
    this.misses = 0;
    this.explained = false;
  }

  // The offset NOW. For the latency readout and "is there a clock at all"; converting a
  // captured position goes through audioToMediaMs, which uses the offset of its own time.
  offsetMs(): number | undefined {
    const current = this.timeline.currentOffsetMs();
    if (current !== undefined) {
      this.lastGoodOffsetMs = current;
    }
    return this.lastGoodOffsetMs;
  }

  // What to park with the transcript: this panel's latest offset, or the one it was
  // handed, so a second reload still carries it.
  carry(): CarriedClock | undefined {
    const offsetMs = this.timeline.currentOffsetMs() ?? this.lastGoodOffsetMs;
    return offsetMs !== undefined ? { offsetMs } : this.carried;
  }

  adoptCarried(carried: CarriedClock | undefined): void {
    this.carried = carried;
  }

  // A capture is starting here: its audio has nothing to do with the page before.
  dropCarried(): void {
    this.carried = undefined;
  }

  audioToMediaMs(audioMs?: number): number | undefined {
    if (audioMs === undefined) {
      return undefined;
    }
    const still = this.standstillAt(audioMs);
    if (still) {
      return still.mediaMs;
    }
    const offsetMs = this.offsetFor(audioMs);
    return offsetMs === undefined ? undefined : audioMs - offsetMs;
  }

  // Both ends on the offset of the START. A span keeps its own duration: converting the ends
  // separately would, for a span that happens to straddle a timeline jump, put its end
  // minutes before its start. A span begun while the media stood starts at the point it
  // stood at.
  bridgedSpan(audioStartMs: number, audioEndMs: number): { start: number; end: number } | undefined {
    const still = this.standstillAt(audioStartMs);
    if (still) {
      return { start: still.mediaMs, end: still.mediaMs + (audioEndMs - audioStartMs) };
    }
    const offsetMs = this.offsetFor(audioStartMs);
    return offsetMs === undefined ? undefined : { start: audioStartMs - offsetMs, end: audioEndMs - offsetMs };
  }

  // How long the media had stood still when this audio was captured; undefined while it
  // played, and wherever there is no media clock of this panel's own.
  pausedMsAt(audioMs: number): number | undefined {
    return this.standstillAt(audioMs)?.pausedMs;
  }

  private standstillAt(audioMs: number): { mediaMs: number; pausedMs: number } | undefined {
    return this.mediaClockElement() ? this.timeline.standstillAt(audioMs) : undefined;
  }

  // This panel's own offset needs a media element on the page to mean anything. A carried
  // one does not: it describes the video the audio was captured from, on the page before,
  // and the reloaded page's player has usually not even started.
  private offsetFor(audioMs: number): number | undefined {
    const own = this.timeline.offsetAtAudioMs(audioMs);
    if (own !== undefined) {
      return this.mediaClockElement() ? own : undefined;
    }
    return this.carried?.offsetMs;
  }

  currentTimeSource(): TimeSource {
    return this.offsetMs() !== undefined && this.mediaClockElement() ? "media" : "elapsed";
  }

  currentMediaTimeSeconds(): number | undefined {
    return this.mediaClockElement()?.currentTime;
  }

  canSeek(): boolean {
    return this.offsetMs() !== undefined && this.seekableMediaElement() !== undefined;
  }

  seekToMs(mediaMs: number): void {
    const media = this.seekableMediaElement();
    if (!media) {
      return;
    }
    media.currentTime = Math.max(0, (mediaMs - SEEK_PREROLL_MS) / 1000);
    void media.play().catch(() => undefined);
  }

  private stop(): void {
    if (this.timer !== undefined) {
      clearInterval(this.timer);
      this.timer = undefined;
      this.watchMediaClockBreaks(false);
    }
  }

  // Keep pre-break history for delayed lines, but expose no current offset until a new probe.
  private reanchor = (): void => {
    this.breaks += 1;
    this.timeline.breakNext();
    this.lastGoodOffsetMs = undefined;
    this.options.onReanchor();
    void this.probe();
  };

  private watchMediaClockBreaks(watch: boolean): void {
    const method = watch ? "addEventListener" : "removeEventListener";
    document[method]("seeked", this.reanchor, true);
    document[method]("ratechange", this.reanchor, true);
  }

  private miss(reason: string): void {
    this.misses += 1;
    if (this.misses === 5 && !this.explained) {
      this.explained = true;
      if (DEBUG_CLOCK_BRIDGE) {
        console.debug(`[clock] paari ei saa: ${reason}`);
      }
    }
  }

  private async probe(): Promise<void> {
    const breaksBefore = this.breaks;
    const startedAt = performance.now();
    const before = this.currentMediaTimeSeconds();
    if (before === undefined) {
      this.miss("lehel pole loetavat meediakella (peatatud algusesse, otseülekanne, või pleier võõras iframe'is)");
      return;
    }
    if (!playbackRateIsOne()) {
      // Cleared, not broken: at any rate but 1x audio and media are not an offset apart at
      // all, so no earlier timeline can be trusted to describe what comes after it either.
      this.timeline.clear();
      this.lastGoodOffsetMs = undefined;
      this.miss("taasesituse kiirus ei ole 1x, ajad tulevad salvestuse algusest");
      return;
    }

    let audioMs: number | undefined;
    try {
      const response = (await chrome.runtime.sendMessage({
        target: "background",
        type: "TRANSCRIBE_CLOCK_PING"
      } satisfies ControlCommand)) as ClockPingResponse | undefined;
      audioMs = response?.audioMs;
    } catch {
      this.miss("offscreen ei vasta");
      return;
    }

    const after = this.currentMediaTimeSeconds();
    if (audioMs === undefined || after === undefined) {
      this.miss("offscreen ei salvesta");
      return;
    }
    // A probe is valid only if the media clock ran continuously while its ping was in flight.
    // Page events catch seeks; wall-time disagreement also catches silent source changes.
    if (this.breaks !== breaksBefore || clockProbeJumped(before, after, performance.now() - startedAt)) {
      return;
    }
    const mediaMs = (before * 1000 + after * 1000) / 2;
    const media = this.mediaClockElement();
    const playing = media ? !media.paused && !media.ended : true;
    this.timeline.add({ mediaMs, audioMs, playing });
    this.options.onProbe();
  }

  private mediaClockElement(): HTMLMediaElement | undefined {
    const medias = Array.from(document.querySelectorAll("video, audio")) as HTMLMediaElement[];
    let best: HTMLMediaElement | undefined;
    for (const media of medias) {
      if (!Number.isFinite(media.currentTime) || media.currentTime <= 0) {
        continue;
      }
      if (!best) {
        best = media;
        continue;
      }
      const playing = !media.paused && !media.ended;
      const bestPlaying = !best.paused && !best.ended;
      if (playing !== bestPlaying) {
        if (playing) {
          best = media;
        }
      } else if (media.currentTime > best.currentTime) {
        best = media;
      }
    }
    if (best) {
      this.lastClockElement = best;
      return best;
    }
    return this.lastClockElement?.isConnected ? this.lastClockElement : undefined;
  }

  private seekableMediaElement(): HTMLMediaElement | undefined {
    const media = this.mediaClockElement();
    if (!media) {
      return undefined;
    }
    const ranges = media.seekable;
    if (ranges.length === 0) {
      return undefined;
    }
    const end = ranges.end(ranges.length - 1);
    return Number.isFinite(end) && end > 0 ? media : undefined;
  }
}

export type LatencyInput = {
  clock: ClockBridge;
  vadRegions: Array<{ startMs: number; endMs: number }>;
  outputUpToMs?: number;
  owedFromMs?: number;
  pendingLineStartMs?: number;
  lastLatencyMs?: number;
  latencyIdleSince?: number;
};

export type LatencyResult = {
  latencyMs?: number;
  lastLatencyMs?: number;
  latencyIdleSince?: number;
};

export function currentLatency(input: LatencyInput): LatencyResult {
  // Missing clock data hides the current reading but preserves hold state for the next valid
  // probe. A stale pre-seek latency must not be displayed as current.
  const unchanged = { lastLatencyMs: input.lastLatencyMs, latencyIdleSince: input.latencyIdleSince };
  if (input.clock.offsetMs() === undefined) {
    return unchanged;
  }
  const mediaSeconds = input.clock.currentMediaTimeSeconds();
  if (mediaSeconds === undefined) {
    return unchanged;
  }
  const nowMs = mediaSeconds * 1000;
  let anchorMs: number | undefined;
  if (input.outputUpToMs !== undefined) {
    for (let i = input.vadRegions.length - 1; i >= 0; i -= 1) {
      const region = input.vadRegions[i];
      if (region.endMs <= input.outputUpToMs) {
        break;
      }
      const from = Math.max(region.startMs, input.outputUpToMs);
      if (from < nowMs) {
        anchorMs = from;
      }
    }
  }
  if (anchorMs === undefined && input.owedFromMs !== undefined && input.owedFromMs < nowMs) {
    anchorMs = input.owedFromMs;
  }
  if (anchorMs === undefined && input.pendingLineStartMs !== undefined) {
    anchorMs = input.pendingLineStartMs;
  }
  if (anchorMs !== undefined) {
    const latencyMs = Math.max(0, nowMs - anchorMs);
    return { latencyMs, lastLatencyMs: latencyMs, latencyIdleSince: undefined };
  }
  const now = performance.now();
  const latencyIdleSince = input.latencyIdleSince ?? now;
  if (now - latencyIdleSince < LATENCY_IDLE_HOLD_MS) {
    return {
      latencyMs: input.lastLatencyMs,
      lastLatencyMs: input.lastLatencyMs,
      latencyIdleSince
    };
  }
  return { latencyMs: undefined, lastLatencyMs: undefined, latencyIdleSince };
}

export function formatElapsed(atMs?: number): string {
  const totalSeconds = Math.max(0, Math.floor((atMs ?? 0) / 1000));
  const hours = Math.floor(totalSeconds / 3600);
  const minutes = Math.floor((totalSeconds % 3600) / 60);
  const seconds = totalSeconds % 60;
  const mm = String(minutes).padStart(2, "0");
  const ss = String(seconds).padStart(2, "0");
  return hours > 0 ? `${hours}:${mm}:${ss}` : `${mm}:${ss}`;
}

export function formatLatency(ms: number): string {
  return `${(ms / 1000).toFixed(1)} s`;
}

function playbackRateIsOne(): boolean {
  const medias = Array.from(document.querySelectorAll("video, audio")) as HTMLMediaElement[];
  return medias.every((media) => media.paused || media.playbackRate === 1);
}

function median(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  return sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}
