// Decoding pyannote's powerset output into spans of speech.
//
// The model emits one logit vector per frame over SEG_POWERSET - the subsets of up to
// SEG_LOCAL_SPEAKERS that can be active at once - and this turns that into per-speaker
// frames, then spans, then the runs an embedding is taken over.
//
// Deterministic over its inputs, so it can be tested on built logits without a model.

import {
  SEG_LOCAL_SPEAKERS,
  SEG_MIN_TURN_SECONDS,
  SEG_POOL_MAX_GAP_SECONDS,
  SEG_POWERSET,
  SEG_SPEAKER_ACTIVE_THRESHOLD,
  TARGET_SAMPLE_RATE
} from "./constants";
import type { LocalSpan } from "./types";

// Counters for the debug line at the end of the chunk. Nothing here affects behaviour.
export type ChunkStats = {
  windows: number;
  speakersPerWindow: number[];
  rawSpans: number;
  rawSpanSeconds: number;
  embeddedRuns: number;
  orphanSpans: number;
  committedSeconds: number;
  embeddedFrameSeconds: number;
  cleanSelectedSeconds: number;
  cleanPooledRuns: number;
  fallbackFrameRuns: number;
  marginalOnlyFrames: number;
  constraints: number;
  committedTurns: number;
};

export function emptyChunkStats(): ChunkStats {
  return {
    windows: 0,
    speakersPerWindow: [],
    rawSpans: 0,
    rawSpanSeconds: 0,
    embeddedRuns: 0,
    orphanSpans: 0,
    committedSeconds: 0,
    embeddedFrameSeconds: 0,
    cleanSelectedSeconds: 0,
    cleanPooledRuns: 0,
    fallbackFrameRuns: 0,
    marginalOnlyFrames: 0,
    constraints: 0,
    committedTurns: 0
  };
}

// Use per-speaker marginals across powerset classes rather than winner-takes-all argmax,
// which would erase likely secondary speakers in overlaps and fast exchanges.
export function activeFramesFromLogits(logits: Float32Array, frameCount: number, stats: ChunkStats): boolean[][] {
  const active: boolean[][] = Array.from({ length: SEG_LOCAL_SPEAKERS }, () => new Array<boolean>(frameCount).fill(false));
  const probs = new Float64Array(7);
  const marginals = new Float64Array(SEG_LOCAL_SPEAKERS);
  for (let frame = 0; frame < frameCount; frame += 1) {
    let max = -Infinity;
    for (let cls = 0; cls < 7; cls += 1) {
      const value = logits[frame * 7 + cls];
      if (value > max) {
        max = value;
      }
    }
    let total = 0;
    for (let cls = 0; cls < 7; cls += 1) {
      probs[cls] = Math.exp(logits[frame * 7 + cls] - max);
      total += probs[cls];
    }
    marginals.fill(0);
    for (let cls = 0; cls < 7; cls += 1) {
      probs[cls] /= total;
      for (const speaker of SEG_POWERSET[cls]) {
        marginals[speaker] += probs[cls];
      }
    }

    let argmax = 0;
    for (let speaker = 1; speaker < SEG_LOCAL_SPEAKERS; speaker += 1) {
      if (marginals[speaker] > marginals[argmax]) {
        argmax = speaker;
      }
    }
    for (let speaker = 0; speaker < SEG_LOCAL_SPEAKERS; speaker += 1) {
      if (marginals[speaker] >= SEG_SPEAKER_ACTIVE_THRESHOLD) {
        active[speaker][frame] = true;
        if (speaker !== argmax) {
          stats.marginalOnlyFrames += 1;
        }
      }
    }
  }
  return active;
}

// Which local speakers were ever active in the same frame as which others.
export function simultaneousPairs(active: boolean[][], frameCount: number): boolean[][] {
  const simultaneous: boolean[][] = Array.from({ length: SEG_LOCAL_SPEAKERS }, () =>
    new Array<boolean>(SEG_LOCAL_SPEAKERS).fill(false)
  );
  for (let frame = 0; frame < frameCount; frame += 1) {
    for (let i = 0; i < SEG_LOCAL_SPEAKERS; i += 1) {
      if (!active[i][frame]) {
        continue;
      }
      for (let j = i + 1; j < SEG_LOCAL_SPEAKERS; j += 1) {
        if (active[j][frame]) {
          simultaneous[i][j] = true;
        }
      }
    }
  }
  return simultaneous;
}

// The active frames of one local speaker, grouped into contiguous spans and mapped
// back onto absolute time. Anything shorter than SEG_MIN_TURN_SECONDS is dropped.
export function collectLocalSpans(
  activeFrames: boolean[],
  frameCount: number,
  secondsPerFrame: number,
  windowSampleCount: number,
  windowStart: number,
  chunkStartMs: number
): LocalSpan[] {
  const spans: LocalSpan[] = [];
  let spanStart = -1;
  for (let frame = 0; frame <= frameCount; frame += 1) {
    const on = frame < frameCount && activeFrames[frame];
    if (on && spanStart < 0) {
      spanStart = frame;
    } else if (!on && spanStart >= 0) {
      const startFrame = spanStart;
      const endFrame = frame;
      spanStart = -1;
      if ((endFrame - startFrame) * secondsPerFrame < SEG_MIN_TURN_SECONDS) {
        continue;
      }
      const startSample = Math.floor(startFrame * secondsPerFrame * TARGET_SAMPLE_RATE);
      const endSample = Math.min(windowSampleCount, Math.floor(endFrame * secondsPerFrame * TARGET_SAMPLE_RATE));
      spans.push({
        startMs: ((windowStart + startSample) / TARGET_SAMPLE_RATE) * 1000 + chunkStartMs,
        endMs: ((windowStart + endSample) / TARGET_SAMPLE_RATE) * 1000 + chunkStartMs,
        startSample,
        endSample,
        startFrame,
        endFrame
      });
    }
  }
  return spans;
}

// Contiguous runs: a gap this short inside one local speaker is a breath, so
// pooling across it adds signal. A longer gap is where somebody else spoke.
export function groupIntoRuns(spans: LocalSpan[]): LocalSpan[][] {
  const runs: LocalSpan[][] = [];
  for (const span of spans) {
    const current = runs[runs.length - 1];
    const previous = current?.[current.length - 1];
    if (current && previous && (span.startSample - previous.endSample) / TARGET_SAMPLE_RATE <= SEG_POOL_MAX_GAP_SECONDS) {
      current.push(span);
    } else {
      runs.push([span]);
    }
  }
  return runs;
}

export function clipSpanToRange(
  span: Pick<LocalSpan, "startMs" | "endMs">,
  startMs: number,
  endMs: number
): { startMs: number; endMs: number } | undefined {
  const clippedStart = Math.max(span.startMs, startMs);
  const clippedEnd = Math.min(span.endMs, endMs);
  return clippedEnd > clippedStart ? { startMs: clippedStart, endMs: clippedEnd } : undefined;
}
