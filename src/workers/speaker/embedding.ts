import * as ort from "onnxruntime-web";
import {
  FBANK_FRAME_LENGTH,
  FBANK_FRAME_SHIFT,
  FBANK_NUM_MEL,
  applyCmn,
  computeFbank,
  computeFbankRaw,
  type FbankFeatures
} from "../fbank";
import { normalizeVector } from "../../voice/math";
import { fallbackEmbedding } from "./audio";
import { SEG_MIN_EMBED_SECONDS, TARGET_SAMPLE_RATE } from "./constants";
import type { LocalSpan, SampleRange, SpeakerModel } from "./types";

type ModelLoader = () => Promise<SpeakerModel | undefined>;

// ECAPA embedding for audio whose silence has already been stripped.
export async function embedSpeech(
  speech: Float32Array,
  original: Float32Array,
  getModel: ModelLoader
): Promise<Float32Array> {
  const fbank = computeFbank(speech);
  return embedFbank(fbank, () => original, getModel);
}

// fallbackAudio is a thunk: the degenerate RMS/zero-crossing vector is a last
// resort that costs a full audio concat to build, and this runs a few times per
// second of capture, so callers should not pay for it on the normal path.
async function embedFbank(
  fbank: FbankFeatures,
  fallbackAudio: () => Float32Array,
  getModel: ModelLoader
): Promise<Float32Array> {
  const speakerModel = await getModel();
  if (!speakerModel) {
    return fallbackEmbedding(fallbackAudio());
  }

  if (fbank.frameCount === 0) {
    return fallbackEmbedding(fallbackAudio());
  }

  const feats = new ort.Tensor("float32", fbank.data, [1, fbank.frameCount, FBANK_NUM_MEL]);
  const output = await speakerModel.session.run({ [speakerModel.inputName]: feats });
  const embedding = output[speakerModel.outputName]?.data;
  if (!embedding || embedding.length === 0) {
    return fallbackEmbedding(fallbackAudio());
  }
  const data = embedding instanceof Float32Array ? embedding : Float32Array.from(embedding as ArrayLike<number>);
  return normalizeVector(data.slice());
}

export async function computeEmbeddingFromCleanFrames(
  window: Float32Array,
  run: LocalSpan[],
  active: boolean[][],
  speaker: number,
  secondsPerFrame: number,
  getModel: ModelLoader
): Promise<{ embedding: Float32Array; embedSec: number; cleanSec: number } | undefined> {
  const pieces: SampleRange[] = [];
  let cleanSamples = 0;
  for (const span of run) {
    let cleanStartFrame = -1;
    for (let frame = span.startFrame; frame < span.endFrame; frame += 1) {
      const clean = isSingleSpeakerFrame(active, speaker, frame);
      if (clean && cleanStartFrame < 0) {
        cleanStartFrame = frame;
      } else if (!clean && cleanStartFrame >= 0) {
        const piece = frameRangeToSamples(span, cleanStartFrame, frame, secondsPerFrame);
        if (piece) {
          pieces.push(piece);
          cleanSamples += piece.endSample - piece.startSample;
        }
        cleanStartFrame = -1;
      }
    }
    if (cleanStartFrame >= 0) {
      const piece = frameRangeToSamples(span, cleanStartFrame, span.endFrame, secondsPerFrame);
      if (piece) {
        pieces.push(piece);
        cleanSamples += piece.endSample - piece.startSample;
      }
    }
  }

  // Gate on frames, not samples: short clean pieces can lose their last partial frame.
  const cleanFrames = pieces.reduce((total, piece) => total + framesForSamples(piece.endSample - piece.startSample), 0);
  if (framesToSeconds(cleanFrames) < SEG_MIN_EMBED_SECONDS) {
    return undefined;
  }

  const embedded = await computeEmbeddingFromFrameRanges(window, pieces, getModel);
  return embedded ? { ...embedded, cleanSec: cleanSamples / TARGET_SAMPLE_RATE } : undefined;
}

export async function computeEmbeddingFromRunFrames(
  window: Float32Array,
  run: LocalSpan[],
  secondsPerFrame: number,
  getModel: ModelLoader
): Promise<{ embedding: Float32Array; embedSec: number } | undefined> {
  const pieces = run
    .map((span) => frameRangeToSamples(span, span.startFrame, span.endFrame, secondsPerFrame))
    .filter((piece): piece is SampleRange => Boolean(piece));
  return computeEmbeddingFromFrameRanges(window, pieces, getModel);
}

async function computeEmbeddingFromFrameRanges(
  window: Float32Array,
  pieces: SampleRange[],
  getModel: ModelLoader
): Promise<{ embedding: Float32Array; embedSec: number } | undefined> {
  const rawFeatures: FbankFeatures[] = [];
  const usedPieces: SampleRange[] = [];
  let frameCount = 0;
  for (const piece of pieces) {
    const fbank = computeFbankRaw(window.subarray(piece.startSample, piece.endSample));
    if (fbank.frameCount === 0) {
      continue;
    }
    rawFeatures.push(fbank);
    usedPieces.push(piece);
    frameCount += fbank.frameCount;
  }
  if (frameCount === 0) {
    return undefined;
  }

  const combined = new Float32Array(frameCount * FBANK_NUM_MEL);
  let cursor = 0;
  for (const features of rawFeatures) {
    combined.set(features.data, cursor);
    cursor += features.data.length;
  }
  const embedding = await embedFbank(applyCmn({ data: combined, frameCount }), () => concatSampleRanges(window, usedPieces), getModel);
  return { embedding, embedSec: framesToSeconds(frameCount) };
}

function concatSampleRanges(window: Float32Array, pieces: SampleRange[]): Float32Array {
  const total = pieces.reduce((sum, piece) => sum + (piece.endSample - piece.startSample), 0);
  const out = new Float32Array(total);
  let cursor = 0;
  for (const piece of pieces) {
    out.set(window.subarray(piece.startSample, piece.endSample), cursor);
    cursor += piece.endSample - piece.startSample;
  }
  return out;
}

function framesForSamples(sampleCount: number): number {
  return sampleCount < FBANK_FRAME_LENGTH ? 0 : 1 + Math.floor((sampleCount - FBANK_FRAME_LENGTH) / FBANK_FRAME_SHIFT);
}

function framesToSeconds(frameCount: number): number {
  return (frameCount * FBANK_FRAME_SHIFT) / TARGET_SAMPLE_RATE;
}

function frameRangeToSamples(
  span: LocalSpan,
  startFrame: number,
  endFrame: number,
  secondsPerFrame: number
): SampleRange | undefined {
  const startSample = Math.max(span.startSample, Math.floor(startFrame * secondsPerFrame * TARGET_SAMPLE_RATE));
  const endSample = Math.min(span.endSample, Math.floor(endFrame * secondsPerFrame * TARGET_SAMPLE_RATE));
  return endSample > startSample ? { startSample, endSample } : undefined;
}

function isSingleSpeakerFrame(active: boolean[][], speaker: number, frame: number): boolean {
  if (!active[speaker]?.[frame]) {
    return false;
  }
  for (let other = 0; other < active.length; other += 1) {
    if (other !== speaker && active[other][frame]) {
      return false;
    }
  }
  return true;
}
