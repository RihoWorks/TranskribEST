// Where one segment holds two speakers, and where the change falls.
//
// ECAPA is slid over short windows and the single 2-way split whose mean embedding differs
// most either side is taken, if it differs enough. The embedder comes in as an argument, so
// the decision - which split, and whether any split at all - is testable without an ONNX
// session; the worker keeps the model.

import {
  CHANGE_DIST_PENALTY,
  CHANGE_DIST_THRESHOLD,
  CHANGE_HOP_SECONDS,
  CHANGE_MIN_SIDE_WINDOWS,
  CHANGE_WINDOW_SECONDS,
  EMBEDDING_VAD_MIN_SPEECH_SECONDS,
  EMBEDDING_VAD_WINDOW,
  TARGET_SAMPLE_RATE
} from "./constants";
import { cosineSimilarity, normalizeVector } from "../../voice/math";

// `speech` is the audio with silence stripped; `original` is what it was stripped from, for
// the fallback when the model cannot produce an embedding.
export type EmbedSpeech = (speech: Float32Array, original: Float32Array) => Promise<Float32Array>;

// Slide ECAPA over short windows and pick the single 2-way split where the mean
// embedding before vs after differs most. Returns that split (and the two side
// means) if the distance clears the threshold, else null (one speaker).
export async function scanForChange(
  audio: Float32Array,
  keep: boolean[] | undefined,
  embed: EmbedSpeech
): Promise<{ startFraction: number; before: Float32Array; after: Float32Array } | null> {
  const winLen = Math.floor(TARGET_SAMPLE_RATE * CHANGE_WINDOW_SECONDS);
  const hop = Math.floor(TARGET_SAMPLE_RATE * CHANGE_HOP_SECONDS);
  const count = Math.floor((audio.length - winLen) / hop) + 1;
  // Need enough windows to give both sides their minimum.
  if (count < 2 * CHANGE_MIN_SIDE_WINDOWS) {
    return null;
  }

  // The caller's single VAD pass is sliced per window rather than re-run: the
  // windows overlap 50%, so running Silero per window re-scored the same frames
  // ~2x over (~400 inferences on a long segment). Window edges land mid-VAD-frame,
  // so the slice rounds to the nearest frame - at most 32 ms, well inside the
  // +-96 ms padding the mask already applies.
  const framesPerHop = hop / EMBEDDING_VAD_WINDOW;
  const framesPerWindow = winLen / EMBEDDING_VAD_WINDOW;

  const embeddings: Float32Array[] = [];
  for (let i = 0; i < count; i += 1) {
    const slice = audio.subarray(i * hop, i * hop + winLen);
    const speech = keep
      ? applyKeepMask(audio, keep, Math.round(i * framesPerHop), Math.round(i * framesPerHop + framesPerWindow))
      : slice;
    embeddings.push(await embed(speech, slice));
  }

  const firstK = CHANGE_MIN_SIDE_WINDOWS;
  const lastK = count - CHANGE_MIN_SIDE_WINDOWS;
  let bestK = -1;
  let bestDist = -1;
  let bestBefore: Float32Array | undefined;
  let bestAfter: Float32Array | undefined;
  for (let k = firstK; k <= lastK; k += 1) {
    const before = averageEmbedding(embeddings.slice(0, k));
    const after = averageEmbedding(embeddings.slice(k));
    const dist = 1 - cosineSimilarity(before, after);
    if (dist > bestDist) {
      bestDist = dist;
      bestK = k;
      bestBefore = before;
      bestAfter = after;
    }
  }

  // Charge the max-over-candidates search for how many chances it had.
  const candidates = lastK - firstK + 1;
  const threshold = CHANGE_DIST_THRESHOLD + CHANGE_DIST_PENALTY * Math.log(candidates);
  if (bestDist < threshold || !bestBefore || !bestAfter) {
    return null;
  }

  // The change sits around the boundary between window bestK-1 and bestK.
  const boundarySample = bestK * hop + winLen / 2 - hop / 2;
  const startFraction = Math.max(0.1, Math.min(0.9, boundarySample / audio.length));
  return { startFraction, before: bestBefore, after: bestAfter };
}

export function averageEmbedding(list: Float32Array[]): Float32Array {
  const sum = new Float32Array(list[0].length);
  for (const embedding of list) {
    for (let i = 0; i < sum.length; i += 1) {
      sum[i] += embedding[i];
    }
  }
  return normalizeVector(sum);
}

// Concatenate the kept windows of `audio` in [fromWindow, toWindow). Falls back to
// the raw slice when too little survives to embed reliably, or when there is no
// mask at all.
export function applyKeepMask(audio: Float32Array, keep: boolean[] | undefined, fromWindow: number, toWindow: number): Float32Array {
  if (!keep) {
    return audio;
  }
  const from = Math.max(0, fromWindow);
  const to = Math.min(keep.length, toWindow);
  const raw = audio.subarray(from * EMBEDDING_VAD_WINDOW, Math.min(audio.length, to * EMBEDDING_VAD_WINDOW));

  let keptWindows = 0;
  for (let w = from; w < to; w += 1) {
    if (keep[w]) {
      keptWindows += 1;
    }
  }
  if (keptWindows * EMBEDDING_VAD_WINDOW < TARGET_SAMPLE_RATE * EMBEDDING_VAD_MIN_SPEECH_SECONDS) {
    return raw;
  }

  const output = new Float32Array(keptWindows * EMBEDDING_VAD_WINDOW);
  let offset = 0;
  for (let w = from; w < to; w += 1) {
    if (!keep[w]) {
      continue;
    }
    output.set(audio.subarray(w * EMBEDDING_VAD_WINDOW, (w + 1) * EMBEDDING_VAD_WINDOW), offset);
    offset += EMBEDDING_VAD_WINDOW;
  }
  return output;
}
