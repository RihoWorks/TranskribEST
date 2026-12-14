import { resampleLinear } from "../shared";
import { MAX_RAW_AUDIO_SECONDS, TARGET_SAMPLE_RATE } from "./constants";
import { normalizeVector } from "../../voice/math";

export function prepareAudio(source: Float32Array, sampleRate: number): Float32Array {
  const maxSamples = Math.floor(sampleRate * MAX_RAW_AUDIO_SECONDS);
  const clipped = source.length > maxSamples ? source.slice(source.length - maxSamples) : source;
  const resampled = sampleRate === TARGET_SAMPLE_RATE ? clipped : resampleLinear(clipped, sampleRate, TARGET_SAMPLE_RATE);
  return normalizeAudio(resampled);
}

function normalizeAudio(audio: Float32Array): Float32Array {
  let peak = 0;
  for (const sample of audio) {
    peak = Math.max(peak, Math.abs(sample));
  }
  if (peak < 0.001) {
    return audio;
  }
  const gain = Math.min(1 / peak, 8);
  return audio.map((sample) => sample * gain);
}

export function fallbackEmbedding(audio: Float32Array): Float32Array {
  let sumSquares = 0;
  let crossings = 0;
  let previous = audio[0] ?? 0;
  for (let index = 0; index < audio.length; index += 1) {
    const sample = audio[index];
    sumSquares += sample * sample;
    if (index > 0 && ((previous < 0 && sample >= 0) || (previous >= 0 && sample < 0))) {
      crossings += 1;
    }
    previous = sample;
  }
  return normalizeVector(new Float32Array([Math.sqrt(sumSquares / Math.max(1, audio.length)), crossings / Math.max(1, audio.length)]));
}
