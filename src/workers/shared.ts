// Helpers shared across the audio contexts (workers and the offscreen document).
// Each worker configures its own onnxruntime-web wasm paths, so there is no common
// model setup here.

// Linear resampling of a stream that arrives in frames. `resampleLinear` below starts every
// call at the frame's first sample and rounds its length, which is right for one clip and
// wrong for a stream: 4096 samples at 48 kHz are 1365.33 at 16 kHz, so each frame lost a
// third of a sample and the diarization audio fell 0.88 s an hour behind the line times,
// which run on the exact clock. This one carries the fractional read position and the
// previous frame's last sample across frames, so the output is one continuous signal at
// exactly the target rate.
export class StreamingResampler {
  private readonly step: number;
  // Where the next output sample is read, in samples from the start of the next frame.
  // Between -1 and 0 it falls between the previous frame's last sample and this one's first.
  private position = 0;
  private previous: number | undefined;

  constructor(
    readonly sourceRate: number,
    readonly targetRate: number
  ) {
    this.step = sourceRate / targetRate;
  }

  push(frame: Float32Array): Float32Array {
    if (this.sourceRate === this.targetRate) {
      return frame.slice();
    }
    const last = frame.length - 1;
    if (last < 0) {
      return new Float32Array(0);
    }
    const count = this.position > last ? 0 : Math.floor((last - this.position) / this.step) + 1;
    const output = new Float32Array(count);
    for (let index = 0; index < count; index += 1) {
      const position = this.position + index * this.step;
      const left = Math.floor(position);
      const mix = position - left;
      const a = left < 0 ? (this.previous ?? frame[0]) : frame[left];
      const b = left + 1 <= last ? frame[left + 1] : a;
      output[index] = a * (1 - mix) + b * mix;
    }
    this.position += count * this.step - frame.length;
    this.previous = frame[last];
    return output;
  }
}

export function resampleLinear(source: Float32Array, sourceRate: number, targetRate: number): Float32Array {
  if (sourceRate === targetRate) {
    return source.slice();
  }
  const targetLength = Math.max(1, Math.round((source.length * targetRate) / sourceRate));
  const output = new Float32Array(targetLength);
  const ratio = sourceRate / targetRate;
  for (let index = 0; index < targetLength; index += 1) {
    const position = index * ratio;
    const left = Math.floor(position);
    const right = Math.min(source.length - 1, left + 1);
    const mix = position - left;
    output[index] = source[left] * (1 - mix) + source[right] * mix;
  }
  return output;
}

// Collapses whitespace and drops the whole-string hallucination markers a streaming
// ASR emits over silence or music. Returns "" for those, so callers must handle an
// empty result.
export function cleanAsrText(text: string): string {
  const normalized = text.replace(/\s+/g, " ").trim();
  const lower = normalized.toLowerCase();

  if (
    lower === "[music]" ||
    lower === "(music)" ||
    lower === "[silence]" ||
    lower === "(silence)" ||
    lower === "thank you." ||
    lower === "thanks for watching."
  ) {
    return "";
  }

  return normalized;
}
