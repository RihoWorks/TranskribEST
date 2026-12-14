export class ChunkedAudioBuffer {
  private chunks: Float32Array[] = [];
  private totalSamples = 0;
  private currentSampleRate: number;

  constructor(
    private readonly maxSeconds: number,
    initialSampleRate: number
  ) {
    this.currentSampleRate = initialSampleRate;
  }

  get samples(): number {
    return this.totalSamples;
  }

  get sampleRate(): number {
    return this.currentSampleRate;
  }

  append(chunk: Float32Array, sampleRate: number): void {
    this.currentSampleRate = sampleRate;
    this.chunks.push(chunk);
    this.totalSamples += chunk.length;
    this.trim();
  }

  read(start = 0, end = this.totalSamples): Float32Array {
    start = Math.max(0, Math.min(start, this.totalSamples));
    end = Math.max(start, Math.min(end, this.totalSamples));
    const audio = new Float32Array(end - start);
    let chunkStart = 0;
    for (const chunk of this.chunks) {
      if (chunkStart >= end) {
        break;
      }
      const from = Math.max(start, chunkStart);
      const to = Math.min(end, chunkStart + chunk.length);
      if (from < to) {
        const samples = to - from === chunk.length ? chunk : chunk.subarray(from - chunkStart, to - chunkStart);
        audio.set(samples, from - start);
      }
      chunkStart += chunk.length;
    }
    return audio;
  }

  take(): Float32Array {
    const audio = this.read();
    this.clear();
    return audio;
  }

  clear(): void {
    this.chunks = [];
    this.totalSamples = 0;
  }

  private trim(): void {
    const maxSamples = Math.ceil(this.currentSampleRate * this.maxSeconds);
    // Keep at least the newest chunk: one worklet frame may itself cross a very small cap.
    while (this.totalSamples > maxSamples && this.chunks.length > 1) {
      this.totalSamples -= this.chunks.shift()!.length;
    }
  }
}
