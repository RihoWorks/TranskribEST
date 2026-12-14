export type RollingAudioSubmission = {
  audio: Float32Array;
  chunkStartSample: number;
  commitStartSample: number;
};

// Retains overlap after each submission while keeping all positions on one cumulative
// sample clock. The worker may inspect the overlap again but commits only new audio.
export class RollingAudioBuffer {
  private chunks: Float32Array[] = [];
  private bufferedSampleCount = 0;
  private totalSampleCount = 0;
  private submittedEndSample = 0;

  get bufferedSamples(): number {
    return this.bufferedSampleCount;
  }

  get totalSamples(): number {
    return this.totalSampleCount;
  }

  get unsubmittedSamples(): number {
    return this.totalSampleCount - this.submittedEndSample;
  }

  append(chunk: Float32Array): void {
    this.chunks.push(chunk);
    this.bufferedSampleCount += chunk.length;
    this.totalSampleCount += chunk.length;
  }

  reset(): void {
    this.chunks = [];
    this.bufferedSampleCount = 0;
    this.totalSampleCount = 0;
    this.submittedEndSample = 0;
  }

  takeSubmission(final: boolean, windowSamples: number, stepSamples: number): RollingAudioSubmission {
    const audio = this.concat();
    const submission = {
      audio,
      chunkStartSample: this.totalSampleCount - this.bufferedSampleCount,
      commitStartSample: this.submittedEndSample
    };
    const overlapSamples = final ? 0 : Math.min(audio.length, windowSamples - stepSamples);
    const overlap = overlapSamples > 0 ? audio.slice(audio.length - overlapSamples) : undefined;
    this.submittedEndSample = this.totalSampleCount;
    this.chunks = overlap ? [overlap] : [];
    this.bufferedSampleCount = overlap?.length ?? 0;
    return submission;
  }

  private concat(): Float32Array {
    const audio = new Float32Array(this.bufferedSampleCount);
    let offset = 0;
    for (const chunk of this.chunks) {
      audio.set(chunk, offset);
      offset += chunk.length;
    }
    return audio;
  }
}
