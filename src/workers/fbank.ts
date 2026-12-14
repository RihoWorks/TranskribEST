// Kaldi-style 80-dim log-mel fbank, matching the torchaudio.compliance.kaldi.fbank
// defaults WeSpeaker trained on (povey window, 0.97 pre-emphasis, per-frame DC
// removal, power spectrum, natural-log mel), followed by per-utterance mean
// normalization (CMN). A global amplitude scale cancels under CMN, so the waveform
// level need not match kaldi's int16 range.
//
// Pure signal processing with no ONNX or worker dependencies, so it can be read,
// tested and ported on its own.

const SAMPLE_RATE = 16_000;
export const FBANK_FRAME_LENGTH = 400; // 25 ms @ 16 kHz
export const FBANK_FRAME_SHIFT = 160; // 10 ms
const FFT_SIZE = 512; // next power of two >= frame length
const LOW_FREQ = 20;
const HIGH_FREQ = SAMPLE_RATE / 2;
const PREEMPHASIS = 0.97;
const LOG_FLOOR = 1.1920929e-7; // torch.finfo(float32).eps, the kaldi log floor

export const FBANK_NUM_MEL = 80;

const POVEY_WINDOW = buildPoveyWindow(FBANK_FRAME_LENGTH);
const MEL_FILTERS = buildMelFilters();

export type FbankFeatures = { data: Float32Array; frameCount: number };

// Returned flat as [frameCount x FBANK_NUM_MEL].
export function computeFbankRaw(samples: Float32Array): FbankFeatures {
  if (samples.length < FBANK_FRAME_LENGTH) {
    return { data: new Float32Array(0), frameCount: 0 };
  }

  const frameCount = 1 + Math.floor((samples.length - FBANK_FRAME_LENGTH) / FBANK_FRAME_SHIFT);
  const out = new Float32Array(frameCount * FBANK_NUM_MEL);
  const frame = new Float32Array(FBANK_FRAME_LENGTH);
  const re = new Float32Array(FFT_SIZE);
  const im = new Float32Array(FFT_SIZE);

  for (let t = 0; t < frameCount; t += 1) {
    const start = t * FBANK_FRAME_SHIFT;
    for (let i = 0; i < FBANK_FRAME_LENGTH; i += 1) {
      frame[i] = samples[start + i];
    }

    // Remove DC offset, then pre-emphasis (kaldi order: high index to low, first
    // sample uses itself), then the povey window.
    let mean = 0;
    for (let i = 0; i < FBANK_FRAME_LENGTH; i += 1) {
      mean += frame[i];
    }
    mean /= FBANK_FRAME_LENGTH;
    for (let i = 0; i < FBANK_FRAME_LENGTH; i += 1) {
      frame[i] -= mean;
    }
    for (let i = FBANK_FRAME_LENGTH - 1; i > 0; i -= 1) {
      frame[i] -= PREEMPHASIS * frame[i - 1];
    }
    frame[0] -= PREEMPHASIS * frame[0];

    re.fill(0);
    im.fill(0);
    for (let i = 0; i < FBANK_FRAME_LENGTH; i += 1) {
      re[i] = frame[i] * POVEY_WINDOW[i];
    }
    fftInPlace(re, im);

    const base = t * FBANK_NUM_MEL;
    for (let m = 0; m < FBANK_NUM_MEL; m += 1) {
      const filter = MEL_FILTERS[m];
      let energy = 0;
      for (let k = 0; k < filter.weights.length; k += 1) {
        const bin = filter.start + k;
        energy += (re[bin] * re[bin] + im[bin] * im[bin]) * filter.weights[k];
      }
      out[base + m] = Math.log(Math.max(energy, LOG_FLOOR));
    }
  }

  return { data: out, frameCount };
}

export function applyCmn(features: FbankFeatures): FbankFeatures {
  const { data, frameCount } = features;
  if (frameCount === 0) {
    return features;
  }
  // CMN: subtract each mel dimension's mean over the utterance.
  for (let m = 0; m < FBANK_NUM_MEL; m += 1) {
    let mean = 0;
    for (let t = 0; t < frameCount; t += 1) {
      mean += data[t * FBANK_NUM_MEL + m];
    }
    mean /= frameCount;
    for (let t = 0; t < frameCount; t += 1) {
      data[t * FBANK_NUM_MEL + m] -= mean;
    }
  }
  return features;
}

export function computeFbank(samples: Float32Array): FbankFeatures {
  return applyCmn(computeFbankRaw(samples));
}

function buildPoveyWindow(length: number): Float32Array {
  const window = new Float32Array(length);
  for (let i = 0; i < length; i += 1) {
    window[i] = Math.pow(0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (length - 1)), 0.85);
  }
  return window;
}

function melScale(freq: number): number {
  return 1127 * Math.log(1 + freq / 700);
}

// Kaldi triangular mel filters over the power-spectrum bins, stored sparsely
// (start bin + contiguous weights) so the fbank loop only touches non-zero bins.
function buildMelFilters(): Array<{ start: number; weights: Float32Array }> {
  const numBins = FFT_SIZE / 2 + 1;
  const binWidth = SAMPLE_RATE / FFT_SIZE;
  const melLow = melScale(LOW_FREQ);
  const melHigh = melScale(HIGH_FREQ);
  const melDelta = (melHigh - melLow) / (FBANK_NUM_MEL + 1);

  const filters: Array<{ start: number; weights: Float32Array }> = [];
  for (let m = 0; m < FBANK_NUM_MEL; m += 1) {
    const leftMel = melLow + m * melDelta;
    const centerMel = melLow + (m + 1) * melDelta;
    const rightMel = melLow + (m + 2) * melDelta;
    const raw = new Float32Array(numBins);
    let start = -1;
    let end = -1;
    for (let k = 0; k < numBins; k += 1) {
      const mel = melScale(k * binWidth);
      if (mel <= leftMel || mel >= rightMel) {
        continue;
      }
      raw[k] = mel <= centerMel ? (mel - leftMel) / (centerMel - leftMel) : (rightMel - mel) / (rightMel - centerMel);
      if (start < 0) {
        start = k;
      }
      end = k;
    }
    filters.push(start < 0 ? { start: 0, weights: new Float32Array() } : { start, weights: raw.slice(start, end + 1) });
  }
  return filters;
}

// In-place iterative radix-2 Cooley-Tukey FFT (size must be a power of two).
function fftInPlace(re: Float32Array, im: Float32Array): void {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i += 1) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) {
      j ^= bit;
    }
    j ^= bit;
    if (i < j) {
      const tr = re[i];
      re[i] = re[j];
      re[j] = tr;
      const ti = im[i];
      im[i] = im[j];
      im[j] = ti;
    }
  }

  for (let len = 2; len <= n; len <<= 1) {
    const angle = (-2 * Math.PI) / len;
    const wr = Math.cos(angle);
    const wi = Math.sin(angle);
    const half = len >> 1;
    for (let i = 0; i < n; i += len) {
      let cr = 1;
      let ci = 0;
      for (let k = 0; k < half; k += 1) {
        const a = i + k;
        const b = a + half;
        const xr = re[b] * cr - im[b] * ci;
        const xi = re[b] * ci + im[b] * cr;
        re[b] = re[a] - xr;
        im[b] = im[a] - xi;
        re[a] += xr;
        im[a] += xi;
        const ncr = cr * wr - ci * wi;
        ci = cr * wi + ci * wr;
        cr = ncr;
      }
    }
  }
}
