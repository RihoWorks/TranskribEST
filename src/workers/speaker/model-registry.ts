import * as ort from "onnxruntime-web";
import type { SpeakerEvent } from "../../types/messages/speaker";
import {
  EMBEDDING_VAD_CONTEXT,
  EMBEDDING_VAD_MODEL_URL,
  EMBEDDING_VAD_PAD_WINDOWS,
  EMBEDDING_VAD_THRESHOLD,
  EMBEDDING_VAD_WINDOW,
  SEG_MODEL_URL,
  SPEAKER_MODEL_ID,
  SPEAKER_MODEL_URL,
  TARGET_SAMPLE_RATE
} from "./constants";
import type { SpeakerModel } from "./types";

type Emit = (event: SpeakerEvent) => void;

export class SpeakerModelRegistry {
  private speakerPromise: Promise<SpeakerModel | undefined> | undefined;
  private vadPromise: Promise<ort.InferenceSession | undefined> | undefined;
  private segmentationPromise: Promise<ort.InferenceSession | undefined> | undefined;

  constructor(private readonly emit: Emit) {}

  get segmentationRequested(): boolean {
    return this.segmentationPromise !== undefined;
  }

  warmSpeaker(): void {
    this.getSpeaker().catch(() => {
      this.speakerPromise = undefined;
    });
  }

  getSpeaker(): Promise<SpeakerModel | undefined> {
    this.speakerPromise ??= this.loadSpeaker();
    return this.speakerPromise;
  }

  getSegmentation(): Promise<ort.InferenceSession | undefined> {
    this.segmentationPromise ??= this.loadSegmentation();
    return this.segmentationPromise;
  }

  async speechKeepMask(audio: Float32Array): Promise<boolean[] | undefined> {
    const vad = await this.getVad();
    const windowCount = Math.floor(audio.length / EMBEDDING_VAD_WINDOW);
    if (!vad || windowCount === 0) {
      return undefined;
    }

    const sampleRate = new ort.Tensor("int64", BigInt64Array.from([BigInt(TARGET_SAMPLE_RATE)]), []);
    // Requests can overlap and arrive out of stream order, so state cannot carry between buffers.
    let state: ort.Tensor = new ort.Tensor("float32", new Float32Array(2 * 128), [2, 1, 128]);
    const speech = new Array<boolean>(windowCount).fill(false);

    for (let window = 0; window < windowCount; window += 1) {
      const start = window * EMBEDDING_VAD_WINDOW;
      const framed = new Float32Array(EMBEDDING_VAD_CONTEXT + EMBEDDING_VAD_WINDOW);
      if (start >= EMBEDDING_VAD_CONTEXT) {
        framed.set(audio.subarray(start - EMBEDDING_VAD_CONTEXT, start + EMBEDDING_VAD_WINDOW));
      } else {
        framed.set(audio.subarray(start, start + EMBEDDING_VAD_WINDOW), EMBEDDING_VAD_CONTEXT);
      }
      const input = new ort.Tensor("float32", framed, [1, EMBEDDING_VAD_CONTEXT + EMBEDDING_VAD_WINDOW]);
      const output = await vad.run({ input, state, sr: sampleRate });
      speech[window] = (output.output.data as Float32Array)[0] >= EMBEDDING_VAD_THRESHOLD;
      state = output.stateN as ort.Tensor;
    }

    const keep = new Array<boolean>(windowCount).fill(false);
    for (let window = 0; window < windowCount; window += 1) {
      if (!speech[window]) {
        continue;
      }
      const from = Math.max(0, window - EMBEDDING_VAD_PAD_WINDOWS);
      const to = Math.min(windowCount - 1, window + EMBEDDING_VAD_PAD_WINDOWS);
      for (let padded = from; padded <= to; padded += 1) {
        keep[padded] = true;
      }
    }
    return keep;
  }

  private getVad(): Promise<ort.InferenceSession | undefined> {
    this.vadPromise ??= this.loadVad();
    return this.vadPromise;
  }

  private async loadSegmentation(): Promise<ort.InferenceSession | undefined> {
    try {
      return await loadSession(SEG_MODEL_URL, "pyannote segmentation model");
    } catch (error) {
      console.warn("[TranskribEST] pyannote segmentation model unavailable, offline diarization disabled", error);
      return undefined;
    }
  }

  private async loadVad(): Promise<ort.InferenceSession | undefined> {
    try {
      return await loadSession(EMBEDDING_VAD_MODEL_URL, "Silero VAD");
    } catch (error) {
      console.warn("[TranskribEST] Silero VAD unavailable, embedding on the full segment", error);
      return undefined;
    }
  }

  private async loadSpeaker(): Promise<SpeakerModel | undefined> {
    try {
      this.emit({ type: "SPEAKER_MODEL_LOADING" });
      const session = await loadSession(SPEAKER_MODEL_URL, "Speaker model", true);
      const inputName = session.inputNames[0] ?? "feats";
      const outputName = session.outputNames[0] ?? "embs";
      this.emit({ type: "SPEAKER_MODEL_READY", modelId: SPEAKER_MODEL_ID, device: "wasm" });
      return { session, inputName, outputName };
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      console.warn("[TranskribEST] Speaker model unavailable, using fallback audio features", error);
      this.emit({ type: "SPEAKER_MODEL_BYPASSED", error: message });
      return undefined;
    }
  }
}

export function speechSeconds(keep: boolean[] | undefined, rawLength: number): number {
  if (!keep) {
    return rawLength / TARGET_SAMPLE_RATE;
  }
  return (keep.reduce((count, kept) => (kept ? count + 1 : count), 0) * EMBEDDING_VAD_WINDOW) / TARGET_SAMPLE_RATE;
}

async function loadSession(url: string, label: string, includeInstallHint = false): Promise<ort.InferenceSession> {
  const response = await fetch(url);
  if (!response.ok) {
    const hint = includeInstallHint ? " Run scripts/download_wespeaker_ecapa.ps1, then npm run build." : "";
    throw new Error(`${label} not found (${response.status}) at ${url}.${hint}`);
  }
  const bytes = new Uint8Array(await response.arrayBuffer());
  return ort.InferenceSession.create(bytes, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
}
