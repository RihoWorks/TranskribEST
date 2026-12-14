// One source of audio in a capture: the device or tab stream, its nodes in the capture's
// audio graph, the sample count its clock is kept by, the 16 kHz copy for diarization, and
// the level and mute that only a microphone has. It hands each frame on and knows nothing
// of what is done with it. The AudioContext is the session's (SessionAudio), shared by all
// its channels. Stage 2 is a capture with two of these (ARCHITECTURE.md).
import { traitsOf, type CaptureSourceTraits } from "../shared/capture-source";
import type { CaptureSource } from "../types/messages/common";
import { StreamingResampler } from "../workers/shared";
import { MicMute } from "./mic-mute";
import type { SessionAudio } from "./session-audio";

export const TARGET_SAMPLE_RATE = 16_000;
const CAPTURE_FRAME_SIZE = 4096;
const CAPTURE_WORKLET_NAME = "audio-capture-processor";
// About eight level reports a second: smooth enough for a meter, cheap enough to route
// through the background.
const MIC_LEVEL_INTERVAL_MS = 125;

export type ChannelFrame = {
  samples: Float32Array;
  sampleRate: number;
  // Where the frame's first sample sits on the capture's timeline.
  startMs: number;
  rms: number;
  // The same audio at 16 kHz, continuous across frames, for diarization.
  samples16k: Float32Array;
};

export type ChannelEvents = {
  // Asked before a frame is counted: a frame refused here does not advance the clock.
  // The pipeline refuses while Stop drains, so the drain finalizes a stable hypothesis.
  accepts(): boolean;
  frame(frame: ChannelFrame): void;
  // 0..1 on a decibel scale, for a source with a live mark only.
  level(level: number): void;
  ended(message: string): void;
};

export class CaptureChannel {
  readonly traits: CaptureSourceTraits;
  private stream: MediaStream | undefined;
  // The session's context, while this channel's nodes are in it.
  private context: AudioContext | undefined;
  private sourceNode: MediaStreamAudioSourceNode | undefined;
  private monitorGain: GainNode | undefined;
  private silentGain: GainNode | undefined;
  private captureNode: AudioWorkletNode | undefined;
  // Where this channel's first sample sits on the capture's timeline: 0 for the channel
  // that opens with the capture, later for one that attaches after it. Every time leaving
  // the channel is already on the one timeline.
  private offsetMs = 0;
  private readonly mute = new MicMute();
  // Samples accepted, counted at 16 kHz with the fraction kept: rounding per frame drifts.
  private samples16k = 0;
  private resampler: StreamingResampler | undefined;
  private levelPeak = 0;
  private levelSentAt = 0;
  private monitorMuted = false;

  constructor(
    readonly source: CaptureSource,
    private readonly events: ChannelEvents
  ) {
    this.traits = traitsOf(source);
  }

  // The device or tab stream. Before the models are told to start, as the capture did
  // when all of this lived in one class.
  async openDevice(streamId: string | undefined): Promise<void> {
    this.stream = this.traits.opens === "microphone" ? await openMicrophone() : await openTabAudio(streamId);
    if (this.traits.mutes === "source") {
      // A mute pressed while the models loaded is already in there; the new track takes it.
      this.mute.attach(this.stream);
    }
    this.stream.getTracks().forEach((track) => {
      track.addEventListener("ended", () => this.events.ended(this.traits.endedMessage));
    });
  }

  // Into the session's graph, which the session has opened with the worklet loaded.
  async connect(audio: SessionAudio, monitorMuted: boolean): Promise<void> {
    const stream = this.stream;
    const context = audio.context;
    if (!stream) {
      throw new Error("The channel has no stream to connect");
    }
    if (!context) {
      throw new Error("The capture's audio is not open");
    }
    this.monitorMuted = monitorMuted;
    this.context = context;
    this.offsetMs = audio.attachOffsetMs();
    this.sourceNode = context.createMediaStreamSource(stream);

    // Route the stream back to output so the tab stays audible (unless the
    // listener muted monitoring - capture below is unaffected either way). Never the
    // microphone: played back, it would come out of the speakers and into itself.
    if (this.traits.playsBack) {
      this.monitorGain = context.createGain();
      this.monitorGain.gain.value = this.monitorMuted ? 0 : 1;
      this.sourceNode.connect(this.monitorGain).connect(context.destination);
    }

    this.captureNode = new AudioWorkletNode(context, CAPTURE_WORKLET_NAME, {
      numberOfInputs: 1,
      numberOfOutputs: 1,
      outputChannelCount: [1],
      processorOptions: { bufferSize: CAPTURE_FRAME_SIZE }
    });
    this.captureNode.port.onmessage = (event: MessageEvent<Float32Array>) => this.receive(event.data);

    // The worklet emits silence - route it through a muted gain so the graph
    // keeps pulling audio without an audible path.
    this.silentGain = context.createGain();
    this.silentGain.gain.value = 0;
    this.sourceNode.connect(this.captureNode);
    this.captureNode.connect(this.silentGain).connect(context.destination);

    // The context can suspend while the graph is still being assembled; re-check once
    // every node is connected so capture either runs or reports a real failure.
    await audio.ensureRunning("after the graph was built");
  }

  // The graph is live: frames can still arrive. False once released.
  get live(): boolean {
    return this.context !== undefined;
  }

  // The capture's timeline at the end of the last accepted frame.
  clockMs(): number {
    return this.offsetMs + (this.samples16k / TARGET_SAMPLE_RATE) * 1000;
  }

  setMonitorMuted(muted: boolean): void {
    this.monitorMuted = muted;
    if (this.monitorGain) {
      this.monitorGain.gain.value = muted ? 0 : 1;
    }
  }

  // May arrive before the microphone is open; MicMute holds it until the track exists.
  setMicMuted(muted: boolean): void {
    this.mute.set(muted);
  }

  // This channel's nodes and its stream; the context is the session's to close. Safe to
  // call twice, and on a graph that was only half built. The clock keeps its count: Stop's
  // final pass still reads it.
  async release(): Promise<void> {
    if (this.captureNode) {
      this.captureNode.port.onmessage = null;
    }
    this.captureNode?.disconnect();
    this.sourceNode?.disconnect();
    this.monitorGain?.disconnect();
    this.silentGain?.disconnect();
    this.captureNode = undefined;
    this.sourceNode = undefined;
    this.monitorGain = undefined;
    this.silentGain = undefined;

    this.stream?.getTracks().forEach((track) => track.stop());
    this.stream = undefined;
    this.context = undefined;
  }

  private receive(samples: Float32Array): void {
    if (!this.events.accepts()) {
      return;
    }
    const sampleRate = this.context?.sampleRate ?? TARGET_SAMPLE_RATE;
    this.samples16k += (samples.length * TARGET_SAMPLE_RATE) / sampleRate;
    const rms = frameRms(samples);
    if (this.traits.liveMark) {
      this.reportLevel(rms);
    }
    if (this.resampler?.sourceRate !== sampleRate) {
      this.resampler = new StreamingResampler(sampleRate, TARGET_SAMPLE_RATE);
    }
    // The clock already counts this frame; a frame begins at its FIRST sample.
    const startMs = this.clockMs() - (samples.length / sampleRate) * 1000;
    this.events.frame({ samples, sampleRate, startMs, rms, samples16k: this.resampler.push(samples) });
  }

  private reportLevel(rms: number): void {
    this.levelPeak = Math.max(this.levelPeak, rms);
    const now = performance.now();
    if (now - this.levelSentAt < MIC_LEVEL_INTERVAL_MS) {
      return;
    }
    // -60 dBFS reads as empty, -6 dBFS as full: the range speech moves in.
    const db = 20 * Math.log10(Math.max(this.levelPeak, 1e-6));
    const level = this.mute.isMuted ? 0 : Math.min(1, Math.max(0, (db + 60) / 54));
    this.levelPeak = 0;
    this.levelSentAt = now;
    this.events.level(level);
  }
}

// Refused or missing microphone, told apart so the background can open the page that asks.
export class MicrophoneError extends Error {
  constructor(
    message: string,
    readonly code: "mic-permission" | "mic-missing"
  ) {
    super(message);
  }
}

async function openTabAudio(streamId: string | undefined): Promise<MediaStream> {
  if (!streamId) {
    throw new Error("Vahekaardi heli hõive id puudub.");
  }
  try {
    return await navigator.mediaDevices.getUserMedia({
      audio: {
        mandatory: { chromeMediaSource: "tab", chromeMediaSourceId: streamId }
      } as MediaTrackConstraints,
      video: false
    });
  } catch (error) {
    throw new Error(`Tab audio capture failed: ${formatError(error)}`);
  }
}

// Chrome's own processing stays on. Echo cancellation keeps a tab playing through the
// speakers out of a memo as far as it can, and the recognizer was trained on speech,
// not on a room's hum. Mono, because one channel is all the pipeline reads.
async function openMicrophone(): Promise<MediaStream> {
  try {
    return await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
      video: false
    });
  } catch (error) {
    const name = error instanceof DOMException ? error.name : "";
    if (name === "NotAllowedError" || name === "SecurityError") {
      // An offscreen document cannot show the prompt, so the first use always lands here.
      throw new MicrophoneError(
        "Mikrofoni kasutamiseks on vaja sinu luba. Luba see avanenud aknas ja vajuta siis uuesti Alusta.",
        "mic-permission"
      );
    }
    if (name === "NotFoundError" || name === "OverconstrainedError") {
      throw new MicrophoneError("Mikrofoni ei leitud. Ühenda mikrofon ja proovi uuesti.", "mic-missing");
    }
    throw new Error(`Mikrofoni avamine ebaõnnestus: ${formatError(error)}`);
  }
}

export function frameRms(frame: Float32Array): number {
  if (frame.length === 0) {
    return 0;
  }
  let sumSquares = 0;
  for (let index = 0; index < frame.length; index += 1) {
    sumSquares += frame[index] * frame[index];
  }
  return Math.sqrt(sumSquares / frame.length);
}

function formatError(error: unknown): string {
  if (error instanceof DOMException) {
    return `${error.name}: ${error.message}`;
  }
  if (error instanceof Error) {
    return error.message;
  }
  return String(error);
}
