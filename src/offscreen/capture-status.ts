// A capture's status, kept by part: where it is in its life, whether the audio has gone
// silent, how much speech waits for the Stop pass, whether a rolling pass is running, what
// the models are doing, and the error that ended it. The status line the background and
// the panel still read is derived from these parts, never kept beside them. Before, five
// writers set that line directly and the rolling pass restored a "previous" status that
// could have gone stale meanwhile; with two channels, two ASRs would overwrite each other
// (ARCHITECTURE.md, stage 1.5).
import type { StatusDetailPart, TranscriberStatus } from "../types/messages/common";

export const SILENT_STREAM_MESSAGE = "Heli ei tule (paus, vaigistus või DRM).";

export type StatusMessage = { status: TranscriberStatus; detail?: string; detailParts?: StatusDetailPart[] };

export class CaptureStatus {
  private phase: "loading" | "running" | "failed" = "loading";
  private silent = false;
  private backlog = 0;
  private speakerWork = 0;
  // A microphone added to the running capture whose recognizer is not ready yet.
  private micLoading = false;
  private readonly models: { asr?: string; speaker?: string } = {};
  private error: string | undefined;

  get isSilent(): boolean {
    return this.silent;
  }

  get isLoading(): boolean {
    return this.phase === "loading";
  }

  get failed(): boolean {
    return this.phase === "failed";
  }

  running(): void {
    if (this.phase === "loading") {
      this.phase = "running";
    }
  }

  fail(error: string): void {
    this.phase = "failed";
    this.error = error;
  }

  setSilent(silent: boolean): void {
    this.silent = silent;
  }

  setMicLoading(loading: boolean): void {
    this.micLoading = loading;
  }

  // How much pooled speech waits for the Stop pass, straight from the worker.
  setBacklog(pending: number): void {
    this.backlog = pending;
  }

  model(source: "asr" | "speaker", detail: string): void {
    this.models[source] = detail;
  }

  // A rolling pass has begun; the returned function ends it. Counted, so two overlapping
  // passes cannot take each other's note down.
  speakerWorkStarted(): () => void {
    this.speakerWork += 1;
    let ended = false;
    return () => {
      if (!ended) {
        ended = true;
        this.speakerWork -= 1;
      }
    };
  }

  message(): StatusMessage {
    if (this.phase === "failed") {
      return { status: "Error", detail: this.error };
    }
    const parts: StatusDetailPart[] = [];
    if (this.silent) {
      parts.push({ text: SILENT_STREAM_MESSAGE, active: true, kind: "status" });
    }
    if (this.backlog > 0) {
      parts.push({ text: `tuvastatud, klasterdamata: ${this.backlog}`, active: false, kind: "status" });
    }
    if (this.speakerWork > 0) {
      parts.push({ text: "tuvastan kõnelejaid", active: true, kind: "speaker-work" });
    }
    if (this.micLoading) {
      parts.push({ text: "mikrofoni mudel laeb", active: true, kind: "mic-loading" });
    }
    const loading = this.phase === "loading";
    // While the models load, what they are doing leads the line, as plain text.
    const models = loading
      ? [this.models.asr ? `asr: ${this.models.asr}` : undefined, this.models.speaker ? `kõneleja: ${this.models.speaker}` : undefined]
      : [];
    const detail = [...models, ...parts.map((part) => part.text)].filter(Boolean).join(" · ");
    return {
      status: loading ? "Loading model" : this.silent ? "Waiting for audio" : "Listening",
      ...(detail ? { detail } : {}),
      ...(parts.length > 0 ? { detailParts: parts } : {})
    };
  }
}
