import type { StatusDetailPart, TranscriberStatus } from "../types/messages/common";
import type { RuntimeEvent } from "../types/messages/overlay";

type StatusSnapshot = {
  status: TranscriberStatus;
  detail?: string;
  detailParts?: StatusDetailPart[];
};

// Events whose loss changes the transcript: text, speaker labels and joins, the link to
// stored voices, and the end of the capture. The rest - status, levels, progress,
// diagnostics - are replaced by the next one and may be dropped.
const DURABLE_EVENTS = new Set([
  "TRANSCRIBE_TEXT",
  "TRANSCRIBE_RELABEL",
  "TRANSCRIBE_RETEXT",
  "TRANSCRIBE_PROFILE_MAP",
  "TRANSCRIBE_CAPTURE_ENDED",
  "TRANSCRIBE_MIC_ENDED"
]);

// A failed send here means the message never arrived - the service worker was not there
// to take it - so sending again cannot deliver it twice. Three more tries over about four
// seconds covers a worker being restarted.
const RETRY_DELAYS_MS = [250, 1000, 3000];

export class OffscreenRuntimeTransport {
  private readonly undelivered = new Map<string, number>();
  private lastStatus: StatusSnapshot = { status: "Idle" };
  // Durable events go one at a time, in order: the background drops a line whose sequence
  // number is not newer than the last one it saw, so a retried line overtaken by the next
  // would be thrown away on arrival.
  private durable: Promise<void> = Promise.resolve();

  constructor(
    private readonly send: (message: RuntimeEvent) => Promise<unknown>,
    private readonly warn: (message: string, error: unknown) => void = console.warn,
    private readonly retryDelaysMs: readonly number[] = RETRY_DELAYS_MS
  ) {}

  get status(): StatusSnapshot {
    return this.lastStatus;
  }

  post(message: RuntimeEvent): void {
    if (DURABLE_EVENTS.has(message.type)) {
      this.durable = this.durable.then(() => this.deliver(message));
      return;
    }
    void this.send(message).catch((error) => this.report(message, error, "dropped (diagnostic, the next one replaces it)"));
  }

  postStatus(captureId: string, status: TranscriberStatus, detail?: string, detailParts?: StatusDetailPart[]): void {
    this.lastStatus = { status, detail, detailParts };
    this.post({ target: "background", type: "TRANSCRIBE_OFFSCREEN_STATUS", captureId, status, detail, detailParts });
  }

  // Resolves either way; a message that exhausts its retries is reported, not rethrown.
  private async deliver(message: RuntimeEvent): Promise<void> {
    for (let attempt = 0; ; attempt += 1) {
      try {
        await this.send(message);
        return;
      } catch (error) {
        const delay = this.retryDelaysMs[attempt];
        if (delay === undefined) {
          this.report(message, error, `lost after ${attempt + 1} tries`);
          return;
        }
        await new Promise((resolve) => setTimeout(resolve, delay));
      }
    }
  }

  private report(message: RuntimeEvent, error: unknown, what: string) {
    const count = (this.undelivered.get(message.type) ?? 0) + 1;
    this.undelivered.set(message.type, count);
    if (count !== 1 && count % 25 !== 0) {
      return;
    }
    this.warn(`[TranskribEST] ${message.type} did not reach the background - ${count} ${what}`, error);
  }
}
