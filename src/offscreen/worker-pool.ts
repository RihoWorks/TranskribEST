// The only thing that creates the offscreen document's workers and the only listener on
// them. The workers live as long as the document, so a second capture starts warm. A
// capture does not hold a worker, it holds a lease: from its Start until the next one,
// the pool hands it what the workers say - and drops, in this one place, anything a
// worker says about a session older than the lease. Until now every handler made that
// check for itself, and a new session class would have to remember all of them
// (ARCHITECTURE.md, stage 1.5).
//
// A capture with two channels needs a second ASR, VAD and segmenter: those keep one
// stream's state at module level, so a second channel gets a second instance, in its own
// slot. Slot 0 is the first channel's - a capture of either source starts warm on it.

export type WorkerRole = "asr" | "segmenter" | "speaker" | "vad";

// How a lease names the worker it listens to: the role alone for slot 0, as before, and
// the role with the slot for a later channel's.
export function workerKey(role: WorkerRole, slot = 0): string {
  return slot === 0 ? role : `${role}#${slot}`;
}

export type WorkerHandlers = {
  message(event: MessageEvent): void;
  error?(event: ErrorEvent): void;
  messageError?(event: MessageEvent): void;
};

export type Lille = {
  // The first session number of the capture that holds it. Session numbers only grow,
  // and a capture's own post-Stop work - its final pass, a re-cluster - carries numbers
  // at or above this one.
  readonly base: number;
  // By workerKey.
  readonly handlers: Partial<Record<string, WorkerHandlers>>;
};

export class WorkerPool {
  private readonly workers = new Map<string, Worker>();
  private current: Lille | undefined;

  constructor(private readonly create: Record<WorkerRole, () => Worker>) {}

  // The worker for this role and slot, created on first use.
  get(role: WorkerRole, slot = 0): Worker {
    const key = workerKey(role, slot);
    const existing = this.workers.get(key);
    if (existing) {
      return existing;
    }
    const worker = this.create[role]();
    worker.addEventListener("message", (event) => this.route(key, "message", event));
    worker.addEventListener("error", (event) => this.route(key, "error", event));
    worker.addEventListener("messageerror", (event) => this.route(key, "messageError", event));
    this.workers.set(key, worker);
    return worker;
  }

  // Replaces whatever lease there was: from now on only this one hears the workers.
  lease(lease: Lille): void {
    this.current = lease;
  }

  private route(key: string, kind: keyof WorkerHandlers, event: Event): void {
    const lease = this.current;
    const handlers = lease?.handlers[key];
    if (!lease || !handlers) {
      // Nobody is listening. An error is left alone, so it still shows in the console.
      return;
    }
    if (kind === "message") {
      const sessionId = (event as MessageEvent).data?.sessionId;
      if (typeof sessionId === "number" && sessionId < lease.base) {
        return;
      }
      handlers.message(event as MessageEvent);
      return;
    }
    if (kind === "error") {
      handlers.error?.(event as ErrorEvent);
      return;
    }
    handlers.messageError?.(event as MessageEvent);
  }
}
