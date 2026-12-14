export type RequestIdentity = {
  requestId: number;
  sessionId: number;
};

// A worker processes one request at a time. Dispatch returns false when the worker is
// unavailable and the item was handled by a fallback instead of becoming in-flight.
export class SerialRequestQueue<T extends RequestIdentity> {
  private activeItem: T | undefined;
  private readonly pending: T[] = [];

  constructor(private readonly dispatch: (item: T) => boolean) {}

  get active(): T | undefined {
    return this.activeItem;
  }

  get idle(): boolean {
    return !this.activeItem && this.pending.length === 0;
  }

  // In flight plus waiting. Read by the pipeline diagnostics: a queue that grows is a
  // stage falling behind, which looks the same on screen as one that dropped the work.
  get depth(): number {
    return (this.activeItem ? 1 : 0) + this.pending.length;
  }

  enqueue(item: T): void {
    if (this.activeItem) {
      this.pending.push(item);
      return;
    }
    this.start(item);
  }

  isActive(requestId: number, sessionId: number): boolean {
    return this.activeItem?.requestId === requestId && this.activeItem.sessionId === sessionId;
  }

  complete(requestId: number, sessionId: number): T | undefined {
    if (!this.isActive(requestId, sessionId)) {
      return undefined;
    }
    const completed = this.activeItem;
    this.activeItem = undefined;
    return completed;
  }

  pump(): void {
    while (!this.activeItem && this.pending.length > 0) {
      this.start(this.pending.shift()!);
    }
  }

  clear(): void {
    this.activeItem = undefined;
    this.pending.length = 0;
  }

  // A dispatch that throws - a worker that will not take the message - costs that one
  // item, not the queue: left to propagate, it stranded every item behind it until some
  // later enqueue happened to pump again.
  private start(item: T): void {
    let dispatched = false;
    try {
      dispatched = this.dispatch(item);
    } catch (error) {
      console.warn(`[TranskribEST] request ${item.requestId} could not be dispatched`, error);
    }
    if (dispatched) {
      this.activeItem = item;
    }
  }
}
