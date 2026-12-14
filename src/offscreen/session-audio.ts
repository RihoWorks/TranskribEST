// The audio a capture's channels share: one AudioContext, the capture worklet loaded into
// it once, the keep-alive that stops Chrome throttling it, and the clock that puts every
// channel on the capture's one timeline. Two contexts would each count from their own
// zero; one context is one clock (ARCHITECTURE.md, stage 2).

const CAPTURE_WORKLET_PATH = "worklets/audio-capture-processor.js";
// Inaudible DC offset that keeps Chrome from routing the graph to its silent sink.
const KEEP_ALIVE_DC_OFFSET = 1e-4;

export class SessionAudio {
  private opened: AudioContext | undefined;
  private keepAliveSource: ConstantSourceNode | undefined;
  // The context's time when the first channel attached: the capture's zero.
  private startTime: number | undefined;

  get context(): AudioContext | undefined {
    return this.opened;
  }

  // Open until closed: frames can still arrive.
  get live(): boolean {
    return this.opened !== undefined;
  }

  // Once per capture; a second call finds it open.
  async open(): Promise<AudioContext> {
    if (this.opened) {
      return this.opened;
    }
    // Held before anything can throw, so close() lets go of a half-opened context.
    const context = new AudioContext();
    this.opened = context;
    await context.resume();
    await context.audioWorklet.addModule(chrome.runtime.getURL(CAPTURE_WORKLET_PATH));

    // Keep the hidden audio graph off Chrome's silent-sink path. A tiny DC offset is
    // inaudible, but makes the rendered buffer non-zero so capture is not throttled.
    this.keepAliveSource = context.createConstantSource();
    this.keepAliveSource.offset.value = KEEP_ALIVE_DC_OFFSET;
    this.keepAliveSource.connect(context.destination);
    this.keepAliveSource.start();
    return context;
  }

  // Where a channel attaching now starts on the capture's timeline. The first one defines
  // zero - with one channel nothing moves - and a later one is shifted by the time that has
  // passed on the shared clock since.
  attachOffsetMs(): number {
    const now = this.opened?.currentTime ?? 0;
    if (this.startTime === undefined) {
      this.startTime = now;
      return 0;
    }
    return (now - this.startTime) * 1000;
  }

  async ensureRunning(when: string): Promise<void> {
    const context = this.opened;
    if (!context || context.state === "running") {
      return;
    }
    console.warn(`[TranskribEST] audio context is "${context.state}" ${when} - resuming again`);
    try {
      await context.resume();
    } catch (error) {
      console.warn("[TranskribEST] audio context would not resume", error);
      return;
    }
    // `resume()` mutates state beyond TypeScript's earlier control-flow narrowing.
    const after: string = context.state;
    if (after !== "running") {
      console.warn(`[TranskribEST] audio context stayed "${after}" - the capture will be silent`);
    }
  }

  // After the channels have let go of their nodes. Safe to call twice, and after an open
  // that failed half way.
  async close(): Promise<void> {
    try {
      this.keepAliveSource?.stop();
    } catch {
      // Already stopped, or never started because the context failed to come up.
    }
    this.keepAliveSource?.disconnect();
    this.keepAliveSource = undefined;
    this.startTime = undefined;
    const context = this.opened;
    this.opened = undefined;
    await context?.close().catch(() => undefined);
  }
}
