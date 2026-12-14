import { describe, expect, it } from "vitest";

import { clockProbeJumped, currentLatency, OffsetTimeline, type ClockBridge } from "./clock";

describe("clockProbeJumped", () => {
  it("accepts a probe taken while the clock ran normally", () => {
    expect(clockProbeJumped(100, 100.08, 80)).toBe(false);
  });

  it("accepts a probe over a slow ping, where the clock advanced just as far", () => {
    expect(clockProbeJumped(100, 102, 2_000)).toBe(false);
  });

  it("accepts a probe taken while the player was paused", () => {
    expect(clockProbeJumped(100, 100, 80)).toBe(false);
  });

  // The case that made a phantom timeline: the programme ended mid-ping.
  it("rejects a probe whose clock went back to the start of the next programme", () => {
    expect(clockProbeJumped(761, 0, 80)).toBe(true);
  });

  it("rejects a probe whose clock jumped forward more than the time that passed", () => {
    expect(clockProbeJumped(100, 130, 80)).toBe(true);
  });
});

/** One probe per second of audio from `fromMs` to `toMs`, with media = audio - offset. */
function probe(timeline: OffsetTimeline, fromMs: number, toMs: number, offsetMs: number) {
  for (let audioMs = fromMs; audioMs <= toMs; audioMs += 1_000) {
    timeline.add({ audioMs, mediaMs: audioMs - offsetMs });
  }
}

const toMedia = (timeline: OffsetTimeline, audioMs: number) => audioMs - timeline.offsetAtAudioMs(audioMs)!;

describe("OffsetTimeline", () => {
  // A media rollover must invalidate delayed audio from the previous timeline.
  it("converts a late line with the offset of its own audio, not the current one", () => {
    const timeline = new OffsetTimeline();
    const oldOffset = 2_000;
    probe(timeline, 2_000, 763_000, oldOffset); // media 0 .. 12:41
    const newOffset = 764_000;
    probe(timeline, 764_000, 784_000, newOffset); // next programme, media 0 .. 0:20

    // "Tänan ja kena päeva kõigile", spoken at audio 758 s - media 12:36.
    expect(toMedia(timeline, 758_000)).toBe(756_000);
    // Whatever the next programme says converts onto its own timeline.
    expect(toMedia(timeline, 780_000)).toBe(16_000);
    // And "now" is the new programme, for the latency readout.
    expect(timeline.currentOffsetMs()).toBe(newOffset);
  });

  it("keeps a single slow probe from becoming a timeline", () => {
    const timeline = new OffsetTimeline();
    probe(timeline, 0, 30_000, 500);
    timeline.add({ audioMs: 31_000, mediaMs: 31_000 - 9_000 }); // ping stalled
    probe(timeline, 32_000, 60_000, 500);

    expect(timeline.currentOffsetMs()).toBe(500);
    expect(toMedia(timeline, 31_000)).toBe(30_500);
  });

  it("leaves no current offset after a reported break, but still converts what came before", () => {
    const timeline = new OffsetTimeline();
    probe(timeline, 0, 30_000, 500);
    timeline.breakNext();

    expect(timeline.currentOffsetMs()).toBeUndefined();
    expect(toMedia(timeline, 20_000)).toBe(19_500);
    // Newer than the last probe: may already be past the seek, so no answer yet.
    expect(timeline.offsetAtAudioMs(30_500)).toBeUndefined();

    // A seek backwards, reported by the page. Small enough that the offset jump alone
    // would not have split it - the break is what does.
    probe(timeline, 31_000, 40_000, 2_500);
    expect(timeline.currentOffsetMs()).toBe(2_500);
    expect(toMedia(timeline, 20_000)).toBe(19_500);
    expect(toMedia(timeline, 35_000)).toBe(32_500);
  });

  it("puts the boundary halfway between the probes either side of a jump", () => {
    const timeline = new OffsetTimeline();
    probe(timeline, 0, 10_000, 0);
    probe(timeline, 11_000, 20_000, 60_000);

    expect(timeline.offsetAtAudioMs(10_400)).toBe(0);
    expect(timeline.offsetAtAudioMs(10_600)).toBe(60_000);
  });

  // The slow case the same change serves. The offset grows as the audio clock falls behind
  // the media; converting minute-old audio with the latest offset displaced VAD regions by
  // 150 s once. Old audio now gets the offset of its own time.
  it("follows a drifting offset instead of applying the newest value to old audio", () => {
    const timeline = new OffsetTimeline();
    for (let second = 0; second <= 600; second += 1) {
      timeline.add({ audioMs: second * 1_000, mediaMs: second * 1_000 - second * 2 });
    }

    expect(timeline.offsetAtAudioMs(100_000)).toBe(200);
    expect(timeline.currentOffsetMs()).toBe(1_186); // median of the last fifteen
  });

  // A probe spanning rollover must be rejected before it creates a third, artificial timeline.
  it("would keep a straddling probe as a timeline of its own, which is why probe() drops it", () => {
    const withStraddle = new OffsetTimeline();
    probe(withStraddle, 760_000, 763_000, 2_000);
    withStraddle.add({ audioMs: 764_000, mediaMs: 380_500 }); // midpoint of two programmes
    probe(withStraddle, 765_000, 780_000, 765_000);
    expect(withStraddle.offsetAtAudioMs(764_000)).toBe(383_500);

    const dropped = new OffsetTimeline();
    probe(dropped, 760_000, 763_000, 2_000);
    probe(dropped, 765_000, 780_000, 765_000);
    expect(dropped.offsetAtAudioMs(763_500)).toBe(2_000);
    expect(dropped.offsetAtAudioMs(765_500)).toBe(765_000);
  });

  it("drops history older than ten minutes and maps older audio onto what is kept", () => {
    const timeline = new OffsetTimeline();
    probe(timeline, 0, 100_000, 1_000);
    probe(timeline, 101_000, 800_000, 50_000);

    // The first timeline is gone entirely; the oldest kept one answers for it.
    expect(timeline.offsetAtAudioMs(50_000)).toBe(50_000);
  });
});

/** One probe per second of audio while the media stands at `mediaMs`, paused or ended. */
function stand(timeline: OffsetTimeline, fromMs: number, toMs: number, mediaMs: number) {
  for (let audioMs = fromMs; audioMs <= toMs; audioMs += 1_000) {
    timeline.add({ audioMs, mediaMs, playing: false });
  }
}

// While the media stands, its clock does not move and the audio clock does: there is no
// offset to speak of. A line said then is placed at the point the media stands at, with how
// far into the standstill it was said (ARCHITECTURE.md, stage 2, step 4b).
describe("OffsetTimeline through a standstill", () => {
  it("gives audio in a pause the pause point and the time since it began, and plays on after it", () => {
    const timeline = new OffsetTimeline();
    probe(timeline, 0, 10_000, -100_000); // media 1:40 .. 1:50
    stand(timeline, 11_000, 20_000, 110_500); // paused at 1:50.5, at audio 10.5 s
    probe(timeline, 21_000, 30_000, -90_000); // resumed at audio 20.5 s

    expect(timeline.standstillAt(5_000)).toBeUndefined();
    expect(toMedia(timeline, 10_000)).toBe(110_000);
    expect(timeline.standstillAt(12_000)).toEqual({ mediaMs: 110_500, pausedMs: 1_500 });
    expect(timeline.standstillAt(20_000)).toEqual({ mediaMs: 110_500, pausedMs: 9_500 });
    // Played again: the media's own time, and the offset it plays at now.
    expect(timeline.standstillAt(25_000)).toBeUndefined();
    expect(toMedia(timeline, 25_000)).toBe(115_000);
    expect(timeline.currentOffsetMs()).toBe(-90_000);
  });

  it("keeps a short pause out of the offsets around it", () => {
    const timeline = new OffsetTimeline();
    probe(timeline, 0, 10_000, -100_000);
    stand(timeline, 11_000, 12_000, 110_500);
    probe(timeline, 13_000, 30_000, -98_000); // resumed at audio 12.5 s
    expect(timeline.standstillAt(11_500)).toEqual({ mediaMs: 110_500, pausedMs: 1_000 });
    expect(toMedia(timeline, 9_000)).toBe(109_000);
    expect(toMedia(timeline, 20_000)).toBe(118_000);
  });

  it("holds an ended video at its end for as long as the microphone goes on", () => {
    const timeline = new OffsetTimeline();
    probe(timeline, 0, 10_000, -100_000);
    stand(timeline, 11_000, 30_000, 110_500);
    expect(timeline.standstillAt(29_000)).toEqual({ mediaMs: 110_500, pausedMs: 18_500 });
    // Audio after the last probe is still the standstill: nothing has said it ended.
    expect(timeline.standstillAt(40_000)).toEqual({ mediaMs: 110_500, pausedMs: 29_500 });
    expect(toMedia(timeline, 9_000)).toBe(109_000);
  });

  it("follows a seek made while paused to the point the media stands at now", () => {
    const timeline = new OffsetTimeline();
    probe(timeline, 0, 10_000, -100_000);
    stand(timeline, 11_000, 15_000, 110_500);
    stand(timeline, 16_000, 20_000, 50_000);
    expect(timeline.standstillAt(13_000)?.mediaMs).toBe(110_500);
    expect(timeline.standstillAt(18_000)?.mediaMs).toBe(50_000);
  });
});

/**
 * Only the two readings `currentLatency` takes. `offsetMs` of undefined is the state the
 * bridge is in whenever it has just re-anchored, which happens on any media clock break.
 */
const clockAt = (offsetMs: number | undefined, mediaSeconds?: number) =>
  ({
    offsetMs: () => offsetMs,
    currentMediaTimeSeconds: () => mediaSeconds
  }) as unknown as ClockBridge;

describe("currentLatency", () => {
  it("measures from the oldest unoutput speech", () => {
    const result = currentLatency({
      clock: clockAt(0, 30),
      vadRegions: [{ startMs: 20_000, endMs: 26_000 }],
      outputUpToMs: 22_000
    });

    // Speech ran to 26 s, output stops at 22 s, the clock is at 30 s: eight seconds owed.
    expect(result.latencyMs).toBe(8_000);
    expect(result.latencyIdleSince).toBeUndefined();
  });

  it("falls back to the owed anchor when no VAD region is newer than the output", () => {
    const result = currentLatency({
      clock: clockAt(0, 30),
      vadRegions: [],
      owedFromMs: 27_500
    });

    expect(result.latencyMs).toBe(2_500);
  });

  // The regression this test exists for: a bare `return {}` here cleared the caller's hold
  // state, so the readout blanked during the very seek the hold is meant to ride out.
  it("keeps the hold state when the clock has no offset yet", () => {
    const result = currentLatency({
      clock: clockAt(undefined),
      vadRegions: [],
      lastLatencyMs: 1_800,
      latencyIdleSince: 42
    });

    expect(result.latencyMs).toBeUndefined();
    expect(result.lastLatencyMs).toBe(1_800);
    expect(result.latencyIdleSince).toBe(42);
  });

  it("keeps the hold state when the page reports no media time", () => {
    const result = currentLatency({
      clock: clockAt(0, undefined),
      vadRegions: [],
      lastLatencyMs: 1_800,
      latencyIdleSince: 42
    });

    expect(result.lastLatencyMs).toBe(1_800);
    expect(result.latencyIdleSince).toBe(42);
  });

  it("holds the last value briefly once nothing is owed, then lets it go", () => {
    const idle = { clock: clockAt(0, 30), vadRegions: [], lastLatencyMs: 1_800 };

    const held = currentLatency({ ...idle, latencyIdleSince: performance.now() });
    expect(held.latencyMs).toBe(1_800);

    const expired = currentLatency({ ...idle, latencyIdleSince: performance.now() - 5_000 });
    expect(expired.latencyMs).toBeUndefined();
    expect(expired.lastLatencyMs).toBeUndefined();
  });
});
