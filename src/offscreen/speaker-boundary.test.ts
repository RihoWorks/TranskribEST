import { describe, expect, it } from "vitest";
import type { SpeakerInfo } from "../types/messages/common";
import { routeSpeakerBoundary } from "./speaker-boundary";

const previous: SpeakerInfo = { speakerId: "speaker-1", speakerLabel: "Kõneleja 1", speakerConfidence: 0.9 };
const current: SpeakerInfo = { speakerId: "speaker-2", speakerLabel: "Kõneleja 2", speakerConfidence: 0.8 };

describe("routeSpeakerBoundary", () => {
  it("leaves an ordinary line with the current speaker", () => {
    expect(routeSpeakerBoundary("Tere tulemast.", current, previous, undefined, 3)).toEqual([
      { text: "Tere tulemast.", speaker: current, span: undefined }
    ]);
  });

  it("keeps a short trailing phrase with the previous speaker", () => {
    expect(routeSpeakerBoundary("Esimene lause. Väike saba", current, previous, undefined, 3)).toEqual([
      { text: "Esimene lause. Väike saba", speaker: previous, span: undefined }
    ]);
  });

  it("splits a substantial tail and divides both relative and audio spans", () => {
    const result = routeSpeakerBoundary(
      "Üks kaks. Kolm neli viis",
      current,
      previous,
      { start: 0.2, end: 0.8, audioStartMs: 1_000, audioEndMs: 6_000 },
      3
    );

    expect(result).toHaveLength(2);
    expect(result[0]).toMatchObject({ text: "Üks kaks.", speaker: previous });
    expect(result[1]).toMatchObject({ text: "Kolm neli viis", speaker: current });
    expect(result[0].span?.end).toBeCloseTo(0.44);
    expect(result[1].span?.start).toBeCloseTo(0.44);
    expect(result[0].span?.audioEndMs).toBe(3_000);
    expect(result[1].span?.audioStartMs).toBe(3_000);
  });

  it("splits text without inventing audio bounds when timing is estimated", () => {
    const result = routeSpeakerBoundary(
      "Üks kaks. Kolm neli viis",
      current,
      previous,
      { start: 0, end: 1 },
      3
    );

    expect(result[0].span?.audioEndMs).toBeUndefined();
    expect(result[1].span?.audioStartMs).toBeUndefined();
  });
});
