// What the store does with two channels that the panel's DOM tests cannot easily set up:
// a media clock that jumps. Lines are ordered on the capture's shared audio clock, and
// only the tab's own lines can say the media was sought or swapped (ARCHITECTURE.md,
// stage 2, step 4).
import { describe, expect, it } from "vitest";
import type { CaptureSource } from "../types/messages/common";
import type { OverlayMessage } from "../types/messages/overlay";
import { TranscriptStore, type TranscriptContext } from "./transcript-store";

type TextMessage = Extract<OverlayMessage, { type: "TRANSCRIBE_OVERLAY_TEXT" }>;

// The media reads the audio clock plus `offset`; a seek changes the offset.
function store() {
  const clock = { offset: 100_000 };
  const context: TranscriptContext = {
    toMediaMs: (audioMs) => (audioMs === undefined ? undefined : audioMs + clock.offset),
    bridgedSpan: (start, end) => ({ start: start + clock.offset, end: end + clock.offset }),
    pausedMsAt: () => undefined,
    speechEndAt: () => undefined,
    source: () => "tab",
    pageTitle: () => "Leht",
    host: () => "example.test"
  };
  return { clock, transcript: new TranscriptStore(context) };
}

// A line whose words were heard in the second before `atMs`.
const line = (channel: CaptureSource, text: string, atMs: number, seq: number): TextMessage => ({
  target: "content",
  type: "TRANSCRIBE_OVERLAY_TEXT",
  area: "final",
  channel,
  captureId: "capture-test",
  text,
  seq,
  atMs,
  span: { start: 0, end: 1, audioStartMs: atMs - 1000, audioEndMs: atMs },
  ...(channel === "mic"
    ? { speakerId: "microphone", speakerLabel: "Mikrofon", speakerConfidence: 0 }
    : { speakerId: "speaker-1", speakerLabel: "Kõneleja 1", speakerConfidence: 0.9 })
});

const texts = (transcript: TranscriptStore) => transcript.lines.map((each) => each.text);

describe("two channels in the store", () => {
  it("orders lines on the shared clock, not by the media time they show, across a seek back", () => {
    const { clock, transcript } = store();
    transcript.acceptFinal(line("tab", "Enne kerimist.", 10_000, 1));
    // The listener seeks back 30 s: below what marks a new show.
    clock.offset -= 30_000;
    transcript.acceptFinal(line("tab", "Pärast kerimist.", 20_000, 2));
    // Said between the two, and shown earlier than both on the media clock.
    transcript.acceptFinal(line("mic", "Vahepeal.", 15_000, 3));
    expect(texts(transcript)).toEqual(["Enne kerimist.", "Vahepeal.", "Pärast kerimist."]);
    expect(transcript.lines.map((each) => each.clockMs)).toEqual([9000, 14_000, 19_000]);
    expect(transcript.lines.map((each) => each.atMs)).toEqual([109_000, 84_000, 89_000]);
    expect(transcript.lines.some((each) => each.marker)).toBe(false);
  });

  it("takes a seek to a new show only from the tab's lines", () => {
    const { clock, transcript } = store();
    transcript.acceptFinal(line("tab", "Saade käib.", 600_000, 1));
    // A microphone line whose media time reads far back - the media paused, say - is not
    // the page swapping its media.
    clock.offset = -500_000;
    transcript.acceptFinal(line("mic", "Mina räägin.", 601_000, 2));
    clock.offset = 100_000;
    transcript.acceptFinal(line("tab", "Saade jätkub.", 602_000, 3));
    expect(transcript.lines.some((each) => each.marker)).toBe(false);

    // The tab's own clock going far back is.
    clock.offset = -590_000;
    transcript.acceptFinal(line("tab", "Uus saade.", 603_000, 4));
    expect(transcript.lines.filter((each) => each.marker).map((each) => each.text)).toEqual(["Uus saade."]);
  });

  it("keeps a line begun before the media loops back in the show it was said in", () => {
    // The media plays at audio time until 8:00, then the page starts it over from 0:00.
    const loopAt = 480_000;
    const media = (audioMs: number) => (audioMs < loopAt ? audioMs : audioMs - loopAt);
    const context: TranscriptContext = {
      toMediaMs: (audioMs) => (audioMs === undefined ? undefined : media(audioMs)),
      bridgedSpan: (start, end) => ({ start: media(start), end: media(end) }),
      pausedMsAt: () => undefined,
      speechEndAt: () => undefined,
      source: () => "tab",
      pageTitle: () => "Leht",
      host: () => "example.test"
    };
    const transcript = new TranscriptStore(context);
    transcript.acceptFinal(line("tab", "Ootan vastuseid.", 473_000, 1));
    // The last sentence starts at 7:57; the loop comes before it is finished, and the
    // capture's Stop closes it with its end already past the loop.
    transcript.setLive("tab", "peaministrilt", 477_000);
    transcript.acceptFinal({ ...line("tab", "Peaministrilt, aitäh.", 482_000, 2), span: { start: 0, end: 1 } });
    expect(transcript.lines.map((each) => [each.text, each.ts, each.marker])).toEqual([
      ["Ootan vastuseid.", "07:52", undefined],
      ["Peaministrilt, aitäh.", "07:57", undefined]
    ]);

    // A line begun after the loop does open the new show.
    transcript.setLive("tab", "tere", 490_000);
    transcript.acceptFinal({ ...line("tab", "Tere tulemast.", 492_000, 3), span: { start: 0, end: 1 } });
    expect(transcript.lines.filter((each) => each.marker).map((each) => each.text)).toEqual(["Tere tulemast."]);
  });

  it("shows a line said while the media stands still at the pause point, with how far into it", () => {
    // Playing at media = audio + 100 s until the pause at audio 50 s, media 2:30.
    const context: TranscriptContext = {
      toMediaMs: (audioMs) => (audioMs === undefined ? undefined : audioMs < 50_000 ? audioMs + 100_000 : 150_000),
      bridgedSpan: (start, end) =>
        start < 50_000 ? { start: start + 100_000, end: end + 100_000 } : { start: 150_000, end: 150_000 + (end - start) },
      pausedMsAt: (audioMs) => (audioMs < 50_000 ? undefined : audioMs - 50_000),
      speechEndAt: () => undefined,
      source: () => "tab",
      pageTitle: () => "Leht",
      host: () => "example.test"
    };
    const transcript = new TranscriptStore(context);
    transcript.acceptFinal(line("tab", "Video räägib.", 40_000, 1));
    // Begun while it played, ended in the pause: it keeps its playing start.
    transcript.acceptFinal(line("mic", "Hakkasin enne.", 50_500, 2));
    transcript.acceptFinal(line("mic", "Pausi ajal.", 62_000, 3));
    transcript.acceptFinal(line("mic", "Ikka pausil.", 81_000, 4));
    expect(transcript.lines.map((each) => [each.ts, each.atMs, each.pausedMs])).toEqual([
      ["02:19", 139_000, undefined],
      ["02:29", 149_500, undefined],
      ["02:30 +11 s", 150_000, 11_000],
      ["02:30 +30 s", 150_000, 30_000]
    ]);
  });

  it("takes a standstill line's time from the pause point, not from a partial that anchored it", () => {
    const context: TranscriptContext = {
      toMediaMs: (audioMs) => (audioMs === undefined ? undefined : audioMs < 50_000 ? audioMs + 100_000 : 150_000),
      bridgedSpan: (start, end) =>
        start < 50_000 ? { start: start + 100_000, end: end + 100_000 } : { start: 150_000, end: 150_000 + (end - start) },
      pausedMsAt: (audioMs) => (audioMs < 50_000 ? undefined : audioMs - 50_000),
      speechEndAt: () => undefined,
      source: () => "tab",
      pageTitle: () => "Leht",
      host: () => "example.test"
    };
    const transcript = new TranscriptStore(context);
    // The partial came after the words had begun: measured from it, the line would start
    // before the pause point.
    transcript.setLive("mic", "pausi ajal", 63_000);
    transcript.acceptFinal(line("mic", "Pausi ajal.", 62_000, 1));
    transcript.setLive("mic", "veel", 72_000);
    transcript.acceptFinal(line("mic", "Veel.", 71_000, 2));
    expect(transcript.lines.map((each) => each.ts)).toEqual(["02:30 +11 s", "02:30 +20 s"]);
    expect(transcript.lines.map((each) => each.atMs)).toEqual([150_000, 150_000]);
  });

  it("never marks the tab's own line as said in a standstill: heard, the media was playing", () => {
    const context: TranscriptContext = {
      toMediaMs: (audioMs) => (audioMs === undefined ? undefined : 150_000),
      bridgedSpan: (start, end) => ({ start: 150_000, end: 150_000 + (end - start) }),
      pausedMsAt: () => 178,
      speechEndAt: () => undefined,
      source: () => "tab",
      pageTitle: () => "Leht",
      host: () => "example.test"
    };
    const transcript = new TranscriptStore(context);
    transcript.acceptFinal(line("tab", "Mulle kindlasti", 10_000, 1));
    expect(transcript.lines[0]).toMatchObject({ ts: "02:30" });
    expect(transcript.lines[0].pausedMs).toBeUndefined();
  });

  it("writes a long standstill in minutes", () => {
    const context: TranscriptContext = {
      toMediaMs: (audioMs) => (audioMs === undefined ? undefined : 150_000),
      bridgedSpan: (start, end) => ({ start: 150_000, end: 150_000 + (end - start) }),
      pausedMsAt: (audioMs) => audioMs,
      speechEndAt: () => undefined,
      source: () => "tab",
      pageTitle: () => "Leht",
      host: () => "example.test"
    };
    const transcript = new TranscriptStore(context);
    transcript.acceptFinal(line("mic", "Pikk paus.", 76_000, 1));
    expect(transcript.lines[0].ts).toBe("02:30 +1:15");
  });

  it("names a microphone line's source by its channel, in a tab capture too", () => {
    const { transcript } = store();
    transcript.acceptFinal(line("tab", "Vahekaart.", 1000, 1));
    transcript.acceptFinal(line("mic", "Mikrofon.", 2000, 2));
    expect(transcript.lines.map((each) => [each.channel, each.source])).toEqual([
      ["tab", "tab"],
      ["mic", "mic"]
    ]);
  });
});
