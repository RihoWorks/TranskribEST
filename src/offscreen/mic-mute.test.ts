import { describe, expect, it } from "vitest";
import { MicMute } from "./mic-mute";

function stream() {
  const track = { enabled: true };
  return { track, source: { getAudioTracks: () => [track] } };
}

describe("MicMute", () => {
  it("mutes an open microphone", () => {
    const mute = new MicMute();
    const { track, source } = stream();
    mute.attach(source);
    mute.set(true);
    expect(track.enabled).toBe(false);
    mute.set(false);
    expect(track.enabled).toBe(true);
  });

  it("applies a mute pressed while Start was still loading to the track that opens later", () => {
    const mute = new MicMute();
    mute.reset();
    mute.set(true);
    const { track, source } = stream();
    mute.attach(source);
    expect(track.enabled).toBe(false);
    expect(mute.isMuted).toBe(true);
  });

  it("starts every capture unmuted", () => {
    const mute = new MicMute();
    mute.set(true);
    mute.reset();
    const { track, source } = stream();
    mute.attach(source);
    expect(track.enabled).toBe(true);
    expect(mute.isMuted).toBe(false);
  });
});
