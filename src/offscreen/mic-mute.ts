// The panel's microphone mute, kept apart from the track it acts on. The mute can be
// pressed while Start is still loading, before the microphone is open, so the state has
// to outlive the missing track and reach it the moment it exists. A disabled track
// delivers silence: the capture and its clock run on, and nothing said reaches the
// recognizer, the VAD or a voice print.
type MutableTrack = { enabled: boolean };
type TrackSource = { getAudioTracks(): MutableTrack[] };

export class MicMute {
  private muted = false;
  private stream: TrackSource | undefined;

  get isMuted(): boolean {
    return this.muted;
  }

  // Every Start begins unmuted, with no track yet.
  reset(): void {
    this.muted = false;
    this.stream = undefined;
  }

  set(muted: boolean): void {
    this.muted = muted;
    this.apply();
  }

  // The microphone has opened: it takes whatever the user chose in the meantime.
  attach(stream: TrackSource): void {
    this.stream = stream;
    this.apply();
  }

  private apply(): void {
    this.stream?.getAudioTracks().forEach((track) => {
      track.enabled = !this.muted;
    });
  }
}
