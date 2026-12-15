# Privacy Policy

Last updated: 2026-12-15

TranskribEST is a local browser extension for live transcription and speaker
labeling of the active tab's audio, your microphone, or both together.

## What the extension processes

When you click **Alusta**, the extension captures audio from the sources chosen with the
panel's two switches - **Vahekaart** (the active browser tab), **Mikrofon** (your
microphone), or both - and processes it locally in your browser to create:

- live and final transcript text;
- speaker labels;
- timestamps;
- optional TXT, SRT or JSON exports that you download yourself.

The extension needs no account and uses no analytics. The chosen sources are captured
only after you press **Alusta**. The microphone is off by default; it can be switched on
before **Alusta** or added to a capture already running. Its switch is red while it
listens, and the same switch mutes it: muted speech is not transcribed, but the device
stays open, and Chrome shows it in use, until you stop. Stopping releases it.

Captured alongside the tab, the microphone is one speaker, "Mikrofon": its audio does not
reach speaker diarization and no voice signature is made from it. Captured alone, it is
diarized like tab audio.

When the tab is captured, the extension also reads the page title, URL and media time for
source metadata, timestamp alignment and seeking; a microphone-only capture uses none of
them and times lines from the start of the recording. It does not build or transmit a
browsing history.

## What is sent to servers

Nothing is sent to the developer's servers. The extension does not use a cloud
speech API, telemetry, analytics, tracking pixels, ads, or remote logging.

The packaged speech and speaker models run locally using WebAssembly and ONNX
Runtime Web. The extension's content security policy only allows extension-local
connections.

The transcript panel is rendered inside a closed shadow root. Ordinary host-page
DOM queries cannot traverse into its transcript or displayed speaker names, and
keyboard events are stopped at the shadow boundary before reaching normal
bubble-phase page shortcuts. A host page using capture-phase keyboard listeners can
nevertheless technically observe keys typed into the panel.

TranskribEST uses information received from Chrome APIs only to provide the
user-facing transcription features described here. Its use of that information
complies with the Chrome Web Store User Data Policy, including the Limited Use
requirements.

## Storage

Audio buffers and embeddings are kept in memory while they are needed. Transcript
text, speaker labels, tab-source metadata when applicable, and extension UI state are
also kept in Chrome's in-memory session storage so the panel can recover after
navigation or a page refresh. When voice memory is enabled, unnamed speakers' voice
signatures may remain there temporarily after transcription stops, until you name the
speaker or the session ends. Chrome does not persist this session storage to disk. A
tab's transcript is removed when the tab closes; the remaining session data is cleared
when the browser session ends.

The extension does not create a user-visible file unless you choose to download a
TXT, SRT or JSON transcript. When the tab is captured, TXT and JSON exports include the
page's full URL, including query parameters; microphone-only exports do not. Exports include no audio
or voice signatures. Review tab exports before sharing them, because URL parameters
may contain sensitive information.

### Stored voice signatures (off by default)

There is one optional feature that keeps data after a recording ends. The panel calls
it voice memory. It does not store audio recordings: when voice memory is switched on,
the extension can store a *voice signature* for a speaker, so that the same person is
recognised as the same speaker in later recordings instead of being numbered afresh.

The panel has one button for all of this. It says what the extension currently
remembers - **"Mäletan 3 inimese häält"**, or **"Ei mäleta"** when the feature is
off - and opens the list of stored voices. The on/off switch is inside that list.

- It is **off unless you switch it on**. While it is off, no signature is used for
  recognition and no new signature is added. Existing signatures remain visible so
  that you can delete them.
- **Only a speaker you have named is kept across browser sessions.** Naming someone
  is the act that moves their voice signature into persistent local storage. If voice
  memory is enabled, unnamed signatures may first be held in memory-only session
  storage so you can name a speaker after transcription stops; they disappear when the
  session ends.
- Recognising a voice means comparing it against every voice already stored, so **the
  more you keep, the more likely it is that someone is given the wrong person's name**.
  Two people who sound alike can be confused even with a small store. Check the names
  it gives you.
- A voice signature is a 192-dimensional numerical vector describing where a voice
  sits relative to others. It is **not an audio recording** and does not preserve the
  words the person said.
- It **is** an identifier: it is what allows the extension to tell that two
  recordings contain the same person. That is why it is opt-in.
- It is stored in Chrome's local extension storage **on your computer only**, and
  is never transmitted anywhere. The models are packaged with the extension, which
  makes no remote network requests while it runs.
- **Naming a speaker in the panel is what stores their voice signature**, so the same
  person is named rather than renumbered in your later recordings. Clearing the name
  again deletes the voice signature. Merging two speakers is stored the same way, so the
  same correction does not have to be made again; undoing the merge takes it back.
- A speaker whose audio holds **more than one voice** is not stored at all, however
  long they spoke. A voice signature built from two people is a description of nobody,
  and once stored it is never revised - so the extension declines rather than
  guesses, and says so in the panel when you name such a speaker.
- **Switching it off stops the extension using or adding to the store.** What is
  already stored stays until you delete it.
- The voice list shows everything stored - each voice by name, and how much speech it
  rests on. **Each can be deleted on its own**, and the same list deletes all of them
  at once. Deletion is immediate and cannot be undone. Removing the extension deletes
  them too.

Be clear-eyed about what the two together are. A voice signature alone is an anonymous
identifier; a voice signature with a name on it is a record that identifies a specific
person by their voice, and a store of them is a means of recognising those people in
future recordings. It stays on your machine, but it is still that. If you record
other people, consider whether keeping such a record of them is appropriate in your
situation, whether they would expect it, and what the law where you live requires -
in the EU, voice data used to identify someone is personal data, and may be
biometric data.

## Permissions

The extension requests:

- `activeTab` and `scripting` to show the transcription panel on the tab where you
  clicked the extension;
- `tabCapture` to capture that tab's audio after you start transcription;
- `offscreen` to run the local audio and model pipeline in a Chrome MV3 offscreen
  document;
- `storage` for temporary session state, and - only if you switch on voice memory -
  for the voice signatures described above.

It does not request host permissions. The microphone is not a manifest permission:
Chrome asks you for it the first time you choose the microphone, in a small window of
the extension's own, and you can withdraw it in Chrome's site settings at any time.

## Consent

Use the extension only where you have the right to transcribe audio. For meetings,
lectures, calls, and private conversations, inform the participants and follow
applicable laws and organizational rules.

**The extension cannot tell one kind of audio from another.** It behaves identically on a public
broadcast archive and on a video call, because it only ever sees audio. Whether the
people in a recording are public figures speaking publicly, or colleagues in a private
meeting, is a judgement only you can make - and it matters most for stored voice
signatures, which outlive the recording.

## Your data, and how to remove it

Everything the extension produces stays on your computer. There is no account, no
server-side copy, and nothing for the developer to look up, hand over, or delete on
your behalf - which also means the controls below are the whole of it.

- **Audio and embeddings** exist only while the extension needs them and are not saved
  as recordings. Closing the captured tab or stopping the capture ends audio processing,
  and stopping releases the microphone.
- **Transcripts and session state** (including speaker labels, the source page title and
  hostname, capture state, speaker count, mute state and temporary unnamed voice
  signatures) live in Chrome's memory-only session storage so the panel can recover after
  navigation or refresh. A tab's transcript is removed when that tab closes; the rest is
  cleared when the browser session ends.
- **Exports** are created only when you download one. TXT and JSON exports include the
  full source URL. Those files are then yours to manage.
- **The voice-memory setting and named voice signatures** are the only extension data
  that persists across browser sessions. The voice button in the panel - the one that
  says how many people are remembered - opens the list of stored signatures, where any
  one of them or all of them can be deleted. Deletion takes effect immediately.
- **Removing the extension** deletes all of it, including the remembered voices.

## Contact

Questions about this policy, or about the data the extension handles, can be sent to
**r.git@mail.ee**.

There is little the developer can do about your data on request, and that is the
point: none of it is held. Nothing about you or your audio reaches the developer, so
there is no account to close, no record to hand over, and nothing to delete at this
end. Everything the extension stores is on your own machine and is listed under
"Your data, and how to remove it" above, where you can delete it yourself.
