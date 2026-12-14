// Shared stored voice-print type used by worker, background and panel code.

export type SpeakerProfile = {
  id: string;
  // What the user called this voice, if they ever renamed it. Carried so a speaker named
  // once is named in every later recording instead of being numbered afresh.
  name?: string;
  // Two profiles the user merged in the panel are one person. They keep both centroids -
  // averaging them would lose the variation that made two clusters in the first place,
  // and would make the merge impossible to undo - and share this key instead, which is
  // what the numbering groups by.
  identity?: string;
  centroid: Float32Array;
  // Committed speech behind this profile. Carried so a profile built from four seconds
  // can be told from one built from four minutes, and so profiles can be ranked when the
  // store has to be trimmed.
  seconds: number;
  // When this voice was last heard, epoch ms. Only used to age the store out.
  lastHeardAt: number;
  // Labels this recording but is excluded from storage because the cluster is not a
  // coherent single voice. See PROFILE_MIN_COHERENCE.
  ephemeral?: true;
};

