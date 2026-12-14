import type { ModelProgressEvent, SpeakerAssignment, SpeakerInfo } from "./common";

// Final-pass clustering metadata stored with the export so quality runs can tell which
// route produced the labels. Legacy fields stay so older exports still parse.
export type CheckpointDiagnostics = {
  reason: string;
  segments: number;
  bar: number;
  barSource: "derived" | "constant";
  groups: number;
};

export type IdentityPassDiagnostics =
  | { ran: true; centroids: number; bar: number; barSource: "derived" | "constant"; groups: number }
  | { ran: false; reason: string; centroids: number };

// Everything the clusterer saw, so a variant can be scored offline against the same
// input. `embeddings` is base64 of the concatenated Float32Array, `dim` values per
// segment; `weights[i]` is segment i's committed speech in seconds; `turns` maps
// time back to segments so DER can be recomputed after re-clustering.
export type DiarizationDump = {
  dim: number;
  count: number;
  embeddings: string;
  weights: number[];
  turns: Array<{ startMs: number; endMs: number; segmentIndex: number }>;
  cannotLink: string[];
  // Per segment, how clean its speaker-only audio was, and whether it was demoted as a blend.
  cleanRatios?: number[];
  blended?: number[];
  // Online label for each segment before Stop-time clustering. Retained so diagnostics can
  // compare or replay both assignments when the passes disagree.
  onlineSpeakers?: number[];
  // The same labels after online ids judged to be one voice were merged.
  onlineSpeakersMerged?: number[];
  // Legacy sealed chunks, kept so old dumps can replay the pass that produced them.
  checkpoints?: Array<{
    start: number;
    end: number;
    groupOf: number[];
    bar: number;
    barSource: "derived" | "constant";
  }>;
};

export type DiarizationDiagnostics = {
  // The clustering route that produced these labels. Current routes are HDBSCAN/PCA,
  // pinned k-means and rolling registry; legacy names stay in the union so older exports
  // and isolation runs can still be read.
  path:
    | "hdbscan"
    | "hdbscan-pca"
    | "hdbscan-solo-rescue"
    // Too few pooled segments for a density clusterer to find a gap between voices, so
    // average linkage ran instead. See HDBSCAN_MIN_POOL_SEGMENTS.
    | "short-pool-linkage"
    | "hdbscan-noise-fallback"
    | "rolling-registry"
    | "kmeans-pinned"
    | "checkpoint"
    | "linkage"
    | "registry";
  // HDBSCAN path only. `minSamples` is the neighbourhood the density is read over and
  // is the parameter that decides the outcome; `noise` is how many segments it
  // declined to place, which the worker then folds into the nearest centroid.
  minClusterSize?: number;
  minSamples?: number;
  noise?: number;
  noiseFallbackFrom?: number;
  // The density gate fired, and this is how many clusters HDBSCAN had found before the
  // coherence test decided whether the pool is one voice. Present whenever the gate fired,
  // whichever way it went; `path` says which.
  noiseGateFired?: number;
  // Children excess-of-mass would have merged and the split guard kept apart - two clusters
  // with real speech behind each that do not sound like one person. See hdbscan.ts SplitGuard.
  splitsKept?: number;
  // "hdbscan-pca" only: projected space and convergence proof for the PCA basis.
  pcaDims?: number;
  pcaFitMs?: number;
  pcaIterations?: number;
  pcaSubspaceDelta?: number;
  clusterMs?: number;
  // Registry metadata. The threshold belongs to "rolling-registry"; profile counts are
  // emitted by every final path so voice-memory changes are visible in exports.
  registryThreshold?: number;
  registryProfilesKnown?: number;
  registryProfilesCreated?: number;
  // The merge bar, which belongs to rolling linkage. A final pass never derives one, so
  // these are absent from every current export.
  mergeSim?: number;
  mergeSimSource?: "derived" | "constant";
  // Legacy checkpoints, when present. See CheckpointDiagnostics.
  checkpoints?: CheckpointDiagnostics[];
  identityPass?: IdentityPassDiagnostics;
  dump?: DiarizationDump;
  // Otsu valley depth (0..1) behind a derived bar, and whether the derived value hit
  // the [MERGE_SIM_MIN, MERGE_SIM_MAX] clamp. Absent when the bar is the constant.
  valleyDepth?: number;
  clamped?: boolean;
  segments: number;
  clusters: number;
  // Absent on the hdbscan path, which is not given the constraints. A count reported
  // beside a result it did not shape reads as if it had.
  cannotLinkPairs?: number;
  // Pooled segments whose embedding held two people talking at once, and which were
  // therefore allowed to join a speaker but not to be one. Only the hdbscan path decides
  // this, so it is absent elsewhere rather than zero.
  blendsDemoted?: number;
};

// Stop-time diarization can take tens of seconds on long recordings; progress keeps both
// the UI and the offscreen watchdog tied to actual work.
export type DiarizationProgress = {
  phase: "pca" | "cluster";
  // 0..1 across the whole pass, not within the phase.
  fraction: number;
  segments: number;
  // The pass is over - finished, stalled or superseded. Sent so the indicator comes down
  // rather than freezing at whatever fraction it last reached, which would keep implying
  // work that has stopped.
  done?: boolean;
};

// Stored-voice links behind transcript speakers, so panel rename/merge actions can update
// the identity that will be matched in later recordings.
export type SpeakerProfileLink = {
  speakerId: string;
  // Usually one, more when the user has merged profiles into a single person. Empty when
  // this speaker was deliberately not stored - see `notRemembered`.
  profileIds: string[];
  // The subset created by this recording, so its learned prints can be undone separately.
  learnedIds?: string[];
  // A near match that waits for user confirmation instead of being written automatically.
  offeredId?: string;
  name?: string;
  // A stored voice this speaker came close to without reaching the automatic naming bar.
  suggestedName?: string;
  // Why there is no voice behind this speaker. Mixed clusters must not become stored
  // voice prints because stored centroids are not revised later.
  notRemembered?: "short" | "mixed";
};

// One remembered voice, as the panel needs to list it - no centroid, which is 192 floats
// the panel has no use for. `seconds` is how much speech is behind it, which is the only
// honest way to tell a well-founded voice from a thin one at a glance.
export type StoredVoiceSummary = {
  // The identity key, not a profile id: one row is one PERSON, however many voice prints
  // they have collected.
  id: string;
  // Never absent: a voice is stored only once it has a name. See pendingVoiceProfiles.
  name: string;
  // Speech behind the whole person - their prints added up.
  seconds: number;
  // Every voice print behind this person, newest first. Listed rather than counted so the
  // panel can remove one bad print without deleting the whole identity.
  // `agreement` is how near this print is to the NEAREST other print of the same person.
  // Absent when there is nothing to compare it to.
  prints: Array<{ id: string; seconds: number; lastHeardAt: number; agreement?: number; duplicate?: boolean }>;
};

// Persistent voice print for cross-recording recognition. Plain numbers survive storage
// serialization; what reaches the disk is quantized separately, see background/voice-codec.ts.
// It is local, non-playable identity data and therefore opt-in.
export type StoredSpeakerProfile = {
  id: string;
  name?: string;
  identity?: string;
  centroid: number[];
  seconds: number;
  lastHeardAt: number;
};

// --- Speaker embedding worker (audio segment -> provisional speaker label) ---

export type SpeakerCommand =
  | { type: "INIT" }
  // 0 = auto (estimate the count); N = constrain diarization to exactly N speakers.
  | { type: "SET_SPEAKER_COUNT"; speakerCount: number }
  // Offline diarization: run pyannote segmentation + embedding over one audio chunk
  // (16 kHz mono) and pool the results. chunkStartMs is the chunk's offset from
  // capture start, so pooled turn times are absolute (aligned to line timestamps).
  // commitStartMs marks the first timestamp that may be added to the retained
  // speaker pool; earlier audio in the same chunk is rolling context only.
  | { type: "DIARIZE_CHUNK"; sessionId: number; audio: Float32Array; chunkStartMs: number; commitStartMs: number }
  // Cluster pooled turns and emit time-ordered assignments. `final` means the Stop pass;
  // `globalCluster` only describes whether any rows are locked.
  | {
      type: "FINALIZE_OFFLINE_DIARIZATION";
      requestId: number;
      sessionId: number;
      globalCluster?: boolean;
      phantomMerge?: boolean;
      final?: boolean;
    }
  | { type: "CLEAR_CONTEXT"; sessionId: number }
  | { type: "PROBE_SPEAKER"; requestId: number; sessionId: number; audio: Float32Array; sampleRate: number }
  | { type: "ATTRIBUTE_SEGMENT"; requestId: number; sessionId: number; seq: number; audio: Float32Array; sampleRate: number }
  | { type: "FINALIZE_DIARIZATION"; requestId: number; sessionId: number }
  // Voice prints from earlier recordings, handed over at Start and whenever the memory
  // switch moves. Empty unless cross-recording memory is on.
  | { type: "SET_SPEAKER_PROFILES"; profiles: StoredSpeakerProfile[] };

export type SpeakerEvent =
  | { type: "SPEAKER_MODEL_LOADING" }
  | { type: "SPEAKER_MODEL_READY"; modelId: string; device: "wasm" }
  | { type: "SPEAKER_MODEL_BYPASSED"; error: string }
  | ModelProgressEvent
  | ({
      type: "SPEAKER_ATTRIBUTED";
      requestId: number;
      sessionId: number;
      speakerChanged: boolean;
      previousSpeaker: SpeakerInfo;
      // Set when a speaker change was detected mid-segment: the segment's text is
      // split at startFraction (0..1 of the words) and the tail goes to this speaker.
      secondPart?: { startFraction: number } & SpeakerInfo;
    } & SpeakerInfo)
  | ({
      type: "SPEAKER_PROBED";
      requestId: number;
      sessionId: number;
      speakerChanged: boolean;
      previousSpeaker: SpeakerInfo;
    } & SpeakerInfo)
  | { type: "DIARIZATION_FINALIZED"; requestId: number; sessionId: number; assignments: SpeakerAssignment[] }
  | ({ type: "DIARIZATION_PROGRESS"; requestId: number; sessionId: number } & DiarizationProgress)
  // The registry pass added voices; the offscreen persists these if memory is on.
  // With the session whose pass produced it, like every answer about a capture: the
  // offscreen worker pool drops one from an older capture instead of saving it late.
  | { type: "SPEAKER_PROFILES_UPDATED"; sessionId: number; profiles: StoredSpeakerProfile[] }
  | { type: "SPEAKER_PROFILE_MAP"; sessionId: number; entries: SpeakerProfileLink[] }
  | {
      type: "OFFLINE_DIARIZATION_TURNS";
      requestId: number;
      sessionId: number;
      turns: Array<{ startMs: number; endMs: number; speakerId: string; speakerLabel: string }>;
    }
  // Sent once, from the final pass only, alongside the turns it explains.
  | { type: "DIARIZATION_DIAGNOSTICS"; sessionId: number; diagnostics: DiarizationDiagnostics }
  // How much speech is pooled and waiting for the Stop pass.
  | { type: "CHECKPOINT_STATE"; sessionId: number; pending: number }
  | { type: "SPEAKER_ERROR"; requestId: number; sessionId: number; error: string };
