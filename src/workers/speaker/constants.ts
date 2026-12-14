export const SPEAKER_MODEL_ID = "WeSpeaker/wespeaker-ecapa-tdnn512-LM";
export const SPEAKER_MODEL_URL = new URL(
  "/models/ecapa/voxceleb_ECAPA512_LM.onnx",
  self.location.href
).href;

export const SEG_MODEL_URL = new URL("/models/pyannote/segmentation-3.0/onnx/model.onnx", self.location.href).href;
export const SEG_WINDOW_SAMPLES = 80_000;
export const SEG_POWERSET: number[][] = [[], [0], [1], [2], [0, 1], [0, 2], [1, 2]];
export const SEG_LOCAL_SPEAKERS = 3;
export const SEG_WINDOW_STEP_SECONDS = 0.5;
export const SEG_MIN_EMBED_SECONDS = 0.7;
export const SEG_MIN_TURN_SECONDS = 0.15;
export const SEG_POOL_MAX_GAP_SECONDS = 0.4;
export const SEG_SPEAKER_ACTIVE_THRESHOLD = 0.3;

export const TARGET_SAMPLE_RATE = 16_000;

export const EMBEDDING_VAD_MODEL_URL = new URL("/models/silero/silero_vad.onnx", self.location.href).href;
export const EMBEDDING_VAD_WINDOW = 512;
export const EMBEDDING_VAD_CONTEXT = 64;
export const EMBEDDING_VAD_THRESHOLD = 0.5;
export const EMBEDDING_VAD_PAD_WINDOWS = 3;
export const EMBEDDING_VAD_MIN_SPEECH_SECONDS = 0.4;

export const MIN_AUDIO_SECONDS = 1.5;
export const MIN_PROBE_AUDIO_SECONDS = 1.6;
export const MAX_AUDIO_SECONDS = 8;
export const MAX_RAW_AUDIO_SECONDS = 30;
export const MAX_SPEAKERS = 8;

export const NEW_SPEAKER_THRESHOLD = 0.4;
export const ACTIVE_STICKY_THRESHOLD = 0.46;
export const SWITCH_MARGIN = 0.08;
export const PROBE_CONFIRM_HITS = 2;
export const SEGMENT_CONFIRM_HITS = 2;

export const CLUSTER_MERGE_SIM = 0.6;
export const SMALL_CLUSTER_MERGE_SIM = 0.36;
export const MICRO_CLUSTER_MERGE_SIM = 0.24;
export const MICRO_CLUSTER_SECONDS = 0.4;

// Average linkage is limited to early rolling grouping; final automatic passes use HDBSCAN
// or the bounded registry path.
export const USE_AVERAGE_LINKAGE = true;
export const ONLINE_PHANTOM_MAX_SECONDS = 1.2;
export const ONLINE_PHANTOM_TARGET_MIN_SECONDS = 4;
export const ONLINE_PHANTOM_MERGE_SIM = 0.52;
export const ONLINE_MICRO_PHANTOM_MERGE_SIM = 0.42;
export const DIART_DELTA_NEW = 0.55;
export const DIART_RHO_UPDATE = 0.35;
export const DIART_MIN_UPDATE_SECONDS = 0.7;
// Two online ids whose centroids agree this well are one voice. Above the highest
// cross-speaker pair measured on 37 recordings (0.731); see docs/TUNING.md.
export const DIART_MERGE_SIM = 0.75;
// Clean, unblended speech an online id must hold before its chip may carry a stored name,
// and the wait before a refused id is offered to the store again. Measured leave-one-show-out
// over 30 recordings: 143 of 146 rolling names correct, no name on two chips at once, and
// every rolling-only error corrected at Stop. Raising it only delays the name - the same
// three errors survive 15 s - so it is set to the shortest value measured. See docs/TUNING.md.
export const ROLLING_NAME_MIN_SECONDS = 3;
export const OFFLINE_MIN_SPEAKER_SECONDS = 1.2;
export const OPENING_FOLD_MIN_SIM = 0.3;
export const OPENING_DOMINANT_MIN_MEMBERS = 3;

export const CHANGE_SPLIT_ENABLED = true;
export const CHANGE_SCAN_MIN_SECONDS = 3.0;
export const CHANGE_WINDOW_SECONDS = 1.5;
export const CHANGE_HOP_SECONDS = 0.75;
export const CHANGE_DIST_THRESHOLD = 0.5;
export const CHANGE_MIN_SIDE_WINDOWS = 2;
export const CHANGE_DIST_PENALTY = 0.03;

export const USE_CANNOT_LINK = true;

// K-means is the only clustering path that treats a pinned speaker count as a hard target.
// See docs/TUNING.md for the comparison with the agglomerative alternatives.
export const USE_KMEANS_WHEN_PINNED = true;
// Best of several deterministic k-means++ starts.
export const KMEANS_RESTARTS = 5;
// Safety cap; assignment normally converges earlier.
export const KMEANS_ITERATIONS = 40;
// Fixed, so re-diarizing the same pool with the same count returns the same grouping. The
// panel offers exactly that, and an answer that moved on its own would read as a bug.
export const KMEANS_SEED = 12345;

// Include raw embedding pools in diagnostics so clustering can be replayed offline.
// This adds several megabytes to a typical export and is intended for validation runs.
// Browser JSON also requires EXPORT_DIAGNOSTICS in content/export.ts to retain the dump.
export const EXPORT_DIARIZATION_EMBEDDINGS = false;
// Minimum weighted mean similarity to the cluster centroid before a voice may be stored.
// A false rejection costs one rename; a blended stored identity poisons later recordings.
// Calibration and blend-rejection measurements are in docs/TUNING.md.
export const PROFILE_MIN_COHERENCE = 0.75;
// Build stored prints only from uninterrupted runs long enough to limit boundary mixing.
// See speaker/profiles.ts and docs/TUNING.md.
export const PROFILE_MIN_RUN_SECONDS = 3;
// Minimum plain cosine for assigning a stored identity to a recording cluster.
// The threshold is calibrated on near-date recordings; long-term voice drift remains a
// known limitation. See docs/TUNING.md, "AS-norm, removed".
export const IDENTIFY_COSINE_THRESHOLD = 0.75;
// Near matches are suggested for confirmation without assigning the name automatically.
export const IDENTIFY_SUGGEST_THRESHOLD = 0.65;
// How near a segment HDBSCAN left unplaced must be before it joins a cluster. Below this it
// stays unplaced and becomes the recording's "Tuvastamata" speaker.
//
// A floor prevents distant HDBSCAN noise from inheriting an arbitrary speaker identity.
// Threshold sweep and error trade-offs are in docs/TUNING.md.
export const NOISE_FOLD_MIN_SIMILARITY = 0.3;

// Minimum single-speaker share for embeddings built from overlapped fallback audio. The
// deliberately low threshold marks a blend only when overlap outweighs clean speech.
// A blend may join a nearby cluster, but cannot form one or influence its centroid.
export const BLEND_MIN_CLEAN_RATIO = 0.5;
// Adding a print changes future recordings, so it requires a stricter match than displaying
// a name. Multiple prints preserve room/channel variation without averaging identities.
// See voice/gallery.ts and docs/TUNING.md.
export const GALLERY_ADD_THRESHOLD = 0.85;
// The stored print must agree with the identity at least as strongly as its source cluster
// agrees with itself, so this shares the coherence threshold.
export const GALLERY_ADD_MIN_SIMILARITY = PROFILE_MIN_COHERENCE;
// The two constants the gallery policy is made of live with that policy in src/voice,
// because the BACKGROUND enforces them too - the panel's naming path and the store's
// trimming - and a copy of a shared number is how they drifted apart once already.
// Re-exported here so the worker keeps one import surface for its tuning.
export { GALLERY_DUPLICATE_SIMILARITY, GALLERY_MAX_PRINTS } from "../../voice/constants";
// Include named voice-match diagnostics in release logs. Must remain false for publication.
export const LOG_IDENTIFICATION = false;
// HDBSCAN reads density over roughly six seconds of pooled speech. If it leaves too much
// noise, the pool is checked directly for single-speaker coherence instead of being fed to
// another quadratic clusterer. Parameter sweeps are in docs/TUNING.md.
export const HDBSCAN_MAX_NOISE_FRACTION = 0.2;
export const HDBSCAN_MIN_CLUSTER_SIZE = 10;
export const HDBSCAN_MIN_SAMPLES = 12;
// Excess-of-mass may not swallow two children that each hold this much speech when a pair
// of them also sounds like two people. The similarity bar is the same-voice bar the online
// registry merges at. 30 s rather than a minute because a four-minute interview's reporter
// is under a minute and is still a person; without the similarity condition 30 s made six
// corpus episodes worse, with it the guard fired only on real merges. See docs/TUNING.md.
export const HDBSCAN_KEEP_SPLIT_MIN_SECONDS = 30;
export const HDBSCAN_KEEP_SPLIT_MAX_SIMILARITY = DIART_MERGE_SIM;
// Pools below this go to agglomerative clustering instead of HDBSCAN. 0 disables that
// route. It was 600 between 2026-08-31 and 2026-09-20, raised against one four-minute
// interview that HDBSCAN merges into fewer speakers than it has. Pool size turned out to be
// a poor proxy for that failure - a 218-segment clip clusters correctly on HDBSCAN and
// badly on linkage - so the bar is off and the merge is accepted as a limitation.
// The route itself is kept for the day a better trigger exists. See docs/TUNING.md.
export const HDBSCAN_MIN_POOL_SEGMENTS = 0;
// Full-width HDBSCAN is quadratic. Above this responsiveness limit, use the bounded registry
// path; this is a runtime policy rather than a memory or correctness limit.
export const HDBSCAN_MAX_SEGMENTS = 25000;
// PCA remains available for experiments but is disabled: it was neutral on short validation
// pools and failed badly on the long recordings where it would actually be used.
// See docs/TUNING.md for the measurements.
export const USE_PCA_PROJECTION = false;
// Projection would apply only to large pools, where its quality has not been reliable.
export const PCA_HDBSCAN_MIN_SEGMENTS = 15000;
// Retained for replaying the PCA experiments documented in docs/TUNING.md.
export const PCA_HDBSCAN_DIMS = 24;
// Near-equal eigenvalues converge slowly; the tolerance decides completion and this cap
// only prevents an unbounded fit.
export const PCA_MAX_ITERATIONS = 3000;
export const PCA_TOLERANCE = 1e-7;
// The registry path bounds clustering work with a sliding buffer, so recording length has
// no hard ceiling.
export const USE_REGISTRY_ABOVE_CAP = true;
// Direct segment-to-profile assignment threshold. False accepts grow with gallery size;
// this remains an experimental long-recording path. See docs/TUNING.md.
export const REGISTRY_THRESHOLD = 0.75;
// How much unexplained speech is looked at together, and how often. The buffer holds only
// what the threshold rejected, so this is three minutes of leftovers rather than three
// minutes of speech.
export const REGISTRY_BUFFER_MS = 180_000;
export const REGISTRY_CLUSTER_EVERY_MS = 30_000;
// Prevent short fragments in the registry buffer from becoming permanent identities.
export const REGISTRY_MIN_PROFILE_SECONDS = 6;
// Progress cadence for long Stop-time passes.
export const PROGRESS_INTERVAL_MS = 200;
// Share of the progress bar reserved for the optional PCA fit.
export const PCA_PROGRESS_SHARE = 0.05;
export const DERIVE_MERGE_SIM = true;
export const MERGE_SIM_BINS = 80;
export const MERGE_SIM_MIN = 0.35;
export const MERGE_SIM_MAX = 0.85;
export const MERGE_SIM_VALLEY_RATIO = 0.75;
export const MERGE_SIM_MIN_SAMPLES = 500;
