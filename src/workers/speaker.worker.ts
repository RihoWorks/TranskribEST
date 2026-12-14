import * as ort from "onnxruntime-web";
import { UNIDENTIFIED_SPEAKER_ID, UNIDENTIFIED_SPEAKER_LABEL } from "../types/messages/common";
import type { SpeakerInfo } from "../types/messages/common";
import type { DiarizationDump, SpeakerCommand, SpeakerEvent, SpeakerProfileLink } from "../types/messages/speaker";
import { prepareAudio } from "./speaker/audio";
import { clusterSegmentsToGroups, groupDiartAssignments } from "./speaker/clustering";
import { asksWhetherOneVoice, chooseClusterer, clusteringPath, demoteBlendsAndFold } from "./speaker/pool-clustering";
import {
  BLEND_MIN_CLEAN_RATIO,
  CHANGE_SCAN_MIN_SECONDS,
  CHANGE_SPLIT_ENABLED,
  CLUSTER_MERGE_SIM,
  DERIVE_MERGE_SIM,
  DIART_DELTA_NEW,
  DIART_MERGE_SIM,
  DIART_MIN_UPDATE_SECONDS,
  DIART_RHO_UPDATE,
  LOG_IDENTIFICATION,
  ROLLING_NAME_MIN_SECONDS,
  EXPORT_DIARIZATION_EMBEDDINGS,
  HDBSCAN_MAX_SEGMENTS,
  HDBSCAN_MAX_NOISE_FRACTION,
  HDBSCAN_MIN_CLUSTER_SIZE,
  HDBSCAN_MIN_POOL_SEGMENTS,
  HDBSCAN_MIN_SAMPLES,
  HDBSCAN_KEEP_SPLIT_MAX_SIMILARITY,
  HDBSCAN_KEEP_SPLIT_MIN_SECONDS,
  MAX_AUDIO_SECONDS,
  MIN_AUDIO_SECONDS,
  MIN_PROBE_AUDIO_SECONDS,
  PCA_HDBSCAN_DIMS,
  PCA_HDBSCAN_MIN_SEGMENTS,
  USE_PCA_PROJECTION,
  PCA_MAX_ITERATIONS,
  PCA_PROGRESS_SHARE,
  PROFILE_MIN_COHERENCE,
  PROFILE_MIN_RUN_SECONDS,
  IDENTIFY_COSINE_THRESHOLD,
  PCA_TOLERANCE,
  REGISTRY_BUFFER_MS,
  REGISTRY_CLUSTER_EVERY_MS,
  REGISTRY_MIN_PROFILE_SECONDS,
  REGISTRY_THRESHOLD,
  PROGRESS_INTERVAL_MS,
  SEG_LOCAL_SPEAKERS,
  SEG_MIN_EMBED_SECONDS,
  SEG_WINDOW_SAMPLES,
  SEG_WINDOW_STEP_SECONDS,
  TARGET_SAMPLE_RATE,
  USE_CANNOT_LINK,
  USE_KMEANS_WHEN_PINNED,
  USE_AVERAGE_LINKAGE,
  USE_REGISTRY_ABOVE_CAP
} from "./speaker/constants";
import { hdbscan, type HdbscanResult } from "./speaker/hdbscan";
import { clusterByKmeans } from "./speaker/kmeans";
import { cleanupFinalAssignments } from "./speaker/final-cleanup";
import { applyKeepMask, scanForChange } from "./speaker/change-scan";
import {
  activeFramesFromLogits,
  clipSpanToRange,
  collectLocalSpans,
  emptyChunkStats,
  groupIntoRuns,
  simultaneousPairs,
  type ChunkStats
} from "./speaker/powerset";
import { deriveMergeThreshold, samplePairSimilarities } from "./speaker/merge-threshold";
import { buildProfile, deserializeProfiles, longRunMembers, serializeProfiles } from "./speaker/profiles";
import { identifyClusters, nameRollingSpeaker } from "./speaker/identity";
import { cosineSimilarity, normalizeVector } from "../voice/math";
import { projectByPca, type PcaProjection } from "./speaker/pca";
import { assignByRegistry, type SpeakerProfile } from "./speaker/registry";
import { computeEmbeddingFromCleanFrames, computeEmbeddingFromRunFrames, embedSpeech } from "./speaker/embedding";
import { clearDiartSpeakerNames, decideDiartAssignment, mergeNearestDiartSpeaker } from "./speaker/diart-assignment";
import { OnlineSpeakerTracker } from "./speaker/online-tracker";
import { clusterLegacyEmbeddings } from "./speaker/legacy-clustering";
import { SpeakerModelRegistry, speechSeconds } from "./speaker/model-registry";
import type { DiartSpeaker, LocalSpan } from "./speaker/types";

// Point ORT at the WASM assets bundled in the extension (MV3 CSP blocks CDNs);
// single-threaded so it needs no cross-origin isolation.
ort.env.wasm.wasmPaths = {
  mjs: new URL("/vendor/ort-wasm-simd-threaded.jsep.mjs", self.location.href).href,
  wasm: new URL("/vendor/ort-wasm-simd-threaded.jsep.wasm", self.location.href).href
};
ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;

let activeSessionId = 0;
const onlineTracker = new OnlineSpeakerTracker();
// Every finalized segment's embedding, kept for the legacy ECAPA fallback
// re-cluster (see finalizeDiarization). Keyed by the transcript line's seq so the
// overlay can relabel by line.
let sessionEmbeddings: Array<{ seq: number; embedding: Float32Array }> = [];
// Expected speaker count from the UI. 0 = auto (threshold-based). When > 0, the
// online path won't open more than this many clusters and the offline Stop pass
// uses it as a target, unless pyannote overlap-derived cannot-link constraints
// prove that merging further would collapse simultaneous speakers.
let targetSpeakerCount = 0;
// Seqs of segments too short (< MIN_AUDIO_SECONDS) to embed reliably. They carry
// an online label but no embedding, so the global re-cluster can't place them by
// voice; it instead inherits the speaker of the temporally nearest embedded line.
let embeddinglessSeqs: number[] = [];
// Offline diarization pool. Each local speaker's spans in a window form one weighted
// embedding; turns retain the time mapping back to transcript lines. `cleanRatio` and
// `blended` keep overlap-contaminated vectors distinguishable during final clustering.
let diarizationSegments: Array<{
  embedding: Float32Array;
  committedSec: number;
  embedSec: number;
  // Current online label; rewritten when its id is merged into another.
  onlineSpeaker: number;
  // The label as given when the segment was assigned, for replaying the registry.
  assignedOnlineSpeaker: number;
  cleanRatio: number;
  blended: boolean;
}> = [];
let diarizationTurns: Array<{ startMs: number; endMs: number; segmentIndex: number }> = [];
let diartSpeakers: DiartSpeaker[] = [];

// Pairs of pooled segments that overlap in the pyannote window. They cannot be the
// same real speaker, so clustering may not merge them. This improves purity at the
// cost of more split labels; the measured trade-off is documented in docs/TUNING.md.
let diarizationCannotLink = new Set<string>();
// Serializes DIARIZE_CHUNK + FINALIZE_OFFLINE_DIARIZATION so finalize sees a full pool.
let diarizationChain: Promise<void> = Promise.resolve();
const models = new SpeakerModelRegistry(post);
const getSpeakerModel = () => models.getSpeaker();

self.addEventListener("message", (event: MessageEvent<SpeakerCommand>) => {
  const message = event.data;

  if (message.type === "CLEAR_CONTEXT") {
    activeSessionId = message.sessionId;
    resetContext();
    // Whatever the previous session still had queued belongs to a pool that no longer
    // exists. It will stop itself at its next session check; the new session must not wait
    // behind it, which on a long recording is tens of seconds of Stop-time work.
    diarizationChain = Promise.resolve();
    return;
  }

  if (message.type === "INIT") {
    models.warmSpeaker();
    return;
  }

  if (message.type === "SET_SPEAKER_COUNT") {
    targetSpeakerCount = Math.max(0, Math.floor(message.speakerCount));
    return;
  }

  if (message.type === "SET_SPEAKER_PROFILES") {
    knownSpeakerProfiles = deserializeProfiles(message.profiles);
    clearDiartSpeakerNames(diartSpeakers);
    console.debug(`[TranskribEST][diar] ${knownSpeakerProfiles.length} voices remembered from earlier recordings`);
    return;
  }

  if (message.type === "FINALIZE_DIARIZATION") {
    finalizeDiarization(message.requestId, message.sessionId);
    return;
  }

  if (message.type === "DIARIZE_CHUNK") {
    // Serialize chunk processing so a following FINALIZE waits for the pool to fill.
    if (message.sessionId === activeSessionId) {
      const { audio, chunkStartMs, commitStartMs, sessionId } = message;
      diarizationChain = diarizationChain
        .then(() => diarizeChunk(sessionId, audio, chunkStartMs, commitStartMs))
        .catch((error) => console.warn("[TranskribEST] diarizeChunk failed", error));
    }
    return;
  }

  if (message.type === "FINALIZE_OFFLINE_DIARIZATION") {
    // Runs after all queued chunks. No session gate: the pool is retained past Stop
    // so a stopped transcript can be re-diarized (e.g. after changing the count).
    const { requestId, sessionId, globalCluster, phantomMerge, final } = message;
    diarizationChain = diarizationChain
      .then(() => finalizeOfflineDiarization(requestId, sessionId, globalCluster === true, phantomMerge === true, final === true))
      .catch((error) => {
        console.warn("[TranskribEST] finalizeOfflineDiarization failed", error);
        post({ type: "OFFLINE_DIARIZATION_TURNS", requestId, sessionId, turns: [] });
      });
    return;
  }

  if (message.type === "PROBE_SPEAKER" || message.type === "ATTRIBUTE_SEGMENT") {
    const seq = message.type === "ATTRIBUTE_SEGMENT" ? message.seq : undefined;
    attributeSegment(message.type, message.requestId, message.sessionId, seq, message.audio, message.sampleRate).catch((error) => {
      post({
        type: "SPEAKER_ERROR",
        requestId: message.requestId,
        sessionId: message.sessionId,
        error: error instanceof Error ? error.message : String(error)
      });
    });
  }
});

async function attributeSegment(
  type: "PROBE_SPEAKER" | "ATTRIBUTE_SEGMENT",
  requestId: number,
  sessionId: number,
  seq: number | undefined,
  sourceAudio: Float32Array,
  sampleRate: number
) {
  if (sessionId !== activeSessionId) {
    return;
  }

  const audio = prepareAudio(sourceAudio, sampleRate);
  // One VAD pass serves the length gate, change scan and embedding. Gate on detected
  // speech duration, not elapsed buffer duration.
  const keep = await models.speechKeepMask(audio);
  if (sessionId !== activeSessionId) {
    return;
  }
  const minSeconds = type === "PROBE_SPEAKER" ? MIN_PROBE_AUDIO_SECONDS : MIN_AUDIO_SECONDS;
  if (speechSeconds(keep, audio.length) < minSeconds) {
    const decision = onlineTracker.fallbackDecision();
    // Too short for a reliable embedding: note the line so the global re-cluster
    // can still give it the nearest embedded line's final speaker.
    if (seq !== undefined) {
      embeddinglessSeqs.push(seq);
    }
    postSpeakerResult(type, requestId, sessionId, decision.speaker, decision.previousSpeaker, decision.speakerChanged, decision.confidence);
    return;
  }

  // Long segments may hold a speaker change - scan for the best split and, if
  // found, attribute both halves and let the offscreen split the text.
  if (CHANGE_SPLIT_ENABLED && type === "ATTRIBUTE_SEGMENT" && audio.length >= TARGET_SAMPLE_RATE * CHANGE_SCAN_MIN_SECONDS) {
    const change = await scanForChange(audio, keep, (speech, original) => embedSpeech(speech, original, getSpeakerModel));
    if (sessionId !== activeSessionId) {
      return;
    }
    if (change) {
      attributeSplitSegment(requestId, sessionId, seq, change);
      return;
    }
  }

  const embedding = await embedSpeech(
    clipSpeechTail(applyKeepMask(audio, keep, 0, keep?.length ?? 0)),
    audio,
    getSpeakerModel
  );
  if (sessionId !== activeSessionId) {
    return;
  }

  // Keep the raw embedding for the legacy ECAPA fallback re-cluster (segments only).
  if (type === "ATTRIBUTE_SEGMENT" && typeof seq === "number") {
    sessionEmbeddings.push({ seq, embedding: embedding.slice() });
  }

  const decision = onlineTracker.attribute(embedding, type, targetSpeakerCount);

  postSpeakerResult(
    type,
    requestId,
    sessionId,
    decision.speaker,
    decision.previousSpeaker,
    decision.speakerChanged,
    decision.confidence
  );
}

// Attribute a segment that a scan split in two: first half and second half each
// get their own speaker, and the offscreen splits the text at startFraction.
function attributeSplitSegment(
  requestId: number,
  sessionId: number,
  seq: number | undefined,
  change: { startFraction: number; before: Float32Array; after: Float32Array }
) {
  const firstDecision = onlineTracker.attribute(change.before, "ATTRIBUTE_SEGMENT", targetSpeakerCount);
  if (typeof seq === "number") {
    sessionEmbeddings.push({ seq, embedding: change.before.slice() });
  }

  const secondDecision = onlineTracker.attribute(change.after, "ATTRIBUTE_SEGMENT", targetSpeakerCount);

  post({
    type: "SPEAKER_ATTRIBUTED",
    requestId,
    sessionId,
    speakerId: firstDecision.speaker.speakerId,
    speakerLabel: firstDecision.speaker.speakerLabel,
    speakerConfidence: firstDecision.confidence,
    previousSpeaker: firstDecision.previousSpeaker,
    speakerChanged: firstDecision.speakerChanged,
    secondPart: {
      startFraction: change.startFraction,
      speakerId: secondDecision.speaker.speakerId,
      speakerLabel: secondDecision.speaker.speakerLabel,
      speakerConfidence: secondDecision.confidence
    }
  });
}
// --- Offline (pyannote) diarization ------------------------------------------

function buildDiarizationDump(
  segments: Array<{
    embedding: Float32Array;
    committedSec: number;
    cleanRatio?: number;
    blended?: boolean;
    onlineSpeaker?: number;
    assignedOnlineSpeaker?: number;
  }>,
  turns: Array<{ startMs: number; endMs: number; segmentIndex: number }>
): DiarizationDump {
  const dim = segments[0]?.embedding.length ?? 0;
  const flat = new Float32Array(segments.length * dim);
  for (let index = 0; index < segments.length; index += 1) {
    flat.set(segments[index].embedding, index * dim);
  }
  // btoa takes a binary string; build it in slices so a long recording does not blow
  // the argument limit of String.fromCharCode.
  const bytes = new Uint8Array(flat.buffer);
  let binary = "";
  for (let offset = 0; offset < bytes.length; offset += 0x8000) {
    binary += String.fromCharCode(...bytes.subarray(offset, offset + 0x8000));
  }
  return {
    dim,
    count: segments.length,
    embeddings: btoa(binary),
    weights: segments.map((segment) => Number(segment.committedSec.toFixed(4))),
    cleanRatios: segments.map((segment) => Number((segment.cleanRatio ?? 1).toFixed(3))),
    // A bit vector rather than a recomputation from cleanRatios: whether a segment is a
    // blend also depends on whether the clean-frame path was available, which the ratio
    // alone does not say.
    blended: segments.map((segment) => (segment.blended ? 1 : 0)),
    // Preserve online labels for offline comparison. Use -1 to keep the array parallel.
    onlineSpeakers: segments.map((segment) => segment.assignedOnlineSpeaker ?? -1),
    onlineSpeakersMerged: segments.map((segment) => segment.onlineSpeaker ?? -1),
    turns: turns.map((turn) => ({
      startMs: Math.round(turn.startMs),
      endMs: Math.round(turn.endMs),
      segmentIndex: turn.segmentIndex
    })),
    cannotLink: [...diarizationCannotLink]
  };
}



// `outside`: nothing inside this window's commit strip, a neighbouring window owns
// it. `orphaned`: real speech, too short or too degenerate to embed, so the caller
// hangs it off the nearest embedded run rather than losing the boundary.
type RunPlacement =
  | { kind: "placed"; segmentIndex: number; midMs: number }
  | { kind: "orphaned" }
  | { kind: "outside" };

// Run segmentation over one audio chunk (16 kHz mono) in DIART-style 5 s rolling
// windows, and for each speaker-homogeneous local segment embed its audio and
// append it to the global pool with an absolute time range. No clustering here -
// that's the finalize step.
// The session this chunk belongs to is carried down the whole call chain and re-checked
// after every await. A chunk takes longer than the message that started it: Stop and a new
// Start replace the pool underneath, and work resuming into the new one would write a
// previous recording's embeddings and times into it. The worst of that is not a wrong label
// but a stored voice print built from two recordings at once.
function staleSession(session: number): boolean {
  return session !== activeSessionId;
}

async function diarizeChunk(session: number, audio: Float32Array, chunkStartMs: number, commitStartMs: number) {
  const seg = await models.getSegmentation();
  if (!seg || staleSession(session)) {
    return;
  }

  // Process full windows and retain only their fresh strip; the rest is rolling context.
  const stats = emptyChunkStats();
  const windowStep = Math.floor(TARGET_SAMPLE_RATE * SEG_WINDOW_STEP_SECONDS);
  const stepMs = SEG_WINDOW_STEP_SECONDS * 1000;
  for (let windowStart = 0; windowStart + SEG_WINDOW_SAMPLES <= audio.length; windowStart += windowStep) {
    const windowStartMs = chunkStartMs + (windowStart / TARGET_SAMPLE_RATE) * 1000;
    const windowEndMs = windowStartMs + (SEG_WINDOW_SAMPLES / TARGET_SAMPLE_RATE) * 1000;
    const firstWindowWithoutPriorContext = commitStartMs <= windowStartMs + 1;
    const windowCommitStartMs = Math.max(commitStartMs, firstWindowWithoutPriorContext ? windowStartMs : windowEndMs - stepMs);
    if (windowCommitStartMs >= windowEndMs) {
      continue;
    }
    if (staleSession(session)) {
      return;
    }
    await diarizeWindow(
      session,
      seg,
      audio.subarray(windowStart, windowStart + SEG_WINDOW_SAMPLES),
      windowStart,
      chunkStartMs,
      windowCommitStartMs,
      windowEndMs,
      stats
    );
  }

  if (staleSession(session)) {
    return;
  }
  logChunkStats(stats);
  reportPendingPool(session);
}

// One 5 s window: segment it, turn the per-frame speaker marginals into local spans,
// embed each run, and record which local speakers overlapped.
async function diarizeWindow(
  session: number,
  seg: ort.InferenceSession,
  window: Float32Array,
  windowStart: number,
  chunkStartMs: number,
  windowCommitStartMs: number,
  windowEndMs: number,
  stats: ChunkStats
) {
  const result = await seg.run({
    [seg.inputNames[0]]: new ort.Tensor("float32", window.slice(), [1, 1, window.length])
  });
  if (staleSession(session)) {
    return;
  }
  const tensor = result[seg.outputNames[0]];
  const logits = tensor.data as Float32Array;
  const frameCount = tensor.dims[1];
  const secondsPerFrame = window.length / frameCount / TARGET_SAMPLE_RATE;

  const active = activeFramesFromLogits(logits, frameCount, stats);
  stats.windows += 1;
  stats.speakersPerWindow.push(active.filter((frames) => frames.some(Boolean)).length);

  const simultaneous = simultaneousPairs(active, frameCount);
  // Segment indices this window produced, per local speaker, so the constraint can
  // be recorded against the pooled runs the clustering actually sees.
  const windowSegments: number[][] = Array.from({ length: SEG_LOCAL_SPEAKERS }, () => []);

  for (let speaker = 0; speaker < SEG_LOCAL_SPEAKERS; speaker += 1) {
    if (staleSession(session)) {
      return;
    }
    await diarizeLocalSpeaker(
      session,
      window,
      windowStart,
      chunkStartMs,
      speaker,
      active,
      frameCount,
      secondsPerFrame,
      windowCommitStartMs,
      windowEndMs,
      windowSegments,
      stats
    );
  }

  recordCannotLink(simultaneous, windowSegments, stats);
}



// Embed contiguous runs from one window-local speaker slot. Slot ids define boundaries;
// global identity comes from embeddings and clustering.
async function diarizeLocalSpeaker(
  session: number,
  window: Float32Array,
  windowStart: number,
  chunkStartMs: number,
  speaker: number,
  active: boolean[][],
  frameCount: number,
  secondsPerFrame: number,
  windowCommitStartMs: number,
  windowEndMs: number,
  windowSegments: number[][],
  stats: ChunkStats
) {
  const spans = collectLocalSpans(active[speaker], frameCount, secondsPerFrame, window.length, windowStart, chunkStartMs);
  if (spans.length === 0) {
    return;
  }
  stats.rawSpans += spans.length;
  stats.rawSpanSeconds += spans.reduce((total, span) => total + (span.endSample - span.startSample), 0) / TARGET_SAMPLE_RATE;

  // Embed stable runs. Shorter runs retain their boundary by inheriting the nearest
  // embedded run of the same local speaker.
  const embedded: Array<{ segmentIndex: number; midMs: number }> = [];
  const orphans: LocalSpan[] = [];
  for (const run of groupIntoRuns(spans)) {
    if (staleSession(session)) {
      return;
    }
    const placement = await embedRun(
      session,
      window,
      run,
      active,
      speaker,
      secondsPerFrame,
      windowCommitStartMs,
      windowEndMs,
      stats
    );
    if (placement.kind === "outside") {
      continue;
    }
    if (placement.kind === "orphaned") {
      orphans.push(...run);
      continue;
    }
    windowSegments[speaker].push(placement.segmentIndex);
    embedded.push({ segmentIndex: placement.segmentIndex, midMs: placement.midMs });
  }

  attachOrphans(orphans, embedded, windowCommitStartMs, windowEndMs, stats);
}



// Embed one run and append it to the global pool with its absolute time range.
async function embedRun(
  session: number,
  window: Float32Array,
  run: LocalSpan[],
  active: boolean[][],
  speaker: number,
  secondsPerFrame: number,
  windowCommitStartMs: number,
  windowEndMs: number,
  stats: ChunkStats
): Promise<RunPlacement> {
  const committedRunSpans = run
    .map((span) => clipSpanToRange(span, windowCommitStartMs, windowEndMs))
    .filter((span): span is { startMs: number; endMs: number } => Boolean(span));
  if (committedRunSpans.length === 0) {
    return { kind: "outside" };
  }
  const committedWeightSec = committedRunSpans.reduce((total, span) => total + (span.endMs - span.startMs) / 1000, 0);
  if (committedWeightSec <= 0) {
    return { kind: "outside" };
  }
  const runLength = run.reduce((total, span) => total + (span.endSample - span.startSample), 0);
  if (runLength / TARGET_SAMPLE_RATE < SEG_MIN_EMBED_SECONDS) {
    return { kind: "orphaned" };
  }
  const cleanEmbedding = await computeEmbeddingFromCleanFrames(
    window,
    run,
    active,
    speaker,
    secondsPerFrame,
    getSpeakerModel
  );
  const useClean = cleanEmbedding !== undefined && cleanEmbedding.embedSec >= SEG_MIN_EMBED_SECONDS;
  // Same frame path, whole run instead of only the clean frames, so the two
  // embeddings differ by frame selection alone and stay comparable by cosine.
  const wholeRunEmbedding = useClean
    ? undefined
    : await computeEmbeddingFromRunFrames(window, run, secondsPerFrame, getSpeakerModel);
  const embeddingResult = cleanEmbedding && useClean ? cleanEmbedding : wholeRunEmbedding;
  if (!embeddingResult) {
    return { kind: "orphaned" };
  }
  const embedSec = embeddingResult.embedSec;
  const embedding = embeddingResult.embedding;
  // Skip a degenerate fallback vector (2-dim) so it can't mix with 192-dim ECAPA
  // embeddings and corrupt the cosine clustering.
  if (embedding.length <= 2) {
    return { kind: "orphaned" };
  }
  // Both embedding paths above are awaited, and everything below writes into the pool:
  // the index, the registry and the turns all have to describe the same recording.
  if (staleSession(session)) {
    return { kind: "outside" };
  }
  const cleanRatio = runLength > 0 ? (cleanEmbedding?.cleanSec ?? 0) / (runLength / TARGET_SAMPLE_RATE) : 0;
  const midMs = (committedRunSpans[0].startMs + committedRunSpans[committedRunSpans.length - 1].endMs) / 2;
  const segmentIndex = diarizationSegments.length;
  // Only the fallback vector can be a blend - the clean-frame path excludes the overlapped
  // frames by construction, whatever its ratio says.
  const blended = !useClean && cleanRatio < BLEND_MIN_CLEAN_RATIO;
  const onlineSpeaker = assignDiartSpeaker(embedding, committedWeightSec, embedSec, cleanRatio, blended, midMs);
  diarizationSegments.push({
    embedding,
    committedSec: committedWeightSec,
    embedSec,
    onlineSpeaker,
    assignedOnlineSpeaker: onlineSpeaker,
    cleanRatio,
    blended
  });
  diartSpeakers[onlineSpeaker]?.members.push(segmentIndex);
  updateRollingName(onlineSpeaker, committedWeightSec, embedSec, cleanRatio, blended);
  for (const span of committedRunSpans) {
    diarizationTurns.push({ startMs: span.startMs, endMs: span.endMs, segmentIndex });
    stats.committedTurns += 1;
  }
  stats.embeddedRuns += 1;
  stats.committedSeconds += committedWeightSec;
  stats.embeddedFrameSeconds += embedSec;
  if (useClean && cleanEmbedding.cleanSec < runLength / TARGET_SAMPLE_RATE) {
    stats.cleanPooledRuns += 1;
    stats.cleanSelectedSeconds += cleanEmbedding.cleanSec;
  } else if (!useClean) {
    stats.fallbackFrameRuns += 1;
  }
  return { kind: "placed", segmentIndex, midMs };
}

// Spans too short to embed still become turns, attached to the nearest embedded run
// of the same local speaker in this window. With nothing embedded there is nothing
// to attach to and the span is dropped.
function attachOrphans(
  orphans: LocalSpan[],
  embedded: Array<{ segmentIndex: number; midMs: number }>,
  windowCommitStartMs: number,
  windowEndMs: number,
  stats: ChunkStats
) {
  if (embedded.length === 0) {
    return;
  }
  for (const span of orphans) {
    const committedSpan = clipSpanToRange(span, windowCommitStartMs, windowEndMs);
    if (!committedSpan) {
      continue;
    }
    const midMs = (committedSpan.startMs + committedSpan.endMs) / 2;
    const nearest = embedded.reduce((best, candidate) =>
      Math.abs(candidate.midMs - midMs) < Math.abs(best.midMs - midMs) ? candidate : best
    );
    diarizationTurns.push({ startMs: committedSpan.startMs, endMs: committedSpan.endMs, segmentIndex: nearest.segmentIndex });
    stats.orphanSpans += 1;
    stats.committedTurns += 1;
  }
}

// Two local speakers active in the same frame can never be the same person, so
// every pooled run of the one is marked cannot-link against every pooled run of the
// other.
function recordCannotLink(simultaneous: boolean[][], windowSegments: number[][], stats: ChunkStats) {
  for (let i = 0; i < SEG_LOCAL_SPEAKERS; i += 1) {
    for (let j = i + 1; j < SEG_LOCAL_SPEAKERS; j += 1) {
      if (!simultaneous[i][j]) {
        continue;
      }
      for (const a of windowSegments[i]) {
        for (const b of windowSegments[j]) {
          diarizationCannotLink.add(a < b ? `${a}:${b}` : `${b}:${a}`);
          stats.constraints += 1;
        }
      }
    }
  }
}

function logChunkStats(stats: ChunkStats) {
  console.debug(
    `[TranskribEST][diar] chunk: ${stats.windows} windows (${SEG_WINDOW_STEP_SECONDS}s step), ` +
      `local speakers per window [${stats.speakersPerWindow.join(",")}], ` +
      `${stats.rawSpans} raw spans (avg ${(stats.rawSpanSeconds / Math.max(1, stats.rawSpans)).toFixed(2)}s) -> ` +
      `${stats.embeddedRuns} runs embedded (avg committed ${(stats.committedSeconds / Math.max(1, stats.embeddedRuns)).toFixed(1)}s, ` +
      `avg frames ${(stats.embeddedFrameSeconds / Math.max(1, stats.embeddedRuns)).toFixed(1)}s), ` +
      `${stats.cleanPooledRuns} clean-frame runs (${stats.cleanSelectedSeconds.toFixed(1)}s selected), ` +
      `${stats.fallbackFrameRuns} all-frame fallback runs, ` +
      `${stats.committedTurns} committed turns, ${stats.orphanSpans} short spans inherited, ` +
      `${stats.marginalOnlyFrames} frames the argmax would have dropped, ` +
      `${stats.constraints} cannot-link pairs (${diarizationCannotLink.size} total)` +
      describeBestSimilarities()
  );
}

// How much speech is pooled and waiting for the Stop-time global pass.
function reportPendingPool(sessionId: number) {
  post({ type: "CHECKPOINT_STATE", sessionId, pending: diarizationSegments.length });
}


function logPairwiseSimilarities(segments: Array<{ embedding: Float32Array }>, sims: number[]) {
  const bins = new Array<number>(10).fill(0);
  let sum = 0;
  for (const sim of sims) {
    bins[Math.max(0, Math.min(9, Math.floor(((sim + 1) / 2) * 10)))] += 1;
    sum += sim;
  }

  // Neighbouring pairs: high mean = a stable embedder, or long turns, or both. Only
  // the gap between this and the uniform mean says anything about separation.
  let neighbourSum = 0;
  let neighbourTaken = 0;
  for (let step = 1; step <= 3; step += 1) {
    for (let i = 0; i + step < segments.length; i += 1) {
      neighbourSum += cosineSimilarity(segments[i].embedding, segments[i + step].embedding);
      neighbourTaken += 1;
    }
  }

  const scale = bins.map((count) => Math.round((count / sims.length) * 100));
  const uniformMean = sum / sims.length;
  const neighbourMean = neighbourTaken > 0 ? neighbourSum / neighbourTaken : 0;
  console.debug(
    `[TranskribEST][diar] pairwise similarity over ${segments.length} segments (${sims.length} uniform pairs), mean ${uniformMean.toFixed(2)}` +
      ` | neighbours (<=3 apart) mean ${neighbourMean.toFixed(2)}, gap ${(neighbourMean - uniformMean).toFixed(2)}\n` +
      `  bin  -1.0 -0.8 -0.6 -0.4 -0.2  0.0  0.2  0.4  0.6  0.8\n` +
      `    %  ${scale.map((percent) => String(percent).padStart(4)).join(" ")}`
  );
}


// Nearest-centroid similarities seen since the last chunk log, so a chunk can
// report the scale its thresholds are being compared against. Cleared each time.
let bestSimSamples: number[] = [];

// Similarity quartiles and threshold crossings expose whether DIART_DELTA_NEW fits
// the active embedding model's scale.
function describeBestSimilarities(): string {
  if (bestSimSamples.length === 0) {
    return "";
  }
  const sorted = [...bestSimSamples].sort((a, b) => a - b);
  bestSimSamples = [];
  const at = (q: number) => sorted[Math.min(sorted.length - 1, Math.floor(q * sorted.length))].toFixed(2);
  const opened = sorted.filter((sim) => 1 - sim > DIART_DELTA_NEW).length;
  return (
    `; nearest-centroid sim p10/p50/p90 ${at(0.1)}/${at(0.5)}/${at(0.9)}, ` +
    `${opened}/${sorted.length} past the ${(1 - DIART_DELTA_NEW).toFixed(2)} new-speaker cut`
  );
}
function assignDiartSpeaker(
  embedding: Float32Array,
  committedSec: number,
  embedSec: number,
  cleanRatio: number,
  blended: boolean,
  atMs: number
): number {
  let bestIndex = -1;
  let bestSim = -Infinity;
  let liveCount = 0;
  for (let index = 0; index < diartSpeakers.length; index += 1) {
    if (diartSpeakers[index].mergedInto !== undefined) {
      continue;
    }
    liveCount += 1;
    const sim = cosineSimilarity(embedding, diartSpeakers[index].centroid);
    if (sim > bestSim) {
      bestSim = sim;
      bestIndex = index;
    }
  }
  // Cosine thresholds are model-specific; record the observed similarity distribution
  // so model-scale mismatch remains diagnosable.
  if (bestIndex >= 0) {
    bestSimSamples.push(bestSim);
  }

  const decision = decideDiartAssignment({
    bestSimilarity: bestSim,
    speakerCount: liveCount,
    targetSpeakerCount,
    committedSec,
    embedSec,
    cleanRatio,
    blended
  });
  if (decision === "open") {
    return createDiartSpeaker(embedding, committedSec, atMs);
  }
  if (bestIndex < 0) {
    // Untrusted evidence before any speaker exists takes the label the first trusted run
    // will open, instead of seeding the registry with a centroid of its own.
    return 0;
  }

  if (decision !== "update") {
    diartSpeakers[bestIndex].lastSeenMs = atMs;
    return bestIndex;
  }
  updateDiartSpeaker(bestIndex, embedding, committedSec, atMs);
  const merge = mergeNearestDiartSpeaker(diartSpeakers, bestIndex, DIART_MERGE_SIM);
  if (!merge) {
    return bestIndex;
  }
  // Relabel the pool so the rolling grouping, and the chips drawn from it, see one voice.
  // The label each segment was given at the time stays in `assignedOnlineSpeaker`.
  for (const segment of diarizationSegments) {
    if (segment.onlineSpeaker === merge.merged) {
      segment.onlineSpeaker = merge.kept;
    }
  }
  return merge.kept;
}

function createDiartSpeaker(embedding: Float32Array, centroidWeightSec: number, atMs: number): number {
  const weight = Math.max(centroidWeightSec, 0.1);
  const sum = new Float32Array(embedding.length);
  for (let index = 0; index < embedding.length; index += 1) {
    sum[index] = embedding[index] * weight;
  }
  const index = diartSpeakers.length;
  // Before the first trusted run, untrusted segments temporarily use id 0. Adopt them
  // when that id is finally created so naming sees the same evidence as the transcript.
  const members = diarizationSegments.flatMap((segment, segmentIndex) =>
    segment.onlineSpeaker === index ? [segmentIndex] : []
  );
  diartSpeakers.push({ sum, centroid: normalizeVector(sum.slice()), weight, lastSeenMs: atMs, members, cleanSec: 0, namedAtSec: 0 });
  return diartSpeakers.length - 1;
}

// A rolling chip carries "Kõneleja N" until its id has heard enough clean speech to be
// matched against the stored voices; from then on it carries the name. Only the speech that
// would be trusted to move a centroid counts, so a run of overlap cannot buy a name.
//
// The name is decided once. Every later pass leaves it alone, and the Stop pass is what
// revises it - a chip that changed its mind mid-capture would be read as a mistake, which,
// measured, it would usually not be.
function updateRollingName(
  speakerIndex: number,
  committedSec: number,
  embedSec: number,
  cleanRatio: number,
  blended: boolean
) {
  const speaker = diartSpeakers[speakerIndex];
  // No registry entry yet (the first untrusted runs), or nothing to be recognised against.
  if (!speaker || knownSpeakerProfiles.length === 0) {
    return;
  }
  // The same evidence gate `decideDiartAssignment` applies before letting a run move a
  // centroid. Speech that may not shape a voice may not name one either.
  if (!blended && cleanRatio >= DIART_RHO_UPDATE && embedSec >= DIART_MIN_UPDATE_SECONDS && committedSec > 0) {
    speaker.cleanSec += committedSec;
  }
  if (speaker.name !== undefined || speaker.cleanSec - speaker.namedAtSec < ROLLING_NAME_MIN_SECONDS) {
    return;
  }
  // Refused ids are asked again, but only after another stretch of speech: the answer
  // cannot change until the centroid does.
  speaker.namedAtSec = speaker.cleanSec;
  const match = nameRollingSpeaker(diarizationSegments, speaker.members, knownSpeakerProfiles);
  if (!match) {
    return;
  }
  speaker.name = match.name;
  if (LOG_IDENTIFICATION) {
    console.warn(
      `[TranskribEST][diar] rolling speaker ${speakerIndex} (${speaker.cleanSec.toFixed(1)}s clean) -> ` +
        `${match.name} at cos ${match.similarity.toFixed(3)}`
    );
  }
}

function updateDiartSpeaker(speakerIndex: number, embedding: Float32Array, centroidWeightSec: number, atMs: number) {
  const speaker = diartSpeakers[speakerIndex];
  const weight = Math.max(centroidWeightSec, 0.1);
  for (let index = 0; index < speaker.sum.length; index += 1) {
    speaker.sum[index] += embedding[index] * weight;
  }
  speaker.weight += weight;
  speaker.centroid = normalizeVector(speaker.sum.slice());
  speaker.lastSeenMs = atMs;
}

// Known voice profiles. Empty unless the user enabled persistent cross-recording memory.
let knownSpeakerProfiles: SpeakerProfile[] = [];

// Identify speakers on every final path, so a fallback route cannot silently skip voice
// memory. Each entry records either the matching voice or why it was unsafe to remember.
function applyStoredIdentities(
  sessionId: number,
  segments: Array<{ embedding: Float32Array; committedSec: number; blended?: boolean }>,
  groupOf: number[],
  speakerNumber: Map<number, number>,
  outTurns: Array<{ startMs: number; endMs: number; speakerId: string; speakerLabel: string }>,
  startMs: number[]
): { known: number; created: number } {
  const before = knownSpeakerProfiles.length;
  const {
    matches: identified,
    offers,
    known
  } = identifyClusters(segments, groupOf, [...speakerNumber.keys()], startMs, {
    known: knownSpeakerProfiles
  });
  // The pass builds a new list rather than editing this one in place, so adopting its
  // answer is a single assignment - and a pass that threw leaves the store untouched.
  knownSpeakerProfiles = known;
  const entries: SpeakerProfileLink[] = [];
  for (const [group, number] of speakerNumber) {
    const entry = identified.get(group);
    if (!entry) {
      continue;
    }
    if (entry.name) {
      for (const turn of outTurns) {
        if (turn.speakerId === `speaker-${number}`) {
          turn.speakerLabel = entry.name;
        }
      }
    }
    entries.push({
      speakerId: `speaker-${number}`,
      profileIds: entry.profileIds,
      ...(entry.name ? { name: entry.name } : {}),
      ...(entry.suggestedName ? { suggestedName: entry.suggestedName } : {}),
      ...(entry.learnedIds?.length ? { learnedIds: entry.learnedIds } : {}),
      ...(entry.offeredId ? { offeredId: entry.offeredId } : {}),
      ...(entry.notRemembered ? { notRemembered: entry.notRemembered } : {})
    });
  }
  const created = knownSpeakerProfiles.length - before;
  if (entries.length > 0) {
    post({ type: "SPEAKER_PROFILE_MAP", sessionId, entries });
    // Offers remain unnamed so background parks them pending explicit acceptance.
    post({ type: "SPEAKER_PROFILES_UPDATED", sessionId, profiles: serializeProfiles([...knownSpeakerProfiles, ...offers]) });
  }
  return { known: before, created };
}

// Put the names the rolling registry earned onto the chips of a rolling pass. Nothing is
// stored, nothing is offered and no profile map is posted: this pass only decides what the
// panel says while the capture runs, and the Stop pass overwrites all of it.
// The name was earned by an online id, but a chip labels a GROUP, and a rolling pass on the
// linkage route can put several ids in one. So the group has to earn it again: every segment
// in it must come from an id carrying the same one name, and the group must hold together as
// one voice. Otherwise an unnamed speaker folded in beside a named one would be shown under
// that name.
function applyRollingNames(
  segments: Array<{ embedding: Float32Array; committedSec: number; onlineSpeaker: number }>,
  groupOf: number[],
  speakerNumber: Map<number, number>,
  outTurns: Array<{ speakerId: string; speakerLabel: string }>
) {
  const membersOf = new Map<number, number[]>();
  for (let index = 0; index < segments.length; index += 1) {
    const group = groupOf[index];
    const members = membersOf.get(group) ?? [];
    members.push(index);
    membersOf.set(group, members);
  }
  for (const [group, number] of speakerNumber) {
    const members = membersOf.get(group);
    if (!members) {
      continue;
    }
    const onlineIds = new Set(members.map((index) => segments[index].onlineSpeaker));
    const names = new Set([...onlineIds].map((index) => diartSpeakers[index]?.name));
    // One name, and nobody unnamed sitting under it.
    if (names.size !== 1) {
      continue;
    }
    const [name] = names;
    if (name === undefined) {
      continue;
    }
    // Recheck the current group: an id can acquire mixed evidence after it earned its name.
    if ((buildProfile(segments, members)?.coherence ?? 0) < PROFILE_MIN_COHERENCE) {
      continue;
    }
    for (const turn of outTurns) {
      if (turn.speakerId === `speaker-${number}`) {
        turn.speakerLabel = name;
      }
    }
  }
}

// "Kõneleja 1" is whoever spoke first, not whichever group the clusterer happened to
// label zero. Shared by every Stop-time path so the numbering does not depend on which
// one ran.
function numberSpeakersByFirstAppearance(
  labels: number[],
  turns: Array<{ startMs: number; endMs: number; segmentIndex: number }>
): { outTurns: Array<{ startMs: number; endMs: number; speakerId: string; speakerLabel: string }>; speakerNumber: Map<number, number> } {
  const firstSeen = new Map<number, number>();
  for (const turn of turns) {
    const group = labels[turn.segmentIndex] ?? 0;
    // Unplaced segments take no number. Leaving them out of `speakerNumber` is also what
    // keeps them out of identification: identifyClusters is handed its groups from these
    // keys, so the bag is never matched against a stored voice and never stored as one.
    if (group < 0) {
      continue;
    }
    const current = firstSeen.get(group);
    if (current === undefined || turn.startMs < current) {
      firstSeen.set(group, turn.startMs);
    }
  }
  const order = [...firstSeen.entries()].sort((a, b) => a[1] - b[1]).map((entry) => entry[0]);
  const speakerNumber = new Map<number, number>(order.map((group, index) => [group, index + 1]));
  const outTurns = turns
    .map((turn) => {
      const group = labels[turn.segmentIndex] ?? 0;
      if (group < 0) {
        return {
          startMs: turn.startMs,
          endMs: turn.endMs,
          speakerId: UNIDENTIFIED_SPEAKER_ID,
          speakerLabel: UNIDENTIFIED_SPEAKER_LABEL
        };
      }
      const number = speakerNumber.get(group) ?? 1;
      return { startMs: turn.startMs, endMs: turn.endMs, speakerId: `speaker-${number}`, speakerLabel: `Kõneleja ${number}` };
    })
    .sort((a, b) => a.startMs - b.startMs);
  return { outTurns, speakerNumber };
}

// The path for pools too large for HDBSCAN to see whole. Profiles plus a short sliding
// buffer, walked in time order: the clusterer only ever sees the buffer, so cost is linear
// in the recording's length and there is no ceiling to fall off.
//
// Evaluation against the full Stop-time pass is documented in docs/TUNING.md.
function emitRegistryTurns(
  requestId: number,
  sessionId: number,
  segments: Array<{ embedding: Float32Array; committedSec: number }>,
  turns: Array<{ startMs: number; endMs: number; segmentIndex: number }>
): boolean {
  const startedAt = performance.now();
  const firstStart = new Map<number, number>();
  for (const turn of turns) {
    if (!firstStart.has(turn.segmentIndex)) {
      firstStart.set(turn.segmentIndex, turn.startMs);
    }
  }
  const input = segments.map((segment, index) => ({
    embedding: segment.embedding,
    committedSec: segment.committedSec,
    startMs: firstStart.get(index) ?? index
  }));
  // Which voices existed before this pass, so the panel can tell a speaker recognised from
  // an earlier recording from one met just now. Taken before the call, because the result
  // mixes both into one list.
  const knownBefore = new Set(knownSpeakerProfiles.map((profile) => profile.id));
  const result = assignByRegistry(input, knownSpeakerProfiles, {
    threshold: REGISTRY_THRESHOLD,
    bufferMs: REGISTRY_BUFFER_MS,
    clusterEveryMs: REGISTRY_CLUSTER_EVERY_MS,
    minClusterSize: HDBSCAN_MIN_CLUSTER_SIZE,
    minSamples: HDBSCAN_MIN_SAMPLES,
    minProfileSeconds: REGISTRY_MIN_PROFILE_SECONDS,
    minCoherence: PROFILE_MIN_COHERENCE,
    // Profile-to-profile matching uses the Stop-time threshold; segment matching has a
    // separate threshold because its embeddings cover much less speech.
    centroidThreshold: IDENTIFY_COSINE_THRESHOLD,
    now: Date.now()
  });
  if (result.profiles.length === 0) {
    console.warn(`[TranskribEST][diar] registry produced no speakers for ${segments.length} segments`);
    return false;
  }
  // Number by identity key so merged profiles remain one speaker while preserving their
  // individual centroids and undoability.
  const identityKeys: string[] = [];
  const identityIndex = new Map<string, number>();
  for (const profile of result.profiles) {
    const key = profile.identity ?? profile.id;
    let index = identityIndex.get(key);
    if (index === undefined) {
      index = identityKeys.length;
      identityKeys.push(key);
      identityIndex.set(key, index);
    }
  }
  const grouped = result.labels.map((label) => identityIndex.get(result.profiles[label].identity ?? result.profiles[label].id) ?? 0);
  const { outTurns, speakerNumber } = numberSpeakersByFirstAppearance(grouped, turns);

  // Apply stored names to identities recognized by the registry.
  const nameOf = new Map<string, string>();
  for (const profile of result.profiles) {
    const key = profile.identity ?? profile.id;
    if (profile.name && !nameOf.has(key)) {
      nameOf.set(key, profile.name);
    }
  }
  const profileOf: SpeakerProfileLink[] = [];
  for (const [group, number] of speakerNumber) {
    const key = identityKeys[group];
    const name = nameOf.get(key);
    if (name) {
      for (const turn of outTurns) {
        if (turn.speakerId === `speaker-${number}`) {
          turn.speakerLabel = name;
        }
      }
    }
    const behind = result.profiles.filter((p) => (p.identity ?? p.id) === key);
    // Offer rename targets only for profiles that survive this pass and reach the store.
    const storable = behind.filter((p) => !p.ephemeral);
    profileOf.push({
      speakerId: `speaker-${number}`,
      // Every profile behind this speaker, so a later rename reaches all of them.
      profileIds: storable.map((p) => p.id),
      ...(name ? { name } : {}),
      // This path has no "too short" case: the registry's own minProfileSeconds already
      // refuses those before a profile exists, so anything unstorable here is a blend.
      ...(storable.length === 0 ? { notRemembered: "mixed" as const } : {})
    });
  }
  const seconds = (performance.now() - startedAt) / 1000;
  console.debug(
    `[TranskribEST][diar] registry: ${segments.length} segments -> ${speakerNumber.size} speakers ` +
      `(${result.created} new, ${knownSpeakerProfiles.length} already known, ${nameOf.size} named) in ${seconds.toFixed(1)}s`
  );
  post({ type: "SPEAKER_PROFILE_MAP", sessionId, entries: profileOf });
  // Do not persist blended or newly orphaned profiles. Existing stored profiles survive
  // even when unused in this recording.
  const used = new Set(result.labels);
  // Rebuild new profiles from long runs after final labels are known. Stored profile
  // centroids remain frozen.
  const cleanMembers = longRunMembers(input, (index) => result.labels[index], PROFILE_MIN_RUN_SECONDS);
  const membersOf = new Map<number, number[]>();
  for (let index = 0; index < result.labels.length; index += 1) {
    if (!cleanMembers.has(index)) {
      continue;
    }
    const label = result.labels[index];
    const list = membersOf.get(label);
    if (list) {
      list.push(index);
    } else {
      membersOf.set(label, [index]);
    }
  }
  // Keep blended, thin and orphaned counts separate because they diagnose different losses.
  let blended = 0;
  let thin = 0;
  let orphaned = 0;
  const remembered: SpeakerProfile[] = [];
  result.profiles.forEach((profile, index) => {
    if (knownBefore.has(profile.id)) {
      remembered.push(profile);
      return;
    }
    if (profile.ephemeral) {
      blended += 1;
      return;
    }
    if (!used.has(index)) {
      orphaned += 1;
      return;
    }
    const print = buildProfile(input, membersOf.get(index) ?? []);
    if (!print || print.seconds < REGISTRY_MIN_PROFILE_SECONDS) {
      thin += 1;
      return;
    }
    if (print.coherence < PROFILE_MIN_COHERENCE) {
      blended += 1;
      return;
    }
    remembered.push({ ...profile, centroid: print.centroid, seconds: print.seconds });
  });
  if (blended > 0 || thin > 0 || orphaned > 0) {
    console.warn(
      `[TranskribEST][diar] registry: ${blended + thin + orphaned} speaker(s) not remembered - ` +
        `${blended} holding more than one voice (coherence below ${PROFILE_MIN_COHERENCE}), ` +
        `${thin} without ${REGISTRY_MIN_PROFILE_SECONDS}s of uninterrupted speech, ` +
        `${orphaned} created and then left with no segments`
    );
  }
  knownSpeakerProfiles = remembered;
  post({ type: "SPEAKER_PROFILES_UPDATED", sessionId, profiles: serializeProfiles(remembered) });
  post({ type: "OFFLINE_DIARIZATION_TURNS", requestId, sessionId, turns: outTurns });
  post({
    type: "DIARIZATION_DIAGNOSTICS",
    sessionId,
    diagnostics: {
      path: "rolling-registry",
      minClusterSize: HDBSCAN_MIN_CLUSTER_SIZE,
      minSamples: HDBSCAN_MIN_SAMPLES,
      segments: segments.length,
      clusters: speakerNumber.size,
      clusterMs: Math.round(performance.now() - startedAt),
      registryThreshold: REGISTRY_THRESHOLD,
      // Counted against what was actually kept. `result.created` includes the blended
      // profiles that were just discarded, and reporting those as voices this recording
      // added would describe a store that does not exist.
      registryProfilesKnown: knownBefore.size,
      registryProfilesCreated: remembered.length - knownBefore.size,
      ...(EXPORT_DIARIZATION_EMBEDDINGS ? { dump: buildDiarizationDump(segments, turns) } : {})
    }
  });
  return true;
}

// Average linkage fallback for short pools, shaped as HdbscanResult. It places every
// segment, though later blend demotion may create work for the noise fold.
function agglomerativeResult(
  segments: Array<{ embedding: Float32Array; committedSec: number }>,
  turns: Array<{ startMs: number; endMs: number; segmentIndex: number }>
): HdbscanResult {
  const labels = clusterSegmentsToGroups(segments, 0, new Set<string>(), CLUSTER_MERGE_SIM);
  console.warn(
    `[TranskribEST][diar] ${segments.length} segments is under ${HDBSCAN_MIN_POOL_SEGMENTS} - ` +
      `average linkage rather than hdbscan, which merges speakers at this size. ` +
      `${new Set(labels).size} clusters over ${turns.length} turns.`
  );
  return { labels, clusterCount: new Set(labels).size, noiseCount: 0 };
}

function emitHdbscanTurns(
  requestId: number,
  sessionId: number,
  segments: Array<{ embedding: Float32Array; committedSec: number; blended?: boolean }>,
  turns: Array<{ startMs: number; endMs: number; segmentIndex: number }>
): boolean {
  const startedAt = performance.now();
  // Long synchronous worker phases report time-throttled progress so the UI does not
  // appear stalled and update rate stays independent of pool size.
  let lastProgressAt = 0;
  const report = (phase: "pca" | "cluster", fraction: number) => {
    const now = performance.now();
    if (now - lastProgressAt < PROGRESS_INTERVAL_MS) {
      return;
    }
    lastProgressAt = now;
    post({
      type: "DIARIZATION_PROGRESS",
      requestId,
      sessionId,
      phase,
      fraction: Math.min(1, Math.max(0, fraction)),
      segments: segments.length
    });
  };
  // Project only large pools. If the projection is unreliable, decline the pass rather
  // than cluster required large input in an unstable space.
  let projection: PcaProjection | undefined;
  let pcaFitMs = 0;
  if (USE_PCA_PROJECTION && segments.length > PCA_HDBSCAN_MIN_SEGMENTS) {
    const fitStartedAt = performance.now();
    projection = projectByPca(
      segments.map((segment) => segment.embedding),
      PCA_HDBSCAN_DIMS,
      PCA_MAX_ITERATIONS,
      PCA_TOLERANCE,
      // The fit is about 5% of the pass; giving it a fifth of the bar would make the bar
      // lie about the wait ahead.
      (fraction) => report("pca", fraction * PCA_PROGRESS_SHARE)
    );
    pcaFitMs = performance.now() - fitStartedAt;
    // A requested projection that cannot be fitted must fall back rather than cluster an
    // untrusted basis.
    if (!projection) {
      console.warn(
        `[TranskribEST][diar] pca projection unusable for ${segments.length} segments - ` +
          `falling back to the online labels rather than clustering ${segments[0]?.embedding.length ?? 0} dimensions`
      );
      return false;
    }
  }
  // All downstream placement uses the same vector space as clustering.
  const vectors = projection ? projection.points : segments.map((segment) => segment.embedding);
  const clusterStartedAt = performance.now();
  const clusterFloor = projection ? PCA_PROGRESS_SHARE : 0;
  // Below HDBSCAN_MIN_POOL_SEGMENTS, use bounded agglomerative clustering because density
  // estimates become merge-prone. PCA is inactive at this size, so metrics stay aligned.
  const clusterer = chooseClusterer(segments.length);
  const result = clusterer === "linkage"
    ? agglomerativeResult(segments, turns)
    : hdbscan(
        vectors,
        HDBSCAN_MIN_CLUSTER_SIZE,
        HDBSCAN_MIN_SAMPLES,
        (fraction) => report("cluster", clusterFloor + fraction * (1 - clusterFloor)),
        {
          weights: segments.map((segment) => segment.committedSec),
          minSeconds: HDBSCAN_KEEP_SPLIT_MIN_SECONDS,
          maxSimilarity: HDBSCAN_KEEP_SPLIT_MAX_SIMILARITY
        }
      );
  const clusterMs = performance.now() - clusterStartedAt;
  // If no density cluster survives, fall back instead of turning all noise into one speaker.
  if (result.clusterCount === 0) {
    console.warn(
      `[TranskribEST][diar] hdbscan found no clusters in ${segments.length} segments - falling back to the online labels`
    );
    return false;
  }
  // Excessive noise means HDBSCAN found no reliable density structure. Check whole-pool
  // coherence for the common single-speaker case; otherwise keep HDBSCAN's conservative
  // answer. A quadratic fallback is slower and prone to severe over-segmentation.
  const noiseFraction = result.noiseCount / segments.length;
  const overNoiseGate = asksWhetherOneVoice(result, segments.length);
  let soloRescue = false;
  if (overNoiseGate) {
    const wholePool = buildProfile(
      segments.map((segment, index) => ({
        embedding: segment.embedding,
        committedSec: segment.committedSec,
        startMs: firstStartOf(segments.length, turns)[index] ?? index
      })),
      segments.map((_, index) => index)
    );
    soloRescue = wholePool !== undefined && wholePool.coherence >= PROFILE_MIN_COHERENCE;
    console.warn(
      `[TranskribEST][diar] hdbscan left ${(noiseFraction * 100).toFixed(0)}% of ${segments.length} segments unplaced ` +
        `(over ${(HDBSCAN_MAX_NOISE_FRACTION * 100).toFixed(0)}%) - it found ${result.clusterCount} speakers but had no density to read. ` +
        `Whole-pool coherence ${(wholePool?.coherence ?? 0).toFixed(3)} against ${PROFILE_MIN_COHERENCE}: ` +
        (soloRescue ? "one voice, so one speaker." : "more than one voice - keeping hdbscan's answer.")
    );
  }
  // One voice means one cluster, and nothing below has anything left to do: there is no
  // noise to fold and no blend that could be its own speaker.
  const clustered = soloRescue ? new Array<number>(segments.length).fill(0) : [...result.labels];

  // Fold noise only into a sufficiently similar cluster; remaining noise becomes an
  // unidentified speaker. Demote blends before folding.
  const folded = demoteBlendsAndFold({
    labels: clustered,
    vectors,
    committedSec: segments.map((segment) => segment.committedSec),
    blended: segments.map((segment) => segment.blended === true),
    noiseCount: result.noiseCount,
    soloRescue
  });
  const blendsDemoted = folded.blendsDemoted;
  const foldedIn = folded.foldedIn;
  const leftUnplaced = folded.leftUnplaced;

  const { outTurns, speakerNumber } = numberSpeakersByFirstAppearance(folded.labels, turns);

  // Apply cross-recording identity matching on the ordinary final path as well.
  const voices = applyStoredIdentities(
    sessionId,
    segments,
    folded.labels,
    speakerNumber,
    outTurns,
    firstStartOf(segments.length, turns)
  );

  console.debug(
    `[TranskribEST][diar] hdbscan: ${segments.length} segments -> ${result.clusterCount} speakers ` +
      `(${foldedIn} of ${result.noiseCount + blendsDemoted} unplaced folded in, ${leftUnplaced} left unidentified, ` +
      `${blendsDemoted} of them blends) in ` +
      `${((performance.now() - startedAt) / 1000).toFixed(1)}s` +
      (projection
        ? ` [pca ${projection.dims}d, ${projection.iterations} iterations, fit ${(pcaFitMs / 1000).toFixed(1)}s]`
        : "")
  );
  post({ type: "OFFLINE_DIARIZATION_TURNS", requestId, sessionId, turns: outTurns });
  post({
    type: "DIARIZATION_DIAGNOSTICS",
    sessionId,
    diagnostics: {
      path: clusteringPath({ clusterer, soloRescue, projected: projection !== undefined }),
      minClusterSize: HDBSCAN_MIN_CLUSTER_SIZE,
      minSamples: HDBSCAN_MIN_SAMPLES,
      // What HDBSCAN left unplaced, whether or not its answer was kept. On the fallback
      // path this is the reason the answer was thrown away, so it matters more, not less.
      noise: result.noiseCount,
      // How many pooled segments were overlapped speech rather than one voice. Reported
      // even at zero on this path: "no blends in this recording" is the answer that says
      // the material was clean, and an absent field would read as "not measured".
      ...(soloRescue ? {} : { blendsDemoted }),
      // The density gate fired: HDBSCAN's answer was not trusted. `soloRescue` says which
      // way the coherence test then went - a pool called one voice, or hdbscan's clusters
      // kept because it holds more than one. Absent when the gate never fired at all.
      ...(overNoiseGate ? { noiseGateFired: result.clusterCount } : {}),
      // Splits excess-of-mass would have merged and the guard kept apart. Zero on almost
      // every recording; when it is not, this is the first thing to check if a speaker who
      // should be one has become two.
      ...(result.splitsKept !== undefined ? { splitsKept: result.splitsKept } : {}),
      segments: segments.length,
      clusters: speakerNumber.size,
      clusterMs: Math.round(clusterMs),
      registryProfilesKnown: voices.known,
      registryProfilesCreated: voices.created,
      ...(projection
        ? {
            pcaDims: projection.dims,
            pcaFitMs: Math.round(pcaFitMs),
            pcaIterations: projection.iterations,
            pcaSubspaceDelta: projection.subspaceDelta
          }
        : {}),
      // No cannotLinkPairs here on purpose. HDBSCAN is not given the constraints, and
      // a count next to a result it did not shape would read as if it had.
      ...(EXPORT_DIARIZATION_EMBEDDINGS ? { dump: buildDiarizationDump(segments, turns) } : {})
    }
  });
  return true;
}

// Cluster the pooled turn embeddings globally (K-constrained, same agglomerative
// merge as the online re-cluster) and emit time-ordered speaker turns. The offscreen
// maps these onto transcript lines by time overlap.
function finalizeOfflineDiarization(requestId: number, sessionId: number, globalCluster: boolean, phantomMerge: boolean, final: boolean) {
  const segments = diarizationSegments;
  const turns = diarizationTurns;
  if (segments.length === 0 || turns.length === 0) {
    // Nothing pooled: either the segmentation model never loaded or it found no
    // speech. Either way the whole transcript falls back to the online guess.
    console.warn(
      `[TranskribEST][diar] nothing to cluster - ${segments.length} pooled segments, ${turns.length} turns` +
        (models.segmentationRequested ? "" : " (segmentation model was never requested)")
    );
    post({ type: "OFFLINE_DIARIZATION_TURNS", requestId, sessionId, turns: [] });
    return;
  }

  // HDBSCAN is the default final pass because it is less order-sensitive than linkage.
  // A pinned speaker count uses k-means because HDBSCAN derives the count from density.
  if (final && targetSpeakerCount <= 0 && segments.length <= HDBSCAN_MAX_SEGMENTS) {
    if (emitHdbscanTurns(requestId, sessionId, segments, turns)) {
      return;
    }
  }
  // Past the cap HDBSCAN cannot see the pool whole. The registry can: it only ever clusters
  // a three-minute buffer, so length stops mattering, and on eleven pools it lands on the
  // full pass rather than below it.
  if (final && targetSpeakerCount <= 0 && segments.length > HDBSCAN_MAX_SEGMENTS && USE_REGISTRY_ABOVE_CAP) {
    if (emitRegistryTurns(requestId, sessionId, segments, turns)) {
      return;
    }
  }

  // Rolling and fallback path. A pinned count selects k-means only for final visible output.
  const pinnedKmeans = final && targetSpeakerCount > 0 && USE_KMEANS_WHEN_PINNED && segments.length > 1;
  // Whole-pool linkage is too costly for a final auto pass; this branch is rolling-only.
  const wholePoolLinkage = !final && globalCluster && USE_AVERAGE_LINKAGE;

  let mergeSim = CLUSTER_MERGE_SIM;
  // Kept for the export. Two runs of the same audio can land on different bars, and
  // the console line below does not survive a release build.
  let derivedBar: { value: number; depth: number; clamped: boolean } | undefined;
  if (wholePoolLinkage && segments.length >= 20) {
    // The histogram describes embedding separability independent of clusterer. The
    // derived merge bar is path-specific and is only used for linkage.
    //
    // Reachable on rolling passes only - see the note on samplePairSimilarities() for why
    // the Stop pass no longer prints one.
    const sims = samplePairSimilarities(segments);
    logPairwiseSimilarities(segments, sims);
    const derived = USE_AVERAGE_LINKAGE && DERIVE_MERGE_SIM ? deriveMergeThreshold(sims) : undefined;
    if (!USE_AVERAGE_LINKAGE) {
      // The path log below says why; nothing to add about a bar that is not in play.
    } else if (!DERIVE_MERGE_SIM) {
      console.debug(
        `[TranskribEST][diar] merge bar pinned to the constant ${CLUSTER_MERGE_SIM} (DERIVE_MERGE_SIM off, isolation run)`
      );
    } else if (derived) {
      mergeSim = derived.value;
      derivedBar = derived;
      console.debug(
        `[TranskribEST][diar] merge bar ${mergeSim.toFixed(2)} derived from this run` +
          ` (otsu, valley depth ${derived.depth.toFixed(2)}${derived.clamped ? ", clamped" : ""}), constant is ${CLUSTER_MERGE_SIM}`
      );
    } else {
      console.debug(
        `[TranskribEST][diar] merge bar stays at the constant ${CLUSTER_MERGE_SIM}: pairwise distribution is not separable enough to read`
      );
    }
  }
  const cannotLink = USE_CANNOT_LINK ? diarizationCannotLink : new Set<string>();
  if (wholePoolLinkage && !USE_CANNOT_LINK) {
    console.debug(
      `[TranskribEST][diar] cannot-link disabled (USE_CANNOT_LINK off, isolation run), ${diarizationCannotLink.size} pairs ignored`
    );
  }
  if (globalCluster && !USE_AVERAGE_LINKAGE) {
    console.debug(
      `[TranskribEST][diar] pass on the REGISTRY path (USE_AVERAGE_LINKAGE off, isolation run) - no linkage, no cannot-link, derived bar unused`
    );
  }
  // If no final clusterer applies, preserve the online labels already shown to the user.
  const rawGroupOf = pinnedKmeans
    ? clusterByKmeans(segments, targetSpeakerCount, cannotLink)
    : wholePoolLinkage
      ? clusterSegmentsToGroups(segments, targetSpeakerCount, cannotLink, mergeSim)
      : groupDiartAssignments(segments, phantomMerge && targetSpeakerCount === 0, cannotLink);
  if (pinnedKmeans) {
    console.debug(
      `[TranskribEST][diar] pinned to ${targetSpeakerCount} speaker(s): k-means over ${segments.length} segments, ` +
        `${cannotLink.size} cannot-link pair(s) honoured`
    );
  }
  const groupOf = final ? cleanupFinalAssignments(rawGroupOf, segments, cannotLink) : rawGroupOf;

  // Number speakers by first appearance in time (each group's earliest turn).
  const firstSeen = new Map<number, number>();
  for (const turn of turns) {
    const group = groupOf[turn.segmentIndex];
    const current = firstSeen.get(group);
    if (current === undefined || turn.startMs < current) {
      firstSeen.set(group, turn.startMs);
    }
  }
  const order = [...firstSeen.entries()].sort((a, b) => a[1] - b[1]).map((entry) => entry[0]);
  const speakerNumber = new Map<number, number>(order.map((group, index) => [group, index + 1]));

  const outTurns = turns
    .map((turn) => {
      const number = speakerNumber.get(groupOf[turn.segmentIndex]) ?? 1;
      return { startMs: turn.startMs, endMs: turn.endMs, speakerId: `speaker-${number}`, speakerLabel: `Kõneleja ${number}` };
    })
    .sort((a, b) => a.startMs - b.startMs);

  const voices = final
    ? applyStoredIdentities(sessionId, segments, groupOf, speakerNumber, outTurns, firstStartOf(segments.length, turns))
    : { known: 0, created: 0 };
  if (!final) {
    applyRollingNames(segments, groupOf, speakerNumber, outTurns);
  }

  post({ type: "OFFLINE_DIARIZATION_TURNS", requestId, sessionId, turns: outTurns });

  // Only the final pass: a rolling pass describes labels that are about to be
  // replaced, and the export should carry the decisions the transcript actually has.
  if (final) {
    post({
      type: "DIARIZATION_DIAGNOSTICS",
      sessionId,
      diagnostics: {
        // Only ever "kmeans-pinned" or "registry" here: this post is behind `final`, and
        // `wholePoolLinkage` is rolling-only, so "linkage" never reaches an export. Both it
        // and "checkpoint" stay in the union - the first for isolation runs, the second
        // because exports written before 2026-08-25 carry it.
        path: pinnedKmeans ? "kmeans-pinned" : "registry",
        registryProfilesKnown: voices.known,
        registryProfilesCreated: voices.created,
        // The merge bar goes out only when it decided something, which on a final pass is
        // never - it belongs to rolling linkage. An exported field that always reads 0.6
        // invites being taken for the bar that produced these labels.
        ...(derivedBar
          ? {
              mergeSim: Number(mergeSim.toFixed(3)),
              mergeSimSource: "derived" as const,
              valleyDepth: Number(derivedBar.depth.toFixed(3)),
              clamped: derivedBar.clamped
            }
          : {}),
        ...(EXPORT_DIARIZATION_EMBEDDINGS ? { dump: buildDiarizationDump(segments, turns) } : {}),
        segments: segments.length,
        clusters: speakerNumber.size,
        cannotLinkPairs: cannotLink.size
      }
    });
  }
}

// ECAPA gains nothing from more than MAX_AUDIO_SECONDS and costs linearly in it.
function clipSpeechTail(speech: Float32Array): Float32Array {
  const maxSamples = Math.floor(TARGET_SAMPLE_RATE * MAX_AUDIO_SECONDS);
  return speech.length > maxSamples ? speech.slice(speech.length - maxSamples) : speech;
}

function postSpeakerResult(
  type: "PROBE_SPEAKER" | "ATTRIBUTE_SEGMENT",
  requestId: number,
  sessionId: number,
  speaker: Required<Pick<SpeakerInfo, "speakerId" | "speakerLabel">>,
  previousSpeaker: SpeakerInfo,
  speakerChanged: boolean,
  confidence: number
) {
  post({
    type: type === "PROBE_SPEAKER" ? "SPEAKER_PROBED" : "SPEAKER_ATTRIBUTED",
    requestId,
    sessionId,
    speakerId: speaker.speakerId,
    speakerLabel: speaker.speakerLabel,
    speakerConfidence: confidence,
    previousSpeaker,
    speakerChanged
  });
}

function resetContext() {
  onlineTracker.reset();
  sessionEmbeddings = [];
  embeddinglessSeqs = [];
  diarizationSegments = [];
  diarizationTurns = [];
  diarizationCannotLink = new Set();
  diartSpeakers = [];
  bestSimSamples = [];
}

// Legacy fallback when offline diarization returns no assignments. Globally re-clusters
// online ECAPA embeddings and returns one speaker per line sequence. It lacks the final
// path's segmentation and constraints, but is preferable to retaining provisional labels.
function finalizeDiarization(requestId: number, sessionId: number) {
  const assignments =
    sessionId === activeSessionId
      ? clusterLegacyEmbeddings(sessionEmbeddings, targetSpeakerCount, embeddinglessSeqs)
      : [];
  post({ type: "DIARIZATION_FINALIZED", requestId, sessionId, assignments });
}

function post(message: SpeakerEvent) {
  self.postMessage(message);
}

// When each segment was first heard. Needed because a voice print is built from
// uninterrupted runs of speech (see speaker/profiles.ts), and "uninterrupted" is a
// statement about time that the embedding pool alone does not carry.
function firstStartOf(count: number, turns: Array<{ startMs: number; segmentIndex: number }>): number[] {
  const startMs = new Array<number>(count).fill(Number.POSITIVE_INFINITY);
  for (const turn of turns) {
    if (turn.segmentIndex < count && turn.startMs < startMs[turn.segmentIndex]) {
      startMs[turn.segmentIndex] = turn.startMs;
    }
  }
  for (let index = 0; index < count; index += 1) {
    if (!Number.isFinite(startMs[index])) {
      startMs[index] = index;
    }
  }
  return startMs;
}
