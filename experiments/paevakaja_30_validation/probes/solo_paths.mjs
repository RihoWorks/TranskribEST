// The question the corpus could not answer: on a pool that is mostly ONE voice, what does
// each Stop-time path say?
//
// The whole noise fallback exists for this case - a single speaker gives a density
// clusterer no gap to find, so HDBSCAN carves the blob up and calls the rest noise. Average
// linkage over the whole pool was the answer, and it is the answer that cannot be computed
// on a long recording without going past the offscreen's stall watchdog.
//
// Every substitute failed: 30 annotated episodes are all multi-speaker, and a synthetic
// solo pool built from one annotated person's segments is too small to chunk and too varied
// to be one voice - studio speech, phone inserts and different rooms all under one name.
//
// This runs on a real one: a lecture on a laptop microphone where one person holds 86% of
// the lines, 6221 segments, six checkpoints' worth.
//
//   node solo_paths.mjs [pool.json]
import { readFileSync, writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { pathToFileURL, fileURLToPath } from "node:url";
import * as esbuild from "esbuild";

const ROOT = fileURLToPath(new URL("../../../", import.meta.url)).replace(/\\/g, "/").replace(/\/$/, "");
const SRC = `${ROOT}/src/workers/speaker`;
const POOL =
  process.argv[2] ?? `${ROOT}/experiments/paevakaja_30_validation/out/pools/lecture-solo-laptop.json`;

const scratch = mkdtempSync(path.join(tmpdir(), "solo-"));
const entry = path.join(scratch, "e.ts");
writeFileSync(
  entry,
  [
    `export { hdbscan } from "${SRC}/hdbscan.ts";`,
    `export { clusterSegmentsToGroups } from "${SRC}/clustering.ts";`,
    `export { foldNoiseIntoClusters } from "${SRC}/noise-fold.ts";`,
    `export { buildProfile } from "${SRC}/profiles.ts";`,
    `export { samplePairSimilarities, deriveMergeThreshold } from "${SRC}/merge-threshold.ts";`,
    `export * as constants from "${SRC}/constants.ts";`
  ].join("\n")
);
const outfile = path.join(scratch, "b.mjs");
await esbuild.build({ entryPoints: [entry], bundle: true, format: "esm", outfile, logLevel: "silent" });
globalThis.self ??= { location: { href: "file:///worker.js" } };
const { hdbscan, clusterSegmentsToGroups, foldNoiseIntoClusters, buildProfile, samplePairSimilarities, deriveMergeThreshold, constants } =
  await import(pathToFileURL(outfile).href);

const data = JSON.parse(readFileSync(POOL, "utf8"));
const dump = (data.diagnostics.speakers ?? data.diagnostics.diarization).dump;
const raw = Buffer.from(dump.embeddings, "base64");
const flat = new Float32Array(raw.buffer, raw.byteOffset, dump.count * dump.dim);
const firstStart = new Map();
for (const turn of dump.turns) if (!firstStart.has(turn.segmentIndex)) firstStart.set(turn.segmentIndex, turn.startMs);
const segments = Array.from({ length: dump.count }, (_, i) => ({
  embedding: flat.subarray(i * dump.dim, (i + 1) * dump.dim),
  committedSec: dump.weights?.[i] ?? 0.5,
  startMs: firstStart.get(i) ?? i * 500
}));
const count = (labels) => new Set(labels.filter((l) => l >= 0)).size;
const timed = (name, run) => {
  const t = Date.now();
  const value = run();
  return { name, value, seconds: (Date.now() - t) / 1000 };
};

console.log(`${segments.length} segments from ${path.basename(POOL)}\n`);

const results = [];

results.push(
  timed("hdbscan + fold", () => {
    const vectors = segments.map((s) => s.embedding);
    const result = hdbscan(vectors, constants.HDBSCAN_MIN_CLUSTER_SIZE, constants.HDBSCAN_MIN_SAMPLES);
    const labels = [...result.labels];
    if (result.noiseCount > 0) {
      const fold = foldNoiseIntoClusters(labels, vectors, segments.map((s) => s.committedSec));
      labels.splice(0, labels.length, ...fold.labels);
    }
    console.log(`  (hdbscan alone: ${result.clusterCount} clusters, ${((result.noiseCount / segments.length) * 100).toFixed(0)}% noise)`);
    return count(labels);
  })
);

// The cheap test the whole argument turns on: is this pool one voice? Linear, and it reuses
// the measure the store already trusts for "does this cluster hold one person".
results.push(
  timed("whole-pool coherence", () => {
    const print = buildProfile(
      segments.map((s) => ({ embedding: s.embedding, committedSec: s.committedSec, startMs: s.startMs })),
      segments.map((_, i) => i)
    );
    console.log(
      `  (coherence ${print ? print.coherence.toFixed(3) : "n/a"} against PROFILE_MIN_COHERENCE ${constants.PROFILE_MIN_COHERENCE})`
    );
    return print && print.coherence >= constants.PROFILE_MIN_COHERENCE ? 1 : 0;
  })
);

// The checkpoint path, both bars.
function checkpointGroups(useDerived) {
  // Was constants.CHECKPOINT_SEGMENTS until checkpoint clustering was removed on
  // 2026-08-25. Kept literal so this probe still replays the path it measured.
  const size = 1000;
  const units = [];
  const chunks = [];
  for (let start = 0; start < segments.length; start += size) {
    const slice = segments.slice(start, Math.min(start + size, segments.length));
    const derived =
      constants.DERIVE_MERGE_SIM && slice.length >= 20 ? deriveMergeThreshold(samplePairSimilarities(slice)) : undefined;
    const bar = useDerived && derived ? derived.value : constants.CLUSTER_MERGE_SIM;
    const groupOf = clusterSegmentsToGroups(slice, 0, new Set(), bar);
    chunks.push({ start, groupOf, index: chunks.length });
    const sums = new Map();
    for (let i = 0; i < slice.length; i += 1) {
      const key = groupOf[i];
      const acc = sums.get(key) ?? { sum: new Float32Array(slice[i].embedding.length), weight: 0 };
      const w = Math.max(slice[i].committedSec, 0.1);
      for (let d = 0; d < acc.sum.length; d += 1) acc.sum[d] += slice[i].embedding[d] * w;
      acc.weight += w;
      sums.set(key, acc);
    }
    for (const [local, acc] of [...sums].sort((a, b) => a[0] - b[0])) {
      const norm = Math.hypot(...acc.sum) || 1;
      units.push({ embedding: acc.sum.map((v) => v / norm), committedSec: acc.weight, startMs: units.length * 1000, chunk: chunks.length - 1, local });
    }
  }
  const derivedJoin =
    constants.DERIVE_MERGE_SIM && units.length >= 20 ? deriveMergeThreshold(samplePairSimilarities(units)) : undefined;
  const joinBar = useDerived && derivedJoin ? derivedJoin.value : constants.CLUSTER_MERGE_SIM;
  const unitGroup = clusterSegmentsToGroups(units, 0, new Set(), joinBar);
  console.log(`  (${chunks.length} chunks, ${units.length} centroids, join bar ${joinBar.toFixed(2)})`);
  return new Set(unitGroup).size;
}
results.push(timed("checkpoints, derived bar", () => checkpointGroups(true)));
results.push(timed("checkpoints, constant bar", () => checkpointGroups(false)));

// The current fallback. Slow on purpose - the number is the point.
results.push(
  timed("whole-pool linkage (current fallback)", () =>
    count(clusterSegmentsToGroups(segments, 0, new Set(), constants.CLUSTER_MERGE_SIM))
  )
);

console.log("\n  path                                    speakers    time");
for (const r of results) {
  console.log(`  ${r.name.padEnd(38)}  ${String(r.value).padStart(8)}  ${r.seconds.toFixed(1).padStart(6)}s`);
}
console.log("\n  Truth is roughly 1: one person holds 86% of the lines.");
