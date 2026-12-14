// What does deleting the checkpoint path cost?
//
// After a pinned count moved to k-means (2026-08-25), nothing normal reads checkpoints any
// more. Rolling passes cannot - `globalCluster` means "no rows locked", true only for the
// first ~30 seconds, and the first checkpoint is sealed at 1000 segments. The Stop pass
// takes HDBSCAN. Over the cap, USE_REGISTRY_ABOVE_CAP gives the registry first refusal. What
// is left is one corner: unpinned, HDBSCAN gave up, and the registry did not save it either.
//
// Meanwhile every capture seals a checkpoint every CHECKPOINT_SEGMENTS, ~0.2 s each, and on
// a normal recording every one of them is thrown away unread. The original justification -
// chunk-then-rejoin beat whole-pool linkage, 15.7% against 19.2% DER - was measured when
// LINKAGE was the Stop path. It is not.
//
// So: if the checkpoint path went away, that corner would fall through to the online DIART
// labels, which is what `groupByCheckpoints() ?? groupDiartAssignments()` already says. This
// prices that fall. The pools do not carry the online labels (the dump has no onlineSpeaker
// field), so the registry is replayed over the pooled segments in time order instead - the
// same code that produces those labels during capture, given the same segments in the same
// order. Close, and not identical: it does not see the ROLLING_DIARIZATION cadence.
//
// HDBSCAN is here as the reference, not as a candidate. It is what actually runs, and it
// says how much of the gap is the corner and how much is the corpus.
//
//   node checkpoint_removal.mjs
import { readFileSync, readdirSync, writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { pathToFileURL, fileURLToPath } from "node:url";
import * as esbuild from "esbuild";

const ROOT = fileURLToPath(new URL("../../../", import.meta.url)).replace(/\\/g, "/").replace(/\/$/, "");
const SRC = `${ROOT}/src/workers/speaker`;
const HERE = `${ROOT}/experiments/paevakaja_30_validation`;

const scratch = mkdtempSync(path.join(tmpdir(), "cpr-"));
const entry = path.join(scratch, "e.ts");
writeFileSync(
  entry,
  [
    `export { hdbscan } from "${SRC}/hdbscan.ts";`,
    `export { clusterSegmentsToGroups } from "${SRC}/clustering.ts";`,
    `export { foldNoiseIntoClusters } from "${SRC}/noise-fold.ts";`,
    `export { assignByRegistry } from "${SRC}/registry.ts";`,
    `export { samplePairSimilarities, deriveMergeThreshold } from "${SRC}/merge-threshold.ts";`,
    `export * as constants from "${SRC}/constants.ts";`
  ].join("\n")
);
const outfile = path.join(scratch, "b.mjs");
await esbuild.build({ entryPoints: [entry], bundle: true, format: "esm", outfile, logLevel: "silent" });
globalThis.self ??= { location: { href: "file:///worker.js" } };
const {
  hdbscan,
  clusterSegmentsToGroups,
  foldNoiseIntoClusters,
  assignByRegistry,
  samplePairSimilarities,
  deriveMergeThreshold,
  constants
} = await import(pathToFileURL(outfile).href);

const key = (a, b) => (a < b ? `${a}:${b}` : `${b}:${a}`);

function derivedBar(items) {
  if (!constants.DERIVE_MERGE_SIM || items.length < 20) {
    return constants.CLUSTER_MERGE_SIM;
  }
  const derived = deriveMergeThreshold(samplePairSimilarities(items));
  return derived ? derived.value : constants.CLUSTER_MERGE_SIM;
}

// ------------------------------------------------------------------ arms

// groupByCheckpoints() with no pinned count: chunk, cluster, join the chunk centroids.
function checkpointGroups(segments, cannotLink) {
  // Was constants.CHECKPOINT_SEGMENTS until checkpoint clustering was removed on
  // 2026-08-25. Kept literal so this probe still replays the path it measured.
  const size = 1000;
  const units = [];
  const owner = [];
  const localOf = new Array(segments.length).fill(0);
  const chunks = [];
  for (let start = 0; start < segments.length; start += size) {
    const end = Math.min(start + size, segments.length);
    const slice = segments.slice(start, end);
    const local = new Set();
    for (const pair of cannotLink) {
      const [a, b] = pair.split(":").map(Number);
      if (a >= start && b >= start && a < end && b < end) local.add(key(a - start, b - start));
    }
    const groupOf = clusterSegmentsToGroups(slice, 0, local, derivedBar(slice));
    chunks.push({ start, groupOf });
    const sums = new Map();
    for (let i = 0; i < slice.length; i += 1) {
      localOf[start + i] = groupOf[i];
      const group = groupOf[i];
      const entryFor = sums.get(group) ?? { sum: new Float32Array(slice[i].embedding.length), weight: 0 };
      const w = Math.max(slice[i].committedSec, 0.1);
      for (let d = 0; d < entryFor.sum.length; d += 1) entryFor.sum[d] += slice[i].embedding[d] * w;
      entryFor.weight += w;
      sums.set(group, entryFor);
    }
    for (const [group, { sum, weight }] of [...sums].sort((a, b) => a[0] - b[0])) {
      const norm = Math.hypot(...sum) || 1;
      units.push({ embedding: sum.map((v) => v / norm), committedSec: weight, startMs: units.length * 1000 });
      owner.push({ chunk: chunks.length - 1, local: group });
    }
  }
  if (chunks.length === 1) {
    return localOf;
  }
  const index = new Map(owner.map((o, i) => [`${o.chunk}:${o.local}`, i]));
  const unitCannotLink = new Set();
  for (let c = 0; c < chunks.length; c += 1) {
    const chunk = chunks[c];
    for (const pair of cannotLink) {
      const [a, b] = pair.split(":").map(Number);
      const inA = a >= chunk.start && a < chunk.start + chunk.groupOf.length;
      const inB = b >= chunk.start && b < chunk.start + chunk.groupOf.length;
      if (!inA || !inB) continue;
      const ua = index.get(`${c}:${chunk.groupOf[a - chunk.start]}`);
      const ub = index.get(`${c}:${chunk.groupOf[b - chunk.start]}`);
      if (ua !== undefined && ub !== undefined && ua !== ub) unitCannotLink.add(key(ua, ub));
    }
  }
  const unitGroup = clusterSegmentsToGroups(units, 0, unitCannotLink, derivedBar(units));
  const out = new Array(segments.length).fill(0);
  for (let c = 0; c < chunks.length; c += 1) {
    const chunk = chunks[c];
    for (let i = 0; i < chunk.groupOf.length; i += 1) {
      out[chunk.start + i] = unitGroup[index.get(`${c}:${chunk.groupOf[i]}`) ?? 0];
    }
  }
  return out;
}

function hdbscanGroups(segments) {
  const vectors = segments.map((s) => s.embedding);
  const result = hdbscan(vectors, constants.HDBSCAN_MIN_CLUSTER_SIZE, constants.HDBSCAN_MIN_SAMPLES);
  const labels = [...result.labels];
  if (result.noiseCount > 0) {
    const fold = foldNoiseIntoClusters(labels, vectors, segments.map((s) => s.committedSec));
    labels.splice(0, labels.length, ...fold.labels);
  }
  return labels;
}

const registryOptions = {
  threshold: constants.REGISTRY_THRESHOLD,
  bufferMs: constants.REGISTRY_BUFFER_MS,
  clusterEveryMs: constants.REGISTRY_CLUSTER_EVERY_MS,
  minClusterSize: constants.HDBSCAN_MIN_CLUSTER_SIZE,
  minSamples: constants.HDBSCAN_MIN_SAMPLES,
  minProfileSeconds: constants.REGISTRY_MIN_PROFILE_SECONDS,
  now: 0
};

// ------------------------------------------------------------------ data

const rows = readFileSync(`${HERE}/reference/blind_validation_30_annotation_blocks.csv`, "utf8")
  .replace(/^﻿/, "")
  .split(/\r?\n/)
  .filter(Boolean)
  .map((line) => line.split(";"));
const head = rows[0];
const col = (name) => head.indexOf(name);
const truthByShow = new Map();
for (const row of rows.slice(1)) {
  const who = (row[col("reference_person")] || "").trim();
  if (!who || ["ignore", "unknown"].includes(who.toLowerCase())) continue;
  const list = truthByShow.get(row[col("show_id")]) ?? [];
  list.push({ start: Number(row[col("start_seconds")]) * 1000, end: Number(row[col("end_seconds")]) * 1000, who });
  truthByShow.set(row[col("show_id")], list);
}

const dir = `${HERE}/out/.pools_offline`;
const pools = [];
for (const file of readdirSync(dir).filter((f) => f.endsWith(".json"))) {
  const show = file.replace(/\.json$/, "");
  const truth = truthByShow.get(show);
  if (!truth) continue;
  const data = JSON.parse(readFileSync(path.join(dir, file), "utf8"));
  const dump = data.diagnostics.speakers.dump;
  const raw = Buffer.from(dump.embeddings, "base64");
  const flat = new Float32Array(raw.buffer, raw.byteOffset, dump.count * dump.dim);
  const spans = new Map();
  for (const turn of dump.turns) {
    const list = spans.get(turn.segmentIndex) ?? [];
    list.push(turn);
    spans.set(turn.segmentIndex, list);
  }
  const segments = Array.from({ length: dump.count }, (_, i) => ({
    embedding: flat.subarray(i * dump.dim, (i + 1) * dump.dim),
    committedSec: dump.weights?.[i] ?? 0.5,
    startMs: spans.get(i)?.[0]?.startMs ?? i * 500
  }));
  const owner = segments.map((_, i) => {
    const seconds = new Map();
    for (const turn of spans.get(i) ?? []) {
      for (const block of truth) {
        const overlap = Math.min(turn.endMs, block.end) - Math.max(turn.startMs, block.start);
        if (overlap > 0) seconds.set(block.who, (seconds.get(block.who) ?? 0) + overlap);
      }
    }
    let who;
    let most = 0;
    for (const [person, ms] of seconds) {
      if (ms > most) {
        most = ms;
        who = person;
      }
    }
    return who;
  });
  pools.push({ show, segments, owner, cannotLink: new Set(dump.cannotLink ?? []) });
}

function score(labels, owner) {
  const perCluster = new Map();
  const perPerson = new Map();
  let covered = 0;
  labels.forEach((label, i) => {
    if (label < 0 || owner[i] === undefined) return;
    covered += 1;
    const inner = perCluster.get(label) ?? new Map();
    inner.set(owner[i], (inner.get(owner[i]) ?? 0) + 1);
    perCluster.set(label, inner);
    const back = perPerson.get(owner[i]) ?? new Map();
    back.set(label, (back.get(label) ?? 0) + 1);
    perPerson.set(owner[i], back);
  });
  let pure = 0;
  for (const inner of perCluster.values()) pure += Math.max(...inner.values());
  let held = 0;
  for (const back of perPerson.values()) held += Math.max(...back.values());
  return {
    purity: covered > 0 ? pure / covered : 1,
    coverage: covered > 0 ? held / covered : 1,
    clusters: new Set(labels.filter((l) => l >= 0)).size
  };
}

// ------------------------------------------------------------------ the comparison

const ARMS = ["hdbscan", "checkpoint", "registry"];
console.log(`${pools.length} pools, no pinned count - the case the checkpoint path still serves\n`);
console.log("  pool                           truth   " + ARMS.map((a) => `${a} f/pur/cov`.padEnd(22)).join(""));

const totals = new Map(ARMS.map((a) => [a, { purity: 0, coverage: 0, off: 0, seconds: 0 }]));
let counted = 0;
for (const pool of pools) {
  const people = new Set(pool.owner.filter(Boolean)).size;
  const results = new Map();
  for (const arm of ARMS) {
    const startedAt = performance.now();
    const labels =
      arm === "hdbscan"
        ? hdbscanGroups(pool.segments)
        : arm === "checkpoint"
          ? checkpointGroups(pool.segments, pool.cannotLink)
          : assignByRegistry(pool.segments, [], registryOptions).labels;
    const seconds = (performance.now() - startedAt) / 1000;
    const result = score(labels, pool.owner);
    results.set(arm, result);
    const t = totals.get(arm);
    t.purity += result.purity;
    t.coverage += result.coverage;
    t.off += Math.abs(result.clusters - people);
    t.seconds += seconds;
  }
  counted += 1;
  console.log(
    `  ${pool.show.slice(0, 28).padEnd(28)}  ${String(people).padStart(5)}   ` +
      ARMS.map((a) => {
        const r = results.get(a);
        return `${String(r.clusters).padStart(3)}/${(r.purity * 100).toFixed(0).padStart(3)}/${(r.coverage * 100)
          .toFixed(0)
          .padStart(3)}`.padEnd(22);
      }).join("")
  );
}

console.log(`\n  means over ${counted} pools\n`);
console.log("  arm          |found - truth|   purity   coverage   seconds/pool");
for (const arm of ARMS) {
  const t = totals.get(arm);
  console.log(
    `  ${arm.padEnd(12)} ${(t.off / counted).toFixed(1).padStart(15)}   ` +
      `${((t.purity / counted) * 100).toFixed(1).padStart(6)}%   ` +
      `${((t.coverage / counted) * 100).toFixed(1).padStart(7)}%   ` +
      `${(t.seconds / counted).toFixed(1).padStart(12)}`
  );
}
