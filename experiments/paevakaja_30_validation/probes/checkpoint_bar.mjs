// Could the checkpoint path be the noise fallback, if its bar were the constant one?
//
// The Stop pass rescues a pool HDBSCAN cannot read by re-clustering the WHOLE pool with
// average linkage. That is n(n-1)/2 cosines and two n x n arrays: at 5704 segments it went
// past the offscreen's stall watchdog and the pass was abandoned. The checkpoint path has
// no such ceiling - it clusters chunks of at most CHECKPOINT_SEGMENTS and then joins their
// centroids - and it is already computed during every capture and thrown away.
//
// It was tried for this and rejected, for a stated reason: it derives its bar from the
// chunk, and on a single voice Otsu finds a valley anyway, the bar goes to its 0.85 ceiling
// and the speaker is split again. That is an argument against the DERIVED BAR, not against
// chunking. So: the same path, both bars, against the annotation.
//
// The solo case matters most and no solo pool exists here, so one is built per episode from
// the most-talkative annotated person's own segments. Real embeddings, one true speaker.
import { readFileSync, readdirSync, writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { pathToFileURL, fileURLToPath } from "node:url";
import * as esbuild from "esbuild";

const ROOT = fileURLToPath(new URL("../../../", import.meta.url)).replace(/\\/g, "/").replace(/\/$/, "");
const SRC = `${ROOT}/src/workers/speaker`;
const HERE = `${ROOT}/experiments/paevakaja_30_validation`;

const scratch = mkdtempSync(path.join(tmpdir(), "cpb-"));
const entry = path.join(scratch, "e.ts");
writeFileSync(
  entry,
  [
    `export { hdbscan } from "${SRC}/hdbscan.ts";`,
    `export { clusterSegmentsToGroups } from "${SRC}/clustering.ts";`,
    `export { foldNoiseIntoClusters } from "${SRC}/noise-fold.ts";`,
    `export { samplePairSimilarities, deriveMergeThreshold } from "${SRC}/merge-threshold.ts";`,
    `export * as constants from "${SRC}/constants.ts";`
  ].join("\n")
);
const outfile = path.join(scratch, "b.mjs");
await esbuild.build({ entryPoints: [entry], bundle: true, format: "esm", outfile, logLevel: "silent" });
globalThis.self ??= { location: { href: "file:///worker.js" } };
const { hdbscan, clusterSegmentsToGroups, foldNoiseIntoClusters, samplePairSimilarities, deriveMergeThreshold, constants } =
  await import(pathToFileURL(outfile).href);

// mergeBarFor() lives in speaker.worker.ts, which a harness cannot bundle. Same decision.
function derivedBar(items) {
  if (!constants.DERIVE_MERGE_SIM || items.length < 20) {
    return constants.CLUSTER_MERGE_SIM;
  }
  const derived = deriveMergeThreshold(samplePairSimilarities(items));
  return derived ? derived.value : constants.CLUSTER_MERGE_SIM;
}

// The checkpoint path: chunk, cluster each chunk, then cluster the chunk centroids.
function checkpointGroups(segments, useDerivedBar) {
  // Was constants.CHECKPOINT_SEGMENTS until checkpoint clustering was removed on
  // 2026-08-25. Kept literal so this probe still replays the path it measured.
  const size = 1000;
  const units = [];
  const owner = [];
  const localOf = new Array(segments.length).fill(0);
  const chunks = [];
  for (let start = 0; start < segments.length; start += size) {
    const slice = segments.slice(start, Math.min(start + size, segments.length));
    const bar = useDerivedBar ? derivedBar(slice) : constants.CLUSTER_MERGE_SIM;
    const groupOf = clusterSegmentsToGroups(slice, 0, new Set(), bar);
    chunks.push({ start, groupOf });
    const sums = new Map();
    for (let i = 0; i < slice.length; i += 1) {
      localOf[start + i] = groupOf[i];
      const key = groupOf[i];
      const entryFor = sums.get(key) ?? { sum: new Float32Array(slice[i].embedding.length), weight: 0 };
      const w = Math.max(slice[i].committedSec, 0.1);
      for (let d = 0; d < entryFor.sum.length; d += 1) entryFor.sum[d] += slice[i].embedding[d] * w;
      entryFor.weight += w;
      sums.set(key, entryFor);
    }
    for (const [local, { sum, weight }] of [...sums].sort((a, b) => a[0] - b[0])) {
      const norm = Math.hypot(...sum) || 1;
      units.push({ embedding: sum.map((v) => v / norm), committedSec: weight, startMs: units.length * 1000 });
      owner.push({ chunk: chunks.length - 1, local });
    }
  }
  // One chunk needs no join - its own clustering already separated everyone it saw.
  if (chunks.length === 1) {
    return localOf;
  }
  const joinBar = useDerivedBar ? derivedBar(units) : constants.CLUSTER_MERGE_SIM;
  const unitGroup = clusterSegmentsToGroups(units, 0, new Set(), joinBar);
  const index = new Map(owner.map((o, i) => [`${o.chunk}:${o.local}`, i]));
  const out = new Array(segments.length).fill(0);
  for (const chunk of chunks) {
    for (let i = 0; i < chunk.groupOf.length; i += 1) {
      out[chunk.start + i] = unitGroup[index.get(`${chunk.start / size}:${chunk.groupOf[i]}`) ?? 0];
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
  return { labels, noise: result.noiseCount / segments.length };
}

const count = (labels) => new Set(labels.filter((l) => l >= 0)).size;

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
    startMs: (spans.get(i)?.[0]?.startMs ?? i * 500)
  }));
  // Who owns each segment, by overlapping speech.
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
    for (const [person, ms] of seconds) if (ms > most) { most = ms; who = person; }
    return who;
  });
  pools.push({ show, segments, owner });
}

function purity(labels, owner) {
  const counts = new Map();
  let covered = 0;
  labels.forEach((label, i) => {
    if (label < 0 || owner[i] === undefined) return;
    covered += 1;
    const inner = counts.get(label) ?? new Map();
    inner.set(owner[i], (inner.get(owner[i]) ?? 0) + 1);
    counts.set(label, inner);
  });
  let correct = 0;
  for (const inner of counts.values()) correct += Math.max(...inner.values());
  return covered > 0 ? correct / covered : 1;
}

// ------------------------------------------------------------------ the comparison

console.log(`${pools.length} pools\n`);
console.log("FULL POOLS - how many speakers, and how pure\n");
console.log("  pool                            truth   hdbscan   cp-derived   cp-constant   purity h/d/c");
const totals = { hd: 0, cd: 0, cc: 0, n: 0, phd: 0, pcd: 0, pcc: 0 };
for (const pool of pools) {
  const people = new Set(pool.owner.filter(Boolean)).size;
  const hd = hdbscanGroups(pool.segments);
  const cd = checkpointGroups(pool.segments, true);
  const cc = checkpointGroups(pool.segments, false);
  const p = [purity(hd.labels, pool.owner), purity(cd, pool.owner), purity(cc, pool.owner)];
  totals.hd += Math.abs(count(hd.labels) - people);
  totals.cd += Math.abs(count(cd) - people);
  totals.cc += Math.abs(count(cc) - people);
  totals.phd += p[0];
  totals.pcd += p[1];
  totals.pcc += p[2];
  totals.n += 1;
  console.log(
    `  ${pool.show.slice(0, 30).padEnd(30)}  ${String(people).padStart(5)}  ${String(count(hd.labels)).padStart(8)}  ` +
      `${String(count(cd)).padStart(11)}  ${String(count(cc)).padStart(12)}   ` +
      p.map((v) => (v * 100).toFixed(0)).join("/")
  );
}
console.log(
  `\n  mean |clusters - truth|:  hdbscan ${(totals.hd / totals.n).toFixed(1)}  ` +
    `cp-derived ${(totals.cd / totals.n).toFixed(1)}  cp-constant ${(totals.cc / totals.n).toFixed(1)}`
);
console.log(
  `  mean purity:              hdbscan ${((totals.phd / totals.n) * 100).toFixed(1)}%  ` +
    `cp-derived ${((totals.pcd / totals.n) * 100).toFixed(1)}%  cp-constant ${((totals.pcc / totals.n) * 100).toFixed(1)}%`
);

// The case the fallback exists for. One speaker, so anything above 1 is a split.
console.log("\nSOLO POOLS - one annotated speaker's own segments. Truth is 1.\n");
console.log("  pool                            segs   hdbscan   cp-derived   cp-constant   linkage");
const solo = { hd: 0, cd: 0, cc: 0, li: 0, n: 0 };
for (const pool of pools) {
  const seconds = new Map();
  pool.owner.forEach((who, i) => {
    if (who) seconds.set(who, (seconds.get(who) ?? 0) + pool.segments[i].committedSec);
  });
  let top;
  let most = 0;
  for (const [who, s] of seconds) if (s > most) { most = s; top = who; }
  const picked = pool.segments.filter((_, i) => pool.owner[i] === top);
  if (picked.length < 200) continue;
  const hd = hdbscanGroups(picked);
  const cd = checkpointGroups(picked, true);
  const cc = checkpointGroups(picked, false);
  const li = clusterSegmentsToGroups(picked, 0, new Set(), constants.CLUSTER_MERGE_SIM);
  solo.hd += count(hd.labels);
  solo.cd += count(cd);
  solo.cc += count(cc);
  solo.li += count(li);
  solo.n += 1;
  console.log(
    `  ${pool.show.slice(0, 30).padEnd(30)}  ${String(picked.length).padStart(4)}  ${String(count(hd.labels)).padStart(8)}  ` +
      `${String(count(cd)).padStart(11)}  ${String(count(cc)).padStart(12)}  ${String(count(li)).padStart(7)}`
  );
}
console.log(
  `\n  mean speakers found (truth 1):  hdbscan ${(solo.hd / solo.n).toFixed(1)}  ` +
    `cp-derived ${(solo.cd / solo.n).toFixed(1)}  cp-constant ${(solo.cc / solo.n).toFixed(1)}  ` +
    `whole-pool linkage ${(solo.li / solo.n).toFixed(1)}`
);
