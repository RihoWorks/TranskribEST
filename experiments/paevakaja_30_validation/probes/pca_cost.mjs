// Does the projection cost anything, and on what?
//
// Above PCA_HDBSCAN_MIN_SEGMENTS the Stop pass clusters in a PCA_HDBSCAN_DIMS-dimensional
// projection instead of the full 192. That was adopted on 2026-08-09 to lift the segment
// ceiling, measured on pools that were all UNDER the threshold - concatenated ones stood in
// for long recordings.
//
// The first real pool over the threshold arrived on 2026-08-24: a 6221-segment lecture where
// one person holds 86% of the lines. In 192 dimensions HDBSCAN finds 3 clusters and 6% noise.
// The shipped pass, in 24, reported 42 clusters and 80% noise. If that gap is the projection
// rather than the recording, the ceiling was lifted at a price nobody has priced.
//
// So: every pool, both spaces, same clusterer. The annotated ones say whether the projection
// changes the ANSWER; the lecture says how far it can go.
import { readFileSync, readdirSync, writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { pathToFileURL, fileURLToPath } from "node:url";
import * as esbuild from "esbuild";

const ROOT = fileURLToPath(new URL("../../../", import.meta.url)).replace(/\\/g, "/").replace(/\/$/, "");
const SRC = `${ROOT}/src/workers/speaker`;
const HERE = `${ROOT}/experiments/paevakaja_30_validation`;

const scratch = mkdtempSync(path.join(tmpdir(), "pca-"));
const entry = path.join(scratch, "e.ts");
writeFileSync(
  entry,
  [
    `export { hdbscan } from "${SRC}/hdbscan.ts";`,
    `export { foldNoiseIntoClusters } from "${SRC}/noise-fold.ts";`,
    `export { projectByPca } from "${SRC}/pca.ts";`,
    `export * as constants from "${SRC}/constants.ts";`
  ].join("\n")
);
const outfile = path.join(scratch, "b.mjs");
await esbuild.build({ entryPoints: [entry], bundle: true, format: "esm", outfile, logLevel: "silent" });
globalThis.self ??= { location: { href: "file:///worker.js" } };
const { hdbscan, foldNoiseIntoClusters, projectByPca, constants } = await import(pathToFileURL(outfile).href);

const rows = readFileSync(`${HERE}/reference/blind_validation_30_annotation_blocks.csv`, "utf8")
  .replace(/^﻿/, "")
  .split(/\r?\n/)
  .filter(Boolean)
  .map((line) => line.split(";"));
const head = rows[0];
const truthByShow = new Map();
for (const row of rows.slice(1)) {
  const who = (row[head.indexOf("reference_person")] || "").trim();
  if (!who || ["ignore", "unknown"].includes(who.toLowerCase())) continue;
  const list = truthByShow.get(row[head.indexOf("show_id")]) ?? [];
  list.push({
    start: Number(row[head.indexOf("start_seconds")]) * 1000,
    end: Number(row[head.indexOf("end_seconds")]) * 1000,
    who
  });
  truthByShow.set(row[head.indexOf("show_id")], list);
}

function clusterIn(vectors, weights) {
  const result = hdbscan(vectors, constants.HDBSCAN_MIN_CLUSTER_SIZE, constants.HDBSCAN_MIN_SAMPLES);
  const labels = [...result.labels];
  if (result.noiseCount > 0) {
    const fold = foldNoiseIntoClusters(labels, vectors, weights);
    labels.splice(0, labels.length, ...fold.labels);
  }
  return { labels, clusters: new Set(labels.filter((l) => l >= 0)).size, noise: result.noiseCount / vectors.length };
}

function purityOf(labels, owner) {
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

console.log(
  `projection: ${constants.PCA_HDBSCAN_DIMS} dims, used above ${constants.PCA_HDBSCAN_MIN_SEGMENTS} segments\n`
);
console.log("  pool                            segs  truth   192d          24d           purity 192/24");
const seen = new Set();
const drift = { clusters: 0, purity192: 0, purity24: 0, n: 0 };
for (const dir of [`${HERE}/out/.pools_offline`, `${HERE}/out/pools`]) {
  let files;
  try {
    files = readdirSync(dir).filter((f) => f.endsWith(".json"));
  } catch {
    continue;
  }
  for (const file of files) {
    const show = file.replace(/\.json$/, "").replace(/_(r\d+|teine_jooks|full)$/, "");
    if (seen.has(show)) continue;
    seen.add(show);
    const data = JSON.parse(readFileSync(path.join(dir, file), "utf8"));
    const dump = (data.diagnostics.speakers ?? data.diagnostics.diarization)?.dump;
    if (!dump) continue;
    const raw = Buffer.from(dump.embeddings, "base64");
    const flat = new Float32Array(raw.buffer, raw.byteOffset, dump.count * dump.dim);
    const vectors = Array.from({ length: dump.count }, (_, i) => flat.subarray(i * dump.dim, (i + 1) * dump.dim));
    const weights = Array.from({ length: dump.count }, (_, i) => dump.weights?.[i] ?? 0.5);

    const truth = truthByShow.get(show);
    const spans = new Map();
    for (const turn of dump.turns) {
      const list = spans.get(turn.segmentIndex) ?? [];
      list.push(turn);
      spans.set(turn.segmentIndex, list);
    }
    const owner = vectors.map((_, i) => {
      if (!truth) return undefined;
      const seconds = new Map();
      for (const turn of spans.get(i) ?? []) {
        for (const block of truth) {
          const overlap = Math.min(turn.endMs, block.end) - Math.max(turn.startMs, block.start);
          if (overlap > 0) seconds.set(block.who, (seconds.get(block.who) ?? 0) + overlap);
        }
      }
      let best;
      let most = 0;
      for (const [person, ms] of seconds) if (ms > most) { most = ms; best = person; }
      return best;
    });
    const people = truth ? new Set(owner.filter(Boolean)).size : undefined;

    const full = clusterIn(vectors, weights);
    // Same projection the pass uses, at every size - the question is what it does, not when.
    const projection = projectByPca(
      vectors,
      constants.PCA_HDBSCAN_DIMS,
      constants.PCA_MAX_ITERATIONS,
      constants.PCA_TOLERANCE
    );
    if (!projection) {
      console.log(`  ${show.slice(0, 30).padEnd(30)}  ${String(vectors.length).padStart(4)}  projection unavailable`);
      continue;
    }
    // `points`, not `vectors` - PcaProjection names the projected rows `points`.
    const low = clusterIn(projection.points, weights);

    const p192 = purityOf(full.labels, owner);
    const p24 = purityOf(low.labels, owner);
    if (people !== undefined) {
      drift.clusters += Math.abs(low.clusters - people) - Math.abs(full.clusters - people);
      drift.purity192 += p192;
      drift.purity24 += p24;
      drift.n += 1;
    }
    const flag = vectors.length > constants.PCA_HDBSCAN_MIN_SEGMENTS ? " *" : "  ";
    console.log(
      `  ${show.slice(0, 30).padEnd(30)}  ${String(vectors.length).padStart(4)}${flag}${String(people ?? "-").padStart(5)}  ` +
        `${String(full.clusters).padStart(3)} / ${(full.noise * 100).toFixed(0).padStart(2)}%   ` +
        `${String(low.clusters).padStart(3)} / ${(low.noise * 100).toFixed(0).padStart(2)}%     ` +
        `${truth ? (p192 * 100).toFixed(0) + "/" + (p24 * 100).toFixed(0) : "-"}`
    );
  }
}
console.log(
  `\n  * = over the threshold, so the shipped pass projects it.\n` +
    `  mean change in |clusters - truth| from projecting: ${(drift.clusters / drift.n).toFixed(2)}\n` +
    `  mean purity: 192d ${((drift.purity192 / drift.n) * 100).toFixed(1)}%  24d ${((drift.purity24 / drift.n) * 100).toFixed(1)}%`
);
