// When HDBSCAN gives up, is the fallback actually better?
//
// Above HDBSCAN_MAX_NOISE_FRACTION the Stop pass throws HDBSCAN's answer away and
// re-clusters the whole pool with average linkage at the constant bar. That was built for
// ONE failure: a solo recording, where a single speaker has no density gap and HDBSCAN
// reports most of the pool as noise. Average linkage has no such blind spot.
//
// A lecture recorded on a laptop microphone found the other failure. 85% noise, and the
// fallback turned HDBSCAN's 14 clusters into 122 - not too little structure but too much
// chaos, and average linkage at a fixed bar shatters rather than rescues.
//
// So: over every pool, what does each path say, and which is nearer the truth?
import { readFileSync, readdirSync, writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { pathToFileURL, fileURLToPath } from "node:url";
import * as esbuild from "esbuild";

const ROOT = fileURLToPath(new URL("../../../", import.meta.url)).replace(/\\/g, "/").replace(/\/$/, "");
const SRC = `${ROOT}/src/workers/speaker`;
const HERE = `${ROOT}/experiments/paevakaja_30_validation`;

const scratch = mkdtempSync(path.join(tmpdir(), "nfb-"));
const entry = path.join(scratch, "e.ts");
writeFileSync(
  entry,
  [
    `export { hdbscan } from "${SRC}/hdbscan.ts";`,
    `export { clusterSegmentsToGroups } from "${SRC}/clustering.ts";`,
    `export { foldNoiseIntoClusters } from "${SRC}/noise-fold.ts";`,
    `export * as constants from "${SRC}/constants.ts";`
  ].join("\n")
);
const outfile = path.join(scratch, "b.mjs");
await esbuild.build({ entryPoints: [entry], bundle: true, format: "esm", outfile, logLevel: "silent" });
globalThis.self ??= { location: { href: "file:///worker.js" } };
const { hdbscan, clusterSegmentsToGroups, foldNoiseIntoClusters, constants } = await import(pathToFileURL(outfile).href);

// The annotation, for the pools that have one. Pools without it still report their cluster
// counts - the shape of the disagreement is visible without truth.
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

function purityOf(labels, pool, truth) {
  if (!truth) return undefined;
  const spans = new Map();
  for (const turn of pool.turns) {
    const list = spans.get(turn.segmentIndex) ?? [];
    list.push(turn);
    spans.set(turn.segmentIndex, list);
  }
  const counts = new Map();
  let covered = 0;
  for (let i = 0; i < labels.length; i += 1) {
    if (labels[i] < 0) continue;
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
    if (who === undefined) continue;
    covered += 1;
    const inner = counts.get(labels[i]) ?? new Map();
    inner.set(who, (inner.get(who) ?? 0) + 1);
    counts.set(labels[i], inner);
  }
  let correct = 0;
  for (const inner of counts.values()) correct += Math.max(...inner.values());
  return covered > 0 ? { purity: correct / covered, covered } : undefined;
}

const dirs = [`${HERE}/out/.pools_offline`, `${HERE}/out/pools`];
const seen = new Set();
console.log("  pool                                    segs  noise   hdbscan  +fold   linkage   truth  purity(h/l)");
for (const dir of dirs) {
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
    const firstStart = new Map();
    for (const turn of dump.turns) if (!firstStart.has(turn.segmentIndex)) firstStart.set(turn.segmentIndex, turn.startMs);
    const segments = Array.from({ length: dump.count }, (_, i) => ({
      embedding: flat.subarray(i * dump.dim, (i + 1) * dump.dim),
      committedSec: dump.weights?.[i] ?? 0.5,
      startMs: firstStart.get(i) ?? i
    }));
    const pool = { turns: dump.turns };
    const truth = truthByShow.get(show);

    const result = hdbscan(segments.map((s) => s.embedding), constants.HDBSCAN_MIN_CLUSTER_SIZE, constants.HDBSCAN_MIN_SAMPLES);
    const noise = result.noiseCount / segments.length;

    const folded = [...result.labels];
    if (result.noiseCount > 0) {
      const fold = foldNoiseIntoClusters(folded, segments.map((s) => s.embedding), segments.map((s) => s.committedSec));
      folded.splice(0, folded.length, ...fold.labels);
    }
    const linkage = clusterSegmentsToGroups(
      segments,
      0,
      constants.USE_CANNOT_LINK ? new Set(dump.cannotLink ?? []) : new Set(),
      constants.CLUSTER_MERGE_SIM
    );

    const nHd = new Set(folded.filter((l) => l >= 0)).size;
    const nLi = new Set(linkage.filter((l) => l >= 0)).size;
    const people = truth ? new Set(truth.map((t) => t.who)).size : undefined;
    const ph = purityOf(folded, pool, truth);
    const pl = purityOf(linkage, pool, truth);
    const mark = noise > constants.HDBSCAN_MAX_NOISE_FRACTION ? " *" : "  ";
    console.log(
      `  ${show.slice(0, 36).padEnd(36)}  ${String(segments.length).padStart(5)}  ` +
        `${(noise * 100).toFixed(0).padStart(4)}%${mark} ${String(result.clusterCount).padStart(6)}  ` +
        `${String(nHd).padStart(5)}  ${String(nLi).padStart(8)}  ${String(people ?? "-").padStart(5)}   ` +
        `${ph ? (ph.purity * 100).toFixed(1) + "%" : "-"} / ${pl ? (pl.purity * 100).toFixed(1) + "%" : "-"}`
    );
  }
}
console.log(`\n  * = over HDBSCAN_MAX_NOISE_FRACTION (${constants.HDBSCAN_MAX_NOISE_FRACTION}), where the pass throws HDBSCAN away`);
console.log("  hdbscan = clusters it found; +fold = after the noise fold; linkage = the fallback's answer");
