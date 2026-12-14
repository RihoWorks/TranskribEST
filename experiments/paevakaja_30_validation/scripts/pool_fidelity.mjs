// Does an offline pool answer the same question as the captured one?
//
// make_pool.mjs drives the shipped worker over a file instead of a tab. The pools cannot be
// identical - a live capture's chunk boundaries depend on when audio arrived - so the test
// is not "same bytes" but "same answer": cluster both with the shipped Stop-time pass and
// score both against the hand annotation.
//
//   node pool_fidelity.mjs <show_id> <captured.json> <offline.json>
import { readFileSync, writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { pathToFileURL, fileURLToPath } from "node:url";
import * as esbuild from "esbuild";

const ROOT = fileURLToPath(new URL("../../../", import.meta.url)).replace(/\\/g, "/").replace(/\/$/, "");
const SRC = `${ROOT}/src/workers/speaker`;
const scratch = mkdtempSync(path.join(tmpdir(), "fid-"));
const entry = path.join(scratch, "e.ts");
writeFileSync(
  entry,
  [
    `export { hdbscan } from "${SRC}/hdbscan.ts";`,
    `export { foldNoiseIntoClusters } from "${SRC}/noise-fold.ts";`,
    `export * as constants from "${SRC}/constants.ts";`
  ].join("\n")
);
const out = path.join(scratch, "b.mjs");
await esbuild.build({ entryPoints: [entry], bundle: true, format: "esm", outfile: out, logLevel: "silent" });
globalThis.self ??= { location: { href: "file:///worker.js" } };
const { hdbscan, foldNoiseIntoClusters, constants } = await import(pathToFileURL(out).href);

const [showId, ...pools] = process.argv.slice(2);

// Who is speaking when, from the hand annotation. Semicolon-separated, BOM at the front.
const blocks = readFileSync(`${ROOT}/experiments/paevakaja_30_validation/reference/blind_validation_30_annotation_blocks.csv`, "utf8")
  .replace(/^﻿/, "")
  .split(/\r?\n/)
  .filter(Boolean)
  .map((line) => line.split(";"));
const head = blocks[0];
const col = (name) => head.indexOf(name);
const truth = blocks
  .slice(1)
  .filter((row) => row[col("show_id")] === showId)
  .map((row) => ({
    start: Number(row[col("start_seconds")]) * 1000,
    end: Number(row[col("end_seconds")]) * 1000,
    who: (row[col("reference_person")] || "").trim()
  }))
  .filter((row) => row.who && !["ignore", "unknown"].includes(row.who.toLowerCase()));
if (truth.length === 0) {
  throw new Error(`no annotation for ${showId}`);
}

function scorePool(file) {
  const data = JSON.parse(readFileSync(file, "utf8"));
  const dump = (data.diagnostics.speakers ?? data.diagnostics.diarization).dump;
  const raw = Buffer.from(dump.embeddings, "base64");
  const flat = new Float32Array(raw.buffer, raw.byteOffset, dump.count * dump.dim);
  const vectors = Array.from({ length: dump.count }, (_, i) => flat.subarray(i * dump.dim, (i + 1) * dump.dim));

  const result = hdbscan(vectors, constants.HDBSCAN_MIN_CLUSTER_SIZE, constants.HDBSCAN_MIN_SAMPLES);
  const labels = [...result.labels];
  if (result.noiseCount > 0) {
    const fold = foldNoiseIntoClusters(labels, vectors, dump.weights ?? vectors.map(() => 1));
    labels.splice(0, labels.length, ...fold.labels);
  }

  // Each segment's owner: the annotated person whose block covers the most of its turns.
  const spanOf = new Map();
  for (const turn of dump.turns) {
    const list = spanOf.get(turn.segmentIndex) ?? [];
    list.push(turn);
    spanOf.set(turn.segmentIndex, list);
  }
  const owner = vectors.map((_, index) => {
    const seconds = new Map();
    for (const turn of spanOf.get(index) ?? []) {
      for (const block of truth) {
        const overlap = Math.min(turn.endMs, block.end) - Math.max(turn.startMs, block.start);
        if (overlap > 0) {
          seconds.set(block.who, (seconds.get(block.who) ?? 0) + overlap);
        }
      }
    }
    let best;
    let most = 0;
    for (const [who, ms] of seconds) {
      if (ms > most) {
        most = ms;
        best = who;
      }
    }
    return best;
  });

  // Purity: of the segments the annotation covers, how many sit in the cluster that owns
  // their person. The same definition the regression test uses.
  const counts = new Map();
  let covered = 0;
  labels.forEach((label, index) => {
    const who = owner[index];
    if (who === undefined) {
      return;
    }
    covered += 1;
    const inner = counts.get(label) ?? new Map();
    inner.set(who, (inner.get(who) ?? 0) + 1);
    counts.set(label, inner);
  });
  let correct = 0;
  for (const inner of counts.values()) {
    correct += Math.max(...inner.values());
  }
  const people = new Set(owner.filter(Boolean));
  return {
    segments: dump.count,
    clusters: new Set(labels.filter((l) => l >= 0)).size,
    covered,
    purity: covered > 0 ? correct / covered : 0,
    people: people.size
  };
}

console.log(`${showId}: ${truth.length} annotated blocks\n`);
console.log("  pool                                    segments  clusters  covered  people  purity");
for (const file of pools) {
  const r = scorePool(file);
  console.log(
    `  ${path.basename(file).padEnd(38)}  ${String(r.segments).padStart(8)}  ${String(r.clusters).padStart(8)}  ` +
      `${String(r.covered).padStart(7)}  ${String(r.people).padStart(6)}  ${(r.purity * 100).toFixed(1)}%`
  );
}
