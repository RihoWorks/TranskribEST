// Does a clustering pass depend on the pass BEFORE it?
//
// Live observation 2026-08-20: one 85 s recording, one speaker, no re-recording. Auto gave
// 4 clusters. Forcing the count to 1 and then switching back to auto gave 1 - same session,
// same embeddings, same setting. Either something is carried between passes or the
// clusterer is not deterministic. This replays the exact sequence on the exported pool.
//
// Usage: node recluster_history.mjs <export-with-dump.json>
import { readFileSync, writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import * as esbuild from "esbuild";

const here = path.dirname(fileURLToPath(import.meta.url));
const SRC = path.resolve(here, "../../../src/workers/speaker");
const scratch = mkdtempSync(path.join(tmpdir(), "recluster-"));
const entry = path.join(scratch, "entry.ts");
const q = (n) => JSON.stringify(path.join(SRC, n).replace(/\\/g, "/"));
writeFileSync(
  entry,
  `export { clusterSegmentsToGroups } from ${q("clustering.ts")};\nexport * as constants from ${q("constants.ts")};\n`
);
const bundle = path.join(scratch, "bundle.mjs");
await esbuild.build({ entryPoints: [entry], bundle: true, format: "esm", outfile: bundle, logLevel: "silent" });
globalThis.self ??= { location: { href: "file:///worker.js" } };
const { clusterSegmentsToGroups, constants } = await import(pathToFileURL(bundle).href);

const file = process.argv[2];
const d = JSON.parse(readFileSync(file, "utf8"));
const dump = d?.diagnostics?.speakers?.dump ?? d?.diagnostics?.diarization?.dump;
if (!dump) {
  console.error("no embedding dump in that export - EXPORT_DIARIZATION_EMBEDDINGS must be on when recording");
  process.exit(1);
}
const raw = Buffer.from(dump.embeddings, "base64");
const flat = new Float32Array(raw.buffer, raw.byteOffset, dump.count * dump.dim);
const first = new Map();
for (const t of dump.turns) if (!first.has(t.segmentIndex)) first.set(t.segmentIndex, t.startMs);
const segments = Array.from({ length: dump.count }, (_, i) => ({
  embedding: flat.subarray(i * dump.dim, (i + 1) * dump.dim),
  committedSec: dump.weights?.[i] ?? 0.5,
  startMs: first.get(i) ?? i
}));
const cannotLink = new Set(dump.cannotLink ?? []);

console.log(`${path.basename(file)}: ${dump.count} segments, dim ${dump.dim}, ${cannotLink.size} cannot-link pairs`);
console.log(`export reports ${d.diagnostics.speakers.clusters} clusters by ${d.diagnostics.speakers.method}\n`);

// A labelling as a canonical string, so two runs can be compared regardless of which
// integer each group happened to get.
const canon = (labels) => {
  const seen = new Map();
  return labels
    .map((l) => {
      let n = seen.get(l);
      if (n === undefined) {
        n = seen.size;
        seen.set(l, n);
      }
      return n;
    })
    .join(",");
};
const count = (labels) => new Set(labels).size;

const run = (k) => clusterSegmentsToGroups(segments, k, cannotLink, constants.CLUSTER_MERGE_SIM);

// 1. Is a single call even deterministic?
const a1 = run(0);
const a2 = run(0);
console.log(`auto, twice in a row:  ${count(a1)} then ${count(a2)} clusters  ->  ${canon(a1) === canon(a2) ? "IDENTICAL" : "DIFFERENT"}`);

// 2. The user's exact sequence: auto, forced 1, auto.
const b1 = run(0);
const forced = run(1);
const b2 = run(0);
console.log(`auto -> forced 1 -> auto:  ${count(b1)} -> ${count(forced)} -> ${count(b2)} clusters`);
console.log(`  the two auto passes are ${canon(b1) === canon(b2) ? "IDENTICAL" : "DIFFERENT"}`);

// 3. And does calling with other counts in between change anything?
run(2);
run(5);
const c = run(0);
console.log(`after forcing 2 and 5:  auto gives ${count(c)} clusters, ${canon(c) === canon(a1) ? "IDENTICAL" : "DIFFERENT"} to the first auto\n`);

const sizes = (labels) => {
  const m = new Map();
  for (const l of labels) m.set(l, (m.get(l) ?? 0) + 1);
  return [...m.values()].sort((x, y) => y - x).join(" / ");
};
console.log(`first auto labelling: ${count(a1)} clusters of ${sizes(a1)} segments`);
