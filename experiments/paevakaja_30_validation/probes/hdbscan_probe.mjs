// What the SHIPPED Stop-time path actually does with a pool, and how stable it is.
//
// The Stop pass sends the whole pool through hdbscan() and returns - it never reaches the
// merge bar or the checkpoint code. So this is the only function whose parameters decide
// how many speakers a finished recording has.
//
// Usage: node hdbscan_probe.mjs <export-with-dump.json> [...]
import { readFileSync, writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import * as esbuild from "esbuild";

const here = path.dirname(fileURLToPath(import.meta.url));
const SRC = path.resolve(here, "../../../src/workers/speaker");
const scratch = mkdtempSync(path.join(tmpdir(), "hdb-"));
const entry = path.join(scratch, "e.ts");
const q = (n) => JSON.stringify(path.join(SRC, n).replace(/\\/g, "/"));
writeFileSync(entry, `export { hdbscan } from ${q("hdbscan.ts")};\nexport * as constants from ${q("constants.ts")};\n`);
const out = path.join(scratch, "b.mjs");
await esbuild.build({ entryPoints: [entry], bundle: true, format: "esm", outfile: out, logLevel: "silent" });
globalThis.self ??= { location: { href: "file:///worker.js" } };
const { hdbscan, constants } = await import(pathToFileURL(out).href);

const load = (file) => {
  const d = JSON.parse(readFileSync(file, "utf8"));
  const dump = d?.diagnostics?.speakers?.dump ?? d?.diagnostics?.diarization?.dump;
  if (!dump) return undefined;
  const raw = Buffer.from(dump.embeddings, "base64");
  const flat = new Float32Array(raw.buffer, raw.byteOffset, dump.count * dump.dim);
  return {
    name: path.basename(file),
    reported: d.diagnostics.speakers.clusters,
    points: Array.from({ length: dump.count }, (_, i) => flat.subarray(i * dump.dim, (i + 1) * dump.dim)),
    weights: dump.weights
  };
};

const MCS = constants.HDBSCAN_MIN_CLUSTER_SIZE;
const MS = constants.HDBSCAN_MIN_SAMPLES;
console.log(`shipped: minClusterSize ${MCS}, minSamples ${MS}\n`);

for (const file of process.argv.slice(2)) {
  const pool = load(file);
  if (!pool) {
    console.log(`${path.basename(file)}: no dump`);
    continue;
  }
  const shipped = hdbscan(pool.points, MCS, MS);
  const again = hdbscan(pool.points, MCS, MS);
  const sizes = (labels) => {
    const m = new Map();
    for (const l of labels) m.set(l, (m.get(l) ?? 0) + 1);
    return [...m.entries()].sort((a, b) => b[1] - a[1]).map(([l, c]) => `${l === -1 ? "noise" : l}:${c}`).join(" ");
  };
  console.log(`${pool.name}: ${pool.points.length} segments, export said ${pool.reported} speakers`);
  console.log(`  replay: ${shipped.clusterCount} clusters, ${shipped.noiseCount} noise  -> ${sizes(shipped.labels)}`);
  console.log(`  deterministic: ${shipped.labels.join() === again.labels.join() ? "yes" : "NO"}`);
  // How much of that answer is the parameter choice rather than the data.
  console.log("  minSamples sweep (minClusterSize fixed):");
  for (const ms of [6, 8, 10, 12, 15, 20, 25, 30]) {
    const r = hdbscan(pool.points, MCS, ms);
    console.log(`    minSamples ${String(ms).padStart(2)}: ${r.clusterCount} clusters, ${r.noiseCount} noise`);
  }
  console.log("  minClusterSize sweep (minSamples fixed):");
  for (const mcs of [5, 8, 10, 15, 20, 30, 40]) {
    const r = hdbscan(pool.points, mcs, MS);
    console.log(`    minClusterSize ${String(mcs).padStart(2)}: ${r.clusterCount} clusters, ${r.noiseCount} noise`);
  }
  console.log("");
}
