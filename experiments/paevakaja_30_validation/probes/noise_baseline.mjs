// What fraction of a pool does the shipped HDBSCAN decline to place, on material it was
// chosen for? Needed before any gate can be hung on that fraction.
import { readFileSync, writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { pathToFileURL, fileURLToPath } from "node:url";
import * as esbuild from "esbuild";
// Resolved from this file, so the checkout can be moved or cloned anywhere.
const ROOT = fileURLToPath(new URL("../../../", import.meta.url)).replace(/\\/g, "/").replace(/\/$/, "");
const SRC = `${ROOT}/src/workers/speaker`;
const scratch = mkdtempSync(path.join(tmpdir(), "nb-"));
const entry = path.join(scratch, "e.ts");
writeFileSync(entry, `export { hdbscan } from "${SRC}/hdbscan.ts";\nexport { clusterSegmentsToGroups } from "${SRC}/clustering.ts";\nexport * as constants from "${SRC}/constants.ts";\n`);
const out = path.join(scratch, "b.mjs");
await esbuild.build({ entryPoints: [entry], bundle: true, format: "esm", outfile: out, logLevel: "silent" });
globalThis.self ??= { location: { href: "file:///worker.js" } };
const { hdbscan, clusterSegmentsToGroups, constants } = await import(pathToFileURL(out).href);
console.debug = () => {};
const rows = [];
for (const file of process.argv.slice(2)) {
  const d = JSON.parse(readFileSync(file, "utf8"));
  const dump = (d?.diagnostics?.speakers ?? d?.diagnostics?.diarization)?.dump;
  if (!dump) continue;
  const raw = Buffer.from(dump.embeddings, "base64");
  const flat = new Float32Array(raw.buffer, raw.byteOffset, dump.count * dump.dim);
  const points = Array.from({ length: dump.count }, (_, i) => flat.subarray(i * dump.dim, (i + 1) * dump.dim));
  const r = hdbscan(points, constants.HDBSCAN_MIN_CLUSTER_SIZE, constants.HDBSCAN_MIN_SAMPLES);
  const segs = points.map((embedding, i) => ({ embedding, committedSec: dump.weights?.[i] ?? 0.5, startMs: i }));
  const linkage = new Set(clusterSegmentsToGroups(segs, 0, new Set(), constants.CLUSTER_MERGE_SIM)).size;
  rows.push({ name: path.basename(file).slice(0, 34), n: dump.count, k: r.clusterCount, noise: r.noiseCount, pct: (r.noiseCount / dump.count) * 100, linkage });
}
rows.sort((a, b) => a.pct - b.pct);
console.log("pool                                 segs  hdbscan  noise        linkage");
for (const r of rows) {
  console.log(`${r.name.padEnd(36)} ${String(r.n).padStart(5)}  ${String(r.k).padStart(7)}  ${String(r.noise).padStart(5)} ${r.pct.toFixed(1).padStart(5)}%  ${String(r.linkage).padStart(7)}`);
}
const p = rows.map((r) => r.pct);
if (p.length) console.log(`\nnoise fraction: min ${Math.min(...p).toFixed(1)}%  median ${p[Math.floor(p.length/2)].toFixed(1)}%  max ${Math.max(...p).toFixed(1)}%`);
