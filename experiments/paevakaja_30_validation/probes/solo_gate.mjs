// Solo recordings, where the truth is one speaker: what each path says, and whether any
// gate shape gets all of them right.
import { readFileSync, writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { pathToFileURL, fileURLToPath } from "node:url";
import * as esbuild from "esbuild";
// Resolved from this file, so the checkout can be moved or cloned anywhere.
const ROOT = fileURLToPath(new URL("../../../", import.meta.url)).replace(/\\/g, "/").replace(/\/$/, "");
const SRC = `${ROOT}/src/workers/speaker`;
const scratch = mkdtempSync(path.join(tmpdir(), "solo-"));
const entry = path.join(scratch, "e.ts");
writeFileSync(entry, [
  `export { hdbscan } from "${SRC}/hdbscan.ts";`,
  `export { clusterSegmentsToGroups } from "${SRC}/clustering.ts";`,
  `export { samplePairSimilarities, deriveMergeThreshold } from "${SRC}/merge-threshold.ts";`,
  `export * as constants from "${SRC}/constants.ts";`
].join("\n"));
const out = path.join(scratch, "b.mjs");
await esbuild.build({ entryPoints: [entry], bundle: true, format: "esm", outfile: out, logLevel: "silent" });
globalThis.self ??= { location: { href: "file:///w.js" } };
const { hdbscan, clusterSegmentsToGroups, samplePairSimilarities, deriveMergeThreshold, constants } =
  await import(pathToFileURL(out).href);
console.debug = () => {}; console.warn = () => {};

const load = (f) => {
  const d = JSON.parse(readFileSync(f, "utf8"));
  const dump = (d.diagnostics.speakers ?? d.diagnostics.diarization).dump;
  if (!dump) return null;
  const raw = Buffer.from(dump.embeddings, "base64");
  const flat = new Float32Array(raw.buffer, raw.byteOffset, dump.count * dump.dim);
  return {
    name: path.basename(f),
    cannotLink: new Set(dump.cannotLink ?? []),
    segments: Array.from({ length: dump.count }, (_, i) => ({
      embedding: flat.subarray(i * dump.dim, (i + 1) * dump.dim),
      committedSec: dump.weights?.[i] ?? 0.5,
      startMs: 0
    }))
  };
};

console.log("pool                          segs  hdb  noise  link  link+CL  cannot-link pairs");
for (const f of process.argv.slice(2)) {
  const p = load(f);
  if (!p) { console.log(`${path.basename(f)}: no dump`); continue; }
  const r = hdbscan(p.segments.map((s) => s.embedding), constants.HDBSCAN_MIN_CLUSTER_SIZE, constants.HDBSCAN_MIN_SAMPLES);
  const noise = r.noiseCount / p.segments.length;
  const link = new Set(clusterSegmentsToGroups(p.segments, 0, new Set(), constants.CLUSTER_MERGE_SIM)).size;
  const linkCL = new Set(clusterSegmentsToGroups(p.segments, 0, p.cannotLink, constants.CLUSTER_MERGE_SIM)).size;
  console.log(
    `${p.name.padEnd(30)} ${String(p.segments.length).padStart(4)}  ${String(r.clusterCount).padStart(3)}  ` +
    `${(noise*100).toFixed(1).padStart(5)}%  ${String(link).padStart(4)}  ${String(linkCL).padStart(7)}  ${p.cannotLink.size}`
  );
}
