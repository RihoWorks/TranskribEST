// How often is a Stop-time cluster NOT one voice? That is how often a name would be
// withheld if identification asked the same question storage already asks.
import { readdirSync, readFileSync, writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { pathToFileURL, fileURLToPath } from "node:url";
import * as esbuild from "esbuild";
// Resolved from this file, so the checkout can be moved or cloned anywhere.
const ROOT = fileURLToPath(new URL("../../../", import.meta.url)).replace(/\\/g, "/").replace(/\/$/, "");
const SRC = `${ROOT}/src/workers/speaker`;
const sc = mkdtempSync(path.join(tmpdir(), "mx-"));
const e = path.join(sc, "e.ts");
writeFileSync(e, [
  `export { hdbscan } from "${SRC}/hdbscan.ts";`,
  `export { clusterSegmentsToGroups } from "${SRC}/clustering.ts";`,
  `export { buildProfile, longRunMembers } from "${SRC}/profiles.ts";`,
  `export * as constants from "${SRC}/constants.ts";`
].join("\n"));
const o = path.join(sc, "b.mjs");
await esbuild.build({ entryPoints: [e], bundle: true, format: "esm", outfile: o, logLevel: "silent" });
globalThis.self ??= { location: { href: "file:///w.js" } };
const { hdbscan, clusterSegmentsToGroups, buildProfile, longRunMembers, constants } = await import(pathToFileURL(o).href);
const log = console.log; console.debug = () => {}; console.warn = () => {};

let totalClusters = 0, belowBar = 0, secsAll = 0, secsBelow = 0;
log("pool                            clusters  below 0.75  their share of speech");
for (const f of process.argv.slice(2)) {
  const d = JSON.parse(readFileSync(f, "utf8"));
  const dump = (d.diagnostics?.speakers ?? d.diagnostics?.diarization)?.dump;
  if (!dump) continue;
  const raw = Buffer.from(dump.embeddings, "base64");
  const flat = new Float32Array(raw.buffer, raw.byteOffset, dump.count * dump.dim);
  const first = new Map();
  for (const t of dump.turns) if (!first.has(t.segmentIndex)) first.set(t.segmentIndex, t.startMs);
  const segs = Array.from({ length: dump.count }, (_, i) => ({
    embedding: flat.subarray(i * dump.dim, (i + 1) * dump.dim),
    committedSec: dump.weights?.[i] ?? 0.5, startMs: first.get(i) ?? 0
  }));
  const r = hdbscan(segs.map((s) => s.embedding), constants.HDBSCAN_MIN_CLUSTER_SIZE, constants.HDBSCAN_MIN_SAMPLES);
  const noise = r.noiseCount / segs.length;
  const labels = r.clusterCount === 0 || noise > constants.HDBSCAN_MAX_NOISE_FRACTION
    ? clusterSegmentsToGroups(segs, 0, new Set(), constants.CLUSTER_MERGE_SIM) : r.labels;
  const groups = new Map();
  labels.forEach((l, i) => { if (!groups.has(l)) groups.set(l, []); groups.get(l).push(i); });
  // Identification scores the WHOLE cluster, so the coherence question is asked of the
  // whole cluster too - not of the long-run subset a stored print is built from.
  let below = 0, secs = 0, secsB = 0;
  for (const [, idx] of groups) {
    const p = buildProfile(segs, idx);
    const s = idx.reduce((t, i) => t + segs[i].committedSec, 0);
    secs += s;
    if (p && p.coherence < constants.PROFILE_MIN_COHERENCE) { below += 1; secsB += s; }
  }
  totalClusters += groups.size; belowBar += below; secsAll += secs; secsBelow += secsB;
  log(`${path.basename(f).slice(0,30).padEnd(30)} ${String(groups.size).padStart(8)}  ${String(below).padStart(10)}  ${(secsB/Math.max(1,secs)*100).toFixed(1)}%`);
}
log(`\nall pools: ${belowBar}/${totalClusters} clusters below the bar, holding ${(secsBelow/secsAll*100).toFixed(1)}% of the speech`);
