// Are there small clusters that sit orthogonal to every voice, and are they the jingle?
//
// A 1.7 s outro of instrumental music became a speaker row on 2026-08-21, at cosine 0.053
// to the one person in the recording. Different SPEAKERS sit at a median of 0.182 and a
// p99 of 0.603 to each other (see docs/TUNING.md), so 0.05 is not somewhere a voice lives.
// One example is not a rule, so this asks the recorded pools how common it is and whether
// such clusters land where a signature tune would.
import { readdirSync, readFileSync, writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { pathToFileURL, fileURLToPath } from "node:url";
import * as esbuild from "esbuild";
// Resolved from this file, so the checkout can be moved or cloned anywhere.
const ROOT = fileURLToPath(new URL("../../../", import.meta.url)).replace(/\\/g, "/").replace(/\/$/, "");
const SRC = `${ROOT}/src/workers/speaker`;
// gallery and math moved to src/voice - the background enforces the same policy.
const VOICE = `${ROOT}/src/voice`;
const sc = mkdtempSync(path.join(tmpdir(), "tiny-"));
const e = path.join(sc, "e.ts");
writeFileSync(e, [
  `export { hdbscan } from "${SRC}/hdbscan.ts";`,
  `export { clusterSegmentsToGroups } from "${SRC}/clustering.ts";`,
  `export { cosineSimilarity, normalizeVector } from "${VOICE}/math.ts";`,
  `export * as constants from "${SRC}/constants.ts";`
].join("\n"));
const o = path.join(sc, "b.mjs");
await esbuild.build({ entryPoints: [e], bundle: true, format: "esm", outfile: o, logLevel: "silent" });
globalThis.self ??= { location: { href: "file:///w.js" } };
const { hdbscan, clusterSegmentsToGroups, cosineSimilarity, normalizeVector, constants } = await import(pathToFileURL(o).href);
const log = console.log; console.debug = () => {}; console.warn = () => {};

const files = process.argv.slice(2);
log("pool                            segs  clusters  | cluster durations and how isolated they are");
for (const f of files) {
  const d = JSON.parse(readFileSync(f, "utf8"));
  const dump = (d.diagnostics?.speakers ?? d.diagnostics?.diarization)?.dump;
  if (!dump) { log(`${path.basename(f)}: no dump`); continue; }
  const raw = Buffer.from(dump.embeddings, "base64");
  const flat = new Float32Array(raw.buffer, raw.byteOffset, dump.count * dump.dim);
  const first = new Map();
  for (const t of dump.turns) if (!first.has(t.segmentIndex)) first.set(t.segmentIndex, t.startMs);
  const segs = Array.from({ length: dump.count }, (_, i) => ({
    embedding: flat.subarray(i * dump.dim, (i + 1) * dump.dim),
    committedSec: dump.weights?.[i] ?? 0.5, startMs: first.get(i) ?? 0
  }));
  // The shipped Stop-time decision.
  const r = hdbscan(segs.map((s) => s.embedding), constants.HDBSCAN_MIN_CLUSTER_SIZE, constants.HDBSCAN_MIN_SAMPLES);
  const noise = r.noiseCount / segs.length;
  const labels = r.clusterCount === 0 || noise > constants.HDBSCAN_MAX_NOISE_FRACTION
    ? clusterSegmentsToGroups(segs, 0, new Set(), constants.CLUSTER_MERGE_SIM)
    : r.labels;

  const groups = new Map();
  labels.forEach((l, i) => { if (!groups.has(l)) groups.set(l, []); groups.get(l).push(i); });
  const centroid = (idx) => {
    const sum = new Float32Array(dump.dim); 
    for (const i of idx) { const w = Math.max(segs[i].committedSec, 0.1); for (let j = 0; j < dump.dim; j++) sum[j] += segs[i].embedding[j] * w; }
    return normalizeVector(sum);
  };
  const cents = [...groups.entries()].map(([l, idx]) => ({ l, idx, c: centroid(idx), secs: idx.reduce((s, i) => s + segs[i].committedSec, 0) }));
  const last = Math.max(...segs.map((s) => s.startMs));
  const durs = cents.map((g) => g.secs).sort((a, b) => a - b);
  const sims = cents.map((g) => {
    const others = cents.filter((x) => x.l !== g.l);
    return others.length ? Math.max(...others.map((x) => cosineSimilarity(g.c, x.c))) : 1;
  });
  const under = (t) => durs.filter((d) => d < t).length;
  const orth = cents.filter((_, i) => sims[i] < 0.15).length;
  log(
    `${path.basename(f).slice(0, 30).padEnd(30)} ${String(segs.length).padStart(5)} ${String(cents.length).padStart(8)}  ` +
    `| shortest ${durs[0].toFixed(1)}s  under 2s: ${under(2)}  under 5s: ${under(5)}  under 10s: ${under(10)}  orthogonal(<0.15): ${orth}`
  );
}
