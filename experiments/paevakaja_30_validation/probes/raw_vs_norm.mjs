// Is AS-norm still earning its keep, or would a raw cosine threshold do the whole job?
//
// Per pool: the lowest score among the clear matches and the highest among the clear
// non-matches, in BOTH scales. A threshold is only as good as how little that boundary
// moves between recordings - a score that separates well inside one pool but whose cut
// point drifts across pools cannot be given a fixed number.
import { readFileSync, writeFileSync, mkdtempSync, readdirSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { pathToFileURL, fileURLToPath } from "node:url";
import * as esbuild from "esbuild";
// Resolved from this file, so the checkout can be moved or cloned anywhere.
const ROOT = fileURLToPath(new URL("../../../", import.meta.url)).replace(/\\/g, "/").replace(/\/$/, "");

const SRC = `${ROOT}/src/workers/speaker`;
const scratch = mkdtempSync(path.join(tmpdir(), "rv-"));
const entry = path.join(scratch, "e.ts");
writeFileSync(entry, [
  `export { hdbscan } from "${SRC}/hdbscan.ts";`,
  `export { buildProfile, longRunMembers } from "${SRC}/profiles.ts";`,
  `export { cohortFromFlat, cohortStats, normalizedScore } from "${SRC}/asnorm.ts";`,
  `export * as constants from "${SRC}/constants.ts";`
].join("\n"));
const out = path.join(scratch, "b.mjs");
await esbuild.build({ entryPoints: [entry], bundle: true, format: "esm", outfile: out, logLevel: "silent" });
globalThis.self ??= { location: { href: "file:///worker.js" } };
const { hdbscan, buildProfile, longRunMembers, cohortFromFlat, cohortStats, normalizedScore, constants } =
  await import(pathToFileURL(out).href);

const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i += 1) s += a[i] * b[i]; return s; };
const unit = (v) => { const f = Float32Array.from(v); let n = 0; for (const x of f) n += x * x; n = Math.sqrt(n) || 1; for (let i = 0; i < f.length; i += 1) f[i] /= n; return f; };

const cohortBytes = readFileSync(path.join(SRC, "../../../public/models/cohort/cohort.bin"));
const cohort = cohortFromFlat(new Float32Array(cohortBytes.buffer, cohortBytes.byteOffset, cohortBytes.length / 4), 192);
const store = JSON.parse(readFileSync(process.argv[2], "utf8"))
  .map((p) => { const c = unit(p.centroid); return { name: p.name, centroid: c, stats: cohortStats(c, cohort, constants.COHORT_TOP_K) }; });

// Labels nothing by hand. A cluster whose best cosine is at least MATCH is the same person
// by any reading; below MISS it is not. The band between is left out of the boundary
// arithmetic and printed separately - those are the cases the thresholds have to decide.
const MATCH = 0.8;
const MISS = 0.7;

const perPool = [];
for (const file of readdirSync("../out/pools").filter((f) => f.endsWith(".json"))) {
  const d = JSON.parse(readFileSync(path.join("../out/pools", file), "utf8"));
  const dump = (d.diagnostics.speakers ?? d.diagnostics.diarization).dump;
  const raw = Buffer.from(dump.embeddings, "base64");
  const flat = new Float32Array(raw.buffer, raw.byteOffset, dump.count * dump.dim);
  const first = new Map();
  for (const t of dump.turns) if (!first.has(t.segmentIndex)) first.set(t.segmentIndex, t.startMs);
  const segments = Array.from({ length: dump.count }, (_, i) => ({
    embedding: flat.subarray(i * dump.dim, (i + 1) * dump.dim),
    committedSec: dump.weights[i],
    startMs: first.get(i) ?? i
  }));
  const labels = hdbscan(segments.map((s) => s.embedding), constants.HDBSCAN_MIN_CLUSTER_SIZE, constants.HDBSCAN_MIN_SAMPLES);
  const groupOf = labels.labels.map((l) => (l < 0 ? 0 : l));
  const clean = longRunMembers(segments, (i) => groupOf[i], constants.PROFILE_MIN_RUN_SECONDS);
  const rows = [];
  for (const g of [...new Set(groupOf)]) {
    const members = [];
    for (let i = 0; i < groupOf.length; i += 1) if (groupOf[i] === g) members.push(i);
    const cm = members.filter((i) => clean.has(i));
    const print = buildProfile(segments, cm.length ? cm : members);
    if (!print) continue;
    const c = unit(print.centroid);
    const stats = cohortStats(c, cohort, constants.COHORT_TOP_K);
    let best = null;
    for (const k of store) {
      const cos = dot(c, k.centroid);
      const z = normalizedScore(cos, k.stats, stats);
      if (!best || z > best.z) best = { name: k.name, cos, z };
    }
    rows.push({ g, sec: print.seconds, cohortMean: stats.mean, cohortStd: stats.std, ...best });
  }
  perPool.push({ pool: file.replace(".json", ""), rows });
}

const f = (x, w = 5) => x.toFixed(2).padStart(w);
console.log("per pool: lowest clear MATCH (cos>=0.8) and highest clear MISS (cos<0.7)\n");
console.log("pool                                 cohort mean   | cos: miss  match | z: miss  match");
const bounds = { cosMiss: [], cosMatch: [], zMiss: [], zMatch: [] };
for (const { pool, rows } of perPool) {
  const match = rows.filter((r) => r.cos >= MATCH);
  const miss = rows.filter((r) => r.cos < MISS);
  const meanRange = `${f(Math.min(...rows.map((r) => r.cohortMean)), 4)}-${f(Math.max(...rows.map((r) => r.cohortMean)), 4)}`;
  const cosMiss = miss.length ? Math.max(...miss.map((r) => r.cos)) : NaN;
  const cosMatch = match.length ? Math.min(...match.map((r) => r.cos)) : NaN;
  const zMiss = miss.length ? Math.max(...miss.map((r) => r.z)) : NaN;
  const zMatch = match.length ? Math.min(...match.map((r) => r.z)) : NaN;
  if (miss.length) { bounds.cosMiss.push(cosMiss); bounds.zMiss.push(zMiss); }
  if (match.length) { bounds.cosMatch.push(cosMatch); bounds.zMatch.push(zMatch); }
  console.log(`${pool.padEnd(34)} ${meanRange}   |     ${f(cosMiss)} ${f(cosMatch)} |   ${f(zMiss)} ${f(zMatch)}`);
}

const spread = (a) => (a.length ? (Math.max(...a) - Math.min(...a)) : NaN);
console.log("\nhow far the boundary moves between pools (smaller is a threshold that transfers):");
console.log(`  cosine: misses top out over a range of ${spread(bounds.cosMiss).toFixed(3)}, matches bottom out over ${spread(bounds.cosMatch).toFixed(3)}`);
console.log(`  z     : misses top out over a range of ${spread(bounds.zMiss).toFixed(3)}, matches bottom out over ${spread(bounds.zMatch).toFixed(3)}`);
console.log(`\n  worst case gap, cosine: ${(Math.min(...bounds.cosMatch) - Math.max(...bounds.cosMiss)).toFixed(3)}`);
console.log(`  worst case gap, z     : ${(Math.min(...bounds.zMatch) - Math.max(...bounds.zMiss)).toFixed(3)}`);

const grey = perPool.flatMap(({ pool, rows }) => rows.filter((r) => r.cos >= MISS && r.cos < MATCH).map((r) => ({ pool, ...r })));
console.log(`\nthe undecided band, cos ${MISS}-${MATCH} (${grey.length} clusters):`);
for (const r of grey.sort((a, b) => b.cos - a.cos)) {
  console.log(`  ${r.pool.padEnd(34)} c${String(r.g).padStart(2)} ${r.sec.toFixed(0).padStart(4)}s  ${r.name.padEnd(16)} cos ${r.cos.toFixed(3)}  z ${r.z.toFixed(2)}`);
}
