// What cosine does the bar of 3.0 actually admit?
//
// Every cluster in every saved pool, scored against the user's own exported store, with the
// raw cosine printed next to the normalised score. The question is not whether genuine
// matches pass - it is how close the best NON-match gets to the bar.
import { readFileSync, writeFileSync, mkdtempSync, readdirSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { pathToFileURL, fileURLToPath } from "node:url";
import * as esbuild from "esbuild";
// Resolved from this file, so the checkout can be moved or cloned anywhere.
const ROOT = fileURLToPath(new URL("../../../", import.meta.url)).replace(/\\/g, "/").replace(/\/$/, "");

const SRC = `${ROOT}/src/workers/speaker`;
const scratch = mkdtempSync(path.join(tmpdir(), "am-"));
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

const dir = "../out/pools";
const rows = [];
for (const file of readdirSync(dir).filter((f) => f.endsWith(".json"))) {
  const d = JSON.parse(readFileSync(path.join(dir, file), "utf8"));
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
  for (const g of [...new Set(groupOf)].sort((a, b) => a - b)) {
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
    rows.push({ pool: file.replace(".json", ""), g, sec: print.seconds, coh: print.coherence, ...best });
  }
}

const bar = constants.IDENTIFY_NORM_THRESHOLD;
const over = rows.filter((r) => r.z >= bar).sort((a, b) => b.z - a.z);
console.log(`${rows.length} clusters over ${new Set(rows.map((r) => r.pool)).size} pools, bar z=${bar}\n`);
console.log(`clusters clearing the bar: ${over.length}`);
for (const r of over) {
  console.log(`  ${r.pool.padEnd(34)} c${String(r.g).padStart(2)} ${r.sec.toFixed(0).padStart(4)}s coh ${r.coh.toFixed(3)}  ${r.name.padEnd(16)} cos ${r.cos.toFixed(3)}  z ${r.z.toFixed(2)}`);
}

const band = (lo, hi) => rows.filter((r) => r.cos >= lo && r.cos < hi);
console.log("\ncosine band -> how many, and the highest z any of them reached:");
for (const [lo, hi] of [[0, 0.3], [0.3, 0.4], [0.4, 0.5], [0.5, 0.6], [0.6, 0.7], [0.7, 0.8], [0.8, 1.01]]) {
  const b = band(lo, hi);
  if (!b.length) continue;
  const maxZ = Math.max(...b.map((r) => r.z));
  const passed = b.filter((r) => r.z >= bar).length;
  console.log(`  cos ${lo.toFixed(1)}-${hi.toFixed(1)}  n=${String(b.length).padStart(3)}  max z ${maxZ.toFixed(2).padStart(5)}  cleared the bar: ${passed}`);
}
