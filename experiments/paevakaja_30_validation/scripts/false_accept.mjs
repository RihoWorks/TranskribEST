// Why does a cluster clear z=3.0 against a stored voice of the other gender?
//
// Replays the shipped pass against the USER'S OWN exported store, and prints, per cluster,
// the raw cosine next to the normalised score and the cohort statistics behind it. If a
// low cosine is arriving as a high z, the inflation is in the normalisation, not the
// embeddings.
import { readFileSync, writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { pathToFileURL, fileURLToPath } from "node:url";
import * as esbuild from "esbuild";
// Resolved from this file, so the checkout can be moved or cloned anywhere.
const ROOT = fileURLToPath(new URL("../../../", import.meta.url)).replace(/\\/g, "/").replace(/\/$/, "");

const SRC = `${ROOT}/src/workers/speaker`;
const scratch = mkdtempSync(path.join(tmpdir(), "fa-"));
const entry = path.join(scratch, "e.ts");
writeFileSync(entry, [
  `export { hdbscan } from "${SRC}/hdbscan.ts";`,
  `export { buildProfile, longRunMembers } from "${SRC}/profiles.ts";`,
  `export { cohortFromFlat, cohortStats, normalizedScore, IDENTITY_STATS } from "${SRC}/asnorm.ts";`,
  `export * as constants from "${SRC}/constants.ts";`
].join("\n"));
const out = path.join(scratch, "b.mjs");
await esbuild.build({ entryPoints: [entry], bundle: true, format: "esm", outfile: out, logLevel: "silent" });
globalThis.self ??= { location: { href: "file:///worker.js" } };
const { hdbscan, buildProfile, longRunMembers, cohortFromFlat, cohortStats, normalizedScore, IDENTITY_STATS, constants } =
  await import(pathToFileURL(out).href);

const store = JSON.parse(readFileSync(process.argv[3], "utf8"));
const d = JSON.parse(readFileSync(process.argv[2], "utf8"));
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
const groups = [...new Set(groupOf)].sort((a, b) => a - b);

const cohortBytes = readFileSync(path.join(SRC, "../../../public/models/cohort/cohort.bin"));
const cohort = cohortFromFlat(
  new Float32Array(cohortBytes.buffer, cohortBytes.byteOffset, cohortBytes.length / 4),
  192
);
console.log(`cohort: ${cohort.count} prints, top-K ${constants.COHORT_TOP_K}, bar ${constants.IDENTIFY_NORM_THRESHOLD}`);

const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i += 1) s += a[i] * b[i]; return s; };
const unit = (v) => { const f = Float32Array.from(v); let n = 0; for (const x of f) n += x * x; n = Math.sqrt(n) || 1; for (let i = 0; i < f.length; i += 1) f[i] /= n; return f; };

const known = store.map((p) => ({ ...p, centroid: unit(p.centroid), stats: cohortStats(unit(p.centroid), cohort, constants.COHORT_TOP_K) }));
console.log("\nstored voices - how the cohort sees each one:");
for (const k of known) {
  console.log(`  ${k.name.padEnd(18)} ${k.seconds.toFixed(0).padStart(4)}s  cohort mean ${k.stats.mean.toFixed(3)} std ${k.stats.std.toFixed(3)}`);
}

const clean = longRunMembers(segments, (i) => groupOf[i], constants.PROFILE_MIN_RUN_SECONDS);
console.log("\nclusters:");
for (const g of groups) {
  const members = [];
  for (let i = 0; i < groupOf.length; i += 1) if (groupOf[i] === g) members.push(i);
  const cleanMembers = members.filter((i) => clean.has(i));
  const print = buildProfile(segments, cleanMembers.length ? cleanMembers : members);
  if (!print) { console.log(`  cluster ${g}: no profile`); continue; }
  const c = unit(print.centroid);
  const stats = cohortStats(c, cohort, constants.COHORT_TOP_K);
  const scored = known
    .map((k) => ({ name: k.name, cos: dot(c, k.centroid), z: normalizedScore(dot(c, k.centroid), k.stats, stats) }))
    .sort((a, b) => b.z - a.z);
  const best = scored[0];
  const flagged = best.z >= constants.IDENTIFY_NORM_THRESHOLD ? "  <== NAMED" : "";
  console.log(
    `  cluster ${String(g).padStart(2)}  ${print.seconds.toFixed(0).padStart(4)}s  coh ${print.coherence.toFixed(3)}  ` +
      `cohort mean ${stats.mean.toFixed(3)} std ${stats.std.toFixed(3)}  ->  ` +
      `${best.name} cos ${best.cos.toFixed(3)} z ${best.z.toFixed(2)}${flagged}`
  );
  if (flagged) {
    for (const s of scored.slice(1, 4)) console.log(`${" ".repeat(20)}runner-up ${s.name.padEnd(18)} cos ${s.cos.toFixed(3)} z ${s.z.toFixed(2)}`);
  }
}
