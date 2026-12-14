// Does a cluster stand out INSIDE its own recording?
//
// For every cluster, its cosine to the identity it claims, and the best cosine any OTHER
// cluster of the same recording reaches to that same identity. The margin between them is
// a within-recording comparison that needs no cohort and no variance estimate - the
// rank-based half of the AS-norm idea, without the part that failed.
//
// The question this settles: do the two known false accepts stand out inside their own
// recording, or do they sink into it - and do the genuine matches stand out?
import { readFileSync, writeFileSync, mkdtempSync, readdirSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { pathToFileURL, fileURLToPath } from "node:url";
import * as esbuild from "esbuild";
// Resolved from this file, so the checkout can be moved or cloned anywhere.
const ROOT = fileURLToPath(new URL("../../../", import.meta.url)).replace(/\\/g, "/").replace(/\/$/, "");

const SRC = `${ROOT}/src/workers/speaker`;
// gallery and math moved to src/voice - the background enforces the same policy.
const VOICE = `${ROOT}/src/voice`;
const scratch = mkdtempSync(path.join(tmpdir(), "wrm-"));
const entry = path.join(scratch, "e.ts");
writeFileSync(entry, [
  `export { hdbscan } from "${SRC}/hdbscan.ts";`,
  `export { buildProfile, longRunMembers } from "${SRC}/profiles.ts";`,
  `export { groupByIdentity, identityCentroid } from "${VOICE}/gallery.ts";`,
  `export { cosineSimilarity } from "${VOICE}/math.ts";`,
  `export * as constants from "${SRC}/constants.ts";`
].join("\n"));
const out = path.join(scratch, "b.mjs");
await esbuild.build({ entryPoints: [entry], bundle: true, format: "esm", outfile: out, logLevel: "silent" });
globalThis.self ??= { location: { href: "file:///worker.js" } };
const { hdbscan, buildProfile, longRunMembers, groupByIdentity, identityCentroid, cosineSimilarity, constants } =
  await import(pathToFileURL(out).href);

const store = JSON.parse(readFileSync(process.argv[2], "utf8")).map((p) => ({
  id: p.id,
  name: p.name,
  identity: p.identity,
  centroid: Float32Array.from(p.centroid),
  seconds: p.seconds
}));
const identities = [...groupByIdentity(store)].map(([key, prints]) => ({
  key,
  name: prints.find((p) => p.name)?.name ?? key,
  centroid: identityCentroid(prints)
}));

const BAR = constants.IDENTIFY_COSINE_THRESHOLD;
const rows = [];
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

  // One centroid per cluster, built the same way identifyClusters builds it.
  const clusters = [];
  for (const g of [...new Set(groupOf)].sort((a, b) => a - b)) {
    const members = [];
    for (let i = 0; i < groupOf.length; i += 1) if (groupOf[i] === g) members.push(i);
    const cm = members.filter((i) => clean.has(i));
    const print = buildProfile(segments, cm.length ? cm : members);
    if (!print) continue;
    let sec = 0;
    for (const m of members) sec += segments[m].committedSec;
    clusters.push({ g, sec, centroid: print.centroid });
  }
  // cos[clusterIndex][identityIndex], computed once.
  const cos = clusters.map((c) => identities.map((id) => cosineSimilarity(c.centroid, id.centroid)));
  for (let i = 0; i < clusters.length; i += 1) {
    let bi = 0;
    for (let k = 1; k < identities.length; k += 1) if (cos[i][k] > cos[i][bi]) bi = k;
    // The best any OTHER cluster of this recording reaches to the SAME person.
    let runner = -Infinity;
    for (let j = 0; j < clusters.length; j += 1) if (j !== i) runner = Math.max(runner, cos[j][bi]);
    rows.push({
      pool: file.replace(".json", ""),
      g: clusters[i].g,
      sec: clusters[i].sec,
      name: identities[bi].name,
      cos: cos[i][bi],
      runner,
      clusters: clusters.length
    });
  }
}

const named = rows.filter((r) => r.cos >= BAR).sort((a, b) => b.cos - a.cos);
const known = rows.filter((r) => r.cos < BAR);
const m = (r) => r.cos - r.runner;
console.log(`146 clusters, naming bar cos ${BAR}\n`);
console.log("clusters the SHIPPED bar names - do they stand out inside their own recording?");
console.log("pool                              clu  cos    2nd best in pool   margin");
for (const r of named) {
  console.log(
    `${r.pool.padEnd(32)} c${String(r.g).padStart(2)}  ${r.cos.toFixed(3)}   ${r.runner.toFixed(3)} (${String(r.clusters).padStart(2)} clusters)   ${m(r) >= 0 ? "+" : ""}${m(r).toFixed(3)}  ${r.name}`
  );
}

// The two known false accepts: cosine 0.643 to Jüri Sepp, in both captures of nr-22143.
console.log("\nthe two measured FALSE accepts (they cleared the old z bar at cos 0.643):");
for (const r of rows.filter((x) => x.pool.startsWith("paevakaja-nr-22143") && x.cos > 0.6 && x.cos < 0.7)) {
  console.log(
    `${r.pool.padEnd(32)} c${String(r.g).padStart(2)}  ${r.cos.toFixed(3)}   ${r.runner.toFixed(3)}   ${m(r) >= 0 ? "+" : ""}${m(r).toFixed(3)}  ${r.name}`
  );
}

const q = (a, p) => { const s = [...a].sort((x, y) => x - y); return s[Math.min(s.length - 1, Math.floor(p * s.length))]; };
const nm = named.map(m);
const km = known.map(m);
console.log("\nmargin distribution (cos to the claimed person, minus the best any other cluster reaches):");
console.log(`  the ${named.length} named    : min ${Math.min(...nm).toFixed(3)}  p25 ${q(nm, 0.25).toFixed(3)}  median ${q(nm, 0.5).toFixed(3)}  max ${Math.max(...nm).toFixed(3)}`);
console.log(`  the ${known.length} unnamed : min ${Math.min(...km).toFixed(3)}  median ${q(km, 0.5).toFixed(3)}  p75 ${q(km, 0.75).toFixed(3)}  p95 ${q(km, 0.95).toFixed(3)}  max ${Math.max(...km).toFixed(3)}`);
console.log("\nwhat a margin rule would cost, applied ON TOP of the shipped cosine bar:");
for (const bar of [0.0, 0.05, 0.1, 0.15, 0.2, 0.3]) {
  console.log(`  margin >= ${bar.toFixed(2)}  keeps ${named.filter((r) => m(r) >= bar).length}/${named.length} of the names`);
}
