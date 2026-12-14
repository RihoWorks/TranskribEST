// The thing that was impossible yesterday: run the SHIPPED identification pass offline.
//
// identifyClusters() lived in speaker.worker.ts, which a harness cannot bundle, so every
// threshold question had to go through a live recording and a pasted console log. Now it
// lives under speaker/ and takes its stored voices as an argument, so a saved pool can be
// identified against any store, at any threshold, in a second.
import { readFileSync, writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { pathToFileURL, fileURLToPath } from "node:url";
import * as esbuild from "esbuild";
// Resolved from this file, so the checkout can be moved or cloned anywhere.
const ROOT = fileURLToPath(new URL("../../../", import.meta.url)).replace(/\\/g, "/").replace(/\/$/, "");
const SRC = `${ROOT}/src/workers/speaker`;
const scratch = mkdtempSync(path.join(tmpdir(), "ident-"));
const entry = path.join(scratch, "e.ts");
writeFileSync(entry, [
  `export { identifyClusters } from "${SRC}/identity.ts";`,
  `export { hdbscan } from "${SRC}/hdbscan.ts";`,
  `export { buildProfile, longRunMembers } from "${SRC}/profiles.ts";`,
  `export { cohortFromFlat, cohortStats, IDENTITY_STATS } from "${SRC}/asnorm.ts";`,
  `export * as constants from "${SRC}/constants.ts";`
].join("\n"));
const out = path.join(scratch, "b.mjs");
await esbuild.build({ entryPoints: [entry], bundle: true, format: "esm", outfile: out, logLevel: "silent" });
globalThis.self ??= { location: { href: "file:///worker.js" } };
const { identifyClusters, hdbscan, buildProfile, longRunMembers, cohortFromFlat, cohortStats, IDENTITY_STATS, constants } =
  await import(pathToFileURL(out).href);

const d = JSON.parse(readFileSync(process.argv[2], "utf8"));
const dump = (d.diagnostics.speakers ?? d.diagnostics.diarization).dump;
const raw = Buffer.from(dump.embeddings, "base64");
const flat = new Float32Array(raw.buffer, raw.byteOffset, dump.count * dump.dim);
const first = new Map();
for (const t of dump.turns) if (!first.has(t.segmentIndex)) first.set(t.segmentIndex, t.startMs);
const segments = Array.from({ length: dump.count }, (_, i) => ({
  embedding: flat.subarray(i * dump.dim, (i + 1) * dump.dim),
  committedSec: dump.weights[i]
}));
const startMs = Array.from({ length: dump.count }, (_, i) => first.get(i) ?? i);

const labels = hdbscan(segments.map((s) => s.embedding), constants.HDBSCAN_MIN_CLUSTER_SIZE, constants.HDBSCAN_MIN_SAMPLES);
const groupOf = labels.labels.map((l) => (l < 0 ? 0 : l));
const groups = [...new Set(groupOf)];

const cohortBytes = readFileSync("../../../public/models/cohort/cohort.bin");
const cohort = cohortFromFlat(
  new Float32Array(cohortBytes.buffer, cohortBytes.byteOffset, cohortBytes.length / 4),
  192
);
const cache = new Map();
const statsFor = (id, centroid) => {
  let s = cache.get(id);
  if (!s) { s = cohort ? cohortStats(centroid, cohort, constants.COHORT_TOP_K) : IDENTITY_STATS; cache.set(id, s); }
  return s;
};

// Enrol the two biggest clusters as if they were named people in an earlier recording,
// then ask the pass to find them again in the same pool.
const size = new Map();
for (const g of groupOf) size.set(g, (size.get(g) ?? 0) + 1);
const biggest = [...size.entries()].sort((a, b) => b[1] - a[1]).slice(0, 2).map(([g]) => g);
const clean = longRunMembers(
  segments.map((s, i) => ({ ...s, startMs: startMs[i] })),
  (i) => groupOf[i],
  constants.PROFILE_MIN_RUN_SECONDS
);
const known = [];
for (const [n, g] of biggest.entries()) {
  const members = [];
  for (let i = 0; i < groupOf.length; i += 1) if (groupOf[i] === g && clean.has(i)) members.push(i);
  const print = buildProfile(segments.map((s, i) => ({ ...s, startMs: startMs[i] })), members);
  if (print) known.push({ id: `enrolled-${n}`, name: `Person ${n + 1}`, centroid: print.centroid, seconds: print.seconds, lastHeardAt: Date.now() });
}

console.log(`${dump.count} segments, ${groups.length} clusters, enrolled ${known.length} voices`);
const result = identifyClusters(segments, groupOf, groups, startMs, { known, cohort, statsFor });
const named = [...result.matches.values()].filter((m) => m.name);
const mixed = [...result.matches.values()].filter((m) => m.notRemembered === "mixed");
console.log(`identified: ${named.length} of ${groups.length} clusters  -> ${named.map((m) => m.name).join(", ") || "(none)"}`);
console.log(`refused as mixed: ${mixed.length}`);
console.log(`store after the pass: ${result.known.length} prints (was ${known.length}), ${result.offers.length} offered`);
