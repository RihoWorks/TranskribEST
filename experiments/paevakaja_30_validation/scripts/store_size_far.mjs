// How many PEOPLE can the store hold before somebody gets the wrong name?
//
// MAX_STORED_VOICES = 50 was picked from a false-accept rate of 0.446%, measured on the
// AS-norm z-scale that was removed on 2026-08-22. The arithmetic behind it - 1-(1-FAR)^N -
// is still right; the FAR it was fed is not. So the cap is a number inherited from a
// scoring scheme that no longer exists.
//
// This measures the rate the shipped bar actually produces, and how it grows with N.
//
// The store is synthetic and built from the pools themselves: one cluster centroid per
// "person", drawn from pools OTHER than the one being tested. That is the whole trick -
// every match it finds is by construction a false accept, because the person cannot be in
// a recording they were not drawn from.
//
// EXCEPT THAT THE TRICK DOES NOT HOLD ON THIS MATERIAL, and the number below is an upper
// bound rather than a rate (established 2026-08-23). Two reasons, one fixed and one not:
//
//   Fixed: "another pool" was counting repeat captures of the SAME show as strangers, and
//   folding every unplaced segment into a single extra cluster that scored high against
//   anything. Together those two were most of the number - 16.7% became 5.0% at N=10.
//
//   Not fixed: Päevakaja anchors recur across episodes. A different SHOW is not a
//   different person, so some of what remains is genuine recognition counted as failure.
//   The annotation names 7 people appearing in more than one of the six shows we hold
//   pools for, and cross_show_truth.mjs puts the impostor maximum at 0.751 against these
//   clusters' 0.977 - the gap is impure clusters and recurring people, not the bar.
//
// Use cross_show_truth.mjs for the rate. This one is for the SHAPE: how the best-of-N
// score climbs with N, which is the part that does not need identity truth.
import { readFileSync, writeFileSync, mkdtempSync, readdirSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { pathToFileURL, fileURLToPath } from "node:url";
import * as esbuild from "esbuild";
// Resolved from this file, so the checkout can be moved or cloned anywhere.
const ROOT = fileURLToPath(new URL("../../../", import.meta.url)).replace(/\\/g, "/").replace(/\/$/, "");

const SRC = `${ROOT}/src/workers/speaker`;
const VOICE = `${ROOT}/src/voice`;
const scratch = mkdtempSync(path.join(tmpdir(), "ssf-"));
const entry = path.join(scratch, "e.ts");
writeFileSync(entry, [
  `export { hdbscan } from "${SRC}/hdbscan.ts";`,
  `export { buildProfile, longRunMembers } from "${SRC}/profiles.ts";`,
  `export { cosineSimilarity } from "${VOICE}/math.ts";`,
  `export * as constants from "${SRC}/constants.ts";`
].join("\n"));
const out = path.join(scratch, "b.mjs");
await esbuild.build({ entryPoints: [entry], bundle: true, format: "esm", outfile: out, logLevel: "silent" });
globalThis.self ??= { location: { href: "file:///worker.js" } };
const { hdbscan, buildProfile, longRunMembers, cosineSimilarity, constants } = await import(pathToFileURL(out).href);

const BAR = constants.IDENTIFY_COSINE_THRESHOLD;

// Every pool's clusters, as the shipped pass would build them.
const pools = [];
for (const file of readdirSync("../out/pools").filter((f) => f.endsWith(".json"))) {
  const d = JSON.parse(readFileSync(path.join("../out/pools", file), "utf8"));
  const dump = (d.diagnostics.speakers ?? d.diagnostics.diarization).dump;
  const raw = Buffer.from(dump.embeddings, "base64");
  const flat = new Float32Array(raw.buffer, raw.byteOffset, dump.count * dump.dim);
  const first = new Map();
  for (const t of dump.turns) if (!first.has(t.segmentIndex)) first.set(t.segmentIndex, t.startMs);
  const segments = Array.from({ length: dump.count }, (_, i) => ({
    embedding: flat.subarray(i * dump.dim, (i + 1) * dump.dim),
    committedSec: dump.weights?.[i] ?? 0.5,
    startMs: first.get(i) ?? i
  }));
  const labels = hdbscan(segments.map((s) => s.embedding), constants.HDBSCAN_MIN_CLUSTER_SIZE, constants.HDBSCAN_MIN_SAMPLES);
  // Unplaced segments are DROPPED, not folded into group 0. Mapping every -1 onto 0 built
  // one extra "cluster" out of everything HDBSCAN refused to place, and then collided it
  // with the real cluster 0. That object is a blend of every voice in the recording, it
  // scores high against almost anything, and it was in every store this measured.
  const groupOf = labels.labels;
  const clean = longRunMembers(segments, (i) => groupOf[i], constants.PROFILE_MIN_RUN_SECONDS);
  const clusters = [];
  for (const g of new Set(groupOf.filter((l) => l >= 0))) {
    const members = [];
    for (let i = 0; i < groupOf.length; i += 1) if (groupOf[i] === g) members.push(i);
    const cm = members.filter((i) => clean.has(i));
    const print = buildProfile(segments, cm.length ? cm : members);
    if (print) clusters.push({ centroid: print.centroid, seconds: print.seconds });
  }
  // The SHOW, not the capture. Four of these pools are repeat captures of nr-22088 and two
  // of nr-22143, and "a pool that is not this one" counted those as strangers - so the same
  // person, recorded twice, was scored as a false accept every time. That is a genuine
  // match by any definition, and it was the largest term in the number this printed.
  const pool = file.replace(".json", "");
  const show = pool.replace(/_(r\d+|teine_jooks|full)$/, "");
  pools.push({ pool, show, clusters });
}
const total = pools.reduce((n, p) => n + p.clusters.length, 0);
console.log(`${pools.length} pools, ${total} clusters, bar cos ${BAR}\n`);

// Deterministic shuffle, so a rerun reports the same numbers.
function seeded(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Every cluster's best score against a store of `size` strangers, repeated over `trials`
// different random stores. Strangers come from other pools only.
function measure(size, trials) {
  const random = seeded(size * 7919 + 13);
  let compared = 0;
  let accepted = 0;
  let worst = -Infinity;
  const perCluster = [];
  for (const target of pools) {
    const strangers = pools.filter((p) => p.show !== target.show).flatMap((p) => p.clusters);
    if (strangers.length < size) continue;
    for (const cluster of target.clusters) {
      for (let t = 0; t < trials; t += 1) {
        // Sample `size` distinct strangers.
        const picked = new Set();
        while (picked.size < size) picked.add(Math.floor(random() * strangers.length));
        let best = -Infinity;
        for (const index of picked) {
          best = Math.max(best, cosineSimilarity(cluster.centroid, strangers[index].centroid));
        }
        compared += 1;
        if (best >= BAR) accepted += 1;
        worst = Math.max(worst, best);
        perCluster.push(best);
      }
    }
  }
  perCluster.sort((a, b) => a - b);
  const q = (p) => perCluster[Math.min(perCluster.length - 1, Math.floor(p * perCluster.length))];
  return { compared, accepted, worst, p50: q(0.5), p95: q(0.95), p99: q(0.99) };
}

console.log("store size = how many STRANGERS a cluster is scored against.");
console.log("A match is a false accept by construction: none of them is in this recording.\n");
console.log("     N   trials   cluster-passes   rate      p50    p95    p99    worst");
for (const size of [10, 25, 50, 100, 200, 400]) {
  const trials = size <= 50 ? 40 : 20;
  const r = measure(size, trials);
  if (r.compared === 0) {
    console.log(`  ${String(size).padStart(4)}   (not enough strangers to fill a store this size)`);
    continue;
  }
  console.log(
    `  ${String(size).padStart(4)}  ${String(trials).padStart(6)}   ${String(r.accepted).padStart(6)}/${String(r.compared).padEnd(7)}  ` +
      `${((r.accepted / r.compared) * 100).toFixed(3)}%   ${r.p50.toFixed(3)}  ${r.p95.toFixed(3)}  ${r.p99.toFixed(3)}  ${r.worst.toFixed(3)}`
  );
}
