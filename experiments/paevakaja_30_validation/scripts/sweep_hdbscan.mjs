// Sweep HDBSCAN's two size parameters over the captured pools.
//
// Runs the same three steps the worker takes - hdbscan, the noise fallback check, then the
// fold - so a cluster count here is a cluster count there. Reports clusters and purity per
// episode, so a setting that rescues the short recording can be checked against the
// twenty-nine that already work.
//
//   node sweep_hdbscan.mjs                 one line per (mcs, ms) over every pool
//   node sweep_hdbscan.mjs <show-substring> per-episode detail for one show
import { readdirSync, readFileSync, writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import * as esbuild from "esbuild";

const ROOT = fileURLToPath(new URL("../../../", import.meta.url)).replace(/\\/g, "/").replace(/\/$/, "");
const SRC = `${ROOT}/src/workers/speaker`;
const POOLS = `${ROOT}/experiments/paevakaja_30_validation/out/pools_30_08_2026`;
const REFCSV = `${ROOT}/experiments/paevakaja_30_validation/out/reference_30.csv`;

const scratch = mkdtempSync(path.join(tmpdir(), "sweep-"));
const entry = path.join(scratch, "e.ts");
writeFileSync(entry, [
  `export { hdbscan } from "${SRC}/hdbscan.ts";`,
  `export { foldNoiseIntoClusters } from "${SRC}/noise-fold.ts";`,
  `export { clusterSegmentsToGroups } from "${SRC}/clustering.ts";`,
  `export * as constants from "${SRC}/constants.ts";`
].join("\n"));
const out = path.join(scratch, "b.mjs");
await esbuild.build({ entryPoints: [entry], bundle: true, format: "esm", outfile: out, logLevel: "silent" });
globalThis.self ??= { location: { href: "file:///w.js" } };
const { hdbscan, clusterSegmentsToGroups, foldNoiseIntoClusters, constants } = await import(pathToFileURL(out).href);
console.debug = () => {};

// reference_30.csv is comma separated with a BOM, and reference_person carries the name.
const rows = readFileSync(REFCSV, "utf8").replace(/^\ufeff/, "").split(/\r?\n/).filter(Boolean);
const head = rows[0].split(",");
const [iShow, iStart, iEnd, iWho] = ["show_id", "start_seconds", "end_seconds", "reference_person"].map((k) => head.indexOf(k));
const REF = new Map();
for (const row of rows.slice(1)) {
  const c = row.split(",");
  if (c.length <= iWho || ["ignore", "unknown", ""].includes(c[iWho])) continue;
  const list = REF.get(c[iShow]) ?? [];
  list.push({ start: +c[iStart] * 1000, end: +c[iEnd] * 1000, who: c[iWho] });
  REF.set(c[iShow], list);
}

const pools = readdirSync(POOLS).filter((f) => f.endsWith(".json")).map((file) => {
  const d = JSON.parse(readFileSync(path.join(POOLS, file), "utf8"));
  const dump = d?.diagnostics?.speakers?.dump;
  const raw = Buffer.from(dump.embeddings, "base64");
  const flat = new Float32Array(raw.buffer, raw.byteOffset, dump.count * dump.dim);
  const segments = Array.from({ length: dump.count }, (_, i) => ({
    embedding: flat.subarray(i * dump.dim, (i + 1) * dump.dim),
    committedSec: dump.weights?.[i] ?? 0.5
  }));
  const first = new Map();
  for (const t of dump.turns) if (!first.has(t.segmentIndex)) first.set(t.segmentIndex, t.startMs);
  const show = file.replace(/\.json$/, "");
  return { file, show, segments, first, turns: dump.turns, ref: REF.get(show), people: new Set((REF.get(show) ?? []).map((s) => s.who)).size };
});

// The agglomerative path the worker already falls back to when HDBSCAN finds nothing or
// drowns in noise. On a short pool HDBSCAN has too few points to see two speakers as two
// density regions - 483 segments put Veski and Luik in one cluster - and loosening
// its size parameters was measured to cost more elsewhere than it gains here. This asks
// whether skipping it entirely on a short pool does better.
function fallbackLabels(pool) {
  return clusterSegmentsToGroups(
    pool.segments.map((s) => ({ ...s, startMs: 0 })),
    0,
    new Set(),
    constants.CLUSTER_MERGE_SIM
  );
}

function labelsFor(pool, mcs, ms) {
  const r = hdbscan(pool.segments.map((s) => s.embedding), mcs, ms);
  const noise = r.noiseCount / pool.segments.length;
  const fallback = r.clusterCount === 0 || noise > constants.HDBSCAN_MAX_NOISE_FRACTION;
  const fold = fallback
    ? { labels: clusterSegmentsToGroups(pool.segments.map((s) => ({ ...s, startMs: 0 })), 0, new Set(), constants.CLUSTER_MERGE_SIM), unplaced: 0 }
    : foldNoiseIntoClusters([...r.labels], pool.segments.map((s) => s.embedding), pool.segments.map((s) => s.committedSec));
  return { labels: fold.labels, noise, fallback };
}

function run(pool, mcs, ms) {
  const { labels, noise, fallback } = labelsFor(pool, mcs, ms);
  const counts = new Map();
  let covered = 0;
  labels.forEach((label, i) => {
    const at = pool.first.get(i);
    const who = at !== undefined && pool.ref ? pool.ref.find((x) => x.start <= at && at <= x.end)?.who : undefined;
    if (who === undefined) { return; }
    covered += 1;
    const inner = counts.get(label) ?? new Map();
    inner.set(who, (inner.get(who) ?? 0) + 1);
    counts.set(label, inner);
  });
  let correct = 0;
  for (const inner of counts.values()) { correct += Math.max(...inner.values()); }
  return {
    clusters: new Set(labels.filter((l) => l >= 0)).size,
    noise,
    purity: covered ? correct / covered : 1,
    fallback
  };
}

const GRID = [
  [10, 12], [8, 10], [6, 8], [5, 6], [4, 5], [4, 4], [3, 4], [3, 3]
];
const filter = process.argv[2];

// Purity makes over-splitting free, so it cannot decide a parameter change on its own - a
// setting that shatters every speaker scores beautifully. This writes each grid point as
// export-shaped files so evaluate_der.py can charge for the clusters purity ignores.
//
// Scored at (10, 12) first: that is what shipped, so its DER says how much of the real path
// this harness reproduces. It runs hdbscan, the noise fallback and the fold, but not the
// Stop-time merge, so the numbers are comparable to each other rather than to the capture.
// Emits one directory per segment-count cutoff: pools under it take the agglomerative
// fallback, pools over it keep the shipped HDBSCAN settings. A cutoff of 0 is the shipped
// path unchanged and is the row every other row has to beat.
if (filter === "--fallback") {
  const root = process.argv[3];
  const { mkdirSync } = await import("node:fs");
  // Only three cutoffs are distinct on this sample: nothing, the two pools under 600
  // segments, and those plus the 1340-segment episode above them. Running the fallback on
  // every pool is deliberately not offered - it is n(n-1)/2 cosines, minutes per pool at
  // this size, and the question is about short recordings.
  for (const cutoff of [0, 600, 1400]) {
    const dir = path.join(root, `fallback${cutoff}`);
    mkdirSync(dir, { recursive: true });
    let used = 0;
    for (const pool of pools) {
      const short = pool.segments.length < cutoff;
      if (short) { used += 1; }
      const labels = short
        ? fallbackLabels(pool)
        : labelsFor(pool, constants.HDBSCAN_MIN_CLUSTER_SIZE, constants.HDBSCAN_MIN_SAMPLES).labels;
      const lines = [];
      for (const turn of pool.turns) {
        const label = labels[turn.segmentIndex];
        if (label === undefined || label < 0) { continue; }
        lines.push({ startMs: turn.startMs, endMs: turn.endMs, speakerId: `c${label}` });
      }
      writeFileSync(path.join(dir, `${pool.show}.json`), JSON.stringify({ lines }));
    }
    console.log(`cutoff ${cutoff}: fallback used on ${used}/${pools.length} pools -> ${dir}`);
  }
  process.exit(0);
}

if (filter === "--emit") {
  const root = process.argv[3];
  const { mkdirSync } = await import("node:fs");
  for (const [mcs, ms] of GRID) {
    const dir = path.join(root, `mcs${mcs}_ms${ms}`);
    mkdirSync(dir, { recursive: true });
    for (const pool of pools) {
      const { labels } = labelsFor(pool, mcs, ms);
      const lines = [];
      for (const turn of pool.turns) {
        const label = labels[turn.segmentIndex];
        if (label === undefined || label < 0) { continue; }
        lines.push({ startMs: turn.startMs, endMs: turn.endMs, speakerId: `c${label}` });
      }
      writeFileSync(path.join(dir, `${pool.show}.json`), JSON.stringify({ lines }));
    }
    console.log(`${dir}: ${pools.length} episodes`);
  }
  process.exit(0);
}

if (filter) {
  const pool = pools.find((p) => p.show.includes(filter));
  console.log(`${pool.show}: ${pool.segments.length} segments, ${pool.people} people in the reference\n`);
  console.log(`  mcs   ms  clusters  noise  purity  fallback`);
  for (const [mcs, ms] of GRID) {
    const r = run(pool, mcs, ms);
    console.log(`  ${String(mcs).padStart(3)}  ${String(ms).padStart(3)}  ${String(r.clusters).padStart(8)}  ${(r.noise * 100).toFixed(1).padStart(5)}%  ${(r.purity * 100).toFixed(1).padStart(5)}%  ${r.fallback ? "YES" : ""}`);
  }
} else {
  console.log(`  mcs   ms   mean purity   episodes where clusters < people   worst shortfall`);
  for (const [mcs, ms] of GRID) {
    let sum = 0;
    let short = 0;
    let worst = 0;
    let worstShow = "";
    for (const pool of pools) {
      const r = run(pool, mcs, ms);
      sum += r.purity;
      const gap = pool.people - r.clusters;
      if (gap > 0) { short += 1; }
      if (gap > worst) { worst = gap; worstShow = pool.show; }
    }
    console.log(`  ${String(mcs).padStart(3)}  ${String(ms).padStart(3)}   ${(sum / pools.length * 100).toFixed(2).padStart(10)}%   ${String(short).padStart(32)}   ${worst} (${worstShow.slice(0, 30)})`);
  }
}
