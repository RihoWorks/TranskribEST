// How much of the corpus cohort's advantage is the evaluation speakers being IN it?
//
// The cohort excludes the 30 validation EPISODES. It cannot exclude the validation
// PEOPLE: Paevakaja anchors appear in hundreds of other episodes and the corpus has no
// identity annotation (0 of 5006 rows carry reference_person). So a speaker being scored
// is very likely present in the background they are scored against.
//
// cohortStats already drops the single nearest cohort entry for exactly this reason. That
// is enough when dedup guarantees one print per voice. At dedup 0.90 it is not: the same
// person can now be in the cohort many times, and dropping one leaves the rest.
//
// This measures the exposure directly - how many cohort prints sit near each evaluation
// speaker - and then re-runs the comparison with those neighbours removed, which is the
// leakage-free version of the same number.
//
// Usage: node cohort_leakage.mjs <cohort.bin> <pool.json> [...]
import { readFileSync, writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import * as esbuild from "esbuild";

const here = path.dirname(fileURLToPath(import.meta.url));
const SRC = path.resolve(here, "../../../src/workers/speaker");
const scratch = mkdtempSync(path.join(tmpdir(), "leak-"));
const entry = path.join(scratch, "e.ts");
const q = (n) => JSON.stringify(path.join(SRC, n).replace(/\\/g, "/"));
writeFileSync(
  entry,
  `export { longRunMembers, buildProfile } from ${q("profiles.ts")};\n` +
    `export { cohortStats, normalizedScore, cohortFromFlat } from ${q("asnorm.ts")};\n` +
    `export * as constants from ${q("constants.ts")};\n`
);
const bundle = path.join(scratch, "bundle.mjs");
await esbuild.build({ entryPoints: [entry], bundle: true, format: "esm", outfile: bundle, logLevel: "silent" });
globalThis.self ??= { location: { href: "file:///worker.js" } };
const { longRunMembers, buildProfile, cohortStats, normalizedScore, cohortFromFlat, constants } =
  await import(pathToFileURL(bundle).href);

const TOP_K = 110;
const COHORT_FILE = process.argv[2];
const FILES = process.argv.slice(3).filter((a) => a.endsWith(".json"));

const cos = (a, b) => {
  let s = 0;
  for (let i = 0; i < a.length; i += 1) s += a[i] * b[i];
  return s;
};

function loadReference() {
  const file = path.resolve(here, "../reference/blind_validation_30_raw_rttm_segments.csv");
  const rows = readFileSync(file, "utf8").split(/\r?\n/).filter(Boolean);
  const head = rows[0].replace(/^﻿/, "").split(",");
  const [iShow, iStart, iEnd, iSpk] = ["show_id", "start_seconds", "end_seconds", "speaker_cluster"].map((k) =>
    head.indexOf(k)
  );
  const byShow = new Map();
  for (const row of rows.slice(1)) {
    const c = row.split(",");
    if (c.length <= iSpk) continue;
    const list = byShow.get(c[iShow]) ?? [];
    list.push({ start: Number(c[iStart]) * 1000, end: Number(c[iEnd]) * 1000, who: c[iSpk] });
    byShow.set(c[iShow], list);
  }
  return byShow;
}
const REF = loadReference();
const matchShow = (file) => {
  const stem = path.basename(file).replace(/\.json$/, "");
  for (const key of REF.keys()) if (stem.includes(key) || key.includes(stem)) return key;
  const core = stem.replace(/^paevakaja-/, "").split("_")[0];
  for (const key of REF.keys()) if (core && key.includes(core)) return key;
  return undefined;
};

const pools = [];
for (const file of FILES) {
  const d = JSON.parse(readFileSync(file, "utf8"));
  const dump = d?.diagnostics?.speakers?.dump ?? d?.diagnostics?.diarization?.dump;
  const show = matchShow(file) ?? "";
  const segs = REF.get(show);
  if (!dump || !segs) continue;
  const raw = Buffer.from(dump.embeddings, "base64");
  const flat = new Float32Array(raw.buffer, raw.byteOffset, dump.count * dump.dim);
  const firstStart = new Map();
  const owner = new Map();
  for (const t of dump.turns) {
    if (!firstStart.has(t.segmentIndex)) firstStart.set(t.segmentIndex, t.startMs);
    const mid = (t.startMs + t.endMs) / 2;
    for (const r of segs) {
      if (r.start <= mid && mid <= r.end) {
        if (!owner.has(t.segmentIndex)) owner.set(t.segmentIndex, r.who);
        break;
      }
    }
  }
  const speakers = [...new Set(owner.values())];
  const labelOf = new Array(dump.count).fill(-1);
  for (const [i, who] of owner) labelOf[i] = speakers.indexOf(who);
  const segments = Array.from({ length: dump.count }, (_, i) => ({
    embedding: flat.subarray(i * dump.dim, (i + 1) * dump.dim),
    committedSec: dump.weights[i],
    startMs: firstStart.get(i) ?? i
  }));
  const kept = longRunMembers(segments, (i) => labelOf[i], constants.PROFILE_MIN_RUN_SECONDS);
  const entries = [];
  for (let s = 0; s < speakers.length; s += 1) {
    const members = [];
    for (let i = 0; i < dump.count; i += 1) if (labelOf[i] === s && kept.has(i)) members.push(i);
    if (members.length < 6) continue;
    members.sort((a, b) => segments[a].startMs - segments[b].startMs);
    const whole = buildProfile(segments, members);
    if (!whole || whole.seconds < constants.REGISTRY_MIN_PROFILE_SECONDS) continue;
    const half = Math.floor(members.length / 2);
    entries.push({
      who: `${show}:${speakers[s]}`,
      whole,
      a: buildProfile(segments, members.slice(0, half)),
      b: buildProfile(segments, members.slice(half))
    });
  }
  pools.push({ dim: dump.dim, entries });
}

const bytes = readFileSync(COHORT_FILE);
const flat = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.length / 4);
const DIM = 192;
const COUNT = flat.length / DIM;
const prints = Array.from({ length: COUNT }, (_, i) => flat.subarray(i * DIM, (i + 1) * DIM));
const all = pools.flatMap((p) => p.entries);
console.log(`cohort ${COUNT} prints, ${all.length} evaluation speakers\n`);

// 1. Exposure: for every evaluation speaker, how many cohort prints come how close.
//    Genuine same-person pairs bottom out at cosine 0.661 in this space (see
//    docs/TUNING.md), so anything above that is very likely the same voice.
const BANDS = [0.5, 0.6, 0.661, 0.75, 0.85];
const counts = BANDS.map(() => []);
let worst = { who: "", sim: -1 };
for (const e of all) {
  const sims = prints.map((p) => cos(e.whole.centroid, p));
  BANDS.forEach((band, i) => counts[i].push(sims.filter((s) => s >= band).length));
  const max = Math.max(...sims);
  if (max > worst.sim) worst = { who: e.who, sim: max };
}
const median = (xs) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)];
console.log("cohort prints near each evaluation speaker:");
BANDS.forEach((band, i) => {
  const c = counts[i];
  const affected = c.filter((x) => x > 0).length;
  console.log(
    `  >= ${band.toFixed(3)}: median ${median(c)}, max ${Math.max(...c)}, ` +
      `${affected}/${all.length} speakers have at least one`
  );
});
console.log(`nearest cohort print to any evaluation speaker: ${worst.sim.toFixed(3)} (${worst.who})\n`);

// 2. The leakage-free comparison: score each speaker against a cohort with every print
//    above `drop` to THEM removed. Not a global filter - the exclusion is per speaker,
//    which is what "this person is not their own impostor background" means.
function measure(drop) {
  const genuine = [];
  const impostor = [];
  const statsFor = new Map();
  const cohortWithout = (vec) => {
    const keep = [];
    for (const p of prints) if (drop === undefined || cos(vec, p) < drop) keep.push(p);
    const data = new Float32Array(keep.length * DIM);
    keep.forEach((p, i) => data.set(p, i * DIM));
    return cohortFromFlat(data, DIM);
  };
  const stat = (key, vec) => {
    let s = statsFor.get(key);
    if (!s) {
      s = cohortStats(vec, cohortWithout(vec), TOP_K);
      statsFor.set(key, s);
    }
    return s;
  };
  for (const e of all) {
    if (!e.a || !e.b) continue;
    const s = cos(e.a.centroid, e.b.centroid);
    genuine.push(normalizedScore(s, stat(`${e.who}#a`, e.a.centroid), stat(`${e.who}#b`, e.b.centroid)));
  }
  for (let i = 0; i < all.length; i += 1) {
    for (let j = 0; j < all.length; j += 1) {
      if (all[i].who === all[j].who) continue;
      const s = cos(all[i].whole.centroid, all[j].whole.centroid);
      impostor.push(normalizedScore(s, stat(all[i].who, all[i].whole.centroid), stat(all[j].who, all[j].whole.centroid)));
    }
  }
  const g = [...genuine].sort((a, b) => a - b);
  const im = [...impostor].sort((a, b) => a - b);
  const far = (t) => im.filter((x) => x >= t).length / im.length;
  const at = (keep) => {
    const t = g[Math.floor(g.length * (1 - keep))];
    return { t, far: far(t) };
  };
  // The bar that misses nothing - the rule the shipped threshold was chosen by.
  const noMiss = g[0];
  const frr = (t) => g.filter((x) => x < t).length / g.length;
  return { n: g.length, m: im.length, noMiss, g, far, frr };
}

console.log("scored against the cohort with each speaker's own neighbours removed:");
const r = measure(0.661);
console.log(`leakage removed (>= 0.661): ${r.n} genuine, ${r.m} impostor`);
console.log(`genuine: min ${r.g[0].toFixed(2)}  p05 ${r.g[Math.floor(r.n*0.05)].toFixed(2)}  median ${r.g[Math.floor(r.n/2)].toFixed(2)}  max ${r.g[r.n-1].toFixed(2)}`);
console.log("");
console.log("z       FAR        misses");
// The old write bar sat where 58.1% of true matches were refused. Same rule, new scale.
console.log(`write-bar analogue (58.1% of genuine refused): z = ${r.g[Math.floor(r.n * 0.581)].toFixed(2)}`);
console.log(`  FAR there: ${(r.far(r.g[Math.floor(r.n * 0.581)]) * 100).toFixed(3)}%`);
console.log("");
for (const t of [3, 4, 5, 6, 7, 8, 9, 10, 12]) {
  console.log(`${String(t).padStart(2)}      ${(r.far(t)*100).toFixed(3)}%    ${(r.frr(t)*100).toFixed(1)}%`);
}
