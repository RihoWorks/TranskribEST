// Does AS-norm actually separate better than a raw cosine, and where does the threshold go?
//
// Protocol, using the SHIPPED asnorm.ts and profiles.ts:
//   genuine  - one reference speaker, split in half by time, a centroid from each half.
//              Same person, different moments, real within-session variation.
//   impostor - two different reference speakers, in the same pool or across pools.
//   cohort   - speaker centroids from the OTHER pools only (leave-one-pool-out), so a
//              voice is never normalised against itself.
//
// Usage: node asnorm_threshold.mjs <pool.json> [...]
import { readFileSync, writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import * as esbuild from "esbuild";

const here = path.dirname(fileURLToPath(import.meta.url));
const SRC = path.resolve(here, "../../../src/workers/speaker");
const scratch = mkdtempSync(path.join(tmpdir(), "asnorm-"));
const entry = path.join(scratch, "entry.ts");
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

// Which cohort is being tested. With no argument this is the leave-one-pool-out
// cohort the shipped threshold was measured on; --cohort <cohort.bin> swaps in an
// external one, which is how a corpus-scale background gets compared against it.
const COHORT_ARG = process.argv.indexOf("--cohort");
const COHORT_FILE = COHORT_ARG > 0 ? process.argv[COHORT_ARG + 1] : undefined;
// Pools are the .json arguments; the cohort is a .bin, so there is nothing to
// disambiguate.
const FILES = process.argv.slice(2).filter((a) => a.endsWith(".json"));
// TOP_K is deliberately past the size of the 62-print cohort, where a subset is
// noise. On a cohort of thousands the adaptive restriction is the point, so it is
// overridable.
const TOP_K_ARG = process.argv.indexOf("--top-k");
const TOP_K = TOP_K_ARG > 0 ? Number(process.argv[TOP_K_ARG + 1]) : 110;

function loadReference() {
  const file = path.resolve(here, "../reference/blind_validation_30_raw_rttm_segments.csv");
  const rows = readFileSync(file, "utf8").split(/\r?\n/).filter(Boolean);
  const head = rows[0].replace(/^﻿/, "").split(",");
  const iShow = head.indexOf("show_id");
  const iStart = head.indexOf("start_seconds");
  const iEnd = head.indexOf("end_seconds");
  const iSpk = head.indexOf("speaker_cluster");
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

const cos = (a, b) => {
  let s = 0;
  for (let i = 0; i < a.length; i += 1) s += a[i] * b[i];
  return s;
};

// One entry per (pool, reference speaker): the whole-speaker print and the two half prints.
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
    const a = buildProfile(segments, members.slice(0, half));
    const b = buildProfile(segments, members.slice(half));
    // Identity is SHOW plus reference speaker, never the file. nr-22088 has four repeat
    // captures of one episode and nr-22143 two; keying on the filename put the same person
    // in the impostor set against themselves, at cosine 1.000, which is what pushed the
    // impostor p99 to 0.999 and made every threshold look useless.
    entries.push({ who: `${show}:${speakers[s]}`, whole, a, b });
  }
  pools.push({ file: path.basename(file), dim: dump.dim, entries });
}

console.log(`${pools.length} pools, ${pools.reduce((a, p) => a + p.entries.length, 0)} reference speakers with a usable print\n`);

const EXTERNAL_COHORT = COHORT_FILE
  ? (() => {
      const bytes = readFileSync(COHORT_FILE);
      const flat = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.length / 4);
      const c = cohortFromFlat(flat, 192);
      console.log(`external cohort: ${c.count} prints, dim ${c.dim}, top-K ${TOP_K}
`);
      return c;
    })()
  : undefined;

const genuine = { raw: [], norm: [] };
const impostor = { raw: [], norm: [] };

for (let p = 0; p < pools.length; p += 1) {
  const dim = pools[p].dim;
  // Leave-one-pool-out cohort: every other pool's whole-speaker prints.
  const others = pools.filter((_, i) => i !== p).flatMap((x) => x.entries);
  let cohort;
  if (EXTERNAL_COHORT) {
    // No leave-one-out needed: the external cohort was built with the evaluation
    // episodes excluded outright, which is stricter.
    cohort = EXTERNAL_COHORT;
  } else {
    const data = new Float32Array(others.length * dim);
    others.forEach((e, i) => data.set(e.whole.centroid, i * dim));
    cohort = cohortFromFlat(data, dim);
  }
  if (!cohort) continue;
  const statsOf = new Map();
  const stat = (key, vec) => {
    let s = statsOf.get(key);
    if (!s) {
      s = cohortStats(vec, cohort, TOP_K);
      statsOf.set(key, s);
    }
    return s;
  };

  // Genuine: the two halves of one speaker.
  for (const e of pools[p].entries) {
    if (!e.a || !e.b) continue;
    const s = cos(e.a.centroid, e.b.centroid);
    genuine.raw.push(s);
    genuine.norm.push(normalizedScore(s, stat(`${e.who}#a`, e.a.centroid), stat(`${e.who}#b`, e.b.centroid)));
  }
  // Impostor: different speakers, this pool against every other pool and within itself.
  const mine = pools[p].entries;
  const targets = [...mine, ...others];
  for (let i = 0; i < mine.length; i += 1) {
    for (let j = 0; j < targets.length; j += 1) {
      if (mine[i].who === targets[j].who) continue;
      const s = cos(mine[i].whole.centroid, targets[j].whole.centroid);
      impostor.raw.push(s);
      impostor.norm.push(
        normalizedScore(s, stat(mine[i].who, mine[i].whole.centroid), stat(targets[j].who, targets[j].whole.centroid))
      );
    }
  }
}

function report(name, gen, imp) {
  const g = [...gen].sort((a, b) => a - b);
  const i = [...imp].sort((a, b) => a - b);
  const far = (t) => i.filter((x) => x >= t).length / i.length;
  const frr = (t) => g.filter((x) => x < t).length / g.length;
  // EER by scanning candidate thresholds.
  const cands = [...new Set([...g, ...i])].sort((a, b) => a - b);
  let eer = 1;
  let eerT = 0;
  for (const t of cands) {
    const d = Math.abs(far(t) - frr(t));
    if (d < Math.abs(far(eerT) - frr(eerT)) || eer === 1) {
      eer = (far(t) + frr(t)) / 2;
      eerT = t;
    }
  }
  // The operating point that matters here: how strict must it be for 0.1% false accepts,
  // and what does that cost in missed true matches?
  const at = (targetFar) => {
    let chosen = cands[cands.length - 1];
    for (const t of cands) {
      if (far(t) <= targetFar) {
        chosen = t;
        break;
      }
    }
    return { t: chosen, far: far(chosen), frr: frr(chosen) };
  };
  console.log(`${name}:  genuine n=${g.length}  impostor n=${i.length}`);
  console.log(`  genuine   p05=${g[Math.floor(g.length * 0.05)].toFixed(3)}  median=${g[Math.floor(g.length / 2)].toFixed(3)}`);
  console.log(`  impostor  median=${i[Math.floor(i.length / 2)].toFixed(3)}  p99=${i[Math.floor(i.length * 0.99)].toFixed(3)}  max=${i[i.length - 1].toFixed(3)}`);
  console.log(`  EER ${(eer * 100).toFixed(2)}% at threshold ${eerT.toFixed(3)}`);
  // The number that actually decides whether the feature can work. A cluster is compared
  // against every stored profile, so the chance ONE speaker is misnamed is 1-(1-FAR)^N.
  // Per-pair FAR is what compounds; a small improvement here is a large one at N=50.
  const atFrr = (targetFrr) => {
    let chosen = cands[0];
    for (let k = cands.length - 1; k >= 0; k -= 1) {
      if (frr(cands[k]) <= targetFrr) { chosen = cands[k]; break; }
    }
    return chosen;
  };
  for (const keep of [0.05, 0.15, 0.3]) {
    const t = atFrr(keep);
    const f = far(t);
    const n = (N) => (1 - (1 - f) ** N) * 100;
    console.log(
      `  keep ${((1 - keep) * 100).toFixed(0)}% of true matches: threshold ${t.toFixed(3)}  FAR ${(f * 100).toFixed(3)}%` +
        `  ->  misnamed at N=10 ${n(10).toFixed(1)}%,  N=50 ${n(50).toFixed(1)}%,  N=200 ${n(200).toFixed(1)}%`
    );
  }
  // Read-off table for a specific threshold. Since only NAMED voices are stored, N is a
  // handful rather than the whole store, and the operating point that was chosen for
  // N=50 is far stricter than a realistic N needs. Column per plausible store size.
  if (name === "AS-norm") {
    console.log("  threshold   FAR      misses   misnamed at N=3 / 5 / 10 / 25");
    for (const t of [2.5, 2.75, 3.0, 3.25, 3.5, 3.75, 4.0]) {
      const f = far(t);
      const n = (N) => `${((1 - (1 - f) ** N) * 100).toFixed(1)}%`;
      console.log(
        `    ${t.toFixed(2)}      ${(f * 100).toFixed(3)}%   ${(frr(t) * 100).toFixed(1).padStart(5)}%   ` +
          `${n(3)} / ${n(5)} / ${n(10)} / ${n(25)}`
      );
    }
    console.log("");
  }
  for (const target of [0.01, 0.001, 0.0002]) {
    const r = at(target);
    console.log(`  FAR<=${(target * 100).toFixed(2)}%: threshold ${r.t.toFixed(3)}  actual FAR ${(r.far * 100).toFixed(3)}%  misses ${(r.frr * 100).toFixed(1)}% of true matches`);
  }
  console.log("");
}

report("RAW cosine", genuine.raw, impostor.raw);
report("AS-norm", genuine.norm, impostor.norm);
