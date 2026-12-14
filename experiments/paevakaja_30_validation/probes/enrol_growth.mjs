// Does a voice print get better when it is built from more material - and if it does, is
// the right way to hold that material one averaged centroid or several prints?
//
// This is the question behind "the stored centroid should not be static". It cannot be
// answered properly, because there is no cross-show identity annotation (0 of 5006
// reference rows carry `reference_person`), so a print from two DIFFERENT episodes cannot
// be tested. What can be answered is the weaker version that gates it: does more enrolment
// material help at all? If it does not, nothing downstream is worth building.
//
// Protocol, using the SHIPPED profiles.ts and asnorm.ts:
//   Each reference speaker's long-run segments are cut into three equal-TIME thirds A|B|C.
//     enrol-1   - a print from A alone
//     enrol-2   - A and B, held two ways (below)
//     test      - a print from C
//   genuine  = enrolment of a speaker vs their own C.
//   impostor = enrolment of one speaker vs a different speaker's C, within and across pools.
//   cohort   = whole-speaker prints from the OTHER pools (leave-one-pool-out).
//
// The two ways of holding two chunks:
//   averaged - one print built from A and B together. This is what "average the centroids"
//              means; buildProfile over the union IS the seconds-weighted mean.
//   multi    - two prints kept separately, scored against C and the two scores averaged.
//              Costs 768 bytes more and stays reversible: a bad print can be dropped.
//
// Usage: node enrol_growth.mjs ../out/pools/*.json
import { readFileSync, writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import * as esbuild from "esbuild";

const here = path.dirname(fileURLToPath(import.meta.url));
const SRC = path.resolve(here, "../../../src/workers/speaker");
const scratch = mkdtempSync(path.join(tmpdir(), "enrol-"));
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

const TOP_K = 110;
// Each third must carry at least this much speech, or the comparison is measuring noise
// rather than enrolment. Deliberately below REGISTRY_MIN_PROFILE_SECONDS: a third of a
// speaker is not a thing the extension would ever store, it is a probe.
const MIN_CHUNK_SECONDS = 3;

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

// Split members into three equal-TIME thirds, not three equal counts: segments differ in
// length, so equal counts would hand one chunk far more speech than another and the
// comparison would be measuring that instead.
function thirdsByTime(segments, members) {
  const total = members.reduce((sum, i) => sum + segments[i].committedSec, 0);
  const cut = total / 3;
  const out = [[], [], []];
  let seen = 0;
  for (const i of members) {
    const which = seen < cut ? 0 : seen < 2 * cut ? 1 : 2;
    out[which].push(i);
    seen += segments[i].committedSec;
  }
  return out;
}

const pools = [];
for (const file of process.argv.slice(2)) {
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
    if (members.length < 9) continue;
    members.sort((a, b) => segments[a].startMs - segments[b].startMs);
    const whole = buildProfile(segments, members);
    if (!whole) continue;
    const [a, b, c] = thirdsByTime(segments, members);
    const pa = buildProfile(segments, a);
    const pb = buildProfile(segments, b);
    const pc = buildProfile(segments, c);
    const pab = buildProfile(segments, [...a, ...b]);
    if (!pa || !pb || !pc || !pab) continue;
    if (Math.min(pa.seconds, pb.seconds, pc.seconds) < MIN_CHUNK_SECONDS) continue;
    // Identity is SHOW plus reference speaker, never the filename: nr-22088 has four repeat
    // captures of one episode and nr-22143 two, and keying on the file would put the same
    // person into the impostor set against themselves at cosine 1.000.
    entries.push({ who: `${show}:${speakers[s]}`, whole, pa, pb, pc, pab });
  }
  pools.push({ file: path.basename(file), dim: dump.dim, entries });
}

const n = pools.reduce((a, p) => a + p.entries.length, 0);
console.log(`${pools.length} pools, ${n} speakers with three usable thirds (>=${MIN_CHUNK_SECONDS}s each)\n`);

const runs = {
  "enrol-1 (one third)": { gen: [], imp: [] },
  "enrol-2 averaged": { gen: [], imp: [] },
  "enrol-2 multi-print": { gen: [], imp: [] }
};

for (let p = 0; p < pools.length; p += 1) {
  const dim = pools[p].dim;
  const others = pools.filter((_, i) => i !== p).flatMap((x) => x.entries);
  if (others.length === 0) continue;
  const data = new Float32Array(others.length * dim);
  others.forEach((e, i) => data.set(e.whole.centroid, i * dim));
  const cohort = cohortFromFlat(data, dim);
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
  const score = (enrolKey, enrolPrint, testKey, testPrint) =>
    normalizedScore(
      cos(enrolPrint.centroid, testPrint.centroid),
      stat(enrolKey, enrolPrint.centroid),
      stat(testKey, testPrint.centroid)
    );

  const mine = pools[p].entries;
  const targets = [...mine, ...others];
  for (const e of mine) {
    for (const t of targets) {
      const same = e.who === t.who;
      const bucket = same ? "gen" : "imp";
      runs["enrol-1 (one third)"][bucket].push(score(`${e.who}#a`, e.pa, `${t.who}#c`, t.pc));
      runs["enrol-2 averaged"][bucket].push(score(`${e.who}#ab`, e.pab, `${t.who}#c`, t.pc));
      // Scored per IDENTITY, not per print: the mean of the two prints' scores, so a
      // person holding more prints does not get more chances to clear the bar. Taking the
      // max here would quietly put N back, counted in prints instead of people.
      const m =
        (score(`${e.who}#a`, e.pa, `${t.who}#c`, t.pc) + score(`${e.who}#b`, e.pb, `${t.who}#c`, t.pc)) / 2;
      runs["enrol-2 multi-print"][bucket].push(m);
    }
  }
}

function report(name, gen, imp) {
  const g = [...gen].sort((a, b) => a - b);
  const i = [...imp].sort((a, b) => a - b);
  const far = (t) => i.filter((x) => x >= t).length / i.length;
  const frr = (t) => g.filter((x) => x < t).length / g.length;
  const cands = [...new Set([...g, ...i])].sort((a, b) => a - b);
  let eer = 1;
  let eerT = 0;
  let bestGap = Infinity;
  for (const t of cands) {
    const gap = Math.abs(far(t) - frr(t));
    if (gap < bestGap) {
      bestGap = gap;
      eer = (far(t) + frr(t)) / 2;
      eerT = t;
    }
  }
  // FAR at the recall the shipped threshold is chosen for: what does being able to keep
  // (almost) every true match cost in false accepts? That is the number the store size
  // multiplies, so it is the one that decides whether this is worth building.
  const atFrr = (target) => {
    let chosen = cands[0];
    for (let k = cands.length - 1; k >= 0; k -= 1) {
      if (frr(cands[k]) <= target) {
        chosen = cands[k];
        break;
      }
    }
    return chosen;
  };
  const t0 = atFrr(0);
  const t5 = atFrr(0.05);
  console.log(`${name}`);
  console.log(`  genuine n=${g.length}  p05=${g[Math.floor(g.length * 0.05)].toFixed(2)}  median=${g[Math.floor(g.length / 2)].toFixed(2)}`);
  console.log(`  impostor n=${i.length}  p99=${i[Math.floor(i.length * 0.99)].toFixed(2)}  max=${i[i.length - 1].toFixed(2)}`);
  console.log(`  EER ${(eer * 100).toFixed(2)}% at ${eerT.toFixed(2)}`);
  console.log(`  keep 100% of true matches: threshold ${t0.toFixed(2)}  FAR ${(far(t0) * 100).toFixed(3)}%`);
  console.log(`  keep  95% of true matches: threshold ${t5.toFixed(2)}  FAR ${(far(t5) * 100).toFixed(3)}%`);
  console.log("");
}

for (const [name, r] of Object.entries(runs)) report(name, r.gen, r.imp);
