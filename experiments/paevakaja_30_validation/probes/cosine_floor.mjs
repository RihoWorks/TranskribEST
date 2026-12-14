// Would a raw-cosine floor beside the AS-norm bar cost us true matches?
//
// The live complaint it comes from: matches are being accepted at cos 0.43-0.58, because
// AS-norm asks "is this remarkable" and a voice far from the cohort gets a high z at a
// modest cosine. A floor would ask the blunt question as well. This measures where it can
// be put.
//
// Same protocol as asnorm_threshold.mjs, and deliberately the same code paths:
//   genuine  - one reference speaker split in half by time, a centroid from each half.
//   impostor - two different reference speakers, within a pool and across pools.
//   cohort   - the OTHER pools' speakers only (leave-one-pool-out).
//
// Usage: node cosine_floor.mjs ../out/pools/*.json
import { readFileSync, writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import * as esbuild from "esbuild";

const here = path.dirname(fileURLToPath(import.meta.url));
const SRC = path.resolve(here, "../../../src/workers/speaker");
const scratch = mkdtempSync(path.join(tmpdir(), "floor-"));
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
const BAR = constants.IDENTIFY_NORM_THRESHOLD;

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
    if (members.length < 6) continue;
    members.sort((a, b) => segments[a].startMs - segments[b].startMs);
    const whole = buildProfile(segments, members);
    if (!whole || whole.seconds < constants.REGISTRY_MIN_PROFILE_SECONDS) continue;
    const half = Math.floor(members.length / 2);
    const a = buildProfile(segments, members.slice(0, half));
    const b = buildProfile(segments, members.slice(half));
    entries.push({ who: `${show}:${speakers[s]}`, whole, a, b });
  }
  pools.push({ file: path.basename(file), dim: dump.dim, entries });
}

// Every pair scored twice over: the raw cosine and the z that ships.
const genuine = [];
const impostor = [];
for (let p = 0; p < pools.length; p += 1) {
  const dim = pools[p].dim;
  const others = pools.filter((_, i) => i !== p).flatMap((x) => x.entries);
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
  for (const e of pools[p].entries) {
    if (!e.a || !e.b) continue;
    const s = cos(e.a.centroid, e.b.centroid);
    genuine.push({ raw: s, z: normalizedScore(s, stat(`${e.who}#a`, e.a.centroid), stat(`${e.who}#b`, e.b.centroid)) });
  }
  const mine = pools[p].entries;
  const targets = [...mine, ...others];
  for (let i = 0; i < mine.length; i += 1) {
    for (let j = 0; j < targets.length; j += 1) {
      if (mine[i].who === targets[j].who) continue;
      const s = cos(mine[i].whole.centroid, targets[j].whole.centroid);
      impostor.push({
        raw: s,
        z: normalizedScore(s, stat(mine[i].who, mine[i].whole.centroid), stat(targets[j].who, targets[j].whole.centroid))
      });
    }
  }
}

const pct = (list, q) => {
  const s = [...list].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.floor(s.length * q))];
};

console.log(`${pools.length} pools, ${pools.reduce((a, p) => a + p.entries.length, 0)} speakers with a usable print`);
console.log(`genuine n=${genuine.length}  impostor n=${impostor.length}  bar z>=${BAR}\n`);

const gRaw = genuine.map((x) => x.raw);
console.log("RAW cosine of GENUINE pairs (the number a floor would cut on):");
console.log(
  `  min=${Math.min(...gRaw).toFixed(3)}  p01=${pct(gRaw, 0.01).toFixed(3)}  p05=${pct(gRaw, 0.05).toFixed(3)}` +
    `  p10=${pct(gRaw, 0.1).toFixed(3)}  median=${pct(gRaw, 0.5).toFixed(3)}`
);
const iRaw = impostor.map((x) => x.raw);
console.log(
  `IMPOSTOR: median=${pct(iRaw, 0.5).toFixed(3)}  p99=${pct(iRaw, 0.99).toFixed(3)}  max=${Math.max(...iRaw).toFixed(3)}\n`
);

// What the shipped bar admits today, split by raw cosine.
const gPass = genuine.filter((x) => x.z >= BAR);
const iPass = impostor.filter((x) => x.z >= BAR);
console.log(`At z>=${BAR} alone: ${gPass.length}/${genuine.length} true accepted, ${iPass.length}/${impostor.length} false accepted`);
if (iPass.length > 0) {
  const iPassRaw = iPass.map((x) => x.raw);
  console.log(
    `  false accepts by raw cosine: min=${Math.min(...iPassRaw).toFixed(3)}  median=${pct(iPassRaw, 0.5).toFixed(3)}  max=${Math.max(...iPassRaw).toFixed(3)}`
  );
}
console.log("");

// The comparison that matters to the user's question: the OLD rule was a plain cosine bar
// at REGISTRY_THRESHOLD, the new one is z. Which admits what.
const OLD = constants.REGISTRY_THRESHOLD;
const show = (name, gPass, iPass) => {
  const far = iPass.length / impostor.length;
  const n = (N) => `${((1 - (1 - far) ** N) * 100).toFixed(1)}%`;
  const raws = iPass.map((x) => x.raw);
  console.log(
    `${name.padEnd(22)} true ${String(gPass.length).padStart(3)}/${genuine.length} (${((gPass.length / genuine.length) * 100).toFixed(1)}%)` +
      `  false ${String(iPass.length).padStart(4)}/${impostor.length}  FAR ${(far * 100).toFixed(3)}%  N=5 ${n(5)}  N=25 ${n(25)}`
  );
  if (raws.length) {
    console.log(
      `${"".padEnd(22)} those false accepts by cosine: min ${Math.min(...raws).toFixed(3)}  median ${pct(raws, 0.5).toFixed(3)}  max ${Math.max(...raws).toFixed(3)}`
    );
  }
};
console.log("OLD rule vs NEW rule\n");
show(`raw cos >= ${OLD}`, genuine.filter((x) => x.raw >= OLD), impostor.filter((x) => x.raw >= OLD));
show(`z >= ${BAR}`, genuine.filter((x) => x.z >= BAR), impostor.filter((x) => x.z >= BAR));
show(`z >= ${BAR} AND cos >= ${OLD}`, genuine.filter((x) => x.z >= BAR && x.raw >= OLD), impostor.filter((x) => x.z >= BAR && x.raw >= OLD));
// How much of the new rule's admission is territory the old bar never allowed.
const newOnly = impostor.filter((x) => x.z >= BAR && x.raw < OLD);
const genNewOnly = genuine.filter((x) => x.z >= BAR && x.raw < OLD);
console.log(
  `\nAdmitted by z but NOT by the old cosine bar: ${newOnly.length} impostors, ${genNewOnly.length} genuine` +
    (newOnly.length ? `  (impostor cosines ${Math.min(...newOnly.map((x) => x.raw)).toFixed(3)}-${Math.max(...newOnly.map((x) => x.raw)).toFixed(3)})` : "")
);
console.log("");

console.log("floor   true kept        false accepts kept     FAR       misnamed at N=5 / 25");
for (const floor of [0.0, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]) {
  const g = genuine.filter((x) => x.z >= BAR && x.raw >= floor).length;
  const i = impostor.filter((x) => x.z >= BAR && x.raw >= floor).length;
  const far = i / impostor.length;
  const n = (N) => `${((1 - (1 - far) ** N) * 100).toFixed(1)}%`;
  console.log(
    `${floor.toFixed(2)}    ${String(g).padStart(3)}/${genuine.length} (${((g / genuine.length) * 100).toFixed(1)}%)` +
      `     ${String(i).padStart(4)}/${impostor.length}` +
      `           ${(far * 100).toFixed(3)}%    ${n(5)} / ${n(25)}`
  );
}
