// Can two DIFFERENT people in the SAME recording land within REGISTRY_THRESHOLD of each
// other, at the cluster-centroid level identification actually uses?
//
// The threshold was validated on 2444 CROSS-EPISODE centroid pairs: zero false matches at
// 0.75. That is the easier case and nobody said so at the time - different episodes mean
// different mics, rooms and days, and the channel difference helps push two people apart.
// Two guests in one studio share all of it.
//
// This is the case that matters when a profile stored from the first half of an episode is
// matched against the second half. Speakers come from the transcript lines, and the
// centroid is built the way the shipped code builds a stored one (long runs only).
//
// Usage: node same_session_pairs.mjs <export-or-pool.json> [...]
import { readFileSync, writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import * as esbuild from "esbuild";

const here = path.dirname(fileURLToPath(import.meta.url));
const SRC = path.resolve(here, "../../../src/workers/speaker");
const scratch = mkdtempSync(path.join(tmpdir(), "same-session-"));
const entry = path.join(scratch, "entry.ts");
const q = (n) => JSON.stringify(path.join(SRC, n).replace(/\\/g, "/"));
writeFileSync(entry, `export { longRunMembers, buildProfile } from ${q("profiles.ts")};\nexport * as constants from ${q("constants.ts")};\n`);
const bundle = path.join(scratch, "bundle.mjs");
await esbuild.build({ entryPoints: [entry], bundle: true, format: "esm", outfile: bundle, logLevel: "silent" });
globalThis.self ??= { location: { href: "file:///worker.js" } };
const { longRunMembers, buildProfile, constants } = await import(pathToFileURL(bundle).href);

// GROUND TRUTH, not the diarizer's own labels. Using the transcript's speakers made every
// over-split - one person appearing as two chips, which this pipeline does on purpose -
// look like two different people landing on top of each other. That is the opposite of
// what this is trying to measure.
function loadReference(base) {
  const rows = readFileSync(base, "utf8").split(/\r?\n/).filter(Boolean);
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
const REF = loadReference(path.resolve(here, "../reference/blind_validation_30_raw_rttm_segments.csv"));
const matchShow = (file) => {
  const stem = path.basename(file).replace(/\.json$/, "");
  for (const key of REF.keys()) if (stem.includes(key) || key.includes(stem)) return key;
  const core = stem.replace(/^paevakaja-/, "").split("_")[0];
  for (const key of REF.keys()) if (core && key.includes(core)) return key;
  return undefined;
};


const THRESHOLD = constants.REGISTRY_THRESHOLD;
const cos = (a, b) => {
  let s = 0;
  for (let i = 0; i < a.length; i += 1) s += a[i] * b[i];
  return s;
};

const all = [];
for (const file of process.argv.slice(2)) {
  const d = JSON.parse(readFileSync(file, "utf8"));
  const dump = d?.diagnostics?.speakers?.dump ?? d?.diagnostics?.diarization?.dump;
  if (!dump) { console.error(`skip ${path.basename(file)} - no dump`); continue; }
  const raw = Buffer.from(dump.embeddings, "base64");
  const flat = new Float32Array(raw.buffer, raw.byteOffset, dump.count * dump.dim);

  const lines = d.lines.filter((l) => typeof l.startMs === "number").sort((a, b) => a.startMs - b.startMs);
  const hitsAt = (offset) => {
    let hits = 0;
    for (const t of dump.turns) {
      const mid = (t.startMs + t.endMs) / 2 + offset;
      for (const l of lines) if (l.startMs <= mid && mid <= l.endMs) { hits += 1; break; }
    }
    return hits;
  };
  const seed = lines[0].startMs - dump.turns[0].endMs;
  let offset = seed;
  let best = -1;
  for (let c = seed - 20000; c <= seed + 20000; c += 250) {
    const h = hitsAt(c);
    if (h > best) { best = h; offset = c; }
  }
  const show = matchShow(file);
  const segs = show ? REF.get(show) : undefined;
  if (!segs) { console.log(`${path.basename(file).padEnd(42)} no reference - skipped`); continue; }
  const firstStart = new Map();
  const owner = new Map();
  for (const t of dump.turns) {
    if (!firstStart.has(t.segmentIndex)) firstStart.set(t.segmentIndex, t.startMs);
    const mid = (t.startMs + t.endMs) / 2;
    for (const r of segs) {
      if (r.start <= mid && mid <= r.end) { if (!owner.has(t.segmentIndex)) owner.set(t.segmentIndex, r.who); break; }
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

  const prints = new Map();
  for (let s = 0; s < speakers.length; s += 1) {
    const members = [];
    for (let i = 0; i < dump.count; i += 1) if (labelOf[i] === s && kept.has(i)) members.push(i);
    const print = buildProfile(segments, members);
    if (print && print.seconds >= constants.REGISTRY_MIN_PROFILE_SECONDS && print.coherence >= constants.PROFILE_MIN_COHERENCE) {
      prints.set(speakers[s], print.centroid);
    }
  }
  const names = [...prints.keys()];
  const pairs = [];
  for (let i = 0; i < names.length; i += 1) {
    for (let j = i + 1; j < names.length; j += 1) {
      pairs.push({ a: names[i], b: names[j], sim: cos(prints.get(names[i]), prints.get(names[j])) });
    }
  }
  pairs.sort((x, y) => y.sim - x.sim);
  const over = pairs.filter((p) => p.sim >= THRESHOLD);
  console.log(
    `${path.basename(file).padEnd(42)} storable speakers=${String(names.length).padStart(3)}  pairs=${String(pairs.length).padStart(4)}` +
      `  >=${THRESHOLD}: ${over.length}` + (pairs.length ? `   highest ${pairs[0].sim.toFixed(3)} (${pairs[0].a} / ${pairs[0].b})` : "")
  );
  for (const p of over) console.log(`      FALSE MATCH ${p.sim.toFixed(3)}  ${p.a}  <->  ${p.b}`);
  all.push(...pairs.map((p) => p.sim));
}

all.sort((a, b) => b - a);
if (all.length) {
  const over = all.filter((s) => s >= THRESHOLD).length;
  console.log(
    `\nall same-session pairs: n=${all.length}  >=${THRESHOLD}: ${over} (${((over / all.length) * 100).toFixed(2)}%)` +
      `  max=${all[0].toFixed(3)}  p99=${all[Math.floor(all.length * 0.01)].toFixed(3)}  median=${all[Math.floor(all.length / 2)].toFixed(3)}`
  );
}
