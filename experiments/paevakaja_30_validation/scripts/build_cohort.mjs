// Builds the impostor cohort AS-norm normalises against: one voice print per reference
// speaker across the saved pools, written as raw float32 for the worker to fetch.
//
// Output: public/models/cohort/cohort.bin  (count * 192 float32, unit vectors)
//         public/models/cohort/cohort.json (dim, count, provenance)
//
// Usage: node build_cohort.mjs ../out/pools/*.json
import { readFileSync, writeFileSync, mkdirSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import * as esbuild from "esbuild";

const here = path.dirname(fileURLToPath(import.meta.url));
const SRC = path.resolve(here, "../../../src/workers/speaker");
const OUT = path.resolve(here, "../../../public/models/cohort");
const scratch = mkdtempSync(path.join(tmpdir(), "cohort-"));
const entry = path.join(scratch, "entry.ts");
const q = (n) => JSON.stringify(path.join(SRC, n).replace(/\\/g, "/"));
writeFileSync(entry, `export { longRunMembers, buildProfile } from ${q("profiles.ts")};\nexport * as constants from ${q("constants.ts")};\n`);
const bundle = path.join(scratch, "bundle.mjs");
await esbuild.build({ entryPoints: [entry], bundle: true, format: "esm", outfile: bundle, logLevel: "silent" });
globalThis.self ??= { location: { href: "file:///worker.js" } };
const { longRunMembers, buildProfile, constants } = await import(pathToFileURL(bundle).href);

const refFile = path.resolve(here, "../reference/blind_validation_30_raw_rttm_segments.csv");
const rows = readFileSync(refFile, "utf8").split(/\r?\n/).filter(Boolean);
const head = rows[0].replace(/^﻿/, "").split(",");
const [iShow, iStart, iEnd, iSpk] = ["show_id", "start_seconds", "end_seconds", "speaker_cluster"].map((k) => head.indexOf(k));
const REF = new Map();
for (const row of rows.slice(1)) {
  const c = row.split(",");
  if (c.length <= iSpk) continue;
  const list = REF.get(c[iShow]) ?? [];
  list.push({ start: Number(c[iStart]) * 1000, end: Number(c[iEnd]) * 1000, who: c[iSpk] });
  REF.set(c[iShow], list);
}
const matchShow = (file) => {
  const stem = path.basename(file).replace(/\.json$/, "");
  for (const key of REF.keys()) if (stem.includes(key) || key.includes(stem)) return key;
  const core = stem.replace(/^paevakaja-/, "").split("_")[0];
  for (const key of REF.keys()) if (core && key.includes(core)) return key;
  return undefined;
};

// One print per PERSON, not per file: the repeat captures of nr-22088 and nr-22143 are the
// same people, and putting them in four times would let those voices dominate the
// statistics they are supposed to provide a neutral background for.
const byPerson = new Map();
let dim = 0;
for (const file of process.argv.slice(2)) {
  const d = JSON.parse(readFileSync(file, "utf8"));
  const dump = d?.diagnostics?.speakers?.dump ?? d?.diagnostics?.diarization?.dump;
  const show = matchShow(file);
  const segs = show ? REF.get(show) : undefined;
  if (!dump || !segs) continue;
  dim = dump.dim;
  const raw = Buffer.from(dump.embeddings, "base64");
  const flat = new Float32Array(raw.buffer, raw.byteOffset, dump.count * dump.dim);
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
  for (let s = 0; s < speakers.length; s += 1) {
    const members = [];
    for (let i = 0; i < dump.count; i += 1) if (labelOf[i] === s && kept.has(i)) members.push(i);
    const print = buildProfile(segments, members);
    if (!print || print.seconds < constants.REGISTRY_MIN_PROFILE_SECONDS || print.coherence < constants.PROFILE_MIN_COHERENCE) continue;
    const key = `${show}:${speakers[s]}`;
    const existing = byPerson.get(key);
    if (!existing || print.seconds > existing.seconds) byPerson.set(key, print);
  }
}

const people = [...byPerson.values()];
const data = new Float32Array(people.length * dim);
people.forEach((p, i) => data.set(p.centroid, i * dim));
mkdirSync(OUT, { recursive: true });
writeFileSync(path.join(OUT, "cohort.bin"), Buffer.from(data.buffer));
writeFileSync(
  path.join(OUT, "cohort.json"),
  JSON.stringify(
    {
      dim,
      count: people.length,
      builtAt: new Date().toISOString().slice(0, 10),
      source: "Estonian broadcast news (ERR Päevakaja), one anonymous voice print per annotated speaker",
      note:
        "Impostor background for AS-norm. Anonymous 192-value centroids: no names, no audio, " +
        "not invertible to speech. Used only as a statistical reference for how close a stranger's voice is."
    },
    null,
    2
  )
);
console.log(`${people.length} voices, dim ${dim} -> ${(data.byteLength / 1024).toFixed(0)} KB at ${OUT}`);
