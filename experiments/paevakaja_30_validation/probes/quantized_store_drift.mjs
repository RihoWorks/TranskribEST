// What does storing a voice print as int8 cost the comparison it exists for?
//
// The store keeps a 192-dimensional unit vector per print. Since 2026-09-20 it is persisted
// quantized, which is about a fifth of the bytes. The bars that read those vectors -
// IDENTIFY_COSINE_THRESHOLD, IDENTIFY_SUGGEST_THRESHOLD, GALLERY_ADD_THRESHOLD - were
// calibrated on the float ones, so the question is not "is the error small" but "does any
// pair in the corpus change which side of a bar it is on".
//
// One print per (show, person) from the hand annotation, the way a stored voice is built,
// then every pair scored twice: as stored before, and after a round trip through the codec.
//
// Usage: node quantized_store_drift.mjs
import { readFileSync, readdirSync } from "node:fs";
import path from "node:path";
import { pathToFileURL, fileURLToPath } from "node:url";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import * as esbuild from "esbuild";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, "../../..").replace(/\\/g, "/");
const SRC = `${ROOT}/src/workers/speaker`;
const VOICE = `${ROOT}/src/voice`;
const scratch = mkdtempSync(path.join(tmpdir(), "qdrift-"));
const entry = path.join(scratch, "e.ts");
writeFileSync(entry, [
  `export { buildProfile, longRunMembers } from "${SRC}/profiles.ts";`,
  `export { cosineSimilarity } from "${VOICE}/math.ts";`,
  `export { encodeVoiceStore, decodeVoiceStore } from "${ROOT}/src/background/voice-codec.ts";`,
  `export * as constants from "${SRC}/constants.ts";`
].join("\n"));
const bundle = path.join(scratch, "b.mjs");
await esbuild.build({ entryPoints: [entry], bundle: true, format: "esm", outfile: bundle, logLevel: "silent" });
globalThis.self ??= { location: { href: "file:///worker.js" } };
// The codec is written for a browser; Node has these under different names.
globalThis.btoa ??= (binary) => Buffer.from(binary, "binary").toString("base64");
globalThis.atob ??= (data) => Buffer.from(data, "base64").toString("binary");
const { buildProfile, longRunMembers, cosineSimilarity, encodeVoiceStore, decodeVoiceStore, constants } =
  await import(pathToFileURL(bundle).href);

const POOLS = path.resolve(HERE, "../out/pools_30_08_2026");

function annotation() {
  const text = readFileSync(path.resolve(HERE, "../reference/blind_validation_30_annotation_blocks.csv"), "utf8");
  const lines = text.split(/\r?\n/).filter(Boolean);
  const head = lines[0].replace(/^﻿/, "").split(";");
  const col = (name) => head.indexOf(name);
  const [iShow, iStart, iEnd, iPerson] = ["show_id", "start_seconds", "end_seconds", "reference_person"].map(col);
  const byShow = new Map();
  for (const line of lines.slice(1)) {
    const cells = line.split(";");
    const person = (cells[iPerson] ?? "").trim();
    if (!person || person === "ignore" || person === "unknown") continue;
    const list = byShow.get(cells[iShow]) ?? [];
    list.push({ start: Number(cells[iStart]) * 1000, end: Number(cells[iEnd]) * 1000, person });
    byShow.set(cells[iShow], list);
  }
  return byShow;
}

const blocks = annotation();
const matchShow = (stem) => {
  for (const key of blocks.keys()) if (stem.includes(key) || key.includes(stem)) return key;
  const core = stem.replace(/^paevakaja-/, "").split("_")[0];
  for (const key of blocks.keys()) if (core && key.includes(core)) return key;
  return undefined;
};

const prints = [];
const seen = new Set();
for (const file of readdirSync(POOLS).filter((f) => f.endsWith(".json"))) {
  const show = matchShow(file.replace(".json", ""));
  const annotated = show ? blocks.get(show) : undefined;
  if (!annotated || seen.has(show)) continue;
  seen.add(show);
  const d = JSON.parse(readFileSync(path.join(POOLS, file), "utf8"));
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
  const owner = segments.map((s) => annotated.find((r) => r.start <= s.startMs && s.startMs <= r.end)?.person);
  const byPerson = new Map();
  owner.forEach((person, i) => {
    if (person) byPerson.set(person, [...(byPerson.get(person) ?? []), i]);
  });
  const people = [...byPerson.keys()];
  const clean = longRunMembers(
    segments,
    (i) => (owner[i] === undefined ? -1 : people.indexOf(owner[i])),
    constants.PROFILE_MIN_RUN_SECONDS
  );
  for (const [person, members] of byPerson) {
    const cm = members.filter((i) => clean.has(i));
    const print = buildProfile(segments, cm.length ? cm : members);
    if (print && print.seconds >= constants.REGISTRY_MIN_PROFILE_SECONDS) {
      prints.push({ id: `${show}:${person}`, show, person, centroid: print.centroid, seconds: print.seconds });
    }
  }
}

// Through the codec, exactly as the store does it.
const stored = prints.map((p) => ({
  id: p.id,
  name: p.person,
  identity: p.person,
  centroid: [...p.centroid],
  seconds: p.seconds,
  lastHeardAt: 0
}));
const restored = decodeVoiceStore(encodeVoiceStore(stored)).profiles.map((p) => Float32Array.from(p.centroid));

const before = JSON.stringify(stored).length;
const after = JSON.stringify(encodeVoiceStore(stored)).length;
console.log(`${prints.length} prints over ${seen.size} shows`);
console.log(`stored size ${(before / 1024).toFixed(0)} KB -> ${(after / 1024).toFixed(0)} KB (${(before / after).toFixed(1)}x smaller)\n`);

let worstNorm = 0;
for (const centroid of restored) {
  let norm = 0;
  for (const value of centroid) norm += value * value;
  worstNorm = Math.max(worstNorm, Math.abs(Math.sqrt(norm) - 1));
}
console.log(`largest deviation from unit length after the round trip: ${worstNorm.toExponential(2)}`);

const BARS = [
  ["suggest", constants.IDENTIFY_SUGGEST_THRESHOLD],
  ["name", constants.IDENTIFY_COSINE_THRESHOLD],
  ["gallery add", constants.GALLERY_ADD_THRESHOLD],
  ["coherence", constants.PROFILE_MIN_COHERENCE]
];
const crossings = new Map(BARS.map(([name]) => [name, 0]));
let worst = 0;
let pairs = 0;
let sum = 0;
for (let i = 0; i < prints.length; i += 1) {
  for (let j = i + 1; j < prints.length; j += 1) {
    const plain = cosineSimilarity(prints[i].centroid, prints[j].centroid);
    const coded = cosineSimilarity(restored[i], restored[j]);
    const drift = Math.abs(coded - plain);
    worst = Math.max(worst, drift);
    sum += drift;
    pairs += 1;
    for (const [name, bar] of BARS) {
      if (plain >= bar !== coded >= bar) crossings.set(name, crossings.get(name) + 1);
    }
  }
}
console.log(`\n${pairs} pairs scored both ways`);
console.log(`mean |drift| ${(sum / pairs).toExponential(2)}, worst ${worst.toExponential(2)}`);
console.log("\npairs that change which side of a bar they are on:");
for (const [name, bar] of BARS) {
  console.log(`  ${name.padEnd(12)} ${bar.toFixed(2)}   ${crossings.get(name)}`);
}
