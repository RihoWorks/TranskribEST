// The measurement every threshold in this project has been guessing at.
//
// docs/TUNING.md said, in four places, that cross-recording genuine pairs cannot be
// measured because the reference carries no identity annotation. That was true of
// blind_validation_30_raw_rttm_segments.csv - the file the harnesses happened to read -
// and false of the folder: blind_validation_30_annotation_blocks.csv beside it carries
// 2763 hand-annotated blocks naming 358 people, 53 of whom appear in more than one show.
//
// So: build one voice print per (show, person) from the pools, the way the extension builds
// a stored print, and compare them.
//
//   genuine  = same person, DIFFERENT shows - the distribution the bar actually judges
//   impostor = different people
//
// Repeat captures of one show are excluded from genuine pairs by construction, which is
// what makes this different from every earlier attempt here.
import { readFileSync, writeFileSync, mkdtempSync, readdirSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { pathToFileURL, fileURLToPath } from "node:url";
import * as esbuild from "esbuild";
// Resolved from this file, so the checkout can be moved or cloned anywhere.
const ROOT = fileURLToPath(new URL("../../../", import.meta.url)).replace(/\\/g, "/").replace(/\/$/, "");

const SRC = `${ROOT}/src/workers/speaker`;
const VOICE = `${ROOT}/src/voice`;
const scratch = mkdtempSync(path.join(tmpdir(), "cst-"));
const entry = path.join(scratch, "e.ts");
writeFileSync(entry, [
  `export { buildProfile, longRunMembers } from "${SRC}/profiles.ts";`,
  `export { cosineSimilarity } from "${VOICE}/math.ts";`,
  `export * as constants from "${SRC}/constants.ts";`
].join("\n"));
const out = path.join(scratch, "b.mjs");
await esbuild.build({ entryPoints: [entry], bundle: true, format: "esm", outfile: out, logLevel: "silent" });
globalThis.self ??= { location: { href: "file:///worker.js" } };
const { buildProfile, longRunMembers, cosineSimilarity, constants } = await import(pathToFileURL(out).href);

const BAR = constants.IDENTIFY_COSINE_THRESHOLD;
const SUGGEST = constants.IDENTIFY_SUGGEST_THRESHOLD;
const WRITE = constants.GALLERY_ADD_THRESHOLD;

// Hand annotation: one row per block of one speaker, with the person's real name.
function annotation() {
  const text = readFileSync("../reference/blind_validation_30_annotation_blocks.csv", "utf8");
  const lines = text.split(/\r?\n/).filter(Boolean);
  const head = lines[0].replace(/^\uFEFF/, "").split(";");
  const col = (name) => head.indexOf(name);
  const [iShow, iStart, iEnd, iPerson] = ["show_id", "start_seconds", "end_seconds", "reference_person"].map(col);
  const byShow = new Map();
  for (const line of lines.slice(1)) {
    const cells = line.split(";");
    const person = (cells[iPerson] ?? "").trim();
    if (!person || person === "ignore" || person === "unknown") {
      continue;
    }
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

// One print per (show, person), built the way a stored voice is: long uninterrupted runs
// only, seconds-weighted.
const prints = [];
const seenShow = new Set();
for (const file of readdirSync("../out/pools").filter((f) => f.endsWith(".json"))) {
  const stem = file.replace(".json", "");
  const show = matchShow(stem);
  const segs = show ? blocks.get(show) : undefined;
  if (!segs) continue;
  // Repeat captures of one show would look like a second recording and are not one.
  if (seenShow.has(show)) continue;
  seenShow.add(show);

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
  const owner = segments.map((s) => segs.find((r) => r.start <= s.startMs && s.startMs <= r.end)?.person);
  const byPerson = new Map();
  owner.forEach((person, i) => {
    if (!person) return;
    const list = byPerson.get(person) ?? [];
    list.push(i);
    byPerson.set(person, list);
  });
  // The long-run filter, applied per PERSON: the annotation says who, and this keeps only
  // the stretches where they spoke without interruption.
  const clean = longRunMembers(segments, (i) => (owner[i] === undefined ? -1 : [...byPerson.keys()].indexOf(owner[i])), constants.PROFILE_MIN_RUN_SECONDS);
  for (const [person, members] of byPerson) {
    const cm = members.filter((i) => clean.has(i));
    const print = buildProfile(segments, cm.length ? cm : members);
    if (print && print.seconds >= constants.REGISTRY_MIN_PROFILE_SECONDS) {
      prints.push({ show, person, centroid: print.centroid, seconds: print.seconds });
    }
  }
}

const people = new Set(prints.map((p) => p.person));
console.log(`${prints.length} prints over ${seenShow.size} distinct shows, ${people.size} people`);
const inMany = [...people].filter((n) => new Set(prints.filter((p) => p.person === n).map((p) => p.show)).size > 1);
console.log(`${inMany.length} of them appear in more than one of those shows\n`);

const genuine = [];
const impostor = [];
for (let i = 0; i < prints.length; i += 1) {
  for (let j = i + 1; j < prints.length; j += 1) {
    const score = cosineSimilarity(prints[i].centroid, prints[j].centroid);
    if (prints[i].person === prints[j].person) {
      if (prints[i].show !== prints[j].show) genuine.push({ score, who: prints[i].person, a: prints[i].show, b: prints[j].show });
    } else {
      impostor.push({
        score,
        a: prints[i].person,
        b: prints[j].person,
        secondsA: prints[i].seconds,
        secondsB: prints[j].seconds,
        shortest: Math.min(prints[i].seconds, prints[j].seconds)
      });
    }
  }
}
const q = (arr, p) => {
  const s = arr.map((x) => x.score).sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.floor(p * s.length))];
};
console.log(`GENUINE  cross-recording pairs: ${genuine.length}`);
if (genuine.length) {
  console.log(
    `  min ${q(genuine, 0).toFixed(3)}  p05 ${q(genuine, 0.05).toFixed(3)}  p25 ${q(genuine, 0.25).toFixed(3)}  ` +
      `median ${q(genuine, 0.5).toFixed(3)}  max ${q(genuine, 1).toFixed(3)}`
  );
}
console.log(`IMPOSTOR pairs: ${impostor.length}`);
if (impostor.length) {
  console.log(
    `  median ${q(impostor, 0.5).toFixed(3)}  p95 ${q(impostor, 0.95).toFixed(3)}  p99 ${q(impostor, 0.99).toFixed(3)}  ` +
      `p999 ${q(impostor, 0.999).toFixed(3)}  max ${q(impostor, 1).toFixed(3)}`
  );
}

console.log("\nwhat the shipped bars do to these:");
for (const [name, bar] of [["suggest", SUGGEST], ["name", BAR], ["write", WRITE]]) {
  const kept = genuine.filter((g) => g.score >= bar).length;
  const through = impostor.filter((i) => i.score >= bar).length;
  console.log(
    `  ${name.padEnd(8)} ${bar.toFixed(2)}   genuine kept ${kept}/${genuine.length} (${((kept / Math.max(1, genuine.length)) * 100).toFixed(0)}%)` +
      `   impostors through ${through}/${impostor.length} (${((through / Math.max(1, impostor.length)) * 100).toFixed(3)}%)`
  );
}

console.log("\nthe genuine pairs the naming bar misses:");
for (const g of genuine.filter((x) => x.score < BAR).sort((a, b) => b.score - a.score).slice(0, 12)) {
  console.log(`  ${g.score.toFixed(3)}  ${g.who}  (${g.a} vs ${g.b})`);
}
console.log("\nthe impostor pairs that come closest:");
for (const i of impostor.sort((a, b) => b.score - a.score).slice(0, 8)) {
  console.log(
    `  ${i.score.toFixed(3)}  ${i.a} (${i.secondsA.toFixed(0)}s)  vs  ${i.b} (${i.secondsB.toFixed(0)}s)`
  );
}

// Does the tail come from short prints? A print near the storage minimum is a noisy
// estimate of a voice, and a noisy estimate lands closer to strangers than a good one.
console.log("");
console.log("the closest impostor pair, by how much speech the SHORTER print rests on:");
for (const [lo, hi] of [[0, 10], [10, 20], [20, 40], [40, 80], [80, 1e9]]) {
  const band = impostor.filter((x) => x.shortest >= lo && x.shortest < hi);
  if (!band.length) continue;
  const max = Math.max(...band.map((x) => x.score));
  const over = band.filter((x) => x.score >= BAR).length;
  console.log(
    `  shorter print ${String(lo).padStart(3)}-${hi > 1e8 ? "  +" : String(hi).padStart(3)} s   n=${String(band.length).padStart(4)}   ` +
      `max ${max.toFixed(3)}   over the bar: ${over}`
  );
}
const shortPrints = prints.filter((p) => p.seconds < 20).length;
console.log("");
console.log(`${shortPrints} of ${prints.length} prints rest on under 20 s.`);
