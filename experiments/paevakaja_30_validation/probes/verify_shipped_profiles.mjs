// Runs the SHIPPED longRunMembers/buildProfile over the same pools the decision was made
// on. The analysis in long_run_profiles.mjs had its own implementation; if the extension's
// disagrees with it, the numbers in docs/TUNING.md describe something that is not shipping.
//
// Usage: node verify_shipped_profiles.mjs <pool-or-export.json> [...]
import { readFileSync, writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import * as esbuild from "esbuild";

const here = path.dirname(fileURLToPath(import.meta.url));
const SRC = path.resolve(here, "../../../src/workers/speaker");
const scratch = mkdtempSync(path.join(tmpdir(), "shipped-profiles-"));
const entry = path.join(scratch, "entry.ts");
const q = (n) => JSON.stringify(path.join(SRC, n).replace(/\\/g, "/"));
writeFileSync(entry, `export { longRunMembers, buildProfile } from ${q("profiles.ts")};\nexport * as constants from ${q("constants.ts")};\n`);
const bundle = path.join(scratch, "bundle.mjs");
await esbuild.build({ entryPoints: [entry], bundle: true, format: "esm", outfile: bundle, logLevel: "silent" });
globalThis.self ??= { location: { href: "file:///worker.js" } };
const { longRunMembers, buildProfile, constants } = await import(pathToFileURL(bundle).href);

const MIN_RUN = constants.PROFILE_MIN_RUN_SECONDS;
const GATE = constants.PROFILE_MIN_COHERENCE;
const MIN_SECONDS = constants.REGISTRY_MIN_PROFILE_SECONDS;
console.log(`shipped constants: run>=${MIN_RUN}s, coherence>=${GATE}, seconds>=${MIN_SECONDS}\n`);

const cos = (a, b) => {
  let s = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i += 1) { s += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
  return s / Math.sqrt(na * nb);
};

for (const file of process.argv.slice(2)) {
  const d = JSON.parse(readFileSync(file, "utf8"));
  const dump = d?.diagnostics?.speakers?.dump ?? d?.diagnostics?.diarization?.dump;
  if (!dump) continue;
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
  const firstStart = new Map();
  const owner = new Map();
  for (const t of dump.turns) {
    if (!firstStart.has(t.segmentIndex)) firstStart.set(t.segmentIndex, t.startMs);
    const mid = (t.startMs + t.endMs) / 2 + offset;
    const line = lines.find((l) => l.startMs <= mid && mid <= l.endMs);
    if (line?.speaker && !owner.has(t.segmentIndex)) owner.set(t.segmentIndex, line.speaker);
  }

  const speakers = [...new Set(owner.values())];
  const labelOfIndex = new Array(dump.count).fill(-1);
  for (const [index, who] of owner) labelOfIndex[index] = speakers.indexOf(who);

  const segments = Array.from({ length: dump.count }, (_, i) => ({
    embedding: flat.subarray(i * dump.dim, (i + 1) * dump.dim),
    committedSec: dump.weights[i],
    startMs: firstStart.get(i) ?? i
  }));

  const kept = longRunMembers(segments, (i) => labelOfIndex[i], MIN_RUN);
  console.log(`${path.basename(file)}`);
  console.log("    speaker              full s   clean s   coherence   drift   remembered?");
  for (let s = 0; s < speakers.length; s += 1) {
    const all = [];
    for (let i = 0; i < dump.count; i += 1) if (labelOfIndex[i] === s) all.push(i);
    if (all.length < 2) continue;
    const full = buildProfile(segments, all);
    const clean = buildProfile(segments, all.filter((i) => kept.has(i)));
    const ok = clean && clean.seconds >= MIN_SECONDS && clean.coherence >= GATE;
    console.log(
      `    ${speakers[s].padEnd(20)} ${full.seconds.toFixed(0).padStart(6)} ${(clean?.seconds ?? 0).toFixed(0).padStart(9)}` +
        ` ${(clean?.coherence ?? 0).toFixed(3).padStart(11)} ${(clean ? cos(clean.centroid, full.centroid) : 0).toFixed(4).padStart(7)}   ${ok ? "yes" : "NO"}`
    );
  }
  console.log("");
}
