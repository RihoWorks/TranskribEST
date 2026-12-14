// How often does a transcript line span a speaker change?
//
// mapTurnsToLines() gives a whole line to whichever speaker overlaps it most, so a line
// holding two people cannot be labelled correctly - only less wrongly. This sizes that:
// how many lines are contested, how badly, and how many of them carry the word timings a
// split would need.
//
// The speaker turns are reconstructed by running the SHIPPED hdbscan over the export's
// embedding dump, so this is the pipeline's own answer rather than a model of it.
//
// Usage: node contested_lines.mjs <export-with-dump.json> [...]
import { readFileSync, writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import * as esbuild from "esbuild";

const here = path.dirname(fileURLToPath(import.meta.url));
const SRC = path.resolve(here, "../../../src/workers/speaker");
const scratch = mkdtempSync(path.join(tmpdir(), "contested-"));
const entry = path.join(scratch, "entry.ts");
const q = (n) => JSON.stringify(path.join(SRC, n).replace(/\\/g, "/"));
writeFileSync(entry, `export { hdbscan } from ${q("hdbscan.ts")};\nexport * as constants from ${q("constants.ts")};\n`);
const bundle = path.join(scratch, "bundle.mjs");
await esbuild.build({ entryPoints: [entry], bundle: true, format: "esm", outfile: bundle, logLevel: "silent" });
globalThis.self ??= { location: { href: "file:///worker.js" } };
const { hdbscan, constants } = await import(pathToFileURL(bundle).href);

// A line is "contested" when the runner-up holds at least this much of the overlap. Below
// it, the second speaker is a sliver of a boundary rather than a turn that got swallowed.
const CONTESTED_SHARE = 0.15;

for (const file of process.argv.slice(2)) {
  const d = JSON.parse(readFileSync(file, "utf8"));
  const dump = d?.diagnostics?.speakers?.dump ?? d?.diagnostics?.diarization?.dump;
  if (!dump) { console.error(`skip ${path.basename(file)} - no dump`); continue; }

  const raw = Buffer.from(dump.embeddings, "base64");
  const flat = new Float32Array(raw.buffer, raw.byteOffset, dump.count * dump.dim);
  const vectors = Array.from({ length: dump.count }, (_, i) => flat.subarray(i * dump.dim, (i + 1) * dump.dim));
  const result = hdbscan(vectors, constants.HDBSCAN_MIN_CLUSTER_SIZE, constants.HDBSCAN_MIN_SAMPLES);

  // Noise folds into the nearest cluster centroid, as the worker does.
  const labels = [...result.labels];
  const sums = new Map();
  for (let i = 0; i < labels.length; i += 1) {
    if (labels[i] < 0) continue;
    let e = sums.get(labels[i]);
    if (!e) { e = new Float64Array(dump.dim); sums.set(labels[i], e); }
    for (let k = 0; k < dump.dim; k += 1) e[k] += vectors[i][k];
  }
  const centroids = [...sums.entries()].map(([label, v]) => {
    let n = 0;
    for (const x of v) n += x * x;
    n = Math.sqrt(n) || 1;
    return { label, v: Float64Array.from(v, (x) => x / n) };
  });
  for (let i = 0; i < labels.length; i += 1) {
    if (labels[i] >= 0 || centroids.length === 0) continue;
    let best = centroids[0].label;
    let bestSim = -Infinity;
    for (const c of centroids) {
      let s = 0;
      for (let k = 0; k < dump.dim; k += 1) s += vectors[i][k] * c.v[k];
      if (s > bestSim) { bestSim = s; best = c.label; }
    }
    labels[i] = best;
  }

  // Turns on the capture clock, each carrying the speaker of its segment.
  const turns = dump.turns
    .filter((t) => labels[t.segmentIndex] !== undefined)
    .map((t) => ({ startMs: t.startMs, endMs: t.endMs, speaker: labels[t.segmentIndex] }));

  const lines = d.lines.filter((l) => typeof l.startMs === "number").sort((a, b) => a.startMs - b.startMs);
  const hitsAt = (offset) => {
    let hits = 0;
    for (const t of turns) {
      const mid = (t.startMs + t.endMs) / 2 + offset;
      for (const l of lines) if (l.startMs <= mid && mid <= l.endMs) { hits += 1; break; }
    }
    return hits;
  };
  const seed = lines[0].startMs - turns[0].endMs;
  let offset = seed;
  let best = -1;
  for (let c = seed - 20000; c <= seed + 20000; c += 250) {
    const h = hitsAt(c);
    if (h > best) { best = h; offset = c; }
  }

  let covered = 0;
  let contested = 0;
  let contestedWithWords = 0;
  const shares = [];
  for (const line of lines) {
    const bySpeaker = new Map();
    for (const t of turns) {
      const ov = Math.min(line.endMs, t.endMs + offset) - Math.max(line.startMs, t.startMs + offset);
      if (ov > 0) bySpeaker.set(t.speaker, (bySpeaker.get(t.speaker) ?? 0) + ov);
    }
    if (bySpeaker.size === 0) continue;
    covered += 1;
    const sorted = [...bySpeaker.values()].sort((a, b) => b - a);
    const total = sorted.reduce((a, b) => a + b, 0);
    shares.push(sorted[0] / total);
    if (sorted.length > 1 && sorted[1] / total >= CONTESTED_SHARE) {
      contested += 1;
      if (line.timingSource === "word") contestedWithWords += 1;
    }
  }
  console.log("  lines that visibly hold two people:");
  for (const line of lines) {
    if (!/(Arko|Madis|Ivo)[,.]\s+(Kes|Mis|kes|mis)/.test(line.text)) continue;
    const by = new Map();
    for (const t of turns) {
      const ov = Math.min(line.endMs, t.endMs + offset) - Math.max(line.startMs, t.startMs + offset);
      if (ov > 0) by.set(t.speaker, (by.get(t.speaker) ?? 0) + ov);
    }
    const sorted = [...by.values()].sort((a, b) => b - a);
    const total = sorted.reduce((a, b) => a + b, 0) || 1;
    console.log(`    winnerShare=${(sorted[0] / total).toFixed(2)} distinctSpeakers=${by.size}  "${line.text.slice(0, 58)}"`);
  }
  shares.sort((a, b) => a - b);
  const sweep = [0.02, 0.05, 0.10, 0.15, 0.25].map((bar) => {
    let n = 0;
    for (const line of lines) {
      const by = new Map();
      for (const t of turns) {
        const ov = Math.min(line.endMs, t.endMs + offset) - Math.max(line.startMs, t.startMs + offset);
        if (ov > 0) by.set(t.speaker, (by.get(t.speaker) ?? 0) + ov);
      }
      if (by.size < 2) continue;
      const sorted = [...by.values()].sort((a, b) => b - a);
      const total = sorted.reduce((a, b) => a + b, 0);
      if (sorted[1] / total >= bar) n += 1;
    }
    return `${(bar * 100).toFixed(0)}%:${((n / covered) * 100).toFixed(1)}%`;
  }).join("  ");
  const pct = (p) => shares[Math.floor((shares.length - 1) * p)];
  console.log(
    `${path.basename(file).padEnd(40)} lines=${String(covered).padStart(4)}  speakers=${centroids.length}\n` +
      `  contested (runner-up >=${CONTESTED_SHARE * 100}%): ${contested} (${((contested / covered) * 100).toFixed(1)}%)` +
      `   of those splittable (word timing): ${contestedWithWords} (${contested ? ((contestedWithWords / contested) * 100).toFixed(0) : 0}%)\n` +
      `  runner-up bar sweep: ${sweep}
` +
      `  winner share: p10=${pct(0.1).toFixed(2)} median=${pct(0.5).toFixed(2)}  lines where winner holds <60%: ${shares.filter((s) => s < 0.6).length}\n`
  );
}
