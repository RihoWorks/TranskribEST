// What does folding EVERY noise segment into its nearest cluster cost?
//
// The shipped path computes a best similarity for each unplaced segment and then never
// compares it to anything - the segment joins the nearest centroid at cosine 0.9 or 0.1
// alike. On a live episode that put a female guest's short quote inside the male anchor's
// 227 s cluster, which then matched the anchor's stored voice at 0.892 and wore his name.
//
// Sweeps a floor on that fold and reports, per floor: purity against the hand annotation,
// how much speech is left unplaced, and - the number this is actually about - how often a
// folded segment lands with the wrong speaker.
import { readFileSync, writeFileSync, mkdtempSync, readdirSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { pathToFileURL, fileURLToPath } from "node:url";
import * as esbuild from "esbuild";
// Resolved from this file, so the checkout can be moved or cloned anywhere.
const ROOT = fileURLToPath(new URL("../../../", import.meta.url)).replace(/\\/g, "/").replace(/\/$/, "");

const SRC = `${ROOT}/src/workers/speaker`;
// gallery and math moved to src/voice - the background enforces the same policy.
const VOICE = `${ROOT}/src/voice`;
const scratch = mkdtempSync(path.join(tmpdir(), "nff-"));
const entry = path.join(scratch, "e.ts");
writeFileSync(entry, [
  `export { hdbscan } from "${SRC}/hdbscan.ts";`,
  `export { cosineSimilarity, normalizeVector } from "${VOICE}/math.ts";`,
  `export * as constants from "${SRC}/constants.ts";`
].join("\n"));
const out = path.join(scratch, "b.mjs");
await esbuild.build({ entryPoints: [entry], bundle: true, format: "esm", outfile: out, logLevel: "silent" });
globalThis.self ??= { location: { href: "file:///worker.js" } };
const { hdbscan, cosineSimilarity, normalizeVector, constants } = await import(pathToFileURL(out).href);

const REF = "../reference/blind_validation_30_raw_rttm_segments.csv";
function referenceByShow() {
  const text = readFileSync(REF, "utf8");
  const lines = text.split(/\r?\n/).filter(Boolean);
  const sep = lines[0].includes(";") ? ";" : ",";
  const head = lines[0].replace(/^\uFEFF/, "").split(sep);
  const [iShow, iStart, iEnd, iSpk] = ["show_id", "start_seconds", "end_seconds", "speaker_cluster"].map((k) =>
    head.indexOf(k)
  );
  const byShow = new Map();
  for (const line of lines.slice(1)) {
    const cells = line.split(sep);
    const show = cells[iShow];
    if (!show) continue;
    const list = byShow.get(show) ?? [];
    list.push({ start: Number(cells[iStart]) * 1000, end: Number(cells[iEnd]) * 1000, who: cells[iSpk] });
    byShow.set(show, list);
  }
  return byShow;
}

// The shipped fold, with a floor. floor = 0 reproduces what ships today.
function foldNoise(labels, vectors, segments, floor) {
  const dimension = vectors[0].length;
  const sums = new Map();
  for (let i = 0; i < labels.length; i += 1) {
    if (labels[i] < 0) continue;
    let sum = sums.get(labels[i]);
    if (!sum) {
      sum = new Float32Array(dimension);
      sums.set(labels[i], sum);
    }
    const weight = Math.max(segments[i].committedSec, 0.1);
    for (let d = 0; d < dimension; d += 1) sum[d] += vectors[i][d] * weight;
  }
  const keys = [...sums.keys()];
  const centroids = keys.map((k) => normalizeVector(sums.get(k).slice()));
  const folded = [];
  const out = [...labels];
  for (let i = 0; i < out.length; i += 1) {
    if (out[i] >= 0) continue;
    let best = 0;
    let bestSim = -Infinity;
    for (let c = 0; c < centroids.length; c += 1) {
      const s = cosineSimilarity(vectors[i], centroids[c]);
      if (s > bestSim) {
        bestSim = s;
        best = c;
      }
    }
    if (bestSim >= floor) {
      out[i] = keys[best];
      folded.push({ index: i, sim: bestSim, label: keys[best] });
    }
  }
  return { labels: out, folded };
}

function purityOf(labels, owner) {
  const counts = new Map();
  let covered = 0;
  labels.forEach((label, i) => {
    if (owner[i] === undefined) return;
    covered += 1;
    const inner = counts.get(label) ?? new Map();
    inner.set(owner[i], (inner.get(owner[i]) ?? 0) + 1);
    counts.set(label, inner);
  });
  if (covered === 0) return { purity: 1, covered: 0 };
  let correct = 0;
  for (const inner of counts.values()) correct += Math.max(...inner.values());
  return { purity: correct / covered, covered };
}

// Which reference speaker owns each cluster, by majority of covered segments. Used to ask
// whether a folded segment joined the right person.
function ownerOfCluster(labels, owner) {
  const counts = new Map();
  labels.forEach((label, i) => {
    if (owner[i] === undefined) return;
    const inner = counts.get(label) ?? new Map();
    inner.set(owner[i], (inner.get(owner[i]) ?? 0) + 1);
    counts.set(label, inner);
  });
  const majority = new Map();
  for (const [label, inner] of counts) {
    majority.set(label, [...inner.entries()].sort((a, b) => b[1] - a[1])[0][0]);
  }
  return majority;
}

const FLOORS = [0, 0.3, 0.4, 0.5, 0.6, 0.7];
const byShow = referenceByShow();
const matchShow = (stem) => {
  for (const key of byShow.keys()) if (stem.includes(key) || key.includes(stem)) return key;
  const core = stem.replace(/^paevakaja-/, "").split("_")[0];
  for (const key of byShow.keys()) if (core && key.includes(core)) return key;
  return undefined;
};

const totals = FLOORS.map(() => ({ correct: 0, covered: 0, unplaced: 0, segs: 0, foldedWrong: 0, foldedCovered: 0 }));
console.log("per pool: noise, and what the floor does to it\n");
console.log("pool                             segs  noise   floor 0 wrong   floor .5 wrong   floor .5 unplaced");
for (const file of readdirSync("../out/pools").filter((f) => f.endsWith(".json"))) {
  const d = JSON.parse(readFileSync(path.join("../out/pools", file), "utf8"));
  const dump = (d.diagnostics.speakers ?? d.diagnostics.diarization).dump;
  const raw = Buffer.from(dump.embeddings, "base64");
  const flat = new Float32Array(raw.buffer, raw.byteOffset, dump.count * dump.dim);
  const segments = Array.from({ length: dump.count }, (_, i) => ({
    embedding: flat.subarray(i * dump.dim, (i + 1) * dump.dim),
    committedSec: dump.weights?.[i] ?? 0.5
  }));
  const vectors = segments.map((s) => s.embedding);
  const first = new Map();
  for (const t of dump.turns) if (!first.has(t.segmentIndex)) first.set(t.segmentIndex, t.startMs);
  const show = matchShow(file.replace(/\.json$/, ""));
  const segs = show ? byShow.get(show) : undefined;
  const owner = Array.from({ length: dump.count }, (_, i) => {
    const at = first.get(i);
    if (at === undefined || !segs) return undefined;
    return segs.find((r) => r.start <= at && at <= r.end)?.who;
  });

  const result = hdbscan(vectors, constants.HDBSCAN_MIN_CLUSTER_SIZE, constants.HDBSCAN_MIN_SAMPLES);
  // The noise-fallback path re-clusters instead of folding, so it has no fold to floor.
  if (result.noiseCount / segments.length > constants.HDBSCAN_MAX_NOISE_FRACTION) {
    console.log(`${file.replace(".json", "").slice(0, 30).padEnd(32)} (noise fallback, no fold)`);
    continue;
  }
  const row = [];
  for (let f = 0; f < FLOORS.length; f += 1) {
    const { labels, folded } = foldNoise(result.labels, vectors, segments, FLOORS[f]);
    const { purity, covered } = purityOf(labels, owner);
    const majority = ownerOfCluster(labels, owner);
    let wrong = 0;
    let foldedCovered = 0;
    for (const fold of folded) {
      if (owner[fold.index] === undefined) continue;
      foldedCovered += 1;
      if (majority.get(fold.label) !== owner[fold.index]) wrong += 1;
    }
    const unplaced = labels.filter((l) => l < 0).length;
    totals[f].correct += purity * covered;
    totals[f].covered += covered;
    totals[f].unplaced += unplaced;
    totals[f].segs += segments.length;
    totals[f].foldedWrong += wrong;
    totals[f].foldedCovered += foldedCovered;
    row.push({ wrong, foldedCovered, unplaced });
  }
  console.log(
    `${file.replace(".json", "").slice(0, 30).padEnd(32)} ${String(segments.length).padStart(5)} ${String(result.noiseCount).padStart(6)}   ` +
      `${String(row[0].wrong).padStart(6)}/${String(row[0].foldedCovered).padEnd(6)}  ` +
      `${String(row[3].wrong).padStart(6)}/${String(row[3].foldedCovered).padEnd(6)}  ${String(row[3].unplaced).padStart(10)}`
  );
}

console.log("\nacross every pool that folds:\n");
console.log("floor   purity   folded into the WRONG speaker   segments left unplaced");
for (let f = 0; f < FLOORS.length; f += 1) {
  const t = totals[f];
  const wrongPct = t.foldedCovered > 0 ? (t.foldedWrong / t.foldedCovered) * 100 : 0;
  console.log(
    ` ${FLOORS[f].toFixed(2)}   ${(t.correct / t.covered).toFixed(4)}   ` +
      `${String(t.foldedWrong).padStart(5)} of ${String(t.foldedCovered).padEnd(5)} (${wrongPct.toFixed(1)}%)      ` +
      `${String(t.unplaced).padStart(5)} of ${t.segs} (${((t.unplaced / t.segs) * 100).toFixed(1)}%)`
  );
}
