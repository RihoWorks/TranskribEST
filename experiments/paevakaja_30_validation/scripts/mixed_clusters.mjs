// How often does the Stop pass leave a cluster it could itself tell is two people?
//
// identifyClusters refuses to name or store a cluster whose whole-cluster coherence is below
// PROFILE_MIN_COHERENCE - "mixed". That is a detector the pass already runs, and it acts on
// nothing but the voice store: the cluster stays merged. Before building a split on top of
// it, this asks how good a detector it is.
//
// The shipped Stop path is replayed exactly - HDBSCAN, the noise gate and solo rescue, blend
// demotion and the noise fold - on every annotated pool. Each final cluster is then scored two
// ways: its coherence (what the pass can see) and, from the hand annotation, how much of its
// speech belongs to someone other than its main speaker (what is true).
//
//   node mixed_clusters.mjs [poolsDir]
import { readFileSync, writeFileSync, mkdtempSync, readdirSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { pathToFileURL, fileURLToPath } from "node:url";
import * as esbuild from "esbuild";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, "../../..").replace(/\\/g, "/");
const SRC = `${ROOT}/src/workers/speaker`;
const scratch = mkdtempSync(path.join(tmpdir(), "mixed-"));
const entry = path.join(scratch, "e.ts");
writeFileSync(entry, [
  `export { hdbscan } from "${SRC}/hdbscan.ts";`,
  `export { demoteBlendsAndFold } from "${SRC}/pool-clustering.ts";`,
  `export { buildProfile } from "${SRC}/profiles.ts";`,
  `export * as constants from "${SRC}/constants.ts";`
].join("\n"));
const bundle = path.join(scratch, "b.mjs");
await esbuild.build({ entryPoints: [entry], bundle: true, format: "esm", outfile: bundle, logLevel: "silent" });
globalThis.self ??= { location: { href: "file:///worker.js" } };
const { hdbscan, demoteBlendsAndFold, buildProfile, constants } = await import(pathToFileURL(bundle).href);

const POOLS = process.argv[2] ? path.resolve(process.cwd(), process.argv[2]) : path.resolve(HERE, "../out/pools_30_08_2026");
const BAR = constants.PROFILE_MIN_COHERENCE;
// A cluster is "really two people" when someone other than its main speaker holds at least
// this share of its annotated speech. Lower, and every cluster that swallowed a few boundary
// segments of a neighbour would count; higher, and a genuine merge of a host with a brief
// guest would not.
const SECOND_SHARE = 0.2;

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

const clusters = [];
const perShow = [];
for (const file of readdirSync(POOLS).filter((f) => f.endsWith(".json"))) {
  const stem = file.replace(".json", "");
  const show = matchShow(stem);
  const annotated = show ? blocks.get(show) : undefined;
  if (!annotated) continue;

  const d = JSON.parse(readFileSync(path.join(POOLS, file), "utf8"));
  const dump = (d.diagnostics.speakers ?? d.diagnostics.diarization).dump;
  const raw = Buffer.from(dump.embeddings, "base64");
  const flat = new Float32Array(raw.buffer, raw.byteOffset, dump.count * dump.dim);
  const first = new Map();
  for (const t of dump.turns) if (!first.has(t.segmentIndex)) first.set(t.segmentIndex, t.startMs);
  const segments = Array.from({ length: dump.count }, (_, i) => ({
    embedding: flat.subarray(i * dump.dim, (i + 1) * dump.dim),
    committedSec: dump.weights?.[i] ?? 0.5,
    blended: Boolean(dump.blended?.[i]),
    startMs: first.get(i) ?? i
  }));
  const owner = segments.map((s) => annotated.find((r) => r.start <= s.startMs && s.startMs <= r.end)?.person);

  // The shipped Stop path, step for step (speaker.worker.ts, emitHdbscanTurns).
  const vectors = segments.map((s) => s.embedding);
  const result = hdbscan(vectors, constants.HDBSCAN_MIN_CLUSTER_SIZE, constants.HDBSCAN_MIN_SAMPLES);
  if (result.clusterCount === 0) continue;
  let soloRescue = false;
  if (result.noiseCount / segments.length > constants.HDBSCAN_MAX_NOISE_FRACTION) {
    const whole = buildProfile(segments, segments.map((_, i) => i));
    soloRescue = whole !== undefined && whole.coherence >= BAR;
  }
  const labels = demoteBlendsAndFold({
    labels: soloRescue ? new Array(segments.length).fill(0) : [...result.labels],
    vectors,
    committedSec: segments.map((s) => s.committedSec),
    blended: segments.map((s) => s.blended),
    noiseCount: result.noiseCount,
    soloRescue
  }).labels;

  const byCluster = new Map();
  labels.forEach((label, i) => {
    if (label < 0) return;
    byCluster.set(label, [...(byCluster.get(label) ?? []), i]);
  });
  let showMixed = 0;
  let showMerged = 0;
  for (const [label, members] of byCluster) {
    const coherence = buildProfile(segments, members)?.coherence ?? 0;
    const seconds = members.reduce((sum, i) => sum + segments[i].committedSec, 0);
    const byPerson = new Map();
    let annotatedSec = 0;
    for (const i of members) {
      if (!owner[i]) continue;
      annotatedSec += segments[i].committedSec;
      byPerson.set(owner[i], (byPerson.get(owner[i]) ?? 0) + segments[i].committedSec);
    }
    const ranked = [...byPerson.values()].sort((a, b) => b - a);
    const secondShare = annotatedSec > 0 ? (annotatedSec - (ranked[0] ?? 0)) / annotatedSec : 0;
    const people = [...byPerson.values()].filter((s) => s / Math.max(annotatedSec, 1e-9) >= 0.1).length;
    const mixed = coherence < BAR;
    const merged = secondShare >= SECOND_SHARE;
    if (mixed) showMixed += 1;
    if (merged) showMerged += 1;
    clusters.push({ show, label, seconds, coherence, secondShare, people, mixed, merged });
  }
  perShow.push({ show, clusters: byCluster.size, mixed: showMixed, merged: showMerged });
}

// ------------------------------------------------------------------ report

const count = (predicate) => clusters.filter(predicate).length;
const secs = (predicate) => clusters.filter(predicate).reduce((sum, c) => sum + c.seconds, 0);
console.log(`${perShow.length} annotated shows, ${clusters.length} final clusters\n`);

console.log(`coherence bar ${BAR}; "really two people" = someone else holds >= ${SECOND_SHARE * 100}% of the cluster\n`);
console.log("                        really one person   really two+   total");
console.log(
  `flagged mixed           ${String(count((c) => c.mixed && !c.merged)).padStart(17)}   ${String(count((c) => c.mixed && c.merged)).padStart(11)}   ${String(count((c) => c.mixed)).padStart(5)}`
);
console.log(
  `not flagged             ${String(count((c) => !c.mixed && !c.merged)).padStart(17)}   ${String(count((c) => !c.mixed && c.merged)).padStart(11)}   ${String(count((c) => !c.mixed)).padStart(5)}`
);
console.log(
  `\nspeech in merged clusters: ${(secs((c) => c.merged) / 60).toFixed(1)} min of ${(secs(() => true) / 60).toFixed(1)} ` +
    `(${((100 * secs((c) => c.merged)) / secs(() => true)).toFixed(1)}%)`
);

console.log("\nevery cluster that is really two people or is flagged, largest first:");
console.log("show                            cluster   minutes  coherence  second share  people  flagged");
for (const c of clusters.filter((x) => x.merged || x.mixed).sort((a, b) => b.seconds - a.seconds)) {
  console.log(
    `${c.show.slice(0, 30).padEnd(32)}${String(c.label).padStart(7)}${(c.seconds / 60).toFixed(1).padStart(10)}` +
      `${c.coherence.toFixed(3).padStart(11)}${(c.secondShare * 100).toFixed(0).padStart(12)}%${String(c.people).padStart(8)}   ${c.mixed ? "mixed" : "-"}`
  );
}

// Where the true merges sit on the coherence axis. If they bunch just above the bar, a
// slightly higher bar would catch them; if they spread across it, coherence is not the signal.
console.log("\ncoherence of clusters that are really one person vs really two+:");
for (const [lo, hi] of [[0, 0.7], [0.7, 0.75], [0.75, 0.8], [0.8, 0.85], [0.85, 0.9], [0.9, 1.01]]) {
  const band = clusters.filter((c) => c.coherence >= lo && c.coherence < hi);
  console.log(
    `  ${lo.toFixed(2)}-${hi > 1 ? "1.00" : hi.toFixed(2)}   one person ${String(band.filter((c) => !c.merged).length).padStart(3)}` +
      `   two+ ${String(band.filter((c) => c.merged).length).padStart(3)}`
  );
}
