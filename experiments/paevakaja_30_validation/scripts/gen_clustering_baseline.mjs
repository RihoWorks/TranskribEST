// Writes the baseline the regression test compares against. Run when a change to the
// clustering is INTENDED: the diff in the committed baseline is then the record of it.
import { readdirSync, readFileSync, writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { pathToFileURL, fileURLToPath } from "node:url";
import * as esbuild from "esbuild";
// Resolved from this file, so the checkout can be moved or cloned anywhere.
const ROOT = fileURLToPath(new URL("../../../", import.meta.url)).replace(/\\/g, "/").replace(/\/$/, "");
const SRC = `${ROOT}/src/workers/speaker`;
const scratch = mkdtempSync(path.join(tmpdir(), "base-"));
const entry = path.join(scratch, "e.ts");
writeFileSync(entry, [
  `export { hdbscan } from "${SRC}/hdbscan.ts";`,
  `export { asksWhetherOneVoice, demoteBlendsAndFold } from "${SRC}/pool-clustering.ts";`,
  `export { buildProfile } from "${SRC}/profiles.ts";`,
  `export * as constants from "${SRC}/constants.ts";`
].join("\n"));
const out = path.join(scratch, "b.mjs");
await esbuild.build({ entryPoints: [entry], bundle: true, format: "esm", outfile: out, logLevel: "silent" });
globalThis.self ??= { location: { href: "file:///w.js" } };
const { hdbscan, asksWhetherOneVoice, demoteBlendsAndFold, buildProfile, constants } = await import(pathToFileURL(out).href);
console.debug = () => {};

const POOLS = `${ROOT}/experiments/paevakaja_30_validation/out/pools`;
const REFCSV = `${ROOT}/experiments/paevakaja_30_validation/reference/blind_validation_30_raw_rttm_segments.csv`;
const rows = readFileSync(REFCSV, "utf8").split(/\r?\n/).filter(Boolean);
const head = rows[0].replace(/^\ufeff/, "").split(",");
const [iShow, iStart, iEnd, iSpk] = ["show_id","start_seconds","end_seconds","speaker_cluster"].map((k) => head.indexOf(k));
const REF = new Map();
for (const row of rows.slice(1)) {
  const c = row.split(",");
  if (c.length <= iSpk) continue;
  const list = REF.get(c[iShow]) ?? [];
  list.push({ start: +c[iStart] * 1000, end: +c[iEnd] * 1000, who: c[iSpk] });
  REF.set(c[iShow], list);
}
const matchShow = (file) => {
  const stem = path.basename(file).replace(/\.json$/, "");
  for (const key of REF.keys()) if (stem.includes(key) || key.includes(stem)) return key;
  const core = stem.replace(/^paevakaja-/, "").split("_")[0];
  for (const key of REF.keys()) if (core && key.includes(core)) return key;
};
const baseline = {};
for (const file of readdirSync(POOLS).filter((f) => f.endsWith(".json"))) {
  const d = JSON.parse(readFileSync(path.join(POOLS, file), "utf8"));
  const dump = d?.diagnostics?.speakers?.dump ?? d?.diagnostics?.diarization?.dump;
  if (!dump) continue;
  const raw = Buffer.from(dump.embeddings, "base64");
  const flat = new Float32Array(raw.buffer, raw.byteOffset, dump.count * dump.dim);
  const segments = Array.from({ length: dump.count }, (_, i) => ({
    embedding: flat.subarray(i * dump.dim, (i + 1) * dump.dim),
    committedSec: dump.weights?.[i] ?? 0.5,
    blended: dump.blended?.[i] === 1
  }));
  // The same steps as clusterLikeStop in clustering.regression.test.ts, which mirrors the
  // worker's emitHdbscanTurns: guarded HDBSCAN, whole-pool rescue, blend demotion, fold.
  const vectors = segments.map((s) => s.embedding);
  const committedSec = segments.map((s) => s.committedSec);
  const r = hdbscan(vectors, constants.HDBSCAN_MIN_CLUSTER_SIZE, constants.HDBSCAN_MIN_SAMPLES, undefined, {
    weights: committedSec,
    minSeconds: constants.HDBSCAN_KEEP_SPLIT_MIN_SECONDS,
    maxSimilarity: constants.HDBSCAN_KEEP_SPLIT_MAX_SIMILARITY
  });
  const noise = r.noiseCount / segments.length;
  let soloRescue = false;
  if (r.clusterCount === 0 || asksWhetherOneVoice(r, segments.length)) {
    const whole = buildProfile(segments.map((s, i) => ({ ...s, startMs: i })), segments.map((_, i) => i));
    soloRescue = whole !== undefined && whole.coherence >= constants.PROFILE_MIN_COHERENCE;
  }
  const folded = demoteBlendsAndFold({
    labels: soloRescue ? new Array(segments.length).fill(0) : [...r.labels],
    vectors,
    committedSec,
    blended: segments.map((s) => s.blended),
    noiseCount: r.noiseCount,
    soloRescue
  });
  const labels = folded.labels;
  const unplaced = folded.leftUnplaced / segments.length;
  const show = matchShow(file);
  const segs = show ? REF.get(show) : undefined;
  const first = new Map();
  for (const t of dump.turns) if (!first.has(t.segmentIndex)) first.set(t.segmentIndex, t.startMs);
  const counts = new Map();
  let covered = 0;
  labels.forEach((label, i) => {
    const at = first.get(i);
    const who = at !== undefined && segs ? segs.find((x) => x.start <= at && at <= x.end)?.who : undefined;
    if (who === undefined) return;
    covered += 1;
    const inner = counts.get(label) ?? new Map();
    inner.set(who, (inner.get(who) ?? 0) + 1);
    counts.set(label, inner);
  });
  let correct = 0;
  for (const inner of counts.values()) correct += Math.max(...inner.values());
  const purity = covered ? correct / covered : 1;
  baseline[file] = {
    clusters: new Set(labels.filter((l) => l >= 0)).size,
    noise: +noise.toFixed(4),
    purity: +purity.toFixed(4),
    unplaced: +unplaced.toFixed(4)
  };
  console.log(
    `${file}: ${baseline[file].clusters} clusters, noise ${(noise * 100).toFixed(1)}%, ` +
      `purity ${(purity * 100).toFixed(1)}%, unplaced ${(unplaced * 100).toFixed(1)}%`
  );
}
writeFileSync(`${SRC}/clustering.baseline.json`, JSON.stringify(baseline, null, 2) + "\n");
console.log(`\nwrote ${Object.keys(baseline).length} pools`);
