// Runs the SHIPPED projectByPca + hdbscan over the saved pools and writes the labels,
// so the DER can be scored against the same reference the Python sweep used.
//
// The point is not that the code compiles. A basis that has not converged still produces
// a plausible cluster count - that is exactly how the first JS attempt passed a 47-degree
// subspace error - so the only check worth making is whether the extension's own output
// scores what the experiment said it would.
//
// Usage: node run_shipped_pca.mjs <out.json> ../out/pools/*.json
import { readFileSync, writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import * as esbuild from "esbuild";

const here = path.dirname(fileURLToPath(import.meta.url));
const SRC = path.resolve(here, "../../../src/workers/speaker");

const scratch = mkdtempSync(path.join(tmpdir(), "shipped-pca-"));
const entry = path.join(scratch, "entry.ts");
writeFileSync(
  entry,
  `export { projectByPca } from ${JSON.stringify(path.join(SRC, "pca.ts").replace(/\\/g, "/"))};\n` +
    `export { hdbscan } from ${JSON.stringify(path.join(SRC, "hdbscan.ts").replace(/\\/g, "/"))};\n` +
    `export * as constants from ${JSON.stringify(path.join(SRC, "constants.ts").replace(/\\/g, "/"))};\n`
);
const bundle = path.join(scratch, "bundle.mjs");
await esbuild.build({ entryPoints: [entry], bundle: true, format: "esm", outfile: bundle, logLevel: "silent" });
// constants.ts resolves model URLs against the worker's own location. Nothing here reads
// those, but the module evaluates them at import time.
globalThis.self ??= { location: { href: "file:///worker.js" } };
const { projectByPca, hdbscan, constants } = await import(pathToFileURL(bundle).href);

const { PCA_HDBSCAN_DIMS, PCA_MAX_ITERATIONS, PCA_TOLERANCE, HDBSCAN_MIN_CLUSTER_SIZE, HDBSCAN_MIN_SAMPLES } = constants;
console.log(`shipped constants: dims=${PCA_HDBSCAN_DIMS} maxIter=${PCA_MAX_ITERATIONS} tol=${PCA_TOLERANCE} ` +
  `mcs=${HDBSCAN_MIN_CLUSTER_SIZE} minSamples=${HDBSCAN_MIN_SAMPLES}\n`);

function loadPool(file) {
  const data = JSON.parse(readFileSync(file, "utf8"));
  const diag = data.diagnostics ?? {};
  const dump = (diag.diarization ?? diag.speakers ?? {}).dump;
  if (!dump) return undefined;
  const raw = Buffer.from(dump.embeddings, "base64");
  const flat = new Float32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length));
  const points = [];
  for (let i = 0; i < dump.count; i += 1) points.push(flat.subarray(i * dump.dim, (i + 1) * dump.dim));
  return { source: data.source, points, weights: dump.weights, turns: dump.turns };
}

// The worker's own noise handling: weighted centroid of each cluster, in whichever space
// the clustering ran in, nearest one wins.
function foldNoise(vectors, labels, weights) {
  const dim = vectors[0].length;
  const sums = new Map();
  for (let i = 0; i < labels.length; i += 1) {
    if (labels[i] < 0) continue;
    let sum = sums.get(labels[i]);
    if (!sum) { sum = new Float64Array(dim); sums.set(labels[i], sum); }
    const w = Math.max(weights[i] ?? 0.1, 0.1);
    for (let d = 0; d < dim; d += 1) sum[d] += vectors[i][d] * w;
  }
  const keys = [...sums.keys()];
  const centroids = keys.map((k) => {
    const c = sums.get(k);
    let norm = 0;
    for (let d = 0; d < dim; d += 1) norm += c[d] * c[d];
    norm = Math.sqrt(norm) || 1;
    return c.map((v) => v / norm);
  });
  const out = [...labels];
  for (let i = 0; i < out.length; i += 1) {
    if (out[i] >= 0) continue;
    let best = 0, bestSim = -Infinity;
    for (let c = 0; c < centroids.length; c += 1) {
      let dot = 0;
      for (let d = 0; d < dim; d += 1) dot += vectors[i][d] * centroids[c][d];
      if (dot > bestSim) { bestSim = dot; best = c; }
    }
    out[i] = keys[best];
  }
  return out;
}

const results = {};
for (const file of process.argv.slice(3)) {
  const pool = loadPool(file);
  if (!pool) { console.log(`${path.basename(file)}: no dump`); continue; }

  const fitStart = performance.now();
  const projection = projectByPca(pool.points, PCA_HDBSCAN_DIMS, PCA_MAX_ITERATIONS, PCA_TOLERANCE);
  const fitMs = performance.now() - fitStart;
  if (!projection) { console.log(`${path.basename(file)}: projection unusable`); continue; }

  const vectors = projection.points;
  const clusterStart = performance.now();
  const raw = hdbscan(vectors, HDBSCAN_MIN_CLUSTER_SIZE, HDBSCAN_MIN_SAMPLES);
  const clusterMs = performance.now() - clusterStart;
  const labels = raw.clusterCount === 0 ? undefined : foldNoise(vectors, raw.labels, pool.weights);

  results[path.basename(file, ".json")] = {
    source: pool.source,
    labels: labels ? [...labels] : null,
    clusters: raw.clusterCount,
    noise: raw.noiseCount,
    pcaIterations: projection.iterations,
    pcaSubspaceDelta: projection.subspaceDelta,
    pcaFitMs: Math.round(fitMs),
    clusterMs: Math.round(clusterMs)
  };
  console.log(
    `${path.basename(file, ".json").padEnd(30)} ${String(pool.points.length).padStart(5)} segs  ` +
      `${String(raw.clusterCount).padStart(3)} clusters  ${String(raw.noiseCount).padStart(4)} noise  ` +
      `pca ${String(projection.iterations).padStart(4)} iter / ${(fitMs / 1000).toFixed(2)}s  ` +
      `delta ${projection.subspaceDelta.toExponential(1)}  cluster ${(clusterMs / 1000).toFixed(1)}s`
  );
}
writeFileSync(process.argv[2], JSON.stringify(results));
console.log(`\nlabels -> ${process.argv[2]}`);
