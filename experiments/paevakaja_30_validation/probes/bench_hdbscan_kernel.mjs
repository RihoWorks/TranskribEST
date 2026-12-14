// Where does the O(n^2) time go, and how much of it is layout rather than algorithm?
//
// Splits the shipped hdbscan() into its two quadratic phases and times each, then runs
// a flat-array blocked rewrite of both against the same input. The rewrite must produce
// IDENTICAL core distances and an identical MST weight sum - a faster clusterer that
// quietly disagrees is worthless.
//
// Usage: node bench_hdbscan_kernel.mjs ../out/pools/*.json
import { readFileSync } from "node:fs";
import { transformSync } from "esbuild";
import { fileURLToPath } from "node:url";
import path from "node:path";

const here = path.dirname(fileURLToPath(import.meta.url));
const source = readFileSync(path.resolve(here, "../../../src/workers/speaker/hdbscan.ts"), "utf8");

// Re-export the two internals so they can be timed apart.
const patched = source
  .replace("function coreDistances(", "export function coreDistances(")
  .replace("function mutualReachabilityMst(", "export function mutualReachabilityMst(");
const js = transformSync(patched, { loader: "ts", format: "esm" }).code;
const shipped = await import("data:text/javascript;base64," + Buffer.from(js).toString("base64"));

const MIN_SAMPLES = 12;

function poolEmbeddings(file) {
  const data = JSON.parse(readFileSync(file, "utf8"));
  const diag = data.diagnostics ?? {};
  const dump = (diag.diarization ?? diag.speakers ?? {}).dump;
  if (!dump) return { flat: new Float32Array(0), dim: 0, count: 0 };
  const buf = Buffer.from(dump.embeddings, "base64");
  return { flat: new Float32Array(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.length)), dim: dump.dim, count: dump.count };
}

let dim = 0;
const chunks = [];
let total = 0;
for (const file of process.argv.slice(2)) {
  const p = poolEmbeddings(file);
  if (!p.count) continue;
  dim = p.dim;
  chunks.push(p.flat);
  total += p.count;
}

function buildFlat(n) {
  const flat = new Float32Array(n * dim);
  let written = 0, chunk = 0, offset = 0;
  while (written < n) {
    const source = chunks[chunk % chunks.length];
    const available = source.length / dim - offset;
    const take = Math.min(available, n - written);
    flat.set(source.subarray(offset * dim, (offset + take) * dim), written * dim);
    written += take;
    offset += take;
    if (offset * dim >= source.length) { chunk += 1; offset = 0; }
  }
  return flat;
}

const asRows = (flat, n) => Array.from({ length: n }, (_, i) => flat.subarray(i * dim, (i + 1) * dim));

// --- blocked rewrite -------------------------------------------------------------
// Same arithmetic, different memory order: a tile of the Gram matrix at a time, over
// one contiguous buffer instead of n separate subarrays.
const TILE = 64;

function coreDistancesBlocked(flat, n, minSamples) {
  const k = Math.max(1, Math.min(minSamples, n));
  const core = new Float64Array(n);
  const heaps = new Float64Array(n * k).fill(Infinity);
  const tile = new Float64Array(TILE * TILE);
  for (let i0 = 0; i0 < n; i0 += TILE) {
    const iMax = Math.min(i0 + TILE, n);
    for (let j0 = 0; j0 < n; j0 += TILE) {
      const jMax = Math.min(j0 + TILE, n);
      tile.fill(0, 0, (iMax - i0) * (jMax - j0));
      for (let i = i0; i < iMax; i += 1) {
        const ib = i * dim;
        const row = (i - i0) * (jMax - j0);
        for (let j = j0; j < jMax; j += 1) {
          const jb = j * dim;
          let dot = 0;
          for (let d = 0; d < dim; d += 1) dot += flat[ib + d] * flat[jb + d];
          tile[row + (j - j0)] = i === j ? 0 : Math.max(0, 1 - dot);
        }
      }
      for (let i = i0; i < iMax; i += 1) {
        const row = (i - i0) * (jMax - j0);
        const hb = i * k;
        for (let j = j0; j < jMax; j += 1) {
          const distance = tile[row + (j - j0)];
          if (distance >= heaps[hb + k - 1]) continue;
          let slot = k - 1;
          while (slot > 0 && heaps[hb + slot - 1] > distance) { heaps[hb + slot] = heaps[hb + slot - 1]; slot -= 1; }
          heaps[hb + slot] = distance;
        }
      }
    }
  }
  for (let i = 0; i < n; i += 1) core[i] = heaps[i * k + k - 1];
  return core;
}

function mstBlocked(flat, n, core) {
  const inTree = new Uint8Array(n);
  const best = new Float64Array(n).fill(Infinity);
  const bestFrom = new Int32Array(n).fill(-1);
  let weightSum = 0, edges = 0;
  let current = 0;
  inTree[0] = 1;
  for (let added = 1; added < n; added += 1) {
    let nextNode = -1, nextWeight = Infinity;
    const cb = current * dim, cc = core[current];
    for (let j = 0; j < n; j += 1) {
      if (inTree[j]) continue;
      const jb = j * dim;
      let dot = 0;
      for (let d = 0; d < dim; d += 1) dot += flat[cb + d] * flat[jb + d];
      const direct = Math.max(0, 1 - dot);
      const reach = direct > cc ? (direct > core[j] ? direct : core[j]) : (cc > core[j] ? cc : core[j]);
      if (reach < best[j]) { best[j] = reach; bestFrom[j] = current; }
      if (best[j] < nextWeight) { nextWeight = best[j]; nextNode = j; }
    }
    if (nextNode < 0) break;
    inTree[nextNode] = 1;
    weightSum += nextWeight; edges += 1;
    current = nextNode;
  }
  return { weightSum, edges };
}

// --- run -------------------------------------------------------------------------
console.log(`${total} segments available, dim ${dim}\n`);
console.log("     n    core(ship)   mst(ship)    core(blk)    mst(blk)   speedup   identical");
console.log("-".repeat(84));
for (const n of [2000, 5000, 10000, 15000, 20000]) {
  if (n > total * 8) continue;
  const flat = buildFlat(n);
  const rows = asRows(flat, n);

  let t = performance.now();
  const coreShip = shipped.coreDistances(rows, MIN_SAMPLES);
  const coreShipMs = performance.now() - t;

  t = performance.now();
  const mstShip = shipped.mutualReachabilityMst(rows, coreShip);
  const mstShipMs = performance.now() - t;

  t = performance.now();
  const coreBlk = coreDistancesBlocked(flat, n, MIN_SAMPLES);
  const coreBlkMs = performance.now() - t;

  t = performance.now();
  const mstBlk = mstBlocked(flat, n, coreBlk);
  const mstBlkMs = performance.now() - t;

  let sameCore = true;
  for (let i = 0; i < n && sameCore; i += 1) if (coreShip[i] !== coreBlk[i]) sameCore = false;
  const shipSum = mstShip.reduce((a, e) => a + e.weight, 0);
  const sameMst = Math.abs(shipSum - mstBlk.weightSum) < 1e-9 && mstShip.length === mstBlk.edges;

  const shipTotal = coreShipMs + mstShipMs, blkTotal = coreBlkMs + mstBlkMs;
  console.log(
    `${String(n).padStart(6)}${(coreShipMs / 1000).toFixed(1).padStart(11)}s${(mstShipMs / 1000).toFixed(1).padStart(11)}s` +
      `${(coreBlkMs / 1000).toFixed(1).padStart(12)}s${(mstBlkMs / 1000).toFixed(1).padStart(11)}s` +
      `${(shipTotal / blkTotal).toFixed(2).padStart(9)}x` +
      `${(sameCore && sameMst ? "yes" : `NO core=${sameCore} mst=${sameMst}`).padStart(12)}`
  );
}
