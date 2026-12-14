// Is the core-distance phase of HDBSCAN paying twice for every pair?
//
// `coreDistances()` walks the full n x n square, so d(i,j) is computed once for i and again
// for j. Keeping a k-nearest heap for BOTH ends in one triangular pass halves the distance
// computations. This times that, separately from the memory layout, because the two are
// easy to confuse: a flat contiguous buffer with an unrolled dot product speeds up the same
// arithmetic without removing any of it.
//
//   A  square           - subarray views, scalar loop, full square (shipped until 2026-09-20)
//   B  layout only      - one flat Float32Array, dot product unrolled by 4, full square
//   C  layout + symmetry - the same, over the triangle, both ends updated
//
// Correctness is checked rather than assumed: C must produce the same core distances as A,
// and the same labels out of the whole pass.
//
// WHAT SHIPPED IS NOT C. The triangle and the flat buffer are in, the unrolling is out. Four
// partial sums added at the end are not the same float as one running sum, and the 1e-15 that
// moves is enough to swap two near-equal MST edges: on the real pool `nr-22088_r1758` the
// unrolled version returned 18 clusters where the square returns 17. The label check below
// runs at sizes built by repeating the corpus and did not catch it; only running both
// versions over whole pools did. The shipped triangle keeps the summation order and is
// identical on all 14 pools, at about 1.6x on the whole pass against C's 1.9x.
//
// Usage: node core_distance_symmetry.mjs ../out/pools/*.json
import { readFileSync } from "node:fs";
import { transformSync } from "esbuild";
import { fileURLToPath } from "node:url";
import path from "node:path";

const here = path.dirname(fileURLToPath(import.meta.url));
const SRC = path.resolve(here, "../../../src/workers/speaker/hdbscan.ts");
const js = transformSync(readFileSync(SRC, "utf8"), { loader: "ts", format: "esm" }).code;
const { hdbscan } = await import("data:text/javascript;base64," + Buffer.from(js).toString("base64"));

const MIN_SAMPLES = 12;
const MIN_CLUSTER_SIZE = 10;

function poolEmbeddings(file) {
  const data = JSON.parse(readFileSync(file, "utf8"));
  const diag = data.diagnostics ?? {};
  const dump = (diag.diarization ?? diag.speakers ?? {}).dump;
  if (!dump) return [];
  const flat = new Float32Array(Buffer.from(dump.embeddings, "base64").buffer.slice(0));
  const out = [];
  for (let i = 0; i < dump.count; i += 1) out.push(flat.subarray(i * dump.dim, (i + 1) * dump.dim));
  return out;
}

const files = process.argv.slice(2).filter((a, i, all) => a !== "--sizes" && all[i - 1] !== "--sizes");
const all = [];
for (const file of files) all.push(...poolEmbeddings(file));
if (all.length === 0) {
  console.error("no pooled embeddings - point this at pool exports carrying a dump");
  process.exit(1);
}
const dim = all[0].length;
console.log(`${all.length} segments pooled from ${files.length} files, ${dim} dims\n`);

// --------------------------------------------------------------- the three variants

// A: exactly the shipped loop, copied so the comparison is against this code and not
// against a description of it.
function coreA(points, minSamples) {
  const n = points.length;
  const core = new Float64Array(n);
  const k = Math.max(1, Math.min(minSamples, n));
  const nearest = new Float64Array(k);
  for (let i = 0; i < n; i += 1) {
    nearest.fill(Infinity);
    for (let j = 0; j < n; j += 1) {
      let distance = 0;
      if (i !== j) {
        let dot = 0;
        const a = points[i];
        const b = points[j];
        for (let d = 0; d < a.length; d += 1) dot += a[d] * b[d];
        distance = Math.max(0, 1 - dot);
      }
      if (distance >= nearest[k - 1]) continue;
      let slot = k - 1;
      while (slot > 0 && nearest[slot - 1] > distance) {
        nearest[slot] = nearest[slot - 1];
        slot -= 1;
      }
      nearest[slot] = distance;
    }
    core[i] = nearest[k - 1];
  }
  return core;
}

function flatten(points) {
  const n = points.length;
  const flat = new Float32Array(n * dim);
  for (let i = 0; i < n; i += 1) flat.set(points[i], i * dim);
  return flat;
}

// Unrolled by 4. The remainder loop matters only for dims not divisible by 4; ECAPA is 192.
function dotFlat(flat, ai, bi) {
  let s0 = 0;
  let s1 = 0;
  let s2 = 0;
  let s3 = 0;
  let a = ai;
  let b = bi;
  const end = ai + dim - 3;
  while (a < end) {
    s0 += flat[a] * flat[b];
    s1 += flat[a + 1] * flat[b + 1];
    s2 += flat[a + 2] * flat[b + 2];
    s3 += flat[a + 3] * flat[b + 3];
    a += 4;
    b += 4;
  }
  let rest = 0;
  for (; a < ai + dim; a += 1, b += 1) rest += flat[a] * flat[b];
  return s0 + s1 + s2 + s3 + rest;
}

// B: same square, better layout.
function coreB(points, minSamples) {
  const n = points.length;
  const flat = flatten(points);
  const core = new Float64Array(n);
  const k = Math.max(1, Math.min(minSamples, n));
  const nearest = new Float64Array(k);
  for (let i = 0; i < n; i += 1) {
    nearest.fill(Infinity);
    const ai = i * dim;
    for (let j = 0; j < n; j += 1) {
      const distance = i === j ? 0 : Math.max(0, 1 - dotFlat(flat, ai, j * dim));
      if (distance >= nearest[k - 1]) continue;
      let slot = k - 1;
      while (slot > 0 && nearest[slot - 1] > distance) {
        nearest[slot] = nearest[slot - 1];
        slot -= 1;
      }
      nearest[slot] = distance;
    }
    core[i] = nearest[k - 1];
  }
  return core;
}

// C: the triangle, with one k-heap per point instead of one reused row. Costs n*k doubles -
// 2.4 MB at the 25000 cap, against the n x n matrix this algorithm exists to avoid.
function coreC(points, minSamples) {
  const n = points.length;
  const flat = flatten(points);
  const k = Math.max(1, Math.min(minSamples, n));
  const heaps = new Float64Array(n * k).fill(Infinity);
  const insert = (base, distance) => {
    if (distance >= heaps[base + k - 1]) return;
    let slot = k - 1;
    while (slot > 0 && heaps[base + slot - 1] > distance) {
      heaps[base + slot] = heaps[base + slot - 1];
      slot -= 1;
    }
    heaps[base + slot] = distance;
  };
  // The self distance the square pass sees as i === j.
  for (let i = 0; i < n; i += 1) insert(i * k, 0);
  for (let i = 0; i < n; i += 1) {
    const ai = i * dim;
    const base = i * k;
    for (let j = i + 1; j < n; j += 1) {
      const distance = Math.max(0, 1 - dotFlat(flat, ai, j * dim));
      insert(base, distance);
      insert(j * k, distance);
    }
  }
  const core = new Float64Array(n);
  for (let i = 0; i < n; i += 1) core[i] = heaps[i * k + k - 1];
  return core;
}

// --------------------------------------------------------------- run

const sizeArg = process.argv.indexOf("--sizes");
const sizes = sizeArg >= 0 ? process.argv[sizeArg + 1].split(",").map(Number) : [2000, 5000, 10000];

const time = (fn) => {
  const started = performance.now();
  const value = fn();
  return { ms: performance.now() - started, value };
};

console.log("     n        A shipped      B layout       C symmetry     B/A     C/A    max |C-A|");
console.log("-".repeat(88));
for (const n of sizes) {
  const points = [];
  // Repeat rather than truncate, so every size sees the same material.
  while (points.length < n) points.push(all[points.length % all.length]);
  const a = time(() => coreA(points, MIN_SAMPLES));
  const b = time(() => coreB(points, MIN_SAMPLES));
  const c = time(() => coreC(points, MIN_SAMPLES));
  let worst = 0;
  for (let i = 0; i < n; i += 1) worst = Math.max(worst, Math.abs(c.value[i] - a.value[i]));
  console.log(
    `${String(n).padStart(6)}   ${a.ms.toFixed(0).padStart(10)} ms ${b.ms.toFixed(0).padStart(10)} ms ` +
      `${c.ms.toFixed(0).padStart(10)} ms ${(a.ms / b.ms).toFixed(2).padStart(7)} ${(a.ms / c.ms).toFixed(2).padStart(7)}` +
      `   ${worst.toExponential(2)}`
  );
}

// What the phase is worth in the whole pass: the rest is Prim plus the tree work, and the
// speedup only applies to the part measured above.
const whole = sizes[0];
const points = [];
while (points.length < whole) points.push(all[points.length % all.length]);
const full = time(() => hdbscan(points, MIN_CLUSTER_SIZE, MIN_SAMPLES));
const core = time(() => coreA(points, MIN_SAMPLES));
console.log(
  `\nat n=${whole}: whole pass ${full.ms.toFixed(0)} ms, of which the core phase is ` +
    `${core.ms.toFixed(0)} ms (${((100 * core.ms) / full.ms).toFixed(0)}%)`
);
console.log(
  `a ${(core.ms / time(() => coreC(points, MIN_SAMPLES)).ms).toFixed(2)}x on that phase alone moves the whole pass to ` +
    `${(full.ms - core.ms + time(() => coreC(points, MIN_SAMPLES)).ms).toFixed(0)} ms`
);
console.log(`labels: ${full.value.clusterCount} clusters, ${full.value.noiseCount} noise`);

// Core distances agreeing to 1e-15 is not the same as the pass agreeing: the MST picks the
// smallest edge, and two edges a hair apart can swap. So run the WHOLE shipped pass with
// the symmetric core swapped in, by replacing that one function in the transpiled module.
const patched = js.replace(
  /function coreDistances\(points, minSamples, onProgress\) \{[\s\S]*?\n\}/,
  `function coreDistances(points, minSamples, onProgress) {
  const n = points.length, dim = points[0].length;
  const flat = new Float32Array(n * dim);
  for (let i = 0; i < n; i += 1) flat.set(points[i], i * dim);
  const k = Math.max(1, Math.min(minSamples, n));
  const heaps = new Float64Array(n * k).fill(Infinity);
  const insert = (base, distance) => {
    if (distance >= heaps[base + k - 1]) return;
    let slot = k - 1;
    while (slot > 0 && heaps[base + slot - 1] > distance) { heaps[base + slot] = heaps[base + slot - 1]; slot -= 1; }
    heaps[base + slot] = distance;
  };
  for (let i = 0; i < n; i += 1) insert(i * k, 0);
  for (let i = 0; i < n; i += 1) {
    if (onProgress && (i & 63) === 0) onProgress(i / n);
    const ai = i * dim, base = i * k;
    for (let j = i + 1; j < n; j += 1) {
      let s0 = 0, s1 = 0, s2 = 0, s3 = 0, a = ai, b = j * dim;
      const end = ai + dim - 3;
      while (a < end) { s0 += flat[a] * flat[b]; s1 += flat[a+1] * flat[b+1]; s2 += flat[a+2] * flat[b+2]; s3 += flat[a+3] * flat[b+3]; a += 4; b += 4; }
      let rest = 0;
      for (; a < ai + dim; a += 1, b += 1) rest += flat[a] * flat[b];
      const distance = Math.max(0, 1 - (s0 + s1 + s2 + s3 + rest));
      insert(base, distance);
      insert(j * k, distance);
    }
  }
  const core = new Float64Array(n);
  for (let i = 0; i < n; i += 1) core[i] = heaps[i * k + k - 1];
  return core;
}`
);
if (patched === js) {
  console.log("\nlabel check skipped: coreDistances no longer matches the pattern this probe replaces");
} else {
  const { hdbscan: hdbscanSym } = await import(
    "data:text/javascript;base64," + Buffer.from(patched).toString("base64")
  );
  for (const n of sizes) {
    const sample = [];
    while (sample.length < n) sample.push(all[sample.length % all.length]);
    const shipped = hdbscan(sample, MIN_CLUSTER_SIZE, MIN_SAMPLES);
    const symmetric = hdbscanSym(sample, MIN_CLUSTER_SIZE, MIN_SAMPLES);
    const same = shipped.labels.every((label, i) => label === symmetric.labels[i]);
    console.log(
      `n=${String(n).padStart(5)}  labels ${same ? "identical" : "DIFFER"}  ` +
        `(${shipped.clusterCount} vs ${symmetric.clusterCount} clusters, ${shipped.noiseCount} vs ${symmetric.noiseCount} noise)`
    );
  }
}
