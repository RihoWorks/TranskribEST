// What does fitting the projection cost in JS, and is the basis the same one the
// quality sweep was measured on?
//
// There is no LAPACK here, so the plan is: 192x192 covariance (the only term that scales
// with n), then orthogonal iteration for the top k eigenvectors of a 192x192 matrix,
// which does not scale with n at all. The seed is fixed - the same recording has to give
// the same basis, or determinism is lost at the very first step.
//
// Cosine distance after projection is invariant to rotation WITHIN the subspace, so the
// basis need not match numpy's column for column. The subspace must match, and that is
// what the exported basis is checked for.
//
// Usage: node bench_pca_fit.mjs <pool_d192.bin> <out_basis.bin>
import { readFileSync, writeFileSync } from "node:fs";

const DIM = 192;
const K = 24;

function mulberry32(seed) {
  return function () {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Sum of outer products of the centred rows. Symmetric, so only the upper triangle is
// accumulated: this is the whole n-dependent cost of the fit.
function covariance(flat, n) {
  const mean = new Float64Array(DIM);
  for (let i = 0; i < n; i += 1) {
    const base = (i % (flat.length / DIM)) * DIM;
    for (let d = 0; d < DIM; d += 1) mean[d] += flat[base + d];
  }
  for (let d = 0; d < DIM; d += 1) mean[d] /= n;

  const cov = new Float64Array(DIM * DIM);
  const row = new Float64Array(DIM);
  for (let i = 0; i < n; i += 1) {
    const base = (i % (flat.length / DIM)) * DIM;
    for (let d = 0; d < DIM; d += 1) row[d] = flat[base + d] - mean[d];
    for (let a = 0; a < DIM; a += 1) {
      const va = row[a];
      if (va === 0) continue;
      const ra = a * DIM;
      for (let b = a; b < DIM; b += 1) cov[ra + b] += va * row[b];
    }
  }
  for (let a = 0; a < DIM; a += 1) {
    for (let b = a + 1; b < DIM; b += 1) cov[b * DIM + a] = cov[a * DIM + b];
  }
  return { cov, mean };
}

function orthonormalize(q, k) {
  for (let c = 0; c < k; c += 1) {
    for (let p = 0; p < c; p += 1) {
      let dot = 0;
      for (let d = 0; d < DIM; d += 1) dot += q[c * DIM + d] * q[p * DIM + d];
      for (let d = 0; d < DIM; d += 1) q[c * DIM + d] -= dot * q[p * DIM + d];
    }
    let norm = 0;
    for (let d = 0; d < DIM; d += 1) norm += q[c * DIM + d] ** 2;
    norm = Math.sqrt(norm) || 1;
    for (let d = 0; d < DIM; d += 1) q[c * DIM + d] /= norm;
  }
}

function topEigenvectors(cov, k, iterations) {
  const random = mulberry32(0x5eed);
  const q = new Float64Array(k * DIM);
  for (let i = 0; i < k * DIM; i += 1) q[i] = random() * 2 - 1;
  orthonormalize(q, k);
  const z = new Float64Array(k * DIM);
  for (let step = 0; step < iterations; step += 1) {
    z.fill(0);
    for (let c = 0; c < k; c += 1) {
      for (let a = 0; a < DIM; a += 1) {
        let sum = 0;
        const ra = a * DIM;
        for (let b = 0; b < DIM; b += 1) sum += cov[ra + b] * q[c * DIM + b];
        z[c * DIM + a] = sum;
      }
    }
    q.set(z);
    orthonormalize(q, k);
  }
  return q;
}

const buf = readFileSync(process.argv[2]);
const flat = new Float32Array(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.length));
const available = flat.length / DIM;
console.log(`${available} segments available, dim ${DIM}, k ${K}\n`);

console.log("     n   covariance   eigen(50)   project    total     vs cluster");
console.log("-".repeat(66));
const clusterSeconds = { 5000: 2.2, 10000: 11.4, 20000: 32.6 };
let lastBasis = null;
for (const n of [5000, 10000, 20000, 30000]) {
  let t = performance.now();
  const { cov, mean } = covariance(flat, n);
  const covMs = performance.now() - t;

  t = performance.now();
  const basis = topEigenvectors(cov, K, 50);
  const eigMs = performance.now() - t;

  t = performance.now();
  const out = new Float32Array(n * K);
  for (let i = 0; i < n; i += 1) {
    const base = (i % available) * DIM;
    let norm = 0;
    for (let c = 0; c < K; c += 1) {
      let sum = 0;
      for (let d = 0; d < DIM; d += 1) sum += (flat[base + d] - mean[d]) * basis[c * DIM + d];
      out[i * K + c] = sum;
      norm += sum * sum;
    }
    norm = Math.sqrt(norm) || 1;
    for (let c = 0; c < K; c += 1) out[i * K + c] /= norm;
  }
  const projMs = performance.now() - t;

  const total = (covMs + eigMs + projMs) / 1000;
  const cluster = clusterSeconds[n];
  console.log(
    `${String(n).padStart(6)}${(covMs / 1000).toFixed(2).padStart(12)}s${(eigMs / 1000).toFixed(2).padStart(11)}s` +
      `${(projMs / 1000).toFixed(2).padStart(10)}s${total.toFixed(2).padStart(9)}s` +
      `${(cluster ? `+${((total / cluster) * 100).toFixed(0)}%` : "").padStart(15)}`
  );
  if (n === 20000) lastBasis = basis;
}

if (process.argv[3] && lastBasis) {
  writeFileSync(process.argv[3], Buffer.from(new Float64Array(lastBasis).buffer));
  console.log(`\nbasis written to ${process.argv[3]}`);
}
