// Per-recording PCA projection for reducing HDBSCAN distance cost without discarding
// segments. Projection changes the metric and is therefore an optional approximation, not
// merely a faster implementation of the full-space result. See docs/TUNING.md.

import type { Progress } from "./hdbscan";
import { seededRandom } from "../../voice/math";

// The eigenvector iteration stops on a tolerance, so there is no iteration count to count
// down from - it is reported as a single step between the two phases that can be tracked,
// the covariance and the projection.
const COVARIANCE_SHARE = 0.6;

// No whitening. Dividing by the singular values would scale quiet directions up to match
// loud ones, which is the opposite of the intent: the point is to drop directions that
// carry little, not to give them equal say.
export type PcaProjection = {
  points: Float32Array[];
  dims: number;
  iterations: number;
  // Chordal distance between the subspace of the last two iterations - sqrt(sum of
  // sin^2 of the principal angles). Zero means the subspace stopped moving.
  subspaceDelta: number;
  converged: boolean;
};

// Mean and summed outer products of the centred rows; the only fit phase that scales with n.
function covariance(
  points: Float32Array[],
  dim: number,
  onProgress?: Progress
): { mean: Float64Array; cov: Float64Array } {
  const n = points.length;
  const mean = new Float64Array(dim);
  for (const point of points) {
    for (let d = 0; d < dim; d += 1) {
      mean[d] += point[d];
    }
  }
  for (let d = 0; d < dim; d += 1) {
    mean[d] /= n;
  }

  // Float64 throughout: twenty thousand outer products accumulated in float32 lose the
  // small trailing directions, which are the ones the cut at k is deciding between.
  const cov = new Float64Array(dim * dim);
  const row = new Float64Array(dim);
  let index = 0;
  for (const point of points) {
    if (onProgress && (index & 0x3f) === 0) {
      onProgress(index / n);
    }
    index += 1;
    for (let d = 0; d < dim; d += 1) {
      row[d] = point[d] - mean[d];
    }
    // Upper triangle only; mirrored below.
    for (let a = 0; a < dim; a += 1) {
      const value = row[a];
      if (value === 0) {
        continue;
      }
      const base = a * dim;
      for (let b = a; b < dim; b += 1) {
        cov[base + b] += value * row[b];
      }
    }
  }
  for (let a = 0; a < dim; a += 1) {
    for (let b = a + 1; b < dim; b += 1) {
      cov[b * dim + a] = cov[a * dim + b];
    }
  }
  return { mean, cov };
}

function orthonormalize(basis: Float64Array, k: number, dim: number) {
  for (let c = 0; c < k; c += 1) {
    const base = c * dim;
    for (let p = 0; p < c; p += 1) {
      const previous = p * dim;
      let dot = 0;
      for (let d = 0; d < dim; d += 1) {
        dot += basis[base + d] * basis[previous + d];
      }
      for (let d = 0; d < dim; d += 1) {
        basis[base + d] -= dot * basis[previous + d];
      }
    }
    let norm = 0;
    for (let d = 0; d < dim; d += 1) {
      norm += basis[base + d] * basis[base + d];
    }
    norm = Math.sqrt(norm) || 1;
    for (let d = 0; d < dim; d += 1) {
      basis[base + d] /= norm;
    }
  }
}

// How far the subspace moved, independent of how the basis inside it happens to be
// oriented: sqrt(k - ||A B^T||_F^2), which is sqrt(sum of sin^2 of the principal angles).
// Tracking individual columns instead would stall exactly where this matters - the
// eigenvalues either side of the cut are nearly equal, so the columns there keep rotating
// into each other long after the subspace itself has settled.
function subspaceDistance(a: Float64Array, b: Float64Array, k: number, dim: number): number {
  let squared = 0;
  for (let i = 0; i < k; i += 1) {
    for (let j = 0; j < k; j += 1) {
      let dot = 0;
      for (let d = 0; d < dim; d += 1) {
        dot += a[i * dim + d] * b[j * dim + d];
      }
      squared += dot * dot;
    }
  }
  return Math.sqrt(Math.max(0, k - squared));
}

// Orthogonal iteration for the leading k eigenvectors. Near-equal eigenvalues can converge
// slowly, so completion is tolerance-based and a non-converged basis is rejected.
function leadingEigenvectors(
  cov: Float64Array,
  dim: number,
  k: number,
  maxIterations: number,
  tolerance: number
): { basis: Float64Array; iterations: number; subspaceDelta: number; converged: boolean } {
  // A constant seed, not time or Math.random: the same recording has to give the same
  // basis, or determinism is lost at the very first step of the pass that exists to
  // provide it.
  const random = seededRandom(0x5eed);
  let basis = new Float64Array(k * dim);
  for (let i = 0; i < k * dim; i += 1) {
    basis[i] = random() * 2 - 1;
  }
  orthonormalize(basis, k, dim);

  let next = new Float64Array(k * dim);
  let delta = Infinity;
  let iterations = 0;
  while (iterations < maxIterations) {
    for (let c = 0; c < k; c += 1) {
      const column = c * dim;
      for (let a = 0; a < dim; a += 1) {
        let sum = 0;
        const base = a * dim;
        for (let b = 0; b < dim; b += 1) {
          sum += cov[base + b] * basis[column + b];
        }
        next[column + a] = sum;
      }
    }
    orthonormalize(next, k, dim);
    iterations += 1;
    delta = subspaceDistance(next, basis, k, dim);
    const previous = basis;
    basis = next;
    next = previous;
    if (delta <= tolerance) {
      break;
    }
  }
  return { basis, iterations, subspaceDelta: delta, converged: delta <= tolerance };
}

// Project onto the leading `dims` components and re-normalise. The distance is cosine, so
// the projected vectors have to be unit length again - otherwise a vector's length starts
// carrying a meaning it never had in the original space.
//
// Returns undefined when the pool cannot support a projection, or when the subspace never
// settled. Both are the caller's cue to cluster the original vectors or fall back; neither
// is a reason to cluster a basis we do not trust.
export function projectByPca(
  points: Float32Array[],
  dims: number,
  maxIterations: number,
  tolerance: number,
  onProgress?: Progress
): PcaProjection | undefined {
  const n = points.length;
  if (n === 0) {
    return undefined;
  }
  const dim = points[0].length;
  // A projection needs more rows than the space it keeps, and it has to be a reduction.
  if (dims >= dim || n <= dims) {
    return undefined;
  }

  const { mean, cov } = covariance(points, dim, onProgress && ((f) => onProgress(f * COVARIANCE_SHARE)));
  const { basis, iterations, subspaceDelta, converged } = leadingEigenvectors(
    cov,
    dim,
    dims,
    maxIterations,
    tolerance
  );
  if (!converged) {
    return undefined;
  }
  onProgress?.(COVARIANCE_SHARE);

  const projected: Float32Array[] = [];
  let index = 0;
  for (const point of points) {
    if (onProgress && (index & 0x3f) === 0) {
      onProgress(COVARIANCE_SHARE + (index / n) * (1 - COVARIANCE_SHARE));
    }
    index += 1;
    const out = new Float32Array(dims);
    let norm = 0;
    for (let c = 0; c < dims; c += 1) {
      const column = c * dim;
      let sum = 0;
      for (let d = 0; d < dim; d += 1) {
        sum += (point[d] - mean[d]) * basis[column + d];
      }
      out[c] = sum;
      norm += sum * sum;
    }
    norm = Math.sqrt(norm);
    if (!(norm > 0)) {
      // A segment that lands exactly on the mean has no direction to keep. It cannot be
      // placed by cosine at all, so the projection is not usable for this pool.
      return undefined;
    }
    for (let c = 0; c < dims; c += 1) {
      out[c] /= norm;
    }
    projected.push(out);
  }
  // Report this operation's full 0..1 range; the caller maps it into the wider progress bar.
  onProgress?.(1);

  return { points: projected, dims, iterations, subspaceDelta, converged };
}
