// Spherical k-means for a user-pinned speaker count. HDBSCAN derives its count from density;
// this path treats k as a hard target while honouring cannot-link where possible.
import { KMEANS_ITERATIONS, KMEANS_RESTARTS, KMEANS_SEED } from "./constants";

type SegmentForKmeans = {
  embedding: Float32Array;
  committedSec: number;
};

// Embeddings arrive L2-normalised, so a dot product IS the cosine.
function dot(a: Float32Array, b: Float32Array): number {
  let sum = 0;
  for (let dim = 0; dim < a.length; dim += 1) {
    sum += a[dim] * b[dim];
  }
  return sum;
}

// Partner lists, so a constraint check costs one segment's neighbourhood rather than a scan
// of every pair.
function partnersOf(count: number, cannotLink: Set<string>): number[][] {
  const partners: number[][] = Array.from({ length: count }, () => []);
  for (const pair of cannotLink) {
    const [a, b] = pair.split(":").map(Number);
    if (a < count && b < count) {
      partners[a].push(b);
      partners[b].push(a);
    }
  }
  return partners;
}

// Seeded from a constant, so the same pool and count give the same grouping every time -
// the panel re-runs this pass when the count changes. See KMEANS_SEED.
function makeRandom(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state * 1664525 + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

function seedCentroids(segments: SegmentForKmeans[], k: number, weights: number[], random: () => number): Float32Array[] {
  // k-means++ over cosine distance: after the first centroid, each next one is drawn with
  // probability proportional to its squared distance from the nearest centroid so far,
  // weighted by speech.
  const count = segments.length;
  const centroids: Float32Array[] = [Float32Array.from(segments[Math.floor(random() * count)].embedding)];
  const nearest = new Float64Array(count).fill(Infinity);
  while (centroids.length < k) {
    const last = centroids[centroids.length - 1];
    let total = 0;
    for (let index = 0; index < count; index += 1) {
      const distance = 1 - dot(segments[index].embedding, last);
      if (distance < nearest[index]) {
        nearest[index] = distance;
      }
      total += nearest[index] * nearest[index] * weights[index];
    }
    if (total <= 0) {
      // Every remaining segment sits on a centroid already: fewer distinct voices than the
      // user claimed. Take any segment rather than returning fewer than k clusters.
      centroids.push(Float32Array.from(segments[Math.floor(random() * count)].embedding));
      continue;
    }
    let target = random() * total;
    let pick = count - 1;
    for (let index = 0; index < count; index += 1) {
      target -= nearest[index] * nearest[index] * weights[index];
      if (target <= 0) {
        pick = index;
        break;
      }
    }
    centroids.push(Float32Array.from(segments[pick].embedding));
  }
  return centroids;
}

/**
 * Groups pooled segments into exactly `k` clusters, honouring cannot-link.
 *
 * COP-k-means: a segment takes the best centroid whose cluster does not already hold a
 * segment it cannot link to. "Already" means in assignment order, so this is approximate
 * rather than exact - it broke none of 610 pairs on the corpus, but it could.
 *
 * When every centroid is forbidden the best one is taken anyway: a pinned count has to
 * return an answer.
 */
export function clusterByKmeans(segments: SegmentForKmeans[], k: number, cannotLink: Set<string>): number[] {
  const count = segments.length;
  if (count === 0) {
    return [];
  }
  const clusters = Math.max(1, Math.min(k, count));
  if (clusters === 1) {
    return new Array<number>(count).fill(0);
  }

  const dim = segments[0].embedding.length;
  const weights = segments.map((segment) => Math.max(segment.committedSec, 0.1));
  const partners = cannotLink.size > 0 ? partnersOf(count, cannotLink) : undefined;
  const random = makeRandom(KMEANS_SEED);

  let best: { score: number; labels: number[] } | undefined;
  for (let restart = 0; restart < KMEANS_RESTARTS; restart += 1) {
    const centroids = seedCentroids(segments, clusters, weights, random);
    // -1 until assigned, so the first pass reads no stale constraint partners.
    const labels = new Array<number>(count).fill(-1);
    let score = 0;

    for (let iteration = 0; iteration < KMEANS_ITERATIONS; iteration += 1) {
      let moved = false;
      score = 0;
      for (let index = 0; index < count; index += 1) {
        const forbidden = new Set<number>();
        if (partners) {
          for (const partner of partners[index]) {
            if (labels[partner] >= 0) {
              forbidden.add(labels[partner]);
            }
          }
        }
        let chosen = -1;
        let chosenSim = -Infinity;
        let fallback = 0;
        let fallbackSim = -Infinity;
        for (let cluster = 0; cluster < centroids.length; cluster += 1) {
          const similarity = dot(segments[index].embedding, centroids[cluster]);
          if (similarity > fallbackSim) {
            fallbackSim = similarity;
            fallback = cluster;
          }
          if (!forbidden.has(cluster) && similarity > chosenSim) {
            chosenSim = similarity;
            chosen = cluster;
          }
        }
        if (chosen < 0) {
          chosen = fallback;
          chosenSim = fallbackSim;
        }
        if (labels[index] !== chosen) {
          moved = true;
        }
        labels[index] = chosen;
        score += chosenSim * weights[index];
      }

      const sums = Array.from({ length: centroids.length }, () => new Float64Array(dim));
      const mass = new Float64Array(centroids.length);
      for (let index = 0; index < count; index += 1) {
        const sum = sums[labels[index]];
        const weight = weights[index];
        for (let d = 0; d < dim; d += 1) {
          sum[d] += segments[index].embedding[d] * weight;
        }
        mass[labels[index]] += weight;
      }
      for (let cluster = 0; cluster < centroids.length; cluster += 1) {
        if (mass[cluster] === 0) {
          // An emptied cluster restarts rather than vanishing. The user pinned k; handing
          // back fewer is a different answer to the one they asked for.
          centroids[cluster] = Float32Array.from(segments[Math.floor(random() * count)].embedding);
          moved = true;
          continue;
        }
        let norm = 0;
        for (let d = 0; d < dim; d += 1) {
          norm += sums[cluster][d] * sums[cluster][d];
        }
        norm = Math.sqrt(norm) || 1;
        const next = new Float32Array(dim);
        for (let d = 0; d < dim; d += 1) {
          next[d] = sums[cluster][d] / norm;
        }
        centroids[cluster] = next;
      }
      if (!moved) {
        break;
      }
    }

    // Total weighted cosine to the assigned centroid. Restarts differ only in where
    // k-means++ started, so the best of them is the one that landed deepest.
    if (!best || score > best.score) {
      best = { score, labels: [...labels] };
    }
  }

  return best?.labels ?? new Array<number>(count).fill(0);
}
