// HDBSCAN over cosine distance for Stop-time speaker clustering. The implementation follows
// core distance, mutual reachability, MST, condensed-tree and excess-of-mass extraction,
// using O(n) working memory beyond each point's nearest neighbours. It is regression-checked
// against scikit-learn; algorithm selection measurements are in docs/TUNING.md.

export type HdbscanResult = {
  // One label per input, -1 for noise. Callers decide what noise means; the speaker
  // worker folds it into the nearest cluster centroid.
  labels: number[];
  clusterCount: number;
  noiseCount: number;
  // How many times the split guard overruled excess-of-mass. Absent without a guard.
  splitsKept?: number;
};

// Excess-of-mass selects a parent over its children when the parent is more stable than the
// children together - and a small child beside a large one usually loses. When the children
// are two people, that is a merge nobody can undo: a speaker who talks less disappears into
// one who talks more. Measured on a podcast where a host with 2.3 min vanished into one with
// 14.2 min, both clean sibling clusters in the tree. See docs/TUNING.md.
//
// The guard keeps the children when at least two of them each carry `minSeconds` of speech
// AND at least one such pair has centroids below `maxSimilarity`. The second condition is
// the one that matters: without it, one person heard in two acoustic conditions is split
// too, which on the thirty-episode corpus made six episodes worse and cut a solo lecturer in
// two. With it, the guard fired on three recordings, each a real merge, and nowhere else.
export type SplitGuard = {
  // Speech behind each point, in seconds, so a child is measured in speech, not in points.
  weights: number[];
  minSeconds: number;
  maxSimilarity: number;
};

type MstEdge = { from: number; to: number; weight: number };

// Called with 0..1 during the quadratic phases. Updates are sampled every 64 rows.
export type Progress = (fraction: number) => void;
// Approximate runtime share used to keep the progress bar proportional. It was 0.6 while
// both quadratic phases walked the full square; the core phase now walks a triangle and
// measures about half the pass.
const CORE_SHARE = 0.5;

// Distance between L2-normalised embeddings. Cosine similarity is then a dot product
// and the distance is its complement, clamped because floating point can leave a
// self-similarity a hair above 1.
function cosineDistance(a: Float32Array, b: Float32Array): number {
  let dot = 0;
  for (let index = 0; index < a.length; index += 1) {
    dot += a[index] * b[index];
  }
  return Math.max(0, 1 - dot);
}

// Distance to the k-th nearest neighbour, counting the point itself. This is the
// density estimate: a point in a crowd has a small core distance, a point alone has a
// large one, and mutual reachability below uses it to push sparse points apart
// without moving dense ones.
//
// Walked as a TRIANGLE, not a square: a distance is symmetric, so computing it once and
// offering it to both endpoints halves the arithmetic. That costs one k-list per point
// instead of one reused list - n * minSamples doubles, 2.4 MB at HDBSCAN_MAX_SEGMENTS,
// against the n x n matrix this algorithm exists to avoid. With the contiguous buffer it is
// about twice as fast on real pools, and every distance is computed exactly as before, so
// the labels are unchanged. Measured in probes/core_distance_symmetry.mjs.
function coreDistances(points: Float32Array[], minSamples: number, onProgress?: Progress): Float64Array {
  const n = points.length;
  const dimensions = points[0]?.length ?? 0;
  const k = Math.max(1, Math.min(minSamples, n));
  // One flat buffer: the subarray views are scattered across the pool's backing stores, and
  // the inner loop reads them a hundred million times.
  const flat = new Float32Array(n * dimensions);
  for (let i = 0; i < n; i += 1) {
    flat.set(points[i], i * dimensions);
  }
  const nearest = new Float64Array(n * k).fill(Infinity);
  const offer = (base: number, distance: number) => {
    if (distance >= nearest[base + k - 1]) {
      return;
    }
    let slot = k - 1;
    while (slot > 0 && nearest[base + slot - 1] > distance) {
      nearest[base + slot] = nearest[base + slot - 1];
      slot -= 1;
    }
    nearest[base + slot] = distance;
  };
  // The point itself, which the k-th nearest neighbour counts.
  for (let i = 0; i < n; i += 1) {
    offer(i * k, 0);
  }
  for (let i = 0; i < n; i += 1) {
    if (onProgress && (i & 0x3f) === 0) {
      // The triangle shrinks as i grows, so rows are not equal work: i*(2n-i)/n^2 is the
      // share of pairs done, which keeps the bar moving at a steady rate.
      onProgress((i * (2 * n - i)) / (n * n));
    }
    const rowStart = i * dimensions;
    const base = i * k;
    for (let j = i + 1; j < n; j += 1) {
      // Summed in order, one accumulator. Unrolling into four partial sums measured another
      // 1.7x and is NOT used: floating-point addition is not associative, so the last bits
      // of the dot product move, and that is enough for two near-equal MST edges to swap.
      // On `nr-22088_r1758` it turned 17 clusters into 18. The arithmetic here is identical
      // to the square version's, so the labels are too - verified pool by pool.
      let dot = 0;
      let b = j * dimensions;
      for (let a = rowStart; a < rowStart + dimensions; a += 1, b += 1) {
        dot += flat[a] * flat[b];
      }
      const distance = Math.max(0, 1 - dot);
      offer(base, distance);
      offer(j * k, distance);
    }
  }
  const core = new Float64Array(n);
  for (let i = 0; i < n; i += 1) {
    core[i] = nearest[i * k + k - 1];
  }
  return core;
}

// Prim's, computing distances as it goes so no matrix is ever held. O(n^2) time,
// O(n) memory.
function mutualReachabilityMst(points: Float32Array[], core: Float64Array, onProgress?: Progress): MstEdge[] {
  const n = points.length;
  const inTree = new Uint8Array(n);
  const best = new Float64Array(n).fill(Infinity);
  const bestFrom = new Int32Array(n).fill(-1);
  const edges: MstEdge[] = [];

  let current = 0;
  inTree[0] = 1;
  for (let added = 1; added < n; added += 1) {
    if (onProgress && (added & 0x3f) === 0) {
      onProgress(added / n);
    }
    let nextNode = -1;
    let nextWeight = Infinity;
    for (let j = 0; j < n; j += 1) {
      if (inTree[j]) {
        continue;
      }
      const direct = cosineDistance(points[current], points[j]);
      const reach = Math.max(core[current], core[j], direct);
      if (reach < best[j]) {
        best[j] = reach;
        bestFrom[j] = current;
      }
      if (best[j] < nextWeight) {
        nextWeight = best[j];
        nextNode = j;
      }
    }
    if (nextNode < 0) {
      break;
    }
    inTree[nextNode] = 1;
    edges.push({ from: bestFrom[nextNode], to: nextNode, weight: nextWeight });
    current = nextNode;
  }
  return edges;
}

type TreeNode = { left: number; right: number; weight: number; size: number };

// Single linkage over the MST: sorting its edges and unioning gives the same
// dendrogram as running single linkage on the mutual reachability distances, which is
// the whole reason the MST is built.
function singleLinkage(edges: MstEdge[], n: number): TreeNode[] {
  const sorted = [...edges].sort((a, b) => a.weight - b.weight);
  const parent = new Int32Array(2 * n - 1).fill(-1);
  const representative = new Int32Array(n);
  for (let i = 0; i < n; i += 1) {
    representative[i] = i;
  }
  const size = new Int32Array(2 * n - 1).fill(1);

  const find = (node: number): number => {
    let root = node;
    while (parent[root] >= 0) {
      root = parent[root];
    }
    while (parent[node] >= 0) {
      const next = parent[node];
      parent[node] = root;
      node = next;
    }
    return root;
  };

  const nodes: TreeNode[] = [];
  for (const edge of sorted) {
    const a = find(edge.from);
    const b = find(edge.to);
    if (a === b) {
      continue;
    }
    const created = n + nodes.length;
    parent[a] = created;
    parent[b] = created;
    size[created] = size[a] + size[b];
    nodes.push({ left: a, right: b, weight: edge.weight, size: size[created] });
  }
  return nodes;
}

type CondensedRow = { parent: number; child: number; lambda: number; childSize: number };

// Walk the dendrogram from the root and drop everything smaller than minClusterSize.
// A split where both sides survive creates two clusters; a split where one side is too
// small lets those points fall out as noise at that density, and the surviving side
// keeps the parent's identity. `lambda` is 1/distance, so it rises as the tree is
// descended and a point's lambda is the density at which it left its cluster.
function condense(nodes: TreeNode[], n: number, minClusterSize: number): CondensedRow[] {
  if (nodes.length === 0) {
    return [];
  }
  const rows: CondensedRow[] = [];
  const root = n + nodes.length - 1;
  const relabel = new Int32Array(2 * n - 1).fill(-1);
  relabel[root] = n;
  let nextLabel = n + 1;

  const sizeOf = (node: number): number => (node < n ? 1 : nodes[node - n].size);
  const lambdaOf = (weight: number): number => (weight > 0 ? 1 / weight : Infinity);

  // Iterative so a deep tree cannot blow the stack; a 2800-point pool is routinely
  // 2799 levels deep on one side.
  const stack: number[] = [root];
  const ignore = new Uint8Array(2 * n - 1);
  while (stack.length > 0) {
    const node = stack.pop()!;
    if (ignore[node] || node < n) {
      continue;
    }
    const info = nodes[node - n];
    const lambda = lambdaOf(info.weight);
    const leftSize = sizeOf(info.left);
    const rightSize = sizeOf(info.right);
    const leftBig = leftSize >= minClusterSize;
    const rightBig = rightSize >= minClusterSize;

    if (leftBig && rightBig) {
      for (const child of [info.left, info.right] as const) {
        relabel[child] = nextLabel;
        rows.push({ parent: relabel[node], child: nextLabel, lambda, childSize: sizeOf(child) });
        nextLabel += 1;
        stack.push(child);
      }
      continue;
    }
    // One side (or neither) is big enough: the small side's points leave here.
    for (const [child, big] of [[info.left, leftBig], [info.right, rightBig]] as Array<[number, boolean]>) {
      if (big) {
        relabel[child] = relabel[node];
        stack.push(child);
      } else {
        for (const point of pointsUnder(child, nodes, n)) {
          rows.push({ parent: relabel[node], child: point, lambda, childSize: 1 });
        }
        ignore[child] = 1;
      }
    }
  }
  return rows;
}

function pointsUnder(node: number, nodes: TreeNode[], n: number): number[] {
  if (node < n) {
    return [node];
  }
  const out: number[] = [];
  const stack = [node];
  while (stack.length > 0) {
    const current = stack.pop()!;
    if (current < n) {
      out.push(current);
      continue;
    }
    const info = nodes[current - n];
    stack.push(info.left, info.right);
  }
  return out;
}

// Excess of mass. A cluster's stability is how much density its points survive past
// its own birth; a cluster is selected when it is more stable than its descendants
// put together, which is what stops the tree being cut at one global density.
function extract(
  rows: CondensedRow[],
  n: number,
  guard?: SplitGuard,
  points?: Float32Array[]
): { labels: number[]; splitsKept: number } {
  const labels = new Array<number>(n).fill(-1);
  if (rows.length === 0) {
    return { labels, splitsKept: 0 };
  }
  const clusters = [...new Set(rows.filter((row) => row.child >= n).map((row) => row.child))];
  const root = Math.min(...rows.map((row) => row.parent));
  clusters.push(root);

  const birth = new Map<number, number>();
  for (const row of rows) {
    if (row.child >= n) {
      birth.set(row.child, row.lambda);
    }
  }
  birth.set(root, 0);

  const stability = new Map<number, number>(clusters.map((cluster) => [cluster, 0]));
  for (const row of rows) {
    if (row.child < n) {
      const value = stability.get(row.parent) ?? 0;
      stability.set(row.parent, value + (row.lambda - (birth.get(row.parent) ?? 0)));
    }
  }
  // A child cluster's own points also survive past the parent's birth, which the loop
  // above cannot see because they left through the child, not the parent.
  const childrenOf = new Map<number, number[]>();
  for (const row of rows) {
    if (row.child >= n) {
      const list = childrenOf.get(row.parent) ?? [];
      list.push(row.child);
      childrenOf.set(row.parent, list);
    }
  }
  const sizeOfCluster = new Map<number, number>();
  for (const row of rows) {
    if (row.child >= n) {
      sizeOfCluster.set(row.child, row.childSize);
    }
  }
  for (const [parent, children] of childrenOf) {
    let extra = 0;
    for (const child of children) {
      extra += (sizeOfCluster.get(child) ?? 0) * ((birth.get(child) ?? 0) - (birth.get(parent) ?? 0));
    }
    stability.set(parent, (stability.get(parent) ?? 0) + extra);
  }

  const speech = guard && points ? speechUnder(rows, n, clusters, guard.weights, points) : undefined;
  // Two or more children with real speech behind them, and at least one pair of those that
  // does not sound like the same person.
  const keepsChildren = (children: number[]): boolean => {
    if (!guard || !speech) {
      return false;
    }
    const big = children.filter((child) => (speech.seconds.get(child) ?? 0) >= guard.minSeconds);
    for (let a = 0; a < big.length; a += 1) {
      for (let b = a + 1; b < big.length; b += 1) {
        if (dot(speech.centroid(big[a]), speech.centroid(big[b])) < guard.maxSimilarity) {
          return true;
        }
      }
    }
    return false;
  };

  // Process deepest clusters first so parents see child decisions. The root cannot
  // compete: selecting and then removing it would deselect every real cluster.
  const ordered = [...clusters].sort((a, b) => b - a).filter((cluster) => cluster !== root);
  const selected = new Set<number>();
  const propagated = new Map<number, number>();
  let splitsKept = 0;
  for (const cluster of ordered) {
    const children = childrenOf.get(cluster) ?? [];
    const childTotal = children.reduce((sum, child) => sum + (propagated.get(child) ?? 0), 0);
    const own = stability.get(cluster) ?? 0;
    const keep = children.length >= 2 && own > childTotal && keepsChildren(children);
    if (keep) {
      splitsKept += 1;
    }
    if (children.length === 0 || (own > childTotal && !keep)) {
      selected.add(cluster);
      for (const descendant of descendants(cluster, childrenOf)) {
        selected.delete(descendant);
      }
      propagated.set(cluster, own);
    } else {
      // A kept split carries the parent's stability upward, so an ancestor cannot win the
      // children back by comparing itself against a subtree that now looks weak.
      propagated.set(cluster, keep ? own : childTotal);
    }
  }

  const membersOf = new Map<number, number[]>();
  for (const cluster of selected) {
    membersOf.set(cluster, []);
  }
  for (const row of rows) {
    if (row.child >= n) {
      continue;
    }
    let owner: number | undefined = row.parent;
    while (owner !== undefined && !selected.has(owner)) {
      owner = parentOf(owner, childrenOf);
    }
    if (owner !== undefined) {
      membersOf.get(owner)!.push(row.child);
    }
  }
  // Points that never fell out belong to the deepest selected cluster containing them.
  let next = 0;
  for (const cluster of [...selected].sort((a, b) => a - b)) {
    for (const point of membersOf.get(cluster) ?? []) {
      labels[point] = next;
    }
    next += 1;
  }
  return { labels, splitsKept };
}

// Speech seconds and a weighted centroid for every cluster in the condensed tree, in one pass.
// Each point is added to the cluster it fell out of, then every cluster is added to its parent,
// deepest first - a child's label is always larger than its parent's, so descending order is
// bottom-up. The centroid is only normalised when the guard asks for it.
function speechUnder(
  rows: CondensedRow[],
  n: number,
  clusters: number[],
  weights: number[],
  points: Float32Array[]
): { seconds: Map<number, number>; centroid: (cluster: number) => Float32Array } {
  const dimensions = points[0]?.length ?? 0;
  const seconds = new Map<number, number>();
  const sums = new Map<number, Float32Array>();
  const parent = new Map<number, number>();
  const sumOf = (cluster: number): Float32Array => {
    let sum = sums.get(cluster);
    if (!sum) {
      sum = new Float32Array(dimensions);
      sums.set(cluster, sum);
    }
    return sum;
  };
  for (const row of rows) {
    if (row.child >= n) {
      parent.set(row.child, row.parent);
      continue;
    }
    const weight = weights[row.child] ?? 0;
    seconds.set(row.parent, (seconds.get(row.parent) ?? 0) + weight);
    // Same weighting as a stored print: a short run still counts, a little.
    const scale = Math.max(weight, 0.1);
    const sum = sumOf(row.parent);
    const point = points[row.child];
    for (let d = 0; d < dimensions; d += 1) {
      sum[d] += point[d] * scale;
    }
  }
  for (const cluster of [...clusters].sort((a, b) => b - a)) {
    const up = parent.get(cluster);
    if (up === undefined) {
      continue;
    }
    seconds.set(up, (seconds.get(up) ?? 0) + (seconds.get(cluster) ?? 0));
    const from = sumOf(cluster);
    const into = sumOf(up);
    for (let d = 0; d < dimensions; d += 1) {
      into[d] += from[d];
    }
  }
  return {
    seconds,
    centroid: (cluster) => {
      const sum = sumOf(cluster);
      let norm = 0;
      for (const value of sum) {
        norm += value * value;
      }
      norm = Math.sqrt(norm) || 1;
      return sum.map((value) => value / norm);
    }
  };
}

function dot(a: Float32Array, b: Float32Array): number {
  let sum = 0;
  for (let index = 0; index < a.length; index += 1) {
    sum += a[index] * b[index];
  }
  return sum;
}

function descendants(cluster: number, childrenOf: Map<number, number[]>): number[] {
  const out: number[] = [];
  const stack = [...(childrenOf.get(cluster) ?? [])];
  while (stack.length > 0) {
    const current = stack.pop()!;
    out.push(current);
    stack.push(...(childrenOf.get(current) ?? []));
  }
  return out;
}

function parentOf(cluster: number, childrenOf: Map<number, number[]>): number | undefined {
  for (const [parent, children] of childrenOf) {
    if (children.includes(cluster)) {
      return parent;
    }
  }
  return undefined;
}

export function hdbscan(
  points: Float32Array[],
  minClusterSize: number,
  minSamples: number,
  onProgress?: Progress,
  guard?: SplitGuard
): HdbscanResult {
  const n = points.length;
  if (n === 0) {
    return { labels: [], clusterCount: 0, noiseCount: 0 };
  }
  if (n <= minClusterSize) {
    return { labels: new Array<number>(n).fill(0), clusterCount: 1, noiseCount: 0 };
  }
  // Only the two quadratic phases report. Everything after the MST is near-instant even
  // on the largest pools, so a bar that crawled through them would be lying about where
  // the time goes.
  const core = coreDistances(points, minSamples, onProgress && ((f) => onProgress(f * CORE_SHARE)));
  const mst = mutualReachabilityMst(points, core, onProgress && ((f) => onProgress(CORE_SHARE + f * (1 - CORE_SHARE))));
  const tree = singleLinkage(mst, n);
  const rows = condense(tree, n, minClusterSize);
  const { labels, splitsKept } = extract(rows, n, guard, points);
  const clusterCount = new Set(labels.filter((label) => label >= 0)).size;
  return {
    labels,
    clusterCount,
    noiseCount: labels.filter((label) => label < 0).length,
    ...(guard ? { splitsKept } : {})
  };
}
