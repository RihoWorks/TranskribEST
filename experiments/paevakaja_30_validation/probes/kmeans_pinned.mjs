// When the user pins the speaker count, is the checkpoint path the right way to honour it?
//
// HDBSCAN finds its count from density and has nowhere to be told one, so a pinned count
// leaves the Stop pass on one of two older routes: the checkpoint path (chunk, cluster, join
// the chunk centroids at the pinned k) or whole-pool average linkage stopped at k. Raising
// HDBSCAN_MAX_SEGMENTS to 25000 on 2026-08-25 removed almost everything else that reached
// those routes, so the pinned count is now essentially their only job - and how well they do
// it had never been measured. The k-means refutation elsewhere in TUNING.md was measured
// against the UNPINNED case, where k-means has to guess k and that is the whole difficulty.
// Pinned, it does not have to guess, which is the one setting where it might win.
//
// k comes from the annotation, so every arm is given the true answer and the only question is
// what it does with it.
//
// The first run (2026-08-25) left two things out, and both are in here now.
//
// CANNOT-LINK. Segments that overlap in the pyannote window cannot be the same person, and
// the checkpoint path carries those constraints. Plain k-means cannot, so the first run had
// denied them to both arms - fair, but it measured a checkpoint path stripped of a shipped
// protection. Both are now measured with their constraints, and a constrained k-means
// (assign in order, skip a centroid holding a forbidden partner) is a third arm.
//
// SMALL k. The corpus runs k = 10-28, but a pinned count is a manual choice, and someone
// bothers to make it when they know the studio holds two or three people. So the small-k
// pools are built the way the solo pools were: real embeddings, restricted to the two or
// three most-talkative annotated people.
//
//   node kmeans_pinned.mjs [--with-linkage]
import { readFileSync, readdirSync, writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { pathToFileURL, fileURLToPath } from "node:url";
import * as esbuild from "esbuild";

const ROOT = fileURLToPath(new URL("../../../", import.meta.url)).replace(/\\/g, "/").replace(/\/$/, "");
const SRC = `${ROOT}/src/workers/speaker`;
const HERE = `${ROOT}/experiments/paevakaja_30_validation`;
const WITH_LINKAGE = process.argv.includes("--with-linkage");

const scratch = mkdtempSync(path.join(tmpdir(), "kmp-"));
const entry = path.join(scratch, "e.ts");
writeFileSync(
  entry,
  [
    `export { clusterSegmentsToGroups } from "${SRC}/clustering.ts";`,
    `export { samplePairSimilarities, deriveMergeThreshold } from "${SRC}/merge-threshold.ts";`,
    `export * as constants from "${SRC}/constants.ts";`
  ].join("\n")
);
const outfile = path.join(scratch, "b.mjs");
await esbuild.build({ entryPoints: [entry], bundle: true, format: "esm", outfile, logLevel: "silent" });
globalThis.self ??= { location: { href: "file:///worker.js" } };
const { clusterSegmentsToGroups, samplePairSimilarities, deriveMergeThreshold, constants } = await import(
  pathToFileURL(outfile).href
);

// mergeBarFor() lives in speaker.worker.ts, which a harness cannot bundle. Same decision.
function derivedBar(items) {
  if (!constants.DERIVE_MERGE_SIM || items.length < 20) {
    return constants.CLUSTER_MERGE_SIM;
  }
  const derived = deriveMergeThreshold(samplePairSimilarities(items));
  return derived ? derived.value : constants.CLUSTER_MERGE_SIM;
}

const key = (a, b) => (a < b ? `${a}:${b}` : `${b}:${a}`);

// Partner lists, so a constraint check costs the size of one segment's neighbourhood.
function partnersOf(n, cannotLink) {
  const partners = Array.from({ length: n }, () => []);
  for (const pair of cannotLink) {
    const [a, b] = pair.split(":").map(Number);
    if (a < n && b < n) {
      partners[a].push(b);
      partners[b].push(a);
    }
  }
  return partners;
}

// ------------------------------------------------------------------ arms

// The checkpoint path as shipped: chunks cluster unpinned and with their own local slice of
// the constraints, the join carries the pinned k and the constraints lifted to unit level.
// That is groupByCheckpoints() - the chunk clustering happens live, long before a count is
// known, so only the join can honour it.
function checkpointGroups(segments, targetSpeakers, cannotLink) {
  // Was constants.CHECKPOINT_SEGMENTS until checkpoint clustering was removed on
  // 2026-08-25. Kept literal so this probe still replays the path it measured.
  const size = 1000;
  const units = [];
  const owner = [];
  const localOf = new Array(segments.length).fill(0);
  const chunks = [];
  for (let start = 0; start < segments.length; start += size) {
    const end = Math.min(start + size, segments.length);
    const slice = segments.slice(start, end);
    // Pairs wholly inside this chunk, renumbered. One straddling the seam is dropped: its
    // two segments land in different chunks and the constraint has no pair to attach to.
    const local = new Set();
    for (const pair of cannotLink) {
      const [a, b] = pair.split(":").map(Number);
      if (a >= start && b >= start && a < end && b < end) local.add(key(a - start, b - start));
    }
    const groupOf = clusterSegmentsToGroups(slice, 0, local, derivedBar(slice));
    chunks.push({ start, groupOf });
    const sums = new Map();
    for (let i = 0; i < slice.length; i += 1) {
      localOf[start + i] = groupOf[i];
      const group = groupOf[i];
      const entryFor = sums.get(group) ?? { sum: new Float32Array(slice[i].embedding.length), weight: 0 };
      const w = Math.max(slice[i].committedSec, 0.1);
      for (let d = 0; d < entryFor.sum.length; d += 1) entryFor.sum[d] += slice[i].embedding[d] * w;
      entryFor.weight += w;
      sums.set(group, entryFor);
    }
    for (const [group, { sum, weight }] of [...sums].sort((a, b) => a[0] - b[0])) {
      const norm = Math.hypot(...sum) || 1;
      units.push({ embedding: sum.map((v) => v / norm), committedSec: weight, startMs: units.length * 1000 });
      owner.push({ chunk: chunks.length - 1, local: group });
    }
  }
  // One chunk needs no join - and note what that means: the pinned count is then never
  // applied at all. Shipped behaviour, reproduced rather than corrected.
  if (chunks.length === 1) {
    return localOf;
  }
  const index = new Map(owner.map((o, i) => [`${o.chunk}:${o.local}`, i]));
  const unitCannotLink = new Set();
  for (let c = 0; c < chunks.length; c += 1) {
    const chunk = chunks[c];
    for (const pair of cannotLink) {
      const [a, b] = pair.split(":").map(Number);
      const inA = a >= chunk.start && a < chunk.start + chunk.groupOf.length;
      const inB = b >= chunk.start && b < chunk.start + chunk.groupOf.length;
      if (!inA || !inB) continue;
      const ua = index.get(`${c}:${chunk.groupOf[a - chunk.start]}`);
      const ub = index.get(`${c}:${chunk.groupOf[b - chunk.start]}`);
      if (ua !== undefined && ub !== undefined && ua !== ub) unitCannotLink.add(key(ua, ub));
    }
  }
  const unitGroup = clusterSegmentsToGroups(units, targetSpeakers, unitCannotLink, derivedBar(units));
  const out = new Array(segments.length).fill(0);
  for (let c = 0; c < chunks.length; c += 1) {
    const chunk = chunks[c];
    for (let i = 0; i < chunk.groupOf.length; i += 1) {
      out[chunk.start + i] = unitGroup[index.get(`${c}:${chunk.groupOf[i]}`) ?? 0];
    }
  }
  return out;
}

// Spherical k-means: cosine, weighted by speech, k-means++ start, best of RESTARTS.
// Embeddings are unit vectors already, so a dot product IS the cosine.
//
// With `partners`, this is COP-k-means: a segment takes the best centroid whose cluster does
// not already hold a segment it cannot link to. "Already" means in assignment order, so a
// constraint is enforced against whatever the partner's label currently is - the standard
// approximation, and the reason a few violations survive rather than none. When every
// centroid is forbidden the best one is taken anyway: a pinned k has to return an answer.
const RESTARTS = 5;
const ITERATIONS = 40;

function dot(a, b) {
  let sum = 0;
  for (let d = 0; d < a.length; d += 1) sum += a[d] * b[d];
  return sum;
}

function kmeansGroups(segments, k, seed, partners) {
  const n = segments.length;
  const dim = segments[0].embedding.length;
  const weights = segments.map((s) => Math.max(s.committedSec, 0.1));
  // Deterministic across runs, so a rerun of this probe reproduces its own numbers.
  let state = seed >>> 0;
  const random = () => {
    state = (state * 1664525 + 1013904223) >>> 0;
    return state / 4294967296;
  };

  let best;
  for (let restart = 0; restart < RESTARTS; restart += 1) {
    const centroids = [Float32Array.from(segments[Math.floor(random() * n)].embedding)];
    const nearest = new Float64Array(n).fill(Infinity);
    while (centroids.length < k) {
      let total = 0;
      const last = centroids[centroids.length - 1];
      for (let i = 0; i < n; i += 1) {
        const distance = 1 - dot(segments[i].embedding, last);
        if (distance < nearest[i]) nearest[i] = distance;
        total += nearest[i] * nearest[i] * weights[i];
      }
      if (total <= 0) {
        centroids.push(Float32Array.from(segments[Math.floor(random() * n)].embedding));
        continue;
      }
      let target = random() * total;
      let pick = n - 1;
      for (let i = 0; i < n; i += 1) {
        target -= nearest[i] * nearest[i] * weights[i];
        if (target <= 0) {
          pick = i;
          break;
        }
      }
      centroids.push(Float32Array.from(segments[pick].embedding));
    }

    const labels = new Array(n).fill(-1);
    let score = 0;
    for (let iteration = 0; iteration < ITERATIONS; iteration += 1) {
      let moved = false;
      score = 0;
      for (let i = 0; i < n; i += 1) {
        const forbidden = new Set();
        if (partners) {
          for (const p of partners[i]) if (labels[p] >= 0) forbidden.add(labels[p]);
        }
        let bestC = -1;
        let bestSim = -Infinity;
        let fallbackC = 0;
        let fallbackSim = -Infinity;
        for (let c = 0; c < centroids.length; c += 1) {
          const sim = dot(segments[i].embedding, centroids[c]);
          if (sim > fallbackSim) {
            fallbackSim = sim;
            fallbackC = c;
          }
          if (!forbidden.has(c) && sim > bestSim) {
            bestSim = sim;
            bestC = c;
          }
        }
        if (bestC < 0) {
          bestC = fallbackC;
          bestSim = fallbackSim;
        }
        if (labels[i] !== bestC) moved = true;
        labels[i] = bestC;
        score += bestSim * weights[i];
      }
      const sums = Array.from({ length: centroids.length }, () => new Float64Array(dim));
      const mass = new Float64Array(centroids.length);
      for (let i = 0; i < n; i += 1) {
        const sum = sums[labels[i]];
        for (let d = 0; d < dim; d += 1) sum[d] += segments[i].embedding[d] * weights[i];
        mass[labels[i]] += weights[i];
      }
      for (let c = 0; c < centroids.length; c += 1) {
        // An emptied cluster restarts rather than vanishing: k was pinned by the user and
        // returning fewer than k is a different answer.
        if (mass[c] === 0) {
          centroids[c] = Float32Array.from(segments[Math.floor(random() * n)].embedding);
          moved = true;
          continue;
        }
        let norm = 0;
        for (let d = 0; d < dim; d += 1) norm += sums[c][d] * sums[c][d];
        norm = Math.sqrt(norm) || 1;
        const next = new Float32Array(dim);
        for (let d = 0; d < dim; d += 1) next[d] = sums[c][d] / norm;
        centroids[c] = next;
      }
      if (!moved) break;
    }
    if (!best || score > best.score) best = { score, labels: [...labels] };
  }
  return best.labels;
}

// ------------------------------------------------------------------ data

const rows = readFileSync(`${HERE}/reference/blind_validation_30_annotation_blocks.csv`, "utf8")
  .replace(/^﻿/, "")
  .split(/\r?\n/)
  .filter(Boolean)
  .map((line) => line.split(";"));
const head = rows[0];
const col = (name) => head.indexOf(name);
const truthByShow = new Map();
for (const row of rows.slice(1)) {
  const who = (row[col("reference_person")] || "").trim();
  if (!who || ["ignore", "unknown"].includes(who.toLowerCase())) continue;
  const list = truthByShow.get(row[col("show_id")]) ?? [];
  list.push({ start: Number(row[col("start_seconds")]) * 1000, end: Number(row[col("end_seconds")]) * 1000, who });
  truthByShow.set(row[col("show_id")], list);
}

const dir = `${HERE}/out/.pools_offline`;
const pools = [];
for (const file of readdirSync(dir).filter((f) => f.endsWith(".json"))) {
  const show = file.replace(/\.json$/, "");
  const truth = truthByShow.get(show);
  if (!truth) continue;
  const data = JSON.parse(readFileSync(path.join(dir, file), "utf8"));
  const dump = data.diagnostics.speakers.dump;
  const raw = Buffer.from(dump.embeddings, "base64");
  const flat = new Float32Array(raw.buffer, raw.byteOffset, dump.count * dump.dim);
  const spans = new Map();
  for (const turn of dump.turns) {
    const list = spans.get(turn.segmentIndex) ?? [];
    list.push(turn);
    spans.set(turn.segmentIndex, list);
  }
  const segments = Array.from({ length: dump.count }, (_, i) => ({
    embedding: flat.subarray(i * dump.dim, (i + 1) * dump.dim),
    committedSec: dump.weights?.[i] ?? 0.5,
    startMs: spans.get(i)?.[0]?.startMs ?? i * 500
  }));
  const owner = segments.map((_, i) => {
    const seconds = new Map();
    for (const turn of spans.get(i) ?? []) {
      for (const block of truth) {
        const overlap = Math.min(turn.endMs, block.end) - Math.max(turn.startMs, block.start);
        if (overlap > 0) seconds.set(block.who, (seconds.get(block.who) ?? 0) + overlap);
      }
    }
    let who;
    let most = 0;
    for (const [person, ms] of seconds) {
      if (ms > most) {
        most = ms;
        who = person;
      }
    }
    return who;
  });
  pools.push({ show, segments, owner, cannotLink: new Set(dump.cannotLink ?? []) });
}

// A pool restricted to named people, renumbered. Real embeddings, a known speaker count:
// the same construction the solo pools used, which is the only way this corpus can produce
// the small-k case a manual pin is actually made for.
function restrict(pool, people) {
  const keep = [];
  pool.owner.forEach((who, i) => {
    if (who !== undefined && people.has(who)) keep.push(i);
  });
  const renumber = new Map(keep.map((old, index) => [old, index]));
  const cannotLink = new Set();
  for (const pair of pool.cannotLink) {
    const [a, b] = pair.split(":").map(Number);
    const na = renumber.get(a);
    const nb = renumber.get(b);
    if (na !== undefined && nb !== undefined) cannotLink.add(key(na, nb));
  }
  return {
    show: pool.show,
    segments: keep.map((i) => pool.segments[i]),
    owner: keep.map((i) => pool.owner[i]),
    cannotLink
  };
}

function topPeople(pool, count) {
  const seconds = new Map();
  pool.owner.forEach((who, i) => {
    if (who) seconds.set(who, (seconds.get(who) ?? 0) + pool.segments[i].committedSec);
  });
  return new Set(
    [...seconds]
      .sort((a, b) => b[1] - a[1])
      .slice(0, count)
      .map(([who]) => who)
  );
}

// ------------------------------------------------------------------ scoring
//
// Two numbers, because one of them can always be bought with the other. Purity punishes
// putting two people in one cluster; coverage punishes spreading one person over several.
// The project deliberately leans to splitting, so they are never summarised into one score.

function score(labels, owner) {
  const perCluster = new Map();
  const perPerson = new Map();
  let covered = 0;
  labels.forEach((label, i) => {
    if (label < 0 || owner[i] === undefined) return;
    covered += 1;
    const inner = perCluster.get(label) ?? new Map();
    inner.set(owner[i], (inner.get(owner[i]) ?? 0) + 1);
    perCluster.set(label, inner);
    const back = perPerson.get(owner[i]) ?? new Map();
    back.set(label, (back.get(label) ?? 0) + 1);
    perPerson.set(owner[i], back);
  });
  let pure = 0;
  for (const inner of perCluster.values()) pure += Math.max(...inner.values());
  let held = 0;
  for (const back of perPerson.values()) held += Math.max(...back.values());
  return {
    purity: covered > 0 ? pure / covered : 1,
    coverage: covered > 0 ? held / covered : 1,
    clusters: new Set(labels.filter((l) => l >= 0)).size
  };
}

function violations(labels, cannotLink) {
  let broken = 0;
  for (const pair of cannotLink) {
    const [a, b] = pair.split(":").map(Number);
    if (labels[a] === labels[b]) broken += 1;
  }
  return { broken, pairs: cannotLink.size };
}

// Neither shipped arm has a noise class - clusterSegmentsToGroups assigns every segment, and
// so does k-means. Only HDBSCAN can say "unclustered", and that is exactly what a pinned
// count rules out. So the question is not WHETHER the junk lands on somebody but WHERE:
// gathered into clusters of its own, where a user ignores one row, or smeared across the real
// speakers, where it drags their centroids. Segments the annotation cannot vouch for stand in
// for the junk, and speech seconds are what a smeared centroid is weighted by.
function junk(labels, owner, segments) {
  const perCluster = new Map();
  let unownedTotal = 0;
  labels.forEach((label, i) => {
    if (label < 0) return;
    const seconds = Math.max(segments[i].committedSec, 0.1);
    const entry = perCluster.get(label) ?? { owned: 0, unowned: 0 };
    if (owner[i] === undefined) {
      entry.unowned += seconds;
      unownedTotal += seconds;
    } else {
      entry.owned += seconds;
    }
    perCluster.set(label, entry);
  });
  let gathered = 0;
  let junkClusters = 0;
  let smeared = 0;
  let realSeconds = 0;
  for (const { owned, unowned } of perCluster.values()) {
    if (unowned > owned) {
      gathered += unowned;
      junkClusters += 1;
    } else {
      smeared += unowned;
      realSeconds += owned + unowned;
    }
  }
  return {
    unownedShare: unownedTotal,
    gathered: unownedTotal > 0 ? gathered / unownedTotal : 1,
    junkClusters,
    contamination: realSeconds > 0 ? smeared / realSeconds : 0
  };
}

// ------------------------------------------------------------------ the comparison

const ARMS = ["checkpoint", "k-means", "k-means+cl", ...(WITH_LINKAGE ? ["linkage"] : [])];

function run(labels, pool, k, arm) {
  switch (arm) {
    case "checkpoint":
      return checkpointGroups(pool.segments, k, pool.cannotLink);
    case "k-means":
      return kmeansGroups(pool.segments, k, 12345, undefined);
    case "k-means+cl":
      return kmeansGroups(pool.segments, k, 12345, partnersOf(pool.segments.length, pool.cannotLink));
    default:
      return clusterSegmentsToGroups(pool.segments, k, pool.cannotLink, derivedBar(pool.segments));
  }
}

function compare(title, cases) {
  console.log(`\n${"=".repeat(100)}\n${title}\n`);
  console.log(
    "  pool                           k   " + ARMS.map((a) => `${a} f/pur/cov`.padEnd(22)).join("") + "seconds"
  );
  const totals = new Map(
    ARMS.map((a) => [
      a,
      { purity: 0, coverage: 0, off: 0, seconds: 0, gathered: 0, junkClusters: 0, contamination: 0, broken: 0 }
    ])
  );
  let counted = 0;
  let unowned = 0;
  let pairs = 0;
  for (const { pool, k } of cases) {
    if (k < 2 || pool.segments.length < 200) continue;
    const results = new Map();
    const times = new Map();
    for (const arm of ARMS) {
      const startedAt = performance.now();
      const labels = run(undefined, pool, k, arm);
      times.set(arm, (performance.now() - startedAt) / 1000);
      results.set(arm, {
        ...score(labels, pool.owner),
        ...junk(labels, pool.owner, pool.segments),
        ...violations(labels, pool.cannotLink)
      });
    }
    counted += 1;
    const poolSeconds = pool.segments.reduce((sum, s) => sum + Math.max(s.committedSec, 0.1), 0);
    unowned += results.get(ARMS[0]).unownedShare / poolSeconds;
    pairs += results.get(ARMS[0]).pairs;
    for (const arm of ARMS) {
      const r = results.get(arm);
      const t = totals.get(arm);
      t.purity += r.purity;
      t.coverage += r.coverage;
      t.off += Math.abs(r.clusters - k);
      t.seconds += times.get(arm);
      t.gathered += r.gathered;
      t.junkClusters += r.junkClusters;
      t.contamination += r.contamination;
      t.broken += r.broken;
    }
    console.log(
      `  ${pool.show.slice(0, 28).padEnd(28)}  ${String(k).padStart(2)}   ` +
        ARMS.map((a) => {
          const r = results.get(a);
          return `${String(r.clusters).padStart(3)}/${(r.purity * 100).toFixed(0).padStart(3)}/${(r.coverage * 100)
            .toFixed(0)
            .padStart(3)}`.padEnd(22);
        }).join("") +
        ARMS.map((a) => times.get(a).toFixed(1)).join(" / ")
    );
  }

  console.log(`\n  means over ${counted} pools\n`);
  console.log("  arm          |found - k|   purity   coverage   seconds/pool   cannot-link broken");
  for (const arm of ARMS) {
    const t = totals.get(arm);
    console.log(
      `  ${arm.padEnd(12)} ${(t.off / counted).toFixed(1).padStart(11)}   ` +
        `${((t.purity / counted) * 100).toFixed(1).padStart(6)}%   ` +
        `${((t.coverage / counted) * 100).toFixed(1).padStart(7)}%   ` +
        `${(t.seconds / counted).toFixed(1).padStart(12)}   ` +
        `${t.broken} of ${pairs}`
    );
  }
  console.log(`\n  where the junk goes - ${((unowned / counted) * 100).toFixed(1)}% of speech has no annotated owner\n`);
  console.log("  arm          junk clusters   junk gathered there   contamination of real clusters");
  for (const arm of ARMS) {
    const t = totals.get(arm);
    console.log(
      `  ${arm.padEnd(12)} ${(t.junkClusters / counted).toFixed(1).padStart(13)}   ` +
        `${((t.gathered / counted) * 100).toFixed(1).padStart(19)}%   ` +
        `${((t.contamination / counted) * 100).toFixed(1).padStart(30)}%`
    );
  }
}

console.log(`${pools.length} pools loaded, k pinned to the annotated speaker count`);

compare(
  "FULL POOLS - every annotated speaker, k = 10-28",
  pools.map((pool) => ({ pool, k: new Set(pool.owner.filter(Boolean)).size }))
);

for (const people of [2, 3]) {
  compare(
    `SMALL k - the ${people} most-talkative annotated people only, k = ${people}`,
    pools.map((pool) => {
      const restricted = restrict(pool, topPeople(pool, people));
      return { pool: restricted, k: new Set(restricted.owner.filter(Boolean)).size };
    })
  );
}
