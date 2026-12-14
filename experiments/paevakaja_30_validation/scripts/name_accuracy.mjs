// How often does a name land on the wrong person? The measurement the beta badge waits on.
//
// Everything before this measured PAIRS - one print against another, scored by cosine.
// The badge is about a RECORDING: out of the lines that got a name, how many got the wrong
// one, and out of the people who should have been recognised, how many were. Neither
// question is answerable from a pair distribution.
//
// Leave-one-episode-out. For each annotated episode with a pool: build a store out of the
// OTHER episodes, run the shipped identification pass over this one, and compare what it
// said against the hand annotation. Every part of the decision is the real code - HDBSCAN,
// the blend demotion, the noise fold, identifyClusters - bundled from src/ rather than
// re-implemented.
//
// Four outcomes per cluster, and the two that matter are not the same kind of wrong:
//
//   correct   a name, and it is the right person
//   WRONG     a name, and it is somebody else        <- what the badge is about
//   missed    no name, but that person IS in the store
//   silent    no name, and the person is not in the store either (right answer)
//
//   node name_accuracy.mjs [--pools <dir>] [--sizes 10,30,50,100]
import { readFileSync, readdirSync, writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { pathToFileURL, fileURLToPath } from "node:url";
import * as esbuild from "esbuild";

const ROOT = fileURLToPath(new URL("../../../", import.meta.url)).replace(/\\/g, "/").replace(/\/$/, "");
const SRC = `${ROOT}/src/workers/speaker`;
const HERE = `${ROOT}/experiments/paevakaja_30_validation`;

const args = process.argv.slice(2);
const flag = (name, fallback) => {
  const at = args.indexOf(name);
  return at >= 0 ? args[at + 1] : fallback;
};
const POOL_DIRS = flag("--pools", `${HERE}/out/.pools_offline,${HERE}/out/pools`).split(",");
const SIZES = flag("--sizes", "10,30,50,100").split(",").map(Number);
// Empty means "the bar that ships". Give a list to sweep it: the shipped bar produces no
// wrong names at all on this material, and a rate of zero says nothing about how much room
// is left under it. Lowering the bar until mistakes appear is what locates the edge.
const BARS = flag("--bars", "")
  .split(",")
  .filter(Boolean)
  .map(Number);

const scratch = mkdtempSync(path.join(tmpdir(), "acc-"));

// One bundle per bar. The threshold is a module constant, so it cannot be injected at run
// time; esbuild rewrites constants.ts on the way in, which keeps the shipped default alone.
async function load(bar) {
  const entry = path.join(scratch, `e${bar ?? "ship"}.ts`);
  writeFileSync(
    entry,
    [
      `export { identifyClusters } from "${SRC}/identity.ts";`,
      `export { hdbscan } from "${SRC}/hdbscan.ts";`,
      `export { foldNoiseIntoClusters } from "${SRC}/noise-fold.ts";`,
      `export { buildProfile, longRunMembers } from "${SRC}/profiles.ts";`,
      `export * as constants from "${SRC}/constants.ts";`,
      `export { identityCentroid } from "${ROOT}/src/voice/gallery.ts";`,
      `export { cosineSimilarity } from "${ROOT}/src/voice/math.ts";`
    ].join("\n")
  );
  const outfile = path.join(scratch, `b${bar ?? "ship"}.mjs`);
  await esbuild.build({
    entryPoints: [entry],
    bundle: true,
    format: "esm",
    outfile,
    logLevel: "silent",
    plugins:
      bar === undefined
        ? []
        : [
            {
              name: "bar",
              setup(build) {
                // speaker/constants.ts specifically. There is a src/voice/constants.ts too,
                // and a filter of /constants\.ts$/ hits whichever esbuild loads first.
                build.onLoad({ filter: /speaker[\\/]constants\.ts$/ }, (arg) => {
                  const text = readFileSync(arg.path, "utf8");
                  const pattern = /export const IDENTIFY_COSINE_THRESHOLD = [\d.]+;/;
                  // Whether the line is THERE, not whether rewriting it changed anything.
                  // Sweeping across the shipped value rewrites 0.75 to 0.75, which changes
                  // no text and is perfectly correct.
                  if (!pattern.test(text)) {
                    throw new Error("could not find IDENTIFY_COSINE_THRESHOLD to patch");
                  }
                  return {
                    contents: text.replace(pattern, `export const IDENTIFY_COSINE_THRESHOLD = ${bar};`),
                    loader: "ts"
                  };
                });
              }
            }
          ]
  });
  return import(pathToFileURL(outfile).href);
}

globalThis.self ??= { location: { href: "file:///worker.js" } };
let { identifyClusters, hdbscan, foldNoiseIntoClusters, buildProfile, longRunMembers, constants, identityCentroid, cosineSimilarity } =
  await load(undefined);

// ---------------------------------------------------------------- the annotation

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
  if (!who || ["ignore", "unknown"].includes(who.toLowerCase())) {
    continue;
  }
  const list = truthByShow.get(row[col("show_id")]) ?? [];
  list.push({ start: Number(row[col("start_seconds")]) * 1000, end: Number(row[col("end_seconds")]) * 1000, who });
  truthByShow.set(row[col("show_id")], list);
}

// ---------------------------------------------------------------- the pools

// A pool file is named after its show, except for repeat captures. Those are the SAME
// episode recorded twice, so only one of them may be used - keeping both would put a
// person in the store from a recording of the very episode being tested.
function showOf(file) {
  return file.replace(/\.json$/, "").replace(/_(r\d+|teine_jooks|full)$/, "");
}

const pools = new Map();
for (const dir of POOL_DIRS) {
  let files;
  try {
    files = readdirSync(dir).filter((f) => f.endsWith(".json"));
  } catch {
    continue;
  }
  for (const file of files) {
    const show = showOf(file);
    if (pools.has(show) || !truthByShow.has(show)) {
      continue;
    }
    const data = JSON.parse(readFileSync(path.join(dir, file), "utf8"));
    const dump = (data.diagnostics.speakers ?? data.diagnostics.diarization)?.dump;
    if (!dump) {
      continue;
    }
    const raw = Buffer.from(dump.embeddings, "base64");
    const flat = new Float32Array(raw.buffer, raw.byteOffset, dump.count * dump.dim);
    const firstStart = new Map();
    for (const turn of dump.turns) {
      if (!firstStart.has(turn.segmentIndex)) {
        firstStart.set(turn.segmentIndex, turn.startMs);
      }
    }
    pools.set(show, {
      show,
      segments: Array.from({ length: dump.count }, (_, i) => ({
        embedding: flat.subarray(i * dump.dim, (i + 1) * dump.dim),
        committedSec: dump.weights?.[i] ?? 0.5,
        blended: dump.blended?.[i] === 1
      })),
      startMs: Array.from({ length: dump.count }, (_, i) => firstStart.get(i) ?? i),
      turns: dump.turns
    });
  }
}

// ---------------------------------------------------------------- the shipped pass

// HDBSCAN, the blend demotion, then the fold - the same three steps and the same order as
// emitHdbscanTurns(). Not a summary of them.
function clusterLikeStop(pool) {
  const vectors = pool.segments.map((s) => s.embedding);
  const result = hdbscan(vectors, constants.HDBSCAN_MIN_CLUSTER_SIZE, constants.HDBSCAN_MIN_SAMPLES);
  const labels = [...result.labels];
  let demoted = 0;
  for (let i = 0; i < labels.length; i += 1) {
    if (labels[i] >= 0 && pool.segments[i].blended) {
      labels[i] = -1;
      demoted += 1;
    }
  }
  if (result.noiseCount > 0 || demoted > 0) {
    const fold = foldNoiseIntoClusters(
      labels,
      vectors,
      pool.segments.map((s) => s.committedSec)
    );
    labels.splice(0, labels.length, ...fold.labels);
  }
  return labels;
}

// Who each cluster really is, by speech seconds from the annotation, plus how much of it
// that person holds. A cluster that is not mostly one person cannot be scored: the pass is
// right to refuse it and there is no "correct name" to compare against.
function ownersOf(pool, labels, truth) {
  const perCluster = new Map();
  const spans = new Map();
  for (const turn of pool.turns) {
    const list = spans.get(turn.segmentIndex) ?? [];
    list.push(turn);
    spans.set(turn.segmentIndex, list);
  }
  for (let i = 0; i < labels.length; i += 1) {
    if (labels[i] < 0) {
      continue;
    }
    const seconds = perCluster.get(labels[i]) ?? new Map();
    for (const turn of spans.get(i) ?? []) {
      for (const block of truth) {
        const overlap = Math.min(turn.endMs, block.end) - Math.max(turn.startMs, block.start);
        if (overlap > 0) {
          seconds.set(block.who, (seconds.get(block.who) ?? 0) + overlap / 1000);
        }
      }
    }
    perCluster.set(labels[i], seconds);
  }
  const out = new Map();
  for (const [cluster, seconds] of perCluster) {
    let who;
    let most = 0;
    let total = 0;
    for (const [person, s] of seconds) {
      total += s;
      if (s > most) {
        most = s;
        who = person;
      }
    }
    out.set(cluster, { who, seconds: most, purity: total > 0 ? most / total : 0 });
  }
  return out;
}

// One print per (show, person), built the way the extension builds a stored print: from the
// long runs of a cluster that is mostly that person, through the same two gates.
function printsFrom(pool, truth) {
  const labels = clusterLikeStop(pool);
  const owners = ownersOf(pool, labels, truth);
  const profileSegments = pool.segments.map((s, i) => ({
    embedding: s.embedding,
    committedSec: s.committedSec,
    startMs: pool.startMs[i]
  }));
  const longRuns = longRunMembers(profileSegments, (i) => labels[i], constants.PROFILE_MIN_RUN_SECONDS);
  const out = [];
  for (const [cluster, owner] of owners) {
    // 0.8, not the coherence gate: this asks whether the ANNOTATION calls the cluster one
    // person, which is what makes the stored name trustworthy as ground truth.
    if (!owner.who || owner.purity < 0.8) {
      continue;
    }
    const members = [];
    for (let i = 0; i < labels.length; i += 1) {
      if (labels[i] === cluster && longRuns.has(i) && !pool.segments[i].blended) {
        members.push(i);
      }
    }
    const print = buildProfile(profileSegments, members);
    if (!print || print.seconds < constants.REGISTRY_MIN_PROFILE_SECONDS || print.coherence < constants.PROFILE_MIN_COHERENCE) {
      continue;
    }
    out.push({ person: owner.who, centroid: print.centroid, seconds: print.seconds });
  }
  return out;
}

console.log(`${pools.size} pooled episodes with annotation\n`);
if (pools.size < 3) {
  throw new Error("not enough pooled episodes to leave one out");
}

// Every episode's prints, computed once.
const printsByShow = new Map();
for (const [show, pool] of pools) {
  printsByShow.set(show, printsFrom(pool, truthByShow.get(show)));
}

// Deterministic, so a rerun reports the same numbers.
function seeded(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function measure(size) {
  const random = seeded(size * 104729 + 7);
  const tally = { correct: 0, wrong: 0, missed: 0, silent: 0, correctSec: 0, wrongSec: 0, missedSec: 0, unscorable: 0 };
  const mistakes = [];
  // The store size actually achieved, which is not `size` once the corpus runs out of
  // people. Reported because a table whose rows are identical is otherwise unreadable.
  let storeMin = Infinity;
  let storeMax = 0;
  // Zero wrong names is only believable if the strangers were actually scored. This is the
  // highest any of them reached against a cluster that is NOT them - the number that says
  // how much room is left under the bar, rather than that the bar was never approached.
  let impostorMax = -Infinity;
  let impostorNear = 0;
  for (const [show, pool] of pools) {
    const truth = truthByShow.get(show);
    // The store: everyone the OTHER episodes know. People recurring into this episode are
    // always kept - they are the only genuine cases there are - and the rest is filled with
    // strangers up to `size` people.
    const byPerson = new Map();
    for (const [other, prints] of printsByShow) {
      if (other === show) {
        continue;
      }
      for (const print of prints) {
        const list = byPerson.get(print.person) ?? [];
        list.push(print);
        byPerson.set(print.person, list);
      }
    }
    const labels = clusterLikeStop(pool);
    const owners = ownersOf(pool, labels, truth);
    const present = new Set([...owners.values()].map((o) => o.who).filter(Boolean));
    const recurring = [...byPerson.keys()].filter((p) => present.has(p));
    const strangers = [...byPerson.keys()].filter((p) => !present.has(p));
    for (let i = strangers.length - 1; i > 0; i -= 1) {
      const j = Math.floor(random() * (i + 1));
      [strangers[i], strangers[j]] = [strangers[j], strangers[i]];
    }
    const people = [...recurring, ...strangers.slice(0, Math.max(0, size - recurring.length))];
    storeMin = Math.min(storeMin, people.length);
    storeMax = Math.max(storeMax, people.length);
    const known = [];
    for (const person of people) {
      for (const [n, print] of byPerson.get(person).entries()) {
        known.push({
          // `identity`, not `id`: several prints of one person share this key, and
          // identifyClusters scores them as ONE person by combining their centroids. Get
          // the field name wrong and each print competes on its own, which is a weaker
          // arrangement than the one that ships and gives every person N chances at the bar.
          id: `${person}#${n}`,
          identity: person,
          name: person,
          centroid: print.centroid,
          seconds: print.seconds,
          lastHeardAt: Date.now()
        });
      }
    }

    const groups = [...new Set(labels.filter((l) => l >= 0))];
    const result = identifyClusters(pool.segments, labels, groups, pool.startMs, { known: known.map((k) => ({ ...k })) });

    // What every stranger in the store scored against every cluster that is not them.
    const clusterCentroids = new Map();
    for (const cluster of groups) {
      const sum = new Float32Array(pool.segments[0].embedding.length);
      let weight = 0;
      for (let i = 0; i < labels.length; i += 1) {
        if (labels[i] !== cluster) continue;
        const w = Math.max(pool.segments[i].committedSec, 0.1);
        weight += w;
        for (let d = 0; d < sum.length; d += 1) sum[d] += pool.segments[i].embedding[d] * w;
      }
      if (weight > 0) {
        const norm = Math.hypot(...sum) || 1;
        clusterCentroids.set(cluster, sum.map((v) => v / norm));
      }
    }
    const byIdentity = new Map();
    for (const profile of known) {
      const list = byIdentity.get(profile.identity) ?? [];
      list.push(profile);
      byIdentity.set(profile.identity, list);
    }
    for (const [cluster, centroid] of clusterCentroids) {
      const owner = owners.get(cluster);
      // Only clusters the annotation can vouch for. Where it says nothing, "stranger" is
      // undefined: a high score there may be the right person on a stretch nobody labelled,
      // and counting it as an impostor reading is how a 0.845 appeared above a 0.75 bar
      // with no wrong name behind it.
      if (!owner?.who || owner.purity < 0.8) continue;
      const truthOf = owner.who;
      for (const [person, prints] of byIdentity) {
        if (person === truthOf) continue;
        const score = cosineSimilarity(centroid, identityCentroid(prints));
        if (score > impostorMax) impostorMax = score;
        if (score >= constants.IDENTIFY_COSINE_THRESHOLD - 0.05) impostorNear += 1;
      }
    }

    for (const cluster of groups) {
      const owner = owners.get(cluster);
      if (!owner?.who || owner.purity < 0.8) {
        tally.unscorable += 1;
        continue;
      }
      const said = result.matches.get(cluster)?.name;
      const inStore = people.includes(owner.who);
      if (said && said === owner.who) {
        tally.correct += 1;
        tally.correctSec += owner.seconds;
      } else if (said) {
        tally.wrong += 1;
        tally.wrongSec += owner.seconds;
        mistakes.push({ show, said, really: owner.who, seconds: owner.seconds });
      } else if (inStore) {
        tally.missed += 1;
        tally.missedSec += owner.seconds;
      } else {
        tally.silent += 1;
      }
    }
  }
  return { size, storeMin, storeMax, impostorMax, impostorNear, ...tally, mistakes };
}

// Sweeping the bar: where does the first wrong name appear, and what does buying that
// safety cost in names not given? The shipped bar sits somewhere on this curve and the
// point of the sweep is to see how far along.
if (BARS.length > 0) {
  console.log("  Sweeping the naming bar. Store fixed at the largest size asked for.\n");
  console.log("     bar   correct   WRONG   missed   wrong of named   recognised   by speech");
  const size = Math.max(...SIZES);
  for (const bar of BARS) {
    ({ identifyClusters, hdbscan, foldNoiseIntoClusters, buildProfile, longRunMembers, constants, identityCentroid, cosineSimilarity } =
      await load(bar));
    const r = measure(size);
    const named = r.correct + r.wrong;
    const recognisable = r.correct + r.missed;
    // The same two rates weighted by speech. A cluster is a cluster in the counts above,
    // so an eight-second one missed and a four-minute one missed weigh the same - which is
    // not how a transcript reads.
    const recognisableSec = r.correctSec + r.missedSec;
    console.log(
      `  ${bar.toFixed(2).padStart(6)}  ${String(r.correct).padStart(8)}  ${String(r.wrong).padStart(6)}  ` +
        `${String(r.missed).padStart(7)}  ` +
        `${(named > 0 ? ((r.wrong / named) * 100).toFixed(1) + "%" : "-").padStart(15)}  ` +
        `${(recognisable > 0 ? ((r.correct / recognisable) * 100).toFixed(0) + "%" : "-").padStart(10)}  ` +
        `${recognisableSec > 0 ? ((r.correctSec / recognisableSec) * 100).toFixed(0) + "%" : "-"}` +
        (r.mistakes.length > 0 ? `   ${r.mistakes.map((m) => `${m.said}/${m.really}`).join(", ")}` : "")
    );
  }
  process.exit(0);
}

console.log("  N = people in the store. Recurring people are always kept; the rest are strangers.\n");
console.log("   asked   store   correct   WRONG   missed   silent   wrong of named   recognised");
const runs = [];
for (const size of SIZES) {
  const r = measure(size);
  runs.push(r);
  const named = r.correct + r.wrong;
  const namedSec = r.correctSec + r.wrongSec;
  const recognisable = r.correct + r.missed;
  const store = r.storeMin === r.storeMax ? String(r.storeMin) : `${r.storeMin}-${r.storeMax}`;
  console.log(
    `  ${String(size).padStart(6)}  ${store.padStart(6)}  ${String(r.correct).padStart(8)}  ` +
      `${String(r.wrong).padStart(6)}  ${String(r.missed).padStart(7)}  ${String(r.silent).padStart(7)}  ` +
      `${(named > 0 ? ((r.wrong / named) * 100).toFixed(1) + "%" : "-").padStart(15)}  ` +
      `${recognisable > 0 ? ((r.correct / recognisable) * 100).toFixed(0) + "%" : "-"}`
  );
}

// Zero wrong names means nothing unless the strangers were actually scored. This is how
// close any of them came, which is the difference between "the bar held" and "the bar was
// never approached".
console.log("");
for (const r of runs) {
  console.log(
    `  N=${String(r.size).padEnd(4)} highest a stranger reached: ${r.impostorMax.toFixed(3)} ` +
      `(bar ${constants.IDENTIFY_COSINE_THRESHOLD}), within 0.05 of it: ${r.impostorNear}`
  );
}

const worst = runs[runs.length - 1];
if (worst.mistakes.length > 0) {
  console.log(`\nevery wrong name at N = ${worst.size}:`);
  for (const m of worst.mistakes.sort((a, b) => b.seconds - a.seconds)) {
    console.log(`  ${m.show}: called "${m.said}", really ${m.really} (${m.seconds.toFixed(0)}s)`);
  }
}
console.log(`\nclusters no annotation could score: ${worst.unscorable} (not one person, or nobody named)`);
