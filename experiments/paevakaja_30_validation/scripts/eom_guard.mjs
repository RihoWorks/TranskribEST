// Should excess-of-mass be allowed to swallow two substantial children?
//
// On a 79-minute Algorütm capture HDBSCAN found both hosts as clean sibling clusters -
// 14.2 min of one, 2.3 min of the other, nothing mixed - and EOM selected their parent
// instead, because the parent was more stable than the two children together. The smaller
// host disappeared into the larger. The online registry had kept them apart all along
// (centroid cosine 0.589, 19 cannot-link pairs between them).
//
// The guard: when a cluster's children include at least two that each hold `minutes` of
// speech, keep the children rather than the parent. The `similar` form adds one more
// condition - at least one pair of those children must also have centroids below
// SAME_VOICE, so that one person heard in two acoustic conditions (studio and phone) is not
// split just because both halves are large.
//
// Every other step is the shipped Stop path: HDBSCAN's tree, the noise gate and solo rescue,
// blend demotion and the fold. Each variant is written as export-shaped files and scored by
// evaluate_der.py, the same scorer behind every DER figure in docs/TUNING.md. The scoring is
// on diarization turns rather than on ASR lines, so the absolute numbers differ from the
// published ones; the comparison between rows is what this is for.
//
//   node eom_guard.mjs            emit, then score each variant
import { readdirSync, readFileSync, writeFileSync, mkdtempSync, mkdirSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath, pathToFileURL } from "node:url";
import * as esbuild from "esbuild";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, "../../..").replace(/\\/g, "/");
const SRC = `${ROOT}/src/workers/speaker`;
const POOLS = path.resolve(HERE, "../out/pools_30_08_2026");
const REFCSV = path.resolve(HERE, "../out/reference_30.csv");
const OUT = path.resolve(HERE, "../out/eom_guard");

// hdbscan.ts keeps its phases private; a copy exposes them for this measurement only, so
// the tree is built once per pool and every selection rule reads the same one.
const scratch = mkdtempSync(path.join(tmpdir(), "eomg-"));
writeFileSync(
  path.join(scratch, "hd.ts"),
  readFileSync(`${SRC}/hdbscan.ts`, "utf8") + "\nexport { coreDistances, mutualReachabilityMst, singleLinkage, condense, extract };\n"
);
writeFileSync(path.join(scratch, "e.ts"), [
  `export * from "./hd.ts";`,
  `export { demoteBlendsAndFold } from "${SRC}/pool-clustering.ts";`,
  `export { buildProfile } from "${SRC}/profiles.ts";`,
  `export * as constants from "${SRC}/constants.ts";`
].join("\n"));
await esbuild.build({ entryPoints: [path.join(scratch, "e.ts")], bundle: true, format: "esm", outfile: path.join(scratch, "b.mjs"), logLevel: "silent" });
globalThis.self ??= { location: { href: "file:///w.js" } };
const H = await import(pathToFileURL(path.join(scratch, "b.mjs")).href);
const C = H.constants;

// The same bar that decides two online ids are one voice, and that a named cluster is one
// voice. Children closer than this are treated as one person in two conditions.
const SAME_VOICE = C.DIART_MERGE_SIM;

const VARIANTS = [
  { name: "eom", guard: undefined },
  // 30 s: a four-minute interview's reporter is under a minute and is still a person.
  { name: "size05", guard: { minutes: 0.5, similar: false } },
  { name: "size05_sim", guard: { minutes: 0.5, similar: true } },
  { name: "size1", guard: { minutes: 1, similar: false } },
  { name: "size1_sim", guard: { minutes: 1, similar: true } },
  { name: "size2", guard: { minutes: 2, similar: false } },
  { name: "size2_sim", guard: { minutes: 2, similar: true } }
];

function select(rows, n, seg, guard) {
  const parent = new Map();
  const birth = new Map();
  const childrenOf = new Map();
  for (const r of rows) {
    if (r.child >= n) {
      parent.set(r.child, r.parent);
      birth.set(r.child, r.lambda);
      childrenOf.set(r.parent, [...(childrenOf.get(r.parent) ?? []), r.child]);
    }
  }
  const root = Math.min(...rows.map((r) => r.parent));
  birth.set(root, 0);
  const fellFrom = new Int32Array(n).fill(-1);
  for (const r of rows) if (r.child < n) fellFrom[r.child] = r.parent;
  const ancestors = (c) => {
    const out = [];
    for (let x = c; x !== undefined; x = parent.get(x)) out.push(x);
    return out;
  };
  const pointsIn = new Map();
  for (let i = 0; i < n; i += 1) {
    if (fellFrom[i] < 0) continue;
    for (const c of ancestors(fellFrom[i])) {
      const list = pointsIn.get(c);
      if (list) list.push(i);
      else pointsIn.set(c, [i]);
    }
  }
  // Stability exactly as extract() computes it.
  const stability = new Map();
  for (const r of rows) {
    if (r.child < n) stability.set(r.parent, (stability.get(r.parent) ?? 0) + (r.lambda - (birth.get(r.parent) ?? 0)));
  }
  for (const [p, kids] of childrenOf) {
    let extra = 0;
    for (const k of kids) extra += (pointsIn.get(k)?.length ?? 0) * ((birth.get(k) ?? 0) - (birth.get(p) ?? 0));
    stability.set(p, (stability.get(p) ?? 0) + extra);
  }
  const minutes = (pts) => pts.reduce((s, i) => s + seg[i].committedSec, 0) / 60;
  const centroid = (pts) => H.buildProfile(seg, pts).centroid;
  const cosine = (a, b) => a.reduce((s, v, k) => s + v * b[k], 0);

  let fired = 0;
  const ordered = [...parent.keys()].sort((a, b) => b - a);
  const selected = new Set();
  const propagated = new Map();
  for (const c of ordered) {
    const kids = childrenOf.get(c) ?? [];
    const childTotal = kids.reduce((s, k) => s + (propagated.get(k) ?? 0), 0);
    const own = stability.get(c) ?? 0;
    let keepKids = false;
    if (guard && kids.length >= 2 && own > childTotal) {
      const big = kids.filter((k) => minutes(pointsIn.get(k) ?? []) >= guard.minutes);
      if (big.length >= 2) {
        if (!guard.similar) keepKids = true;
        else {
          const cents = big.map((k) => centroid(pointsIn.get(k)));
          outer: for (let a = 0; a < cents.length; a += 1) {
            for (let b = a + 1; b < cents.length; b += 1) {
              if (cosine(cents[a], cents[b]) < SAME_VOICE) { keepKids = true; break outer; }
            }
          }
        }
      }
    }
    if (keepKids) fired += 1;
    if (kids.length === 0 || (own > childTotal && !keepKids)) {
      selected.add(c);
      const stack = [...kids];
      while (stack.length) {
        const x = stack.pop();
        selected.delete(x);
        stack.push(...(childrenOf.get(x) ?? []));
      }
      propagated.set(c, own);
    } else {
      // A kept split carries the parent's stability upward, so an ancestor does not win
      // it back by comparing itself against children that now look weak.
      propagated.set(c, keepKids ? Math.max(own, childTotal) : childTotal);
    }
  }
  const labels = new Array(n).fill(-1);
  const index = new Map([...selected].sort((a, b) => a - b).map((c, i) => [c, i]));
  for (let i = 0; i < n; i += 1) {
    if (fellFrom[i] < 0) continue;
    for (const c of ancestors(fellFrom[i])) {
      if (selected.has(c)) { labels[i] = index.get(c); break; }
    }
  }
  return { labels, fired };
}

function loadPool(file) {
  const d = JSON.parse(readFileSync(file, "utf8"));
  const dump = d.diagnostics.speakers.dump;
  const raw = Buffer.from(dump.embeddings, "base64");
  const flat = new Float32Array(raw.buffer, raw.byteOffset, dump.count * dump.dim);
  const n = dump.count;
  const seg = Array.from({ length: n }, (_, i) => ({
    embedding: flat.subarray(i * dump.dim, (i + 1) * dump.dim),
    committedSec: dump.weights?.[i] ?? 0.5,
    blended: Boolean(dump.blended?.[i])
  }));
  const vectors = seg.map((s) => s.embedding);
  const core = H.coreDistances(vectors, C.HDBSCAN_MIN_SAMPLES);
  const rows = H.condense(H.singleLinkage(H.mutualReachabilityMst(vectors, core), n), n, C.HDBSCAN_MIN_CLUSTER_SIZE);
  return { dump, n, seg, vectors, rows };
}

// One export, every variant: how many clusters and whether the guard fired. The check that
// the harness does what it says - it has to fire on the capture that motivated it.
//   node eom_guard.mjs --pool <export.json>
if (process.argv[2] === "--pool") {
  const { n, seg, rows } = loadPool(path.resolve(process.argv[3]));
  const describe = (labels) => {
    const ids = [...new Set(labels.filter((l) => l >= 0))].sort((a, b) => a - b);
    const members = ids.map((c) => labels.map((l, i) => (l === c ? i : -1)).filter((i) => i >= 0));
    const profiles = members.map((m) => H.buildProfile(seg, m));
    const sizes = profiles.map((p, k) => `c${ids[k]} ${(p.seconds / 60).toFixed(1)} min coh ${p.coherence.toFixed(2)}`).join(" | ");
    const pairs = [];
    for (let a = 0; a < ids.length; a += 1) {
      for (let b = a + 1; b < ids.length; b += 1) {
        pairs.push(`c${ids[a]}-c${ids[b]} ${profiles[a].centroid.reduce((s, v, k) => s + v * profiles[b].centroid[k], 0).toFixed(3)}`);
      }
    }
    return `${sizes}\n               cosines: ${pairs.join("  ")}`;
  };
  for (const v of VARIANTS) {
    const chosen = v.guard ? select(rows, n, seg, v.guard) : { labels: H.extract(rows, n).labels, fired: 0 };
    console.log(`${v.name.padEnd(12)} clusters ${new Set(chosen.labels.filter((l) => l >= 0)).size}  guard fired ${chosen.fired}`);
    if (v.name === "eom" || v.name === "size1_sim") console.log(`               ${describe(chosen.labels)}`);
  }
  process.exit(0);
}

for (const v of VARIANTS) mkdirSync(path.join(OUT, v.name), { recursive: true });
const summary = new Map(VARIANTS.map((v) => [v.name, { clusters: 0, pools: 0, fired: 0, changed: 0 }]));
const files = readdirSync(POOLS).filter((f) => f.endsWith(".json"));
for (const file of files) {
  const d = JSON.parse(readFileSync(path.join(POOLS, file), "utf8"));
  const dump = d.diagnostics.speakers.dump;
  const raw = Buffer.from(dump.embeddings, "base64");
  const flat = new Float32Array(raw.buffer, raw.byteOffset, dump.count * dump.dim);
  const n = dump.count;
  const seg = Array.from({ length: n }, (_, i) => ({
    embedding: flat.subarray(i * dump.dim, (i + 1) * dump.dim),
    committedSec: dump.weights?.[i] ?? 0.5,
    blended: Boolean(dump.blended?.[i])
  }));
  const vectors = seg.map((s) => s.embedding);
  const core = H.coreDistances(vectors, C.HDBSCAN_MIN_SAMPLES);
  const rows = H.condense(H.singleLinkage(H.mutualReachabilityMst(vectors, core), n), n, C.HDBSCAN_MIN_CLUSTER_SIZE);
  const shipped = H.extract(rows, n).labels;

  let baseline;
  for (const v of VARIANTS) {
    const chosen = v.guard ? select(rows, n, seg, v.guard) : { labels: shipped, fired: 0 };
    const labels = chosen.labels;
    const noise = labels.filter((l) => l < 0).length;
    const clusterCount = new Set(labels.filter((l) => l >= 0)).size;
    // The shipped noise gate: too much left unplaced and the whole pool is one voice.
    let soloRescue = false;
    if (clusterCount > 0 && noise / n > C.HDBSCAN_MAX_NOISE_FRACTION) {
      const whole = H.buildProfile(seg, seg.map((_, i) => i));
      soloRescue = whole !== undefined && whole.coherence >= C.PROFILE_MIN_COHERENCE;
    }
    const final = H.demoteBlendsAndFold({
      labels: soloRescue ? new Array(n).fill(0) : [...labels],
      vectors,
      committedSec: seg.map((s) => s.committedSec),
      blended: seg.map((s) => s.blended),
      noiseCount: noise,
      soloRescue
    }).labels;
    if (!v.guard) baseline = final;
    const s = summary.get(v.name);
    s.clusters += new Set(final.filter((l) => l >= 0)).size;
    s.pools += 1;
    s.fired += chosen.fired;
    if (baseline && final.some((l, i) => l !== baseline[i])) s.changed += 1;
    const lines = [];
    for (const t of dump.turns) {
      const label = final[t.segmentIndex];
      if (label === undefined || label < 0) continue;
      lines.push({ startMs: t.startMs, endMs: t.endMs, speakerId: `c${label}` });
    }
    writeFileSync(path.join(OUT, v.name, file), JSON.stringify({ lines }));
  }
  process.stdout.write(".");
}
console.log(`\n${files.length} pools emitted to ${OUT}\n`);

// Score each variant with the project's DER scorer.
const python = process.platform === "win32" ? "python" : "python3";
console.log("variant      clusters  guard fired  pools changed   DER (overall line from evaluate_der.py)");
for (const v of VARIANTS) {
  const r = spawnSync(python, [path.join(HERE, "evaluate_der.py"), "--exports-dir", path.join(OUT, v.name), "--ref", REFCSV, "--collar", "0.25"], { encoding: "utf8" });
  const text = `${r.stdout}\n${r.stderr}`;
  writeFileSync(path.join(OUT, `${v.name}.der.txt`), text);
  const overall = text.split(/\r?\n/).filter((l) => /DER|overall|total/i.test(l)).slice(-3).join(" | ");
  const s = summary.get(v.name);
  console.log(
    `${v.name.padEnd(12)}${String(s.clusters).padStart(9)}${String(s.fired).padStart(13)}${String(s.changed).padStart(15)}   ${overall}`
  );
}

// Per episode: every show whose DER moved under a guard, against the shipped EOM.
const perEpisode = (name) => {
  const map = new Map();
  for (const line of readFileSync(path.join(OUT, `${name}.der.txt`), "utf8").split(/\r?\n/)) {
    const m = line.match(/^(\S+)\s+([\d.]+)%\s+([\d.]+)%\s+([\d.]+)%\s+([\d.]+)%\s+(\d+)/);
    if (m && m[1] !== "TOTAL") map.set(m[1], { der: +m[2], conf: +m[5] });
  }
  return map;
};
const base = perEpisode("eom");
for (const v of VARIANTS.filter((x) => x.guard)) {
  const cur = perEpisode(v.name);
  const moved = [...cur].filter(([show, r]) => Math.abs(r.der - (base.get(show)?.der ?? r.der)) >= 0.05);
  console.log(`\n${v.name}: ${moved.length} episode(s) moved`);
  for (const [show, r] of moved) {
    const b = base.get(show);
    console.log(`  ${show.slice(0, 44).padEnd(46)} DER ${b.der.toFixed(1)}% -> ${r.der.toFixed(1)}%   CONF ${b.conf.toFixed(1)}% -> ${r.conf.toFixed(1)}%`);
  }
}
