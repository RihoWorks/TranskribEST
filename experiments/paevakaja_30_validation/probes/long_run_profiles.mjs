// Would building a voice print only from LONG runs of speech make it cleaner?
//
// The idea: a 0.4 s emission in the middle of rapid turn-taking is half somebody else's,
// and it goes into the centroid with the same standing as a four-second answer. Labelling
// still needs it; the stored profile does not. So sweep a minimum run length and watch
// three things - does coherence rise past the gate, does contamination fall, and is there
// enough speech left to build a profile from at all.
//
// "Foreign" is reference-free: a segment nearer another speaker's centroid than its own.
// The speaker of a segment is the one its transcript line was given, which is the same
// labelling the user saw.
//
// Usage: node long_run_profiles.mjs <export-or-pool.json> [...]
import { readFileSync } from "node:fs";
import path from "node:path";

const THRESHOLDS = [0, 0.75, 1, 1.5, 2, 3];
const GATE = 0.75;
const MIN_PROFILE_SECONDS = 6;

const dot = (a, b) => {
  let s = 0;
  for (let i = 0; i < a.length; i += 1) s += a[i] * b[i];
  return s;
};
const norm = (v) => {
  const n = Math.sqrt(dot(v, v)) || 1;
  const out = new Float64Array(v.length);
  for (let i = 0; i < v.length; i += 1) out[i] = v[i] / n;
  return out;
};

function load(file) {
  const d = JSON.parse(readFileSync(file, "utf8"));
  const dump = d?.diagnostics?.speakers?.dump ?? d?.diagnostics?.diarization?.dump;
  if (!dump) return null;
  const raw = Buffer.from(dump.embeddings, "base64");
  const flat = new Float32Array(raw.buffer, raw.byteOffset, dump.count * dump.dim);
  const unit = Array.from({ length: dump.count }, (_, i) => norm(flat.subarray(i * dump.dim, (i + 1) * dump.dim)));

  const lines = d.lines.filter((l) => typeof l.startMs === "number").sort((a, b) => a.startMs - b.startMs);
  const hitsAt = (offset) => {
    let hits = 0;
    for (const t of dump.turns) {
      const mid = (t.startMs + t.endMs) / 2 + offset;
      for (const l of lines) if (l.startMs <= mid && mid <= l.endMs) { hits += 1; break; }
    }
    return hits;
  };
  const seed = lines[0].startMs - dump.turns[0].endMs;
  let offset = seed;
  let best = -1;
  for (let c = seed - 20000; c <= seed + 20000; c += 250) {
    const h = hitsAt(c);
    if (h > best) { best = h; offset = c; }
  }
  const owner = new Map();
  for (const t of dump.turns) {
    const mid = (t.startMs + t.endMs) / 2 + offset;
    const line = lines.find((l) => l.startMs <= mid && mid <= l.endMs);
    if (line?.speaker && !owner.has(t.segmentIndex)) owner.set(t.segmentIndex, line.speaker);
  }
  return { dump, unit, owner };
}

// Consecutive segments with the same speaker, and how much speech each such run holds.
function runLengths(owner, weights) {
  const ordered = [...owner.keys()].sort((a, b) => a - b);
  const runOf = new Map();
  let current = [];
  let who = null;
  const close = () => {
    if (!current.length) return;
    const seconds = current.reduce((a, i) => a + weights[i], 0);
    for (const i of current) runOf.set(i, seconds);
    current = [];
  };
  for (const index of ordered) {
    const speaker = owner.get(index);
    if (speaker !== who) { close(); who = speaker; }
    current.push(index);
  }
  close();
  return runOf;
}

const rows = [];
for (const file of process.argv.slice(2)) {
  const loaded = load(file);
  if (!loaded) { console.error(`skip ${path.basename(file)} - no dump`); continue; }
  const { dump, unit, owner } = loaded;
  const runOf = runLengths(owner, dump.weights);
  const groups = new Map();
  for (const [index, who] of owner) {
    if (!groups.has(who)) groups.set(who, []);
    groups.get(who).push(index);
  }

  const centroidOf = (members) => {
    const sum = new Float64Array(dump.dim);
    for (const m of members) {
      const w = Math.max(dump.weights[m], 0.1);
      for (let k = 0; k < dump.dim; k += 1) sum[k] += unit[m][k] * w;
    }
    return norm(sum);
  };
  const fullCentroids = new Map([...groups].map(([who, m]) => [who, centroidOf(m)]));

  for (const minRun of THRESHOLDS) {
    const kept = new Map();
    for (const [who, members] of groups) {
      const k = members.filter((i) => (runOf.get(i) ?? 0) >= minRun);
      if (k.length >= 2) kept.set(who, k);
    }
    const centroids = new Map([...kept].map(([who, m]) => [who, centroidOf(m)]));
    for (const [who, members] of kept) {
      const c = centroids.get(who);
      let sim = 0;
      let weight = 0;
      let foreignSec = 0;
      let seconds = 0;
      for (const m of members) {
        const w = Math.max(dump.weights[m], 0.1);
        sim += dot(unit[m], c) * w;
        weight += w;
        seconds += dump.weights[m];
        let bestSim = dot(unit[m], c);
        let bestWho = who;
        for (const [other, oc] of centroids) {
          if (other === who) continue;
          const s = dot(unit[m], oc);
          if (s > bestSim) { bestSim = s; bestWho = other; }
        }
        if (bestWho !== who) foreignSec += dump.weights[m];
      }
      rows.push({
        pool: path.basename(file),
        quiz: /kuldvillak|0929|0914/i.test(file),
        who,
        minRun,
        coherence: sim / weight,
        foreign: foreignSec / seconds,
        seconds,
        drift: dot(c, fullCentroids.get(who))
      });
    }
  }
}

const median = (xs) => (xs.length ? [...xs].sort((a, b) => a - b)[Math.floor((xs.length - 1) / 2)] : NaN);

for (const scope of ["news", "quiz"]) {
  const subset = rows.filter((r) => (scope === "quiz") === r.quiz);
  if (!subset.length) continue;
  console.log(`\n=== ${scope === "quiz" ? "Kuldvillak (quiz)" : "Paevakaja (broadcast news)"}`);
  console.log("  min run   speakers   median coh   pass 0.75   median foreign   median kept   centroid drift");
  for (const minRun of THRESHOLDS) {
    const at = subset.filter((r) => r.minRun === minRun);
    if (!at.length) continue;
    const enough = at.filter((r) => r.seconds >= MIN_PROFILE_SECONDS);
    const pass = at.filter((r) => r.coherence >= GATE && r.seconds >= MIN_PROFILE_SECONDS);
    console.log(
      `  ${minRun.toFixed(2)}s ${String(at.length).padStart(10)} ${median(at.map((r) => r.coherence)).toFixed(3).padStart(12)}` +
        ` ${((pass.length / at.length) * 100).toFixed(0).padStart(10)}% ${(median(at.map((r) => r.foreign)) * 100).toFixed(1).padStart(15)}%` +
        ` ${median(at.map((r) => r.seconds)).toFixed(0).padStart(12)}s ${median(at.map((r) => r.drift)).toFixed(4).padStart(15)}` +
        `   (${enough.length}/${at.length} still over ${MIN_PROFILE_SECONDS}s)`
    );
  }
}
