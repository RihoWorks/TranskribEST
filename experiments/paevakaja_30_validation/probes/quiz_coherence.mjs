// Why does a quiz show fail the coherence gate when broadcast news does not?
//
// Reference-free, because there is no annotation for Kuldvillak. Each segment is assigned
// the speaker its own transcript line got, so this looks at exactly the labels the
// extension produced - and the per-cluster coherence below should reproduce the numbers
// the worker printed. If it does not, the rest of this is measuring something else.
//
// Usage: node quiz_coherence.mjs <export-with-dump.json>
import { readFileSync } from "node:fs";
import path from "node:path";

const file = process.argv[2];
const d = JSON.parse(readFileSync(file, "utf8"));
// The panel's own export puts it under `speakers`; the converted pools in out/pools/ use
// `diarization`. Same payload, two names, and only one of them was ever tried.
const dump = d?.diagnostics?.speakers?.dump ?? d?.diagnostics?.diarization?.dump;
if (!dump) {
  console.error("no dump in this export - EXPORT_DIARIZATION_EMBEDDINGS was off");
  process.exit(1);
}

const raw = Buffer.from(dump.embeddings, "base64");
const flat = new Float32Array(raw.buffer, raw.byteOffset, dump.count * dump.dim);
const emb = (i) => flat.subarray(i * dump.dim, (i + 1) * dump.dim);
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
const unit = Array.from({ length: dump.count }, (_, i) => norm(emb(i)));

// Segment -> the speaker its transcript line was given. Turns carry the time; the lines
// carry the name the user actually saw.
//
// The two are on DIFFERENT CLOCKS: turns are capture-relative (0 at Start), lines are on
// the page's media timeline. So the offset is estimated rather than assumed - by the value
// that lands the most turns inside some line - and printed, because an alignment nobody
// checked is a good way to measure the wrong thing confidently.
const lines = d.lines.filter((l) => typeof l.startMs === "number").sort((a, b) => a.startMs - b.startMs);
const matchesAt = (offset) => {
  let hits = 0;
  for (const t of dump.turns) {
    const mid = (t.startMs + t.endMs) / 2 + offset;
    for (const l of lines) {
      if (l.startMs <= mid && mid <= l.endMs) {
        hits += 1;
        break;
      }
    }
  }
  return hits;
};
const seed = lines[0].startMs - dump.turns[0].endMs;
let offset = seed;
let bestHits = -1;
for (let candidate = seed - 20000; candidate <= seed + 20000; candidate += 250) {
  const hits = matchesAt(candidate);
  if (hits > bestHits) {
    bestHits = hits;
    offset = candidate;
  }
}
console.log(`clock offset ${(offset / 1000).toFixed(2)}s, ${bestHits}/${dump.turns.length} turns land inside a line\n`);

const owner = new Map();
for (const t of dump.turns) {
  const mid = (t.startMs + t.endMs) / 2 + offset;
  const line = lines.find((l) => l.startMs <= mid && mid <= l.endMs);
  if (line?.speaker && !owner.has(t.segmentIndex)) owner.set(t.segmentIndex, line.speaker);
}
const groups = new Map();
for (const [index, who] of owner) {
  if (!groups.has(who)) groups.set(who, []);
  groups.get(who).push(index);
}

const centroidOf = (members) => {
  const sum = new Float64Array(dump.dim);
  let w = 0;
  for (const m of members) {
    const weight = Math.max(dump.weights[m], 0.1);
    w += weight;
    for (let k = 0; k < dump.dim; k += 1) sum[k] += unit[m][k] * weight;
  }
  return norm(sum);
};
const coherenceOf = (members, c) => {
  let s = 0;
  let w = 0;
  for (const m of members) {
    const weight = Math.max(dump.weights[m], 0.1);
    s += dot(unit[m], c) * weight;
    w += weight;
  }
  return w > 0 ? s / w : 0;
};

console.log(`${path.basename(file)}  ${dump.count} segments, ${groups.size} speakers\n`);
console.log("  speaker                seconds   segs   coherence");
const centroids = new Map();
for (const [who, members] of groups) {
  const c = centroidOf(members);
  centroids.set(who, c);
  const secs = members.reduce((a, m) => a + dump.weights[m], 0);
  console.log(`  ${who.padEnd(20)} ${secs.toFixed(0).padStart(8)}s ${String(members.length).padStart(6)}   ${coherenceOf(members, c).toFixed(3)}`);
}

// How much of each cluster is nearer somebody ELSE's centroid than its own. Reference-free
// contamination: it needs no annotation, only the other speakers in the same recording.
console.log("\n  speaker              foreign segs   foreign share of speech   nearest intruder");
for (const [who, members] of groups) {
  let foreign = 0;
  let foreignSec = 0;
  const byIntruder = new Map();
  for (const m of members) {
    let best = who;
    let bestSim = dot(unit[m], centroids.get(who));
    for (const [other, c] of centroids) {
      if (other === who) continue;
      const s = dot(unit[m], c);
      if (s > bestSim) {
        bestSim = s;
        best = other;
      }
    }
    if (best !== who) {
      foreign += 1;
      foreignSec += dump.weights[m];
      byIntruder.set(best, (byIntruder.get(best) ?? 0) + dump.weights[m]);
    }
  }
  const total = members.reduce((a, m) => a + dump.weights[m], 0);
  const top = [...byIntruder.entries()].sort((a, b) => b[1] - a[1])[0];
  console.log(
    `  ${who.padEnd(20)} ${String(foreign).padStart(12)}   ${((foreignSec / total) * 100).toFixed(1).padStart(22)}%   ${top ? `${top[0]} (${top[1].toFixed(0)}s)` : "-"}`
  );
}

// How long is a CONVERSATIONAL turn here - a run of consecutive segments with the same
// speaker - not the segmentation step, which is a fixed 0.5 s and says nothing.
//
// The change-point splitter needs roughly three seconds of speech on each side of a
// boundary to see it (CHANGE_WINDOW_SECONDS 1.5, CHANGE_MIN_SIDE_WINDOWS 2). If the turns
// are shorter than that, it is structurally blind to this material, and no threshold
// anywhere downstream can recover what it missed.
const ordered = [...owner.keys()].sort((a, b) => a - b);
const runs = [];
let run = null;
for (const index of ordered) {
  const who = owner.get(index);
  if (run && run.who === who) {
    run.seconds += dump.weights[index];
  } else {
    if (run) runs.push(run);
    run = { who, seconds: dump.weights[index] };
  }
}
if (run) runs.push(run);
const runSec = runs.map((r) => r.seconds).sort((a, b) => a - b);
const pct = (p) => runSec[Math.floor((runSec.length - 1) * p)];
console.log(`\n  conversational turns: n=${runs.length}  p10=${pct(0.1).toFixed(2)}s  median=${pct(0.5).toFixed(2)}s  p90=${pct(0.9).toFixed(2)}s`);
console.log(`  turns under the ~3 s the change-splitter needs: ${((runSec.filter((s) => s < 3).length / runSec.length) * 100).toFixed(1)}%`);
console.log(`  turns under 1 s: ${((runSec.filter((s) => s < 1).length / runSec.length) * 100).toFixed(1)}%`);
