// Would it be safe to show a STORED NAME on a rolling chip, before Stop?
//
// The panel draws chips during capture but has only ever written "Kõneleja N" on them. This
// asks what would have happened if the shipped identification pass had also run on the
// rolling ids, at the moment each one had heard enough.
//
// Leave-one-show-out: the store a show is judged against is built from the OTHER shows, the
// way a stored print is built (long uninterrupted runs, seconds-weighted). So every match is
// cross-recording, which is the case the bar actually faces.
//
// The online registry is replayed from the dump under the shipped rule. These pools predate
// `onlineSpeakers`, so the labels are reconstructed rather than recorded, and `embedSec` is
// not in the dump - the trust gate here is blend + clean ratio + committed seconds.
//
// Counted per rolling id, against the annotated person who owns most of its speech:
//   correct   - the name shown is that person
//   wrong     - the name shown is somebody else, or somebody the store cannot know
//   silent    - no name was ever shown (the id stays "Kõneleja N")
//   collision - two live ids carried the same name at the same time. The one failure a
//               user cannot reason about, so it is counted on its own.
import { readFileSync, writeFileSync, mkdtempSync, readdirSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { pathToFileURL, fileURLToPath } from "node:url";
import * as esbuild from "esbuild";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, "../../..").replace(/\\/g, "/");
const SRC = `${ROOT}/src/workers/speaker`;
const VOICE = `${ROOT}/src/voice`;
const scratch = mkdtempSync(path.join(tmpdir(), "live-"));
const entry = path.join(scratch, "e.ts");
writeFileSync(entry, [
  `export { buildProfile, longRunMembers } from "${SRC}/profiles.ts";`,
  `export { identifyClusters } from "${SRC}/identity.ts";`,
  `export { hdbscan } from "${SRC}/hdbscan.ts";`,
  `export { identityCentroid, groupByIdentity } from "${VOICE}/gallery.ts";`,
  `export { cosineSimilarity, normalizeVector } from "${VOICE}/math.ts";`,
  `export * as constants from "${SRC}/constants.ts";`
].join("\n"));
const bundle = path.join(scratch, "b.mjs");
await esbuild.build({ entryPoints: [entry], bundle: true, format: "esm", outfile: bundle, logLevel: "silent" });
globalThis.self ??= { location: { href: "file:///worker.js" } };
const {
  buildProfile,
  longRunMembers,
  identifyClusters,
  hdbscan,
  identityCentroid,
  groupByIdentity,
  cosineSimilarity,
  normalizeVector,
  constants
} = await import(pathToFileURL(bundle).href);

const BAR = constants.IDENTIFY_COSINE_THRESHOLD;
const COHERENCE = constants.PROFILE_MIN_COHERENCE;
const DELTA_NEW = constants.DIART_DELTA_NEW;
const RHO = constants.DIART_RHO_UPDATE;
const MERGE_SIM = constants.DIART_MERGE_SIM;

const POOLS = process.argv[2]
  ? path.resolve(process.cwd(), process.argv[2])
  : path.resolve(HERE, "../out/pools_30_08_2026");
const GATES = [3, 6, 10, 15];
const BARS = [0.75, 0.8, 0.85];

// ---------------------------------------------------------------- material

function annotation() {
  const text = readFileSync(path.resolve(HERE, "../reference/blind_validation_30_annotation_blocks.csv"), "utf8");
  const lines = text.split(/\r?\n/).filter(Boolean);
  const head = lines[0].replace(/^﻿/, "").split(";");
  const col = (name) => head.indexOf(name);
  const [iShow, iStart, iEnd, iPerson] = ["show_id", "start_seconds", "end_seconds", "reference_person"].map(col);
  const byShow = new Map();
  for (const line of lines.slice(1)) {
    const cells = line.split(";");
    const person = (cells[iPerson] ?? "").trim();
    if (!person || person === "ignore" || person === "unknown") continue;
    const list = byShow.get(cells[iShow]) ?? [];
    list.push({ start: Number(cells[iStart]) * 1000, end: Number(cells[iEnd]) * 1000, person });
    byShow.set(cells[iShow], list);
  }
  return byShow;
}

const blocks = annotation();
const matchShow = (stem) => {
  for (const key of blocks.keys()) if (stem.includes(key) || key.includes(stem)) return key;
  const core = stem.replace(/^paevakaja-/, "").split("_")[0];
  for (const key of blocks.keys()) if (core && key.includes(core)) return key;
  return undefined;
};

const shows = [];
for (const file of readdirSync(POOLS).filter((f) => f.endsWith(".json"))) {
  const stem = file.replace(".json", "");
  const show = matchShow(stem);
  const annotated = show ? blocks.get(show) : undefined;
  if (!annotated) continue;
  if (shows.some((s) => s.show === show)) continue;

  const d = JSON.parse(readFileSync(path.join(POOLS, file), "utf8"));
  const dump = (d.diagnostics.speakers ?? d.diagnostics.diarization).dump;
  const raw = Buffer.from(dump.embeddings, "base64");
  const flat = new Float32Array(raw.buffer, raw.byteOffset, dump.count * dump.dim);
  const first = new Map();
  for (const t of dump.turns) if (!first.has(t.segmentIndex)) first.set(t.segmentIndex, t.startMs);
  const segments = Array.from({ length: dump.count }, (_, i) => ({
    embedding: flat.subarray(i * dump.dim, (i + 1) * dump.dim),
    committedSec: dump.weights?.[i] ?? 0.5,
    startMs: first.get(i) ?? i,
    blended: Boolean(dump.blended?.[i]),
    cleanRatio: dump.cleanRatios?.[i] ?? 1
  }));
  // Segments are pooled in arrival order already, but the replay depends on it.
  const order = segments.map((_, i) => i).sort((a, b) => segments[a].startMs - segments[b].startMs);
  const owner = segments.map((s) => annotated.find((r) => r.start <= s.startMs && s.startMs <= r.end)?.person);
  shows.push({ show, stem, dim: dump.dim, segments, order, owner });
}

console.log(`${shows.length} annotated shows from ${POOLS}\n`);

// One print per (show, person): what a stored voice from that recording would look like.
const prints = [];
for (const s of shows) {
  const byPerson = new Map();
  s.owner.forEach((person, i) => {
    if (!person) return;
    byPerson.set(person, [...(byPerson.get(person) ?? []), i]);
  });
  const people = [...byPerson.keys()];
  const clean = longRunMembers(
    s.segments,
    (i) => (s.owner[i] === undefined ? -1 : people.indexOf(s.owner[i])),
    constants.PROFILE_MIN_RUN_SECONDS
  );
  for (const [person, members] of byPerson) {
    const cm = members.filter((i) => clean.has(i));
    const print = buildProfile(s.segments, cm.length ? cm : members);
    if (print && print.seconds >= constants.REGISTRY_MIN_PROFILE_SECONDS) {
      prints.push({ id: `${s.show}:${person}`, show: s.show, name: person, identity: person, centroid: print.centroid, seconds: print.seconds });
    }
  }
}
const people = new Set(prints.map((p) => p.name));
const recurring = [...people].filter((n) => new Set(prints.filter((p) => p.name === n).map((p) => p.show)).size > 1);
console.log(`${prints.length} prints, ${people.size} people, ${recurring.length} of them in more than one show`);

// ---------------------------------------------------------------- the pass under test

// The scoring identifyClusters does, lifted out so the bar can be swept. Verified against
// the shipped pass below before any of the numbers are believed.
function nameFor(segments, members, identities, bar) {
  const dim = segments[0].embedding.length;
  const sum = new Float32Array(dim);
  for (const m of members) {
    const w = Math.max(segments[m].committedSec, 0.1);
    for (let d = 0; d < dim; d += 1) sum[d] += segments[m].embedding[d] * w;
  }
  const centroid = normalizeVector(sum);
  let best;
  let bestSimilarity = -Infinity;
  for (const [key, group] of identities) {
    const similarity = cosineSimilarity(centroid, identityCentroid(group));
    if (similarity > bestSimilarity) {
      bestSimilarity = similarity;
      best = key;
    }
  }
  if (best === undefined || bestSimilarity < bar) return undefined;
  // A mixed cluster may match one of the voices in it; the name would then land on
  // everybody's lines.
  const whole = buildProfile(segments, members);
  if (!whole || whole.coherence < COHERENCE) return undefined;
  return { name: best, similarity: bestSimilarity };
}

function storeFor(show) {
  return groupByIdentity(prints.filter((p) => p.show !== show).map((p) => ({ ...p })));
}

// One show, one (gate, bar): the shipped online registry and the naming gate walked
// together, in time order.
//
// They cannot be separated. Replaying the registry to the end first and then naming over
// the result would let every decision see merges that had not happened yet - two ids that
// join at minute 20 would already be one at minute 0, and the two failures worth counting,
// a name on two chips at once and a merge joining two names, could never occur.
function runLive(show, gate, bar, identities) {
  const { segments, order, dim } = show;
  const speakers = [];
  const members = new Map(); // live root id -> its segments so far, in time order
  const events = [];
  let collisions = 0;
  let contradictions = 0;
  let merges = 0;
  let mergesAfterNaming = 0;

  const open = (i) => {
    const w = Math.max(segments[i].committedSec, 0.1);
    const sum = Float32Array.from(segments[i].embedding, (x) => x * w);
    speakers.push({ sum, weight: w, centroid: normalizeVector(sum.slice()), cleanSec: 0, namedAtSec: 0 });
    members.set(speakers.length - 1, []);
    return speakers.length - 1;
  };
  const live = () => speakers.map((_, k) => k).filter((k) => speakers[k].mergedInto === undefined);

  for (const i of order) {
    const s = segments[i];
    // embedSec is not in these dumps; the rest of the shipped trust gate is applied.
    const trusted = !s.blended && s.cleanRatio >= RHO && s.committedSec > 0;
    let id;
    const known = live();
    if (known.length === 0) {
      id = trusted ? open(i) : 0;
    } else {
      let bestIndex = -1;
      let bestSimilarity = -Infinity;
      for (const k of known) {
        const similarity = cosineSimilarity(s.embedding, speakers[k].centroid);
        if (similarity > bestSimilarity) {
          bestSimilarity = similarity;
          bestIndex = k;
        }
      }
      if (!trusted) {
        id = bestIndex;
      } else if (1 - bestSimilarity > DELTA_NEW) {
        id = open(i);
      } else {
        const target = speakers[bestIndex];
        const w = Math.max(s.committedSec, 0.1);
        for (let d = 0; d < dim; d += 1) target.sum[d] += s.embedding[d] * w;
        target.weight += w;
        target.centroid = normalizeVector(target.sum.slice());
        id = bestIndex;
        // Fold the nearest live neighbour in, keeping the older id.
        let nearest = -1;
        let nearestSimilarity = -Infinity;
        for (const k of live()) {
          if (k === bestIndex) continue;
          const similarity = cosineSimilarity(target.centroid, speakers[k].centroid);
          if (similarity > nearestSimilarity) {
            nearestSimilarity = similarity;
            nearest = k;
          }
        }
        if (nearest >= 0 && nearestSimilarity >= MERGE_SIM) {
          merges += 1;
          if (speakers[bestIndex].name || speakers[nearest].name) mergesAfterNaming += 1;
          const kept = Math.min(bestIndex, nearest);
          const merged = Math.max(bestIndex, nearest);
          const into = speakers[kept];
          const from = speakers[merged];
          for (let d = 0; d < dim; d += 1) into.sum[d] += from.sum[d];
          into.weight += from.weight;
          into.centroid = normalizeVector(into.sum.slice());
          into.cleanSec += from.cleanSec;
          if (from.name && !into.name) {
            into.name = from.name;
          } else if (from.name && into.name && from.name !== into.name) {
            // One voice cannot be two people, so neither name survives - and a name that was
            // on a chip a moment ago has just come off it.
            contradictions += 1;
            events.push({ kind: "contradiction", a: into.name, b: from.name, atMs: s.startMs });
            into.name = undefined;
          } else if (into.name && !from.name) {
            // The surviving chip keeps its name; the other one was never named.
          }
          members.set(kept, [...members.get(kept), ...members.get(merged)].sort((a, b) => a - b));
          members.delete(merged);
          from.mergedInto = kept;
          id = kept;
        }
      }
    }

    const speaker = speakers[id];
    if (!speaker) continue; // untrusted evidence before any id exists
    members.get(id).push(i);
    if (trusted) speaker.cleanSec += s.committedSec;
    if (speaker.name !== undefined || speaker.cleanSec - speaker.namedAtSec < gate) continue;
    speaker.namedAtSec = speaker.cleanSec;
    const hit = nameFor(segments, members.get(id), identities, bar);
    if (!hit) continue;
    // The one failure a user cannot reason about: the same person on two chips at once.
    const clash = live().some((k) => k !== id && speakers[k].name === hit.name);
    if (clash) {
      collisions += 1;
      events.push({ kind: "collision", name: hit.name, atMs: s.startMs });
    }
    speaker.name = hit.name;
    speaker.namedAtMs = s.startMs;
    speaker.similarity = hit.similarity;
  }


  // Truth per surviving id: the annotated person who owns most of its speech.
  const out = {
    correct: 0,
    wrong: 0,
    silent: 0,
    collisions,
    contradictions,
    merges,
    mergesAfterNaming,
    seconds: { correct: 0, wrong: 0, silent: 0 },
    wrongList: [],
    latency: [],
    named: []
  };
  for (const [root, list] of members) {
    const byPerson = new Map();
    let total = 0;
    for (const i of list) {
      total += segments[i].committedSec;
      const person = show.owner[i];
      if (person) byPerson.set(person, (byPerson.get(person) ?? 0) + segments[i].committedSec);
    }
    let truth;
    let bestSeconds = 0;
    for (const [person, seconds] of byPerson) if (seconds > bestSeconds) [truth, bestSeconds] = [person, seconds];
    const st = speakers[root];
    // An id worth judging: something a chip would actually have been drawn for.
    if (total < 1) continue;
    if (!st?.name) {
      out.silent += 1;
      out.seconds.silent += total;
      continue;
    }
    out.named.push({ root, name: st.name, members: list, truth });
    if (st.name === truth) {
      out.correct += 1;
      out.seconds.correct += total;
      // How long the person had been speaking on this chip before their name appeared.
      out.latency.push((st.namedAtMs - segments[list[0]].startMs) / 1000);
    } else {
      out.wrong += 1;
      out.seconds.wrong += total;
      out.wrongList.push({ shown: st.name, truth: truth ?? "(not annotated)", seconds: total, similarity: st.similarity, inStore: identities.has(st.name) });
    }
  }
  out.events = events;
  return out;
}

// What the FINAL pass names on the same show against the same store - the labels the user
// sees today, and the thing a live name has to be no worse than.
function runFinal(show, identities) {
  const { segments } = show;
  const labels = hdbscan(
    segments.map((s) => s.embedding),
    constants.HDBSCAN_MIN_CLUSTER_SIZE,
    constants.HDBSCAN_MIN_SAMPLES
  );
  const groupOf = labels.labels.map((l) => (l < 0 ? 0 : l));
  const out = { correct: 0, wrong: 0, silent: 0, wrongList: [], groupOf, nameOfGroup: new Map() };
  for (const group of [...new Set(groupOf)]) {
    const list = [];
    for (let i = 0; i < groupOf.length; i += 1) if (groupOf[i] === group) list.push(i);
    const byPerson = new Map();
    let total = 0;
    for (const i of list) {
      total += segments[i].committedSec;
      const person = show.owner[i];
      if (person) byPerson.set(person, (byPerson.get(person) ?? 0) + segments[i].committedSec);
    }
    let truth;
    let bestSeconds = 0;
    for (const [person, seconds] of byPerson) if (seconds > bestSeconds) [truth, bestSeconds] = [person, seconds];
    if (total < 1) continue;
    const hit = nameFor(segments, list, identities, BAR);
    out.nameOfGroup.set(group, hit?.name);
    if (!hit) out.silent += 1;
    else if (hit.name === truth) out.correct += 1;
    else {
      out.wrong += 1;
      out.wrongList.push({ shown: hit.name, truth: truth ?? "(not annotated)", seconds: total, similarity: hit.similarity });
    }
  }
  return out;
}

// ---------------------------------------------------------------- fidelity

// Before any of this is believed: does the lifted scorer agree with the shipped pass?
{
  const show = shows[0];
  const identities = storeFor(show.show);
  const known = [...identities.values()].flat();
  const labels = hdbscan(
    show.segments.map((s) => s.embedding),
    constants.HDBSCAN_MIN_CLUSTER_SIZE,
    constants.HDBSCAN_MIN_SAMPLES
  );
  const groupOf = labels.labels.map((l) => (l < 0 ? 0 : l));
  const groups = [...new Set(groupOf)].sort((a, b) => a - b);
  const warn = console.warn;
  console.warn = () => {};
  const shipped = identifyClusters(show.segments, groupOf, groups, show.segments.map((s) => s.startMs), { known });
  console.warn = warn;
  let agree = 0;
  for (const group of groups) {
    const list = [];
    for (let i = 0; i < groupOf.length; i += 1) if (groupOf[i] === group) list.push(i);
    const mine = nameFor(show.segments, list, identities, BAR)?.name;
    if ((shipped.matches.get(group)?.name ?? undefined) === mine) agree += 1;
  }
  console.log(`fidelity: the lifted scorer agrees with identifyClusters on ${agree}/${groups.length} clusters of ${show.show}\n`);
}

// ---------------------------------------------------------------- sweep

const prepared = shows.map((show) => ({ show, identities: storeFor(show.show) }));

console.log("rolling names, leave-one-show-out, summed over shows");
console.log("gate  bar    named  correct  wrong  silent  collisions  contradictions   speech under a wrong name");
for (const gate of GATES) {
  for (const bar of BARS) {
    const total = { correct: 0, wrong: 0, silent: 0, collisions: 0, contradictions: 0, wrongSec: 0, allSec: 0 };
    for (const { show, identities } of prepared) {
      const r = runLive(show, gate, bar, identities);
      total.correct += r.correct;
      total.wrong += r.wrong;
      total.silent += r.silent;
      total.collisions += r.collisions;
      total.contradictions += r.contradictions;
      total.wrongSec += r.seconds.wrong;
      total.correctSec = (total.correctSec ?? 0) + r.seconds.correct;
      total.allSec += r.seconds.correct + r.seconds.wrong + r.seconds.silent;
    }
    const named = total.correct + total.wrong;
    console.log(
      `${String(gate).padStart(4)}  ${bar.toFixed(2)}   ${String(named).padStart(4)}   ${String(total.correct).padStart(6)}  ` +
        `${String(total.wrong).padStart(5)}  ${String(total.silent).padStart(6)}  ${String(total.collisions).padStart(10)}  ` +
        `${String(total.contradictions).padStart(14)}   ${((100 * total.wrongSec) / Math.max(1, total.allSec)).toFixed(1)}%` +
        `   under a correct one ${((100 * total.correctSec) / Math.max(1, total.allSec)).toFixed(1)}%`
    );
  }
}

// ---------------------------------------------------------------- detail

const DETAIL_GATE = Number(process.env.GATE ?? 10);
const DETAIL_BAR = Number(process.env.BAR ?? BAR);
console.log(`\nper show at gate ${DETAIL_GATE}s, bar ${DETAIL_BAR}, against the final pass on the same store`);
console.log("show                                  rolling: corr wrong silent   final: corr wrong silent");
const wrongAll = [];
const finalWrong = [];
const latency = [];
const duplicates = [];
const afterStop = { agrees: 0, differs: 0, silent: 0, differsList: [] };
const mergeTotals = { merges: 0, after: 0 };
for (const { show, identities } of prepared) {
  const live = runLive(show, DETAIL_GATE, DETAIL_BAR, identities);
  const fin = runFinal(show, identities);
  wrongAll.push(...live.wrongList.map((w) => ({ ...w, show: show.show })));
  finalWrong.push(...fin.wrongList.map((w) => ({ ...w, show: show.show })));
  latency.push(...live.latency);
  mergeTotals.merges += live.merges; mergeTotals.after += live.mergesAfterNaming;
  // Two chips carrying one name, whether or not they were named in the same breath.
  const byName = new Map();
  for (const n of live.named) byName.set(n.name, (byName.get(n.name) ?? 0) + 1);
  for (const [name, count] of byName) if (count > 1) duplicates.push({ show: show.show, name, count });
  // What Stop does to a name already on screen: keep it, replace it, or take it away.
  for (const n of live.named) {
    const weight = new Map();
    for (const i of n.members) weight.set(fin.groupOf[i], (weight.get(fin.groupOf[i]) ?? 0) + show.segments[i].committedSec);
    let group;
    let best = 0;
    for (const [g, w] of weight) if (w > best) [group, best] = [g, w];
    const after = fin.nameOfGroup.get(group);
    if (after === n.name) afterStop.agrees += 1;
    else if (after === undefined) afterStop.silent += 1;
    else {
      afterStop.differs += 1;
      afterStop.differsList.push({ show: show.show, rolling: n.name, final: after, truth: n.truth });
    }
  }
  console.log(
    `${show.show.slice(0, 36).padEnd(38)}${String(live.correct).padStart(7)}${String(live.wrong).padStart(6)}` +
      `${String(live.silent).padStart(7)}     ${String(fin.correct).padStart(7)}${String(fin.wrong).padStart(6)}${String(fin.silent).padStart(7)}`
  );
}
const median = (a) => (a.length ? [...a].sort((x, y) => x - y)[Math.floor(a.length / 2)] : NaN);
const q = (a, p) => (a.length ? [...a].sort((x, y) => x - y)[Math.min(a.length - 1, Math.floor(p * a.length))] : NaN);
console.log(
  `\na correct name appears ${median(latency).toFixed(0)}s after that chip's first word ` +
    `(median of ${latency.length}; p25 ${q(latency, 0.25).toFixed(0)}s, p75 ${q(latency, 0.75).toFixed(0)}s, max ${q(latency, 1).toFixed(0)}s)`
);
console.log(
  `merges during capture: ${mergeTotals.merges}, of which ${mergeTotals.after} joined an id that already carried a name`
);
console.log(
  `two rolling chips carrying one name: ${duplicates.length}` +
    (duplicates.length ? ` - ${duplicates.map((d) => `${d.name} x${d.count} in ${d.show}`).join(", ")}` : "")
);
console.log(
  `what Stop does to a name already shown: keeps ${afterStop.agrees}, removes ${afterStop.silent}, replaces ${afterStop.differs}`
);
for (const d of afterStop.differsList) {
  console.log(`  ${d.show.slice(0, 26).padEnd(28)} rolling ${d.rolling.padEnd(20)} -> final ${d.final.padEnd(20)} truth ${d.truth}`);
}

console.log(`\nevery wrong rolling name (${wrongAll.length}):`);
for (const w of wrongAll.sort((a, b) => b.seconds - a.seconds)) {
  console.log(
    `  ${w.show.slice(0, 26).padEnd(28)} shown ${w.shown.padEnd(22)} truth ${String(w.truth).padEnd(22)} ` +
      `${w.seconds.toFixed(0).padStart(4)}s  cos ${w.similarity?.toFixed(3)}${w.inStore ? "" : "  (not in store)"}`
  );
}
console.log(`\nevery wrong final name (${finalWrong.length}):`);
for (const w of finalWrong.sort((a, b) => b.seconds - a.seconds)) {
  console.log(
    `  ${w.show.slice(0, 26).padEnd(28)} shown ${w.shown.padEnd(22)} truth ${String(w.truth).padEnd(22)} ` +
      `${w.seconds.toFixed(0).padStart(4)}s  cos ${w.similarity?.toFixed(3)}`
  );
}
