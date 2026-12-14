// Would cannot-link tell the split guard anything similarity does not?
//
// The guard keeps two children apart when both carry speech and their centroids differ.
// Cannot-link - two local speakers active in the same pyannote frame - is independent
// evidence that two segments are different people, and the Stop pass never reads it. The
// question is whether it separates the cases the guard must decide: at every node where
// excess-of-mass would absorb two children of at least 30 s each, count the cannot-link
// pairs between them and compare with who the children really are.
//
// Truth: the hand annotation on the thirty Päevakaja pools; the online ids on the Algorütm
// capture, where the user confirmed they were right; and "one person" on the solo lecture,
// which is the case a noisy overlap detector would get wrong.
//
//   node cannot_link_signal.mjs [algorytm-export.json]
import { readdirSync, readFileSync, writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import * as esbuild from "esbuild";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, "../../..").replace(/\\/g, "/");
const SRC = `${ROOT}/src/workers/speaker`;
const scratch = mkdtempSync(path.join(tmpdir(), "cls-"));
writeFileSync(
  path.join(scratch, "hd.ts"),
  readFileSync(`${SRC}/hdbscan.ts`, "utf8") + "\nexport { coreDistances, mutualReachabilityMst, singleLinkage, condense };\n"
);
writeFileSync(path.join(scratch, "e.ts"), [
  `export * from "./hd.ts";`,
  `export { buildProfile } from "${SRC}/profiles.ts";`,
  `export * as constants from "${SRC}/constants.ts";`
].join("\n"));
await esbuild.build({ entryPoints: [path.join(scratch, "e.ts")], bundle: true, format: "esm", outfile: path.join(scratch, "b.mjs"), logLevel: "silent" });
globalThis.self ??= { location: { href: "file:///w.js" } };
const H = await import(pathToFileURL(path.join(scratch, "b.mjs")).href);
const C = H.constants;
const MIN_SECONDS = C.HDBSCAN_KEEP_SPLIT_MIN_SECONDS;

// Hand annotation, by show.
const text = readFileSync(path.resolve(HERE, "../reference/blind_validation_30_annotation_blocks.csv"), "utf8").replace(/^\uFEFF/, "").split(/\r?\n/).filter(Boolean);
const head = text[0].split(";");
const [iS, iA, iB, iP] = ["show_id", "start_seconds", "end_seconds", "reference_person"].map((k) => head.indexOf(k));
const blocks = new Map();
for (const line of text.slice(1)) {
  const c = line.split(";");
  const p = (c[iP] ?? "").trim();
  if (!p || p === "ignore" || p === "unknown") continue;
  blocks.set(c[iS], [...(blocks.get(c[iS]) ?? []), { a: +c[iA] * 1000, b: +c[iB] * 1000, p }]);
}
const matchShow = (stem) => {
  for (const key of blocks.keys()) if (stem.includes(key) || key.includes(stem)) return key;
  return undefined;
};

// Every candidate node in one pool: two or more children of >= MIN_SECONDS that plain EOM
// would absorb. Reports each pair of such children.
function candidates(file, truthOf) {
  const d = JSON.parse(readFileSync(file, "utf8"));
  const dump = d.diagnostics.speakers.dump;
  const raw = Buffer.from(dump.embeddings, "base64");
  const flat = new Float32Array(raw.buffer, raw.byteOffset, dump.count * dump.dim);
  const n = dump.count;
  const seg = Array.from({ length: n }, (_, i) => ({ embedding: flat.subarray(i * dump.dim, (i + 1) * dump.dim), committedSec: dump.weights?.[i] ?? 0.5 }));
  const first = new Map();
  for (const t of dump.turns) if (!first.has(t.segmentIndex)) first.set(t.segmentIndex, t.startMs);
  const truth = truthOf(dump, first);

  const vectors = seg.map((s) => s.embedding);
  const rows = H.condense(H.singleLinkage(H.mutualReachabilityMst(vectors, H.coreDistances(vectors, C.HDBSCAN_MIN_SAMPLES)), n), n, C.HDBSCAN_MIN_CLUSTER_SIZE);
  const parent = new Map();
  const birth = new Map();
  const kids = new Map();
  for (const r of rows) if (r.child >= n) { parent.set(r.child, r.parent); birth.set(r.child, r.lambda); kids.set(r.parent, [...(kids.get(r.parent) ?? []), r.child]); }
  const root = Math.min(...rows.map((r) => r.parent));
  birth.set(root, 0);
  const fell = new Int32Array(n).fill(-1);
  for (const r of rows) if (r.child < n) fell[r.child] = r.parent;
  const under = new Map();
  for (let i = 0; i < n; i += 1) for (let c = fell[i]; c !== undefined && c >= 0; c = parent.get(c)) (under.get(c) ?? under.set(c, []).get(c)).push(i);
  const stability = new Map();
  for (const r of rows) if (r.child < n) stability.set(r.parent, (stability.get(r.parent) ?? 0) + (r.lambda - (birth.get(r.parent) ?? 0)));
  for (const [p, ks] of kids) {
    let extra = 0;
    for (const k of ks) extra += (under.get(k)?.length ?? 0) * ((birth.get(k) ?? 0) - (birth.get(p) ?? 0));
    stability.set(p, (stability.get(p) ?? 0) + extra);
  }
  const cannot = dump.cannotLink.map((p) => p.split(":").map(Number));
  const seconds = (pts) => pts.reduce((s, i) => s + seg[i].committedSec, 0);
  const majority = (pts) => {
    const m = new Map();
    for (const i of pts) if (truth[i] !== undefined) m.set(truth[i], (m.get(truth[i]) ?? 0) + seg[i].committedSec);
    return [...m].sort((a, b) => b[1] - a[1])[0]?.[0];
  };

  const out = [];
  const propagated = new Map();
  for (const c of [...parent.keys()].sort((a, b) => b - a)) {
    const ks = kids.get(c) ?? [];
    const childTotal = ks.reduce((s, k) => s + (propagated.get(k) ?? 0), 0);
    const own = stability.get(c) ?? 0;
    if (ks.length === 0 || own > childTotal) {
      propagated.set(c, own);
      const big = ks.filter((k) => seconds(under.get(k) ?? []) >= MIN_SECONDS);
      for (let x = 0; x < big.length; x += 1) {
        for (let y = x + 1; y < big.length; y += 1) {
          const px = under.get(big[x]);
          const py = under.get(big[y]);
          const sx = new Set(px);
          const sy = new Set(py);
          let links = 0;
          for (const [a, b] of cannot) if ((sx.has(a) && sy.has(b)) || (sx.has(b) && sy.has(a))) links += 1;
          const cx = H.buildProfile(seg, px).centroid;
          const cy = H.buildProfile(seg, py).centroid;
          const tx = majority(px);
          const ty = majority(py);
          out.push({
            similarity: cx.reduce((s, v, k) => s + v * cy[k], 0),
            links,
            // Links per minute of the smaller child: two people who talk a lot will overlap more.
            rate: links / (Math.min(seconds(px), seconds(py)) / 60),
            minutes: [seconds(px) / 60, seconds(py) / 60],
            samePerson: tx !== undefined && tx === ty,
            known: tx !== undefined && ty !== undefined
          });
        }
      }
    } else {
      propagated.set(c, childTotal);
    }
  }
  return out;
}

const all = [];
const E = path.resolve(HERE, "../out");
for (const f of readdirSync(`${E}/pools_30_08_2026`).filter((x) => x.endsWith(".json"))) {
  const show = matchShow(f.replace(".json", ""));
  if (!show) continue;
  const ref = blocks.get(show);
  for (const c of candidates(`${E}/pools_30_08_2026/${f}`, (dump, first) =>
    Array.from({ length: dump.count }, (_, i) => ref.find((r) => r.a <= (first.get(i) ?? 0) && (first.get(i) ?? 0) <= r.b)?.p)
  )) all.push({ ...c, pool: show });
  process.stdout.write(".");
}
for (const c of candidates(`${E}/pools/lecture-solo-laptop.json`, (dump) => new Array(dump.count).fill("lecturer"))) all.push({ ...c, pool: "solo lecture" });
// A live capture whose online ids are trusted, passed as the first argument.
if (process.argv[2]) {
  for (const c of candidates(path.resolve(process.argv[2]), (dump) => dump.onlineSpeakersMerged.map((id) => `id${id}`)))
    all.push({ ...c, pool: "algorytm" });
}
console.log("\n");

const known = all.filter((c) => c.known);
console.log(`${all.length} candidate pairs, ${known.length} with a known answer\n`);
console.log("pool                          min A  min B  similarity  cannot-link  per min  truth");
for (const c of known.sort((a, b) => a.similarity - b.similarity)) {
  console.log(
    `${c.pool.slice(0, 28).padEnd(30)}${c.minutes[0].toFixed(1).padStart(5)}${c.minutes[1].toFixed(1).padStart(7)}${c.similarity.toFixed(3).padStart(12)}` +
      `${String(c.links).padStart(13)}${c.rate.toFixed(1).padStart(9)}  ${c.samePerson ? "one person" : "TWO PEOPLE"}`
  );
}
