// The SHIPPED identification pass, over every saved pool, against the user's own exported
// store. Prints who each pool names and at what cosine, so a threshold change can be read
// as names rather than as scores.
import { readFileSync, writeFileSync, mkdtempSync, readdirSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { pathToFileURL, fileURLToPath } from "node:url";
import * as esbuild from "esbuild";
// Resolved from this file, so the checkout can be moved or cloned anywhere.
const ROOT = fileURLToPath(new URL("../../../", import.meta.url)).replace(/\\/g, "/").replace(/\/$/, "");

const SRC = `${ROOT}/src/workers/speaker`;
// gallery and math moved to src/voice - the background enforces the same policy.
const VOICE = `${ROOT}/src/voice`;
const scratch = mkdtempSync(path.join(tmpdir(), "ids-"));
const entry = path.join(scratch, "e.ts");
writeFileSync(entry, [
  `export { identifyClusters } from "${SRC}/identity.ts";`,
  `export { hdbscan } from "${SRC}/hdbscan.ts";`,
  `export { buildProfile } from "${SRC}/profiles.ts";`,
  `export { identityCentroid, groupByIdentity } from "${VOICE}/gallery.ts";`,
  `export { cosineSimilarity } from "${VOICE}/math.ts";`,
  `export * as constants from "${SRC}/constants.ts";`
].join("\n"));
const out = path.join(scratch, "b.mjs");
await esbuild.build({ entryPoints: [entry], bundle: true, format: "esm", outfile: out, logLevel: "silent" });
globalThis.self ??= { location: { href: "file:///worker.js" } };
const { identifyClusters, hdbscan, groupByIdentity, identityCentroid, cosineSimilarity, constants } =
  await import(pathToFileURL(out).href);

const store = JSON.parse(readFileSync(process.argv[2], "utf8")).map((p) => ({
  id: p.id,
  name: p.name,
  identity: p.identity,
  centroid: Float32Array.from(p.centroid),
  seconds: p.seconds,
  lastHeardAt: p.lastHeardAt
}));
console.log(
  `store: ${store.length} prints, ${new Set(store.map((p) => p.identity)).size} people; ` +
    `naming bar cos ${constants.IDENTIFY_COSINE_THRESHOLD}, write bar ${constants.GALLERY_ADD_THRESHOLD}\n`
);

let named = 0;
let refused = 0;
let suggested = 0;
for (const file of readdirSync("../out/pools").filter((f) => f.endsWith(".json"))) {
  const d = JSON.parse(readFileSync(path.join("../out/pools", file), "utf8"));
  const dump = (d.diagnostics.speakers ?? d.diagnostics.diarization).dump;
  const raw = Buffer.from(dump.embeddings, "base64");
  const flat = new Float32Array(raw.buffer, raw.byteOffset, dump.count * dump.dim);
  const first = new Map();
  for (const t of dump.turns) if (!first.has(t.segmentIndex)) first.set(t.segmentIndex, t.startMs);
  const segments = Array.from({ length: dump.count }, (_, i) => ({
    embedding: flat.subarray(i * dump.dim, (i + 1) * dump.dim),
    committedSec: dump.weights[i]
  }));
  const startMs = Array.from({ length: dump.count }, (_, i) => first.get(i) ?? i);
  const labels = hdbscan(segments.map((s) => s.embedding), constants.HDBSCAN_MIN_CLUSTER_SIZE, constants.HDBSCAN_MIN_SAMPLES);
  const groupOf = labels.labels.map((l) => (l < 0 ? 0 : l));
  const groups = [...new Set(groupOf)].sort((a, b) => a - b);

  // The store is passed fresh each time: pools are independent recordings, and carrying a
  // pool's writes into the next one would measure accumulation, not identification.
  const result = identifyClusters(segments, groupOf, groups, startMs, { known: store.map((p) => ({ ...p })) });

  const identities = groupByIdentity(store);
  const lines = [];
  for (const [group, match] of result.matches) {
    if (!match.name) {
      if (match.notRemembered === "mixed") refused += 1;
      if (match.suggestedName) {
        suggested += 1;
        lines.push(`    c${String(group).padStart(2)} ?  -> ${match.suggestedName} (suggested)`);
      }
      continue;
    }
    named += 1;
    // Recomputed only for the printout - the pass itself has already decided.
    const members = [];
    for (let i = 0; i < groupOf.length; i += 1) if (groupOf[i] === group) members.push(i);
    const sum = new Float32Array(dump.dim);
    let sec = 0;
    for (const m of members) {
      const w = Math.max(segments[m].committedSec, 0.1);
      sec += segments[m].committedSec;
      for (let dd = 0; dd < dump.dim; dd += 1) sum[dd] += segments[m].embedding[dd] * w;
    }
    let n = 0;
    for (const x of sum) n += x * x;
    n = Math.sqrt(n) || 1;
    const c = sum.map((x) => x / n);
    let best = -Infinity;
    for (const [, prints] of identities) best = Math.max(best, cosineSimilarity(c, identityCentroid(prints)));
    lines.push(`    c${String(group).padStart(2)} ${sec.toFixed(0).padStart(4)}s -> ${match.name} (cos ${best.toFixed(3)})`);
  }
  console.log(`${file.replace(".json", "").padEnd(34)} ${groups.length} clusters, ${lines.length} named`);
  for (const l of lines) console.log(l);
}
console.log(`\ntotal: ${named} names on 146 clusters, ${refused} refused as mixed`);
