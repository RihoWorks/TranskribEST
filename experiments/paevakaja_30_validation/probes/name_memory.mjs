// The whole point of the feature, end to end on the shipped code:
//   1. cluster recording A, get profiles
//   2. name one of them, the way the panel does
//   3. cluster recording B with those profiles and see what that speaker is called
import { readFileSync, writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { pathToFileURL, fileURLToPath } from "node:url";
import * as esbuild from "esbuild";
// Resolved from this file, so the checkout can be moved or cloned anywhere.
const ROOT = fileURLToPath(new URL("../../../", import.meta.url)).replace(/\\/g, "/").replace(/\/$/, "");
const SRC = `${ROOT}/src/workers/speaker`;
const scratch = mkdtempSync(path.join(tmpdir(), "name-"));
writeFileSync(path.join(scratch, "e.ts"),
  `export { assignByRegistry } from "${SRC}/registry.ts";\nexport * as constants from "${SRC}/constants.ts";\n`);
const out = path.join(scratch, "b.mjs");
await esbuild.build({ entryPoints: [path.join(scratch, "e.ts")], bundle: true, format: "esm", outfile: out, logLevel: "silent" });
globalThis.self ??= { location: { href: "file:///worker.js" } };
const { assignByRegistry, constants } = await import(pathToFileURL(out).href);
const opts = (now) => ({
  threshold: constants.REGISTRY_THRESHOLD, bufferMs: constants.REGISTRY_BUFFER_MS,
  clusterEveryMs: constants.REGISTRY_CLUSTER_EVERY_MS, minClusterSize: constants.HDBSCAN_MIN_CLUSTER_SIZE,
  minSamples: constants.HDBSCAN_MIN_SAMPLES, minProfileSeconds: constants.REGISTRY_MIN_PROFILE_SECONDS, now });

function load(file) {
  const d = JSON.parse(readFileSync(file, "utf8"));
  const dump = (d.diagnostics.diarization ?? d.diagnostics.speakers).dump;
  const raw = Buffer.from(dump.embeddings, "base64");
  const flat = new Float32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length));
  const first = new Map();
  for (const t of dump.turns) if (!first.has(t.segmentIndex)) first.set(t.segmentIndex, t.startMs);
  return { segs: Array.from({ length: dump.count }, (_, i) => ({
    embedding: flat.subarray(i * dump.dim, (i + 1) * dump.dim),
    committedSec: dump.weights?.[i] ?? 0.5, startMs: first.get(i) ?? i })), turns: dump.turns };
}

// Same numbering + naming the worker does.
function label(result, turns) {
  const keyOf = (p) => p.identity ?? p.id;
  const seen = new Map();
  for (const t of turns) {
    const p = result.profiles[result.labels[t.segmentIndex]];
    const k = keyOf(p);
    if (!seen.has(k) || t.startMs < seen.get(k).at) seen.set(k, { at: t.startMs, name: p.name });
  }
  return [...seen.entries()].sort((a, b) => a[1].at - b[1].at)
    .map(([k, v], i) => ({ key: k, label: v.name ?? `Kõneleja ${i + 1}`, at: v.at }));
}

const P = "../out/pools/";
const A = load(P + "paevakaja-nr-22143.json");
const B = load(P + "paevakaja-nr-22143_teine_jooks.json");

const first = assignByRegistry(A.segs, [], opts(1));
const before = label(first, A.turns);
console.log("Recording A, nobody named yet:");
console.log("  " + before.slice(0, 4).map((s) => s.label).join(", ") + ", ...\n");

// The panel renames the second speaker. This is what TRANSCRIBE_NAME_VOICE writes.
const target = before[1].key;
const named = first.profiles.map((p) => ((p.identity ?? p.id) === target ? { ...p, name: "Jüri Sepp" } : p));
console.log(`Panel: "${before[1].label}" renamed to "Jüri Sepp"\n`);

const coldB = label(assignByRegistry(B.segs, [], opts(2)), B.turns);
const warmB = label(assignByRegistry(B.segs, named, opts(2)), B.turns);
console.log("Recording B without memory:");
console.log("  " + coldB.slice(0, 4).map((s) => s.label).join(", ") + ", ...");
console.log("Recording B with memory:");
console.log("  " + warmB.slice(0, 4).map((s) => s.label).join(", ") + ", ...");
console.log(`\nname survived: ${warmB.some((s) => s.label === "Jüri Sepp") ? "YES" : "NO"}`);
