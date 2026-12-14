// Does a voice heard in one recording get recognised in the next?
//
// Runs the SHIPPED registry over pool A, keeps the profiles it produced, and runs pool B
// with them already loaded - which is exactly what the extension does across two
// recordings when cross-recording memory is on.
import { readFileSync, writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { pathToFileURL, fileURLToPath } from "node:url";
import * as esbuild from "esbuild";
// Resolved from this file, so the checkout can be moved or cloned anywhere.
const ROOT = fileURLToPath(new URL("../../../", import.meta.url)).replace(/\\/g, "/").replace(/\/$/, "");
const SRC = `${ROOT}/src/workers/speaker`;
const scratch = mkdtempSync(path.join(tmpdir(), "cross-"));
const entry = path.join(scratch, "e.ts");
writeFileSync(entry, `export { assignByRegistry } from "${SRC}/registry.ts";\nexport * as constants from "${SRC}/constants.ts";\n`);
const out = path.join(scratch, "b.mjs");
await esbuild.build({ entryPoints: [entry], bundle: true, format: "esm", outfile: out, logLevel: "silent" });
globalThis.self ??= { location: { href: "file:///worker.js" } };
const { assignByRegistry, constants } = await import(pathToFileURL(out).href);

const opts = (now) => ({
  threshold: constants.REGISTRY_THRESHOLD, bufferMs: constants.REGISTRY_BUFFER_MS,
  clusterEveryMs: constants.REGISTRY_CLUSTER_EVERY_MS, minClusterSize: constants.HDBSCAN_MIN_CLUSTER_SIZE,
  minSamples: constants.HDBSCAN_MIN_SAMPLES, minProfileSeconds: constants.REGISTRY_MIN_PROFILE_SECONDS, now
});

function load(file) {
  const d = JSON.parse(readFileSync(file, "utf8"));
  const dump = (d.diagnostics.diarization ?? d.diagnostics.speakers).dump;
  const raw = Buffer.from(dump.embeddings, "base64");
  const flat = new Float32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length));
  const first = new Map();
  for (const t of dump.turns) if (!first.has(t.segmentIndex)) first.set(t.segmentIndex, t.startMs);
  return Array.from({ length: dump.count }, (_, i) => ({
    embedding: flat.subarray(i * dump.dim, (i + 1) * dump.dim),
    committedSec: dump.weights?.[i] ?? 0.5, startMs: first.get(i) ?? i
  }));
}

const P = "../out/pools/";
const cases = [
  ["same episode, second capture", "paevakaja-nr-22143.json", "paevakaja-nr-22143_teine_jooks.json"],
  ["different episodes (both have Sepp)", "paevakaja-nr-22143.json", "nr-22088_r1905.json"],
  ["different show entirely", "paevakaja-nr-22143.json", "youtube-WKtzSo6K9s4_full.json"]
];
for (const [label, a, b] of cases) {
  const first = assignByRegistry(load(P + a), [], opts(1));
  const cold = assignByRegistry(load(P + b), [], opts(2));
  const warm = assignByRegistry(load(P + b), first.profiles, opts(2));
  const reused = warm.profiles.length - warm.created - 0;
  // How much of B's speech landed on a voice carried over from A.
  const carried = new Set(first.profiles.map((p) => p.id));
  const segs = load(P + b);
  let carriedSec = 0, totalSec = 0;
  warm.labels.forEach((l, i) => {
    totalSec += segs[i].committedSec;
    if (carried.has(warm.profiles[l]?.id)) carriedSec += segs[i].committedSec;
  });
  console.log(`${label}`);
  console.log(`  A alone: ${first.profiles.length} voices`);
  console.log(`  B cold : ${cold.profiles.length} voices (${cold.created} new)`);
  console.log(`  B warm : ${warm.profiles.length} voices, ${warm.created} new, ` +
    `${first.profiles.length - (warm.profiles.length - warm.created - (first.profiles.length - first.profiles.length))} carried in`);
  console.log(`           ${(100 * carriedSec / totalSec).toFixed(1)}% of B's speech went to a voice already known from A\n`);
}
