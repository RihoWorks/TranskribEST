// Does the registry's book-keeping balance? Every placed segment's speech must be counted
// once, into the profile its final label points at - no more, no less.
//
// Before the fix, place() only ever ADDED, and the buffer keeps already-placed segments
// until they age out, so one segment could be counted up to six times (180 s window, flush
// every 30 s).
import { readFileSync, writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import * as esbuild from "esbuild";

const here = path.dirname(fileURLToPath(import.meta.url));
const SRC = path.resolve(here, "../../../src/workers/speaker");
const scratch = mkdtempSync(path.join(tmpdir(), "registry-seconds-"));
const entry = path.join(scratch, "entry.ts");
const q = (name) => JSON.stringify(path.join(SRC, name).replace(/\\/g, "/"));
writeFileSync(entry, `export { assignByRegistry } from ${q("registry.ts")};\nexport * as constants from ${q("constants.ts")};\n`);
const bundle = path.join(scratch, "bundle.mjs");
await esbuild.build({ entryPoints: [entry], bundle: true, format: "esm", outfile: bundle, logLevel: "silent" });
globalThis.self ??= { location: { href: "file:///worker.js" } };
const { assignByRegistry, constants } = await import(pathToFileURL(bundle).href);

// Four voices, twenty minutes, speakers interleaving - long enough that segments sit in
// the buffer across several flushes, which is the only way to reach the bug.
function makeSegments(speakers, count, dim = 192) {
  let seed = 12345;
  const rnd = () => ((seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff - 0.5);
  const bases = Array.from({ length: speakers }, () => {
    const v = Float32Array.from({ length: dim }, () => rnd());
    const n = Math.hypot(...v);
    return v.map((x) => x / n);
  });
  const segments = [];
  for (let i = 0; i < count; i += 1) {
    const who = Math.floor(i / 7) % speakers;
    const v = bases[who].map((x) => x + rnd() * 0.28);
    const n = Math.hypot(...v);
    segments.push({
      embedding: v.map((x) => x / n),
      committedSec: 0.5,
      startMs: i * 500
    });
  }
  return segments;
}

const segments = makeSegments(4, 2400);
const result = assignByRegistry(segments, [], {
  threshold: constants.REGISTRY_THRESHOLD,
  bufferMs: constants.REGISTRY_BUFFER_MS,
  clusterEveryMs: constants.REGISTRY_CLUSTER_EVERY_MS,
  minClusterSize: constants.HDBSCAN_MIN_CLUSTER_SIZE,
  minSamples: constants.HDBSCAN_MIN_SAMPLES,
  minProfileSeconds: constants.REGISTRY_MIN_PROFILE_SECONDS,
  minCoherence: constants.PROFILE_MIN_COHERENCE,
  now: Date.now()
});

// What the labels say each profile holds.
const expected = new Array(result.profiles.length).fill(0);
for (let i = 0; i < result.labels.length; i += 1) {
  expected[result.labels[i]] += segments[i].committedSec;
}

const total = segments.reduce((a, s) => a + s.committedSec, 0);
const booked = result.profiles.reduce((a, p) => a + p.seconds, 0);

console.log(`segments ${segments.length}, real speech ${total.toFixed(1)}s, profiles ${result.profiles.length} (${result.created} created)`);
console.log(`booked into profiles: ${booked.toFixed(1)}s   ratio ${(booked / total).toFixed(3)}`);
console.log("\n  profile   labels say   profile.seconds   delta");
let worst = 0;
for (let i = 0; i < result.profiles.length; i += 1) {
  const delta = result.profiles[i].seconds - expected[i];
  worst = Math.max(worst, Math.abs(delta));
  console.log(
    `  ${String(i).padStart(7)}   ${expected[i].toFixed(1).padStart(10)}   ${result.profiles[i].seconds.toFixed(1).padStart(15)}   ${delta.toFixed(2).padStart(6)}` +
      (result.profiles[i].ephemeral ? "   (ephemeral)" : "")
  );
}
console.log(`\nworst disagreement: ${worst.toFixed(3)}s`);
console.log(worst < 1e-6 ? "PASS - every second counted exactly once" : "FAIL - book-keeping does not balance");
