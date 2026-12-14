// Runs the SHIPPED assignByRegistry over the saved pools and writes the labels, so the
// DER can be scored against the same reference the Python simulation used.
//
// The Python version is what the decision was made on. If the TypeScript disagrees with
// it, the numbers in docs/TUNING.md describe something that is not in the extension.
//
// Usage: node run_shipped_registry.mjs <out.json> ../out/pools/*.json
import { readFileSync, writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import * as esbuild from "esbuild";

const here = path.dirname(fileURLToPath(import.meta.url));
const SRC = path.resolve(here, "../../../src/workers/speaker");
const scratch = mkdtempSync(path.join(tmpdir(), "shipped-registry-"));
const entry = path.join(scratch, "entry.ts");
const q = (name) => JSON.stringify(path.join(SRC, name).replace(/\\/g, "/"));
writeFileSync(
  entry,
  `export { assignByRegistry } from ${q("registry.ts")};\nexport * as constants from ${q("constants.ts")};\n`
);
const bundle = path.join(scratch, "bundle.mjs");
await esbuild.build({ entryPoints: [entry], bundle: true, format: "esm", outfile: bundle, logLevel: "silent" });
globalThis.self ??= { location: { href: "file:///worker.js" } };
const { assignByRegistry, constants } = await import(pathToFileURL(bundle).href);

const options = {
  threshold: constants.REGISTRY_THRESHOLD,
  bufferMs: constants.REGISTRY_BUFFER_MS,
  clusterEveryMs: constants.REGISTRY_CLUSTER_EVERY_MS,
  minClusterSize: constants.HDBSCAN_MIN_CLUSTER_SIZE,
  minSamples: constants.HDBSCAN_MIN_SAMPLES,
  minProfileSeconds: constants.REGISTRY_MIN_PROFILE_SECONDS,
  now: 0
};
console.log(`threshold=${options.threshold} buffer=${options.bufferMs}ms every=${options.clusterEveryMs}ms ` +
  `mcs=${options.minClusterSize} minSamples=${options.minSamples} minProfileSec=${options.minProfileSeconds}\n`);

function loadPool(file) {
  const data = JSON.parse(readFileSync(file, "utf8"));
  const diag = data.diagnostics ?? {};
  const dump = (diag.diarization ?? diag.speakers ?? {}).dump;
  if (!dump) return undefined;
  const raw = Buffer.from(dump.embeddings, "base64");
  const flat = new Float32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length));
  const firstStart = new Map();
  for (const turn of dump.turns) {
    if (!firstStart.has(turn.segmentIndex)) firstStart.set(turn.segmentIndex, turn.startMs);
  }
  const segments = [];
  for (let i = 0; i < dump.count; i += 1) {
    segments.push({
      embedding: flat.subarray(i * dump.dim, (i + 1) * dump.dim),
      committedSec: dump.weights?.[i] ?? 0.5,
      startMs: firstStart.get(i) ?? i
    });
  }
  return { source: data.source, segments, turns: dump.turns };
}

const results = {};
for (const file of process.argv.slice(3)) {
  const pool = loadPool(file);
  if (!pool) continue;
  const started = performance.now();
  const result = assignByRegistry(pool.segments, [], options);
  const ms = performance.now() - started;
  const sizes = {};
  for (const label of result.labels) sizes[label] = (sizes[label] ?? 0) + 1;
  const ordered = Object.values(sizes).sort((a, b) => b - a);
  results[path.basename(file, ".json")] = {
    source: pool.source,
    labels: result.labels,
    profiles: result.profiles.length,
    created: result.created,
    ms: Math.round(ms)
  };
  console.log(
    `${path.basename(file, ".json").padEnd(30)} ${String(pool.segments.length).padStart(5)} segs  ` +
      `${String(result.profiles.length).padStart(3)} speakers  ${(ms / 1000).toFixed(1)}s  ` +
      `split ${ordered.slice(0, 5).join("/")}`
  );
}
writeFileSync(process.argv[2], JSON.stringify(results));
console.log(`\nlabels -> ${process.argv[2]}`);
