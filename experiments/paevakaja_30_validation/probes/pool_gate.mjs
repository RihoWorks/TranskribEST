// Runs the SHIPPED registry over the saved pools and reports what the coherence gate
// refuses, whether any created profile ends up unused, and whether the seconds book-keeping
// balances. The synthetic test (registry_seconds.mjs) proves the arithmetic; this says
// whether the gate is survivable on real speech.
//
// Usage: node pool_gate.mjs ../out/pools/*.json
import { readFileSync, writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import * as esbuild from "esbuild";

const here = path.dirname(fileURLToPath(import.meta.url));
const SRC = path.resolve(here, "../../../src/workers/speaker");
const scratch = mkdtempSync(path.join(tmpdir(), "pool-gate-"));
const entry = path.join(scratch, "entry.ts");
const q = (n) => JSON.stringify(path.join(SRC, n).replace(/\\/g, "/"));
writeFileSync(entry, `export { assignByRegistry } from ${q("registry.ts")};\nexport * as constants from ${q("constants.ts")};\n`);
const bundle = path.join(scratch, "bundle.mjs");
await esbuild.build({ entryPoints: [entry], bundle: true, format: "esm", outfile: bundle, logLevel: "silent" });
globalThis.self ??= { location: { href: "file:///worker.js" } };
const { assignByRegistry, constants } = await import(pathToFileURL(bundle).href);

for (const file of process.argv.slice(2)) {
  const d = JSON.parse(readFileSync(file, "utf8"));
  const dump = d?.diagnostics?.diarization?.dump;
  if (!dump) continue;
  const raw = Buffer.from(dump.embeddings, "base64");
  const flat = new Float32Array(raw.buffer, raw.byteOffset, dump.count * dump.dim);
  const first = new Map();
  for (const t of dump.turns) if (!first.has(t.segmentIndex)) first.set(t.segmentIndex, t.startMs);
  const segments = Array.from({ length: dump.count }, (_, i) => ({
    embedding: flat.subarray(i * dump.dim, (i + 1) * dump.dim),
    committedSec: dump.weights[i],
    startMs: first.get(i) ?? i
  }));
  const r = assignByRegistry(segments, [], {
    threshold: constants.REGISTRY_THRESHOLD,
    bufferMs: constants.REGISTRY_BUFFER_MS,
    clusterEveryMs: constants.REGISTRY_CLUSTER_EVERY_MS,
    minClusterSize: constants.HDBSCAN_MIN_CLUSTER_SIZE,
    minSamples: constants.HDBSCAN_MIN_SAMPLES,
    minProfileSeconds: constants.REGISTRY_MIN_PROFILE_SECONDS,
    minCoherence: constants.PROFILE_MIN_COHERENCE,
    now: Date.now()
  });
  const expected = new Array(r.profiles.length).fill(0);
  for (let i = 0; i < r.labels.length; i += 1) expected[r.labels[i]] += segments[i].committedSec;
  const worst = Math.max(...r.profiles.map((p, i) => Math.abs(p.seconds - expected[i])));
  const refused = r.profiles.filter((p) => p.ephemeral).length;
  const used = new Set(r.labels);
  const empty = r.profiles.filter((_, i) => !used.has(i)).length;
  console.log(
    `${path.basename(file).padEnd(42)} segs=${String(dump.count).padStart(5)}  speakers=${String(r.profiles.length).padStart(3)}` +
      `  refused=${String(refused).padStart(2)}  unused=${String(empty).padStart(2)}  books off by ${worst.toFixed(4)}s`
  );
}
