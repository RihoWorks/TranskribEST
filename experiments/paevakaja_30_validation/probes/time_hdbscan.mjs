// What does the segment ceiling actually cost?
//
// Times the SHIPPED hdbscan() - transpiled straight out of src/workers/speaker/hdbscan.ts,
// not a Python stand-in - on pools concatenated up to a given size. Concatenation is
// honest for timing and only for timing: an O(n^2) kernel does not care what the vectors
// mean, but a 20000-segment chimera of eight episodes is not a three-hour recording and
// says nothing about quality.
//
// Usage: node time_hdbscan.mjs ../out/pools/*.json
import { readFileSync } from "node:fs";
import { transformSync } from "esbuild";
import { fileURLToPath } from "node:url";
import path from "node:path";

const here = path.dirname(fileURLToPath(import.meta.url));
const SRC = path.resolve(here, "../../../src/workers/speaker/hdbscan.ts");
const js = transformSync(readFileSync(SRC, "utf8"), { loader: "ts", format: "esm" }).code;
const { hdbscan } = await import("data:text/javascript;base64," + Buffer.from(js).toString("base64"));

const MIN_CLUSTER_SIZE = 10;
const MIN_SAMPLES = 12;

function poolEmbeddings(file) {
  const data = JSON.parse(readFileSync(file, "utf8"));
  const diag = data.diagnostics ?? {};
  const dump = (diag.diarization ?? diag.speakers ?? {}).dump;
  if (!dump) return [];
  const flat = new Float32Array(Buffer.from(dump.embeddings, "base64").buffer.slice(0));
  const out = [];
  for (let i = 0; i < dump.count; i += 1) {
    out.push(flat.subarray(i * dump.dim, (i + 1) * dump.dim));
  }
  return out;
}

const all = [];
for (const file of process.argv.slice(2).filter((a, i, all) => a !== "--sizes" && all[i - 1] !== "--sizes")) {
  all.push(...poolEmbeddings(file));
}
console.log(`${all.length} segments pooled from ${process.argv.length - 2} files\n`);

// Overridable, because the list stopped at HDBSCAN_MAX_SEGMENTS and the question on
// 2026-08-25 was whether that cap should move: node time_hdbscan.mjs --sizes 20000,30000 <pools>
const sizeArg = process.argv.indexOf("--sizes");
const sizes =
  sizeArg >= 0
    ? process.argv[sizeArg + 1].split(",").map(Number)
    : [1000, 2000, 3000, 5000, 8000, 10000, 15000, 20000];
console.log("     n     time     clusters   noise    vs 5000");
console.log("-".repeat(50));
let at5000 = null;
for (const n of sizes) {
  if (n > all.length) {
    console.log(`${String(n).padStart(6)}   (only ${all.length} available)`);
    continue;
  }
  // Repeat the pool rather than truncate it, so every size sees the same material.
  const points = [];
  while (points.length < n) points.push(all[points.length % all.length]);
  const started = performance.now();
  const result = hdbscan(points, MIN_CLUSTER_SIZE, MIN_SAMPLES);
  const seconds = (performance.now() - started) / 1000;
  if (n === 5000) at5000 = seconds;
  const ratio = at5000 ? `${(seconds / at5000).toFixed(1)}x` : "";
  console.log(
    `${String(n).padStart(6)}${seconds.toFixed(1).padStart(8)}s${String(result.clusterCount).padStart(12)}` +
      `${String(result.noiseCount).padStart(8)}${ratio.padStart(11)}`
  );
}
