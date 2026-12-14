// What does the noise fallback cost, in seconds?
//
// The Stop pass reports progress from inside HDBSCAN - every 64 iterations of both its
// phases - so the offscreen's stall watchdog can tell a slow machine from a hung one. The
// average-linkage fallback reports NOTHING. On a lecture pool of 5704 segments the pass
// went 60 s without a word and the watchdog gave up on it, keeping the live labels and
// posting no diagnostics at all, which is why that export has no embedding dump.
//
// This times the shipped clusterSegmentsToGroups() at increasing sizes. Pools are
// concatenated, which is honest for timing and only for timing.
import { readFileSync, readdirSync, writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { pathToFileURL, fileURLToPath } from "node:url";
import * as esbuild from "esbuild";

const ROOT = fileURLToPath(new URL("../../../", import.meta.url)).replace(/\\/g, "/").replace(/\/$/, "");
const SRC = `${ROOT}/src/workers/speaker`;

const scratch = mkdtempSync(path.join(tmpdir(), "tl-"));
const entry = path.join(scratch, "e.ts");
writeFileSync(
  entry,
  [
    `export { clusterSegmentsToGroups } from "${SRC}/clustering.ts";`,
    `export { hdbscan } from "${SRC}/hdbscan.ts";`,
    `export * as constants from "${SRC}/constants.ts";`
  ].join("\n")
);
const outfile = path.join(scratch, "b.mjs");
await esbuild.build({ entryPoints: [entry], bundle: true, format: "esm", outfile, logLevel: "silent" });
globalThis.self ??= { location: { href: "file:///worker.js" } };
const { clusterSegmentsToGroups, hdbscan, constants } = await import(pathToFileURL(outfile).href);

const dir = process.argv[2] ?? `${ROOT}/experiments/paevakaja_30_validation/out/.pools_offline`;
const segments = [];
for (const file of readdirSync(dir).filter((f) => f.endsWith(".json"))) {
  const data = JSON.parse(readFileSync(path.join(dir, file), "utf8"));
  const dump = (data.diagnostics.speakers ?? data.diagnostics.diarization)?.dump;
  if (!dump) continue;
  const raw = Buffer.from(dump.embeddings, "base64");
  const flat = new Float32Array(raw.buffer, raw.byteOffset, dump.count * dump.dim);
  for (let i = 0; i < dump.count; i += 1) {
    segments.push({
      embedding: flat.subarray(i * dump.dim, (i + 1) * dump.dim),
      committedSec: dump.weights?.[i] ?? 0.5,
      startMs: segments.length * 500
    });
  }
  if (segments.length > 12000) break;
}

console.log(`${segments.length} segments pooled\n`);
console.log("      n   hdbscan    linkage   linkage clusters");
for (const n of [1000, 2000, 3000, 5000, 5700, 8000, 10000]) {
  if (segments.length < n) break;
  const slice = segments.slice(0, n);
  const t1 = Date.now();
  hdbscan(slice.map((s) => s.embedding), constants.HDBSCAN_MIN_CLUSTER_SIZE, constants.HDBSCAN_MIN_SAMPLES);
  const hd = (Date.now() - t1) / 1000;
  const t2 = Date.now();
  const labels = clusterSegmentsToGroups(slice, 0, new Set(), constants.CLUSTER_MERGE_SIM);
  const li = (Date.now() - t2) / 1000;
  console.log(
    `  ${String(n).padStart(5)}  ${hd.toFixed(1).padStart(7)}s  ${li.toFixed(1).padStart(8)}s  ` +
      `${String(new Set(labels.filter((l) => l >= 0)).size).padStart(16)}`
  );
}
