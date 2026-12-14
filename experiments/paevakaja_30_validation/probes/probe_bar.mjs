import { readFileSync, writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { pathToFileURL, fileURLToPath } from "node:url";
import * as esbuild from "esbuild";
// Resolved from this file, so the checkout can be moved or cloned anywhere.
const ROOT = fileURLToPath(new URL("../../../", import.meta.url)).replace(/\\/g, "/").replace(/\/$/, "");
const SRC = `${ROOT}/src/workers/speaker`;
const scratch = mkdtempSync(path.join(tmpdir(), "bar-"));
const entry = path.join(scratch, "e.ts");
writeFileSync(entry, `export { clusterSegmentsToGroups } from "${SRC}/clustering.ts";\nexport * as constants from "${SRC}/constants.ts";\n`);
const out = path.join(scratch, "b.mjs");
await esbuild.build({ entryPoints: [entry], bundle: true, format: "esm", outfile: out, logLevel: "silent" });
globalThis.self ??= { location: { href: "file:///worker.js" } };
const { clusterSegmentsToGroups, constants } = await import(pathToFileURL(out).href);
const d = JSON.parse(readFileSync(process.argv[2], "utf8"));
const dump = d.diagnostics.speakers.dump;
const raw = Buffer.from(dump.embeddings, "base64");
const flat = new Float32Array(raw.buffer, raw.byteOffset, dump.count * dump.dim);
const first = new Map();
for (const t of dump.turns) if (!first.has(t.segmentIndex)) first.set(t.segmentIndex, t.startMs);
const segments = Array.from({ length: dump.count }, (_, i) => ({
  embedding: flat.subarray(i * dump.dim, (i + 1) * dump.dim),
  committedSec: dump.weights[i], startMs: first.get(i) ?? i
}));
const cl = new Set(dump.cannotLink ?? []);
const orig = console.debug; console.debug = () => {};
console.log("constant CLUSTER_MERGE_SIM =", constants.CLUSTER_MERGE_SIM, " MERGE_SIM range", constants.MERGE_SIM_MIN, "-", constants.MERGE_SIM_MAX);
for (const bar of [0.80,0.82,0.84,0.85]) {
  const n = new Set(clusterSegmentsToGroups(segments, 0, cl, bar)).size;
  const nNoCl = new Set(clusterSegmentsToGroups(segments, 0, new Set(), bar)).size;
  orig(`  merge bar ${bar.toFixed(2)}: ${n} clusters   (without cannot-link: ${nNoCl})`);
}
