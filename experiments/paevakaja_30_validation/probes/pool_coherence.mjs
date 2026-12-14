// Does whole-pool coherence separate one voice from many?
//
// The noise fallback exists because a density clusterer cannot see a single speaker. If
// "is this pool one voice" can be answered directly, the fallback is unnecessary and so is
// its cost - average linkage on a 6221-segment lecture took 290 s and answered 159.
//
// buildProfile() already measures exactly this for a cluster, and PROFILE_MIN_COHERENCE is
// already tuned as the line between one person and two. The question is whether the same
// measure works on a whole pool: near-solo above the line, multi-speaker well below it.
import { readFileSync, readdirSync, writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { pathToFileURL, fileURLToPath } from "node:url";
import * as esbuild from "esbuild";

const ROOT = fileURLToPath(new URL("../../../", import.meta.url)).replace(/\\/g, "/").replace(/\/$/, "");
const SRC = `${ROOT}/src/workers/speaker`;
const HERE = `${ROOT}/experiments/paevakaja_30_validation`;
const scratch = mkdtempSync(path.join(tmpdir(), "coh-"));
const entry = path.join(scratch, "e.ts");
writeFileSync(entry, [
  `export { buildProfile } from "${SRC}/profiles.ts";`,
  `export * as constants from "${SRC}/constants.ts";`
].join("\n"));
const outfile = path.join(scratch, "b.mjs");
await esbuild.build({ entryPoints: [entry], bundle: true, format: "esm", outfile, logLevel: "silent" });
globalThis.self ??= { location: { href: "file:///worker.js" } };
const { buildProfile, constants } = await import(pathToFileURL(outfile).href);

const rows = readFileSync(`${HERE}/reference/blind_validation_30_annotation_blocks.csv`, "utf8")
  .replace(/^\uFEFF/, "").split(/\r?\n/).filter(Boolean).map((l) => l.split(";"));
const head = rows[0];
const truthByShow = new Map();
for (const row of rows.slice(1)) {
  const who = (row[head.indexOf("reference_person")] || "").trim();
  if (!who || ["ignore", "unknown"].includes(who.toLowerCase())) continue;
  const set = truthByShow.get(row[head.indexOf("show_id")]) ?? new Set();
  set.add(who);
  truthByShow.set(row[head.indexOf("show_id")], set);
}

console.log(`bar is PROFILE_MIN_COHERENCE = ${constants.PROFILE_MIN_COHERENCE}\n`);
console.log("  pool                              people   coherence");
const out = [];
for (const dir of [`${HERE}/out/.pools_offline`, `${HERE}/out/pools`]) {
  let files;
  try { files = readdirSync(dir).filter((f) => f.endsWith(".json")); } catch { continue; }
  for (const file of files) {
    const show = file.replace(/\.json$/, "");
    if (out.some((o) => o.show === show)) continue;
    const data = JSON.parse(readFileSync(path.join(dir, file), "utf8"));
    const dump = (data.diagnostics.speakers ?? data.diagnostics.diarization)?.dump;
    if (!dump) continue;
    const raw = Buffer.from(dump.embeddings, "base64");
    const flat = new Float32Array(raw.buffer, raw.byteOffset, dump.count * dump.dim);
    const segments = Array.from({ length: dump.count }, (_, i) => ({
      embedding: flat.subarray(i * dump.dim, (i + 1) * dump.dim),
      committedSec: dump.weights?.[i] ?? 0.5,
      startMs: i * 500
    }));
    const print = buildProfile(segments, segments.map((_, i) => i));
    out.push({ show, people: truthByShow.get(show)?.size, coherence: print ? print.coherence : 0 });
  }
}
out.sort((a, b) => b.coherence - a.coherence);
for (const o of out) {
  const mark = o.coherence >= constants.PROFILE_MIN_COHERENCE ? "  <- would be called ONE voice" : "";
  console.log(`  ${o.show.slice(0, 32).padEnd(32)}  ${String(o.people ?? "?").padStart(6)}   ${o.coherence.toFixed(3)}${mark}`);
}
