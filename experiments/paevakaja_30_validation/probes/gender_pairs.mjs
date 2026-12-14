// Do cross-gender pairs actually score high in the user's own store?
//
// Reported repeatedly by ear - a man wearing a woman's name - and never measured, because
// nothing in the corpora carries gender. The store does, implicitly: Estonian first names
// are unambiguous. Ten named people is a small sample and the only labelled one there is.
import { readFileSync, writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { pathToFileURL, fileURLToPath } from "node:url";
import * as esbuild from "esbuild";
// Resolved from this file, so the checkout can be moved or cloned anywhere.
const ROOT = fileURLToPath(new URL("../../../", import.meta.url)).replace(/\\/g, "/").replace(/\/$/, "");
const SRC = `${ROOT}/src/workers/speaker`;
// gallery and math moved to src/voice - the background enforces the same policy.
const VOICE = `${ROOT}/src/voice`;
const sc = mkdtempSync(path.join(tmpdir(), "gp-"));
const e = path.join(sc, "e.ts");
writeFileSync(e, [
  `export { identityCentroid, groupByIdentity } from "${VOICE}/gallery.ts";`,
  `export { cohortFromFlat, cohortStats, normalizedScore, IDENTITY_STATS } from "${SRC}/asnorm.ts";`,
  `export { cosineSimilarity } from "${VOICE}/math.ts";`,
  `export * as constants from "${SRC}/constants.ts";`
].join("\n"));
const o = path.join(sc, "b.mjs");
await esbuild.build({ entryPoints: [e], bundle: true, format: "esm", outfile: o, logLevel: "silent" });
globalThis.self ??= { location: { href: "file:///w.js" } };
const { identityCentroid, cohortFromFlat, cohortStats, normalizedScore, IDENTITY_STATS, cosineSimilarity, constants } =
  await import(pathToFileURL(o).href);

const GENDER = {
  "Ants Rebane": "M", "Jaan Tamm": "M", "Jüri Sepp": "M",
  "Rasmus Org": "M", "Raivo Pihl": "M", "Heino Hunt": "M",
  "Maie Ruus": "F", "Merike Aru": "F", "Reet Lill": "F", "Ene Nõmm": "F"
};

const store = JSON.parse(readFileSync(process.argv[2], "utf8"));
const byName = new Map();
for (const p of store) {
  const k = p.name;
  if (!k) continue;
  if (!byName.has(k)) byName.set(k, []);
  byName.get(k).push({ ...p, centroid: Float32Array.from(p.centroid) });
}
const people = [...byName.entries()].map(([name, prints]) => ({
  name, gender: GENDER[name] ?? "?", vector: identityCentroid(prints), prints: prints.length
}));

const bytes = readFileSync(`${ROOT}/public/models/cohort/cohort.bin`);
const cohort = cohortFromFlat(new Float32Array(bytes.buffer, bytes.byteOffset, bytes.length / 4), 192);
const cache = new Map();
const stats = (name, vec) => {
  let s = cache.get(name);
  if (!s) { s = cohort ? cohortStats(vec, cohort, constants.COHORT_TOP_K) : IDENTITY_STATS; cache.set(name, s); }
  return s;
};

const same = [], cross = [];
for (let i = 0; i < people.length; i++) for (let j = i + 1; j < people.length; j++) {
  const a = people[i], b = people[j];
  const cos = cosineSimilarity(a.vector, b.vector);
  const z = normalizedScore(cos, stats(a.name, a.vector), stats(b.name, b.vector));
  (a.gender === b.gender ? same : cross).push({ a: a.name, b: b.name, cos, z, g: a.gender + b.gender });
}
const q = (xs, p) => [...xs].sort((x, y) => x - y)[Math.floor(xs.length * p)];
const show = (label, list) => {
  const cs = list.map((x) => x.cos), zs = list.map((x) => x.z);
  console.log(`${label} (${list.length} pairs)`);
  console.log(`  cosine  min ${Math.min(...cs).toFixed(3)}  median ${q(cs,0.5).toFixed(3)}  max ${Math.max(...cs).toFixed(3)}`);
  console.log(`  z       min ${Math.min(...zs).toFixed(2)}  median ${q(zs,0.5).toFixed(2)}  max ${Math.max(...zs).toFixed(2)}`);
  console.log(`  over the ${constants.IDENTIFY_NORM_THRESHOLD} bar: ${list.filter((x) => x.z >= constants.IDENTIFY_NORM_THRESHOLD).length}`);
};
console.log(`${people.length} named people, ${people.filter((p) => p.gender === "M").length}M / ${people.filter((p) => p.gender === "F").length}F\n`);
show("SAME gender", same);
console.log("");
show("CROSS gender", cross);
console.log("\nthe five highest-scoring pairs of all:");
for (const x of [...same, ...cross].sort((p, q2) => q2.z - p.z).slice(0, 5))
  console.log(`  ${x.z.toFixed(2).padStart(6)}  cos ${x.cos.toFixed(3)}  ${x.g}  ${x.a} / ${x.b}`);
