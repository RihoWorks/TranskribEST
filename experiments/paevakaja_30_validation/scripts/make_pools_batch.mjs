// Every annotated episode that has no pool yet, built offline.
//
// Reads the show list out of the annotation, decodes what it needs, and runs make_pool.mjs
// for each. Resumable: an episode whose pool already exists is skipped, so an interrupted
// batch is restarted by running it again.
//
//   node make_pools_batch.mjs [--audio <dir>] [--out <dir>] [--limit N]
import { existsSync, mkdirSync, readFileSync, readdirSync } from "node:fs";
import { spawnSync } from "node:child_process";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = fileURLToPath(new URL("../../../", import.meta.url)).replace(/\\/g, "/").replace(/\/$/, "");
const HERE = `${ROOT}/experiments/paevakaja_30_validation`;

const args = process.argv.slice(2);
const flag = (name, fallback) => {
  const at = args.indexOf(name);
  return at >= 0 ? args[at + 1] : fallback;
};
// The annotated recordings live outside this repo.
const AUDIO_SRC = flag("--audio", process.env.PAEVAKAJA_AUDIO_DIR);
if (!AUDIO_SRC) {
  console.error("Pass --audio <dir> or set PAEVAKAJA_AUDIO_DIR to the annotated recordings.");
  process.exit(2);
}
const OUT = flag("--out", `${HERE}/out/.pools_offline`);
const LIMIT = Number(flag("--limit", "0")) || Infinity;
const DECODED = `${HERE}/out/.audio`;

// show_id -> the audio file it was annotated from. The annotation carries an absolute
// audio_path from the machine it was made on, so only the basename is used.
const rows = readFileSync(`${HERE}/reference/blind_validation_30_annotation_blocks.csv`, "utf8")
  .replace(/^﻿/, "")
  .split(/\r?\n/)
  .filter(Boolean)
  .map((line) => line.split(";"));
const head = rows[0];
const iShow = head.indexOf("show_id");
const iPath = head.indexOf("audio_path");
const shows = new Map();
for (const row of rows.slice(1)) {
  if (!shows.has(row[iShow])) {
    shows.set(row[iShow], path.basename(row[iPath].replace(/\\/g, "/")));
  }
}

mkdirSync(OUT, { recursive: true });
mkdirSync(DECODED, { recursive: true });
const existing = new Set(readdirSync(OUT).filter((f) => f.endsWith(".json")).map((f) => f.slice(0, -5)));

const todo = [...shows].filter(([show]) => !existing.has(show)).slice(0, LIMIT);
console.log(`${shows.size} annotated shows, ${existing.size} already pooled, ${todo.length} to build\n`);

let done = 0;
let failed = 0;
for (const [show, audioName] of todo) {
  const source = path.join(AUDIO_SRC, audioName);
  if (!existsSync(source)) {
    console.log(`SKIP ${show}: no audio at ${source}`);
    failed += 1;
    continue;
  }
  const decoded = path.join(DECODED, `${show}.f32`);
  const started = Date.now();
  if (!existsSync(decoded)) {
    const decode = spawnSync("python", [`${HERE}/scripts/decode_audio.py`, source, decoded], { encoding: "utf8" });
    if (decode.status !== 0) {
      console.log(`FAIL ${show}: decode\n${decode.stderr}`);
      failed += 1;
      continue;
    }
  }
  const build = spawnSync("node", [`${HERE}/scripts/make_pool.mjs`, decoded, path.join(OUT, `${show}.json`)], {
    encoding: "utf8",
    maxBuffer: 256 * 1024 * 1024
  });
  if (build.status !== 0) {
    console.log(`FAIL ${show}\n${(build.stderr || "").slice(-2000)}`);
    failed += 1;
    continue;
  }
  const summary = (build.stdout || "").trim().split("\n").pop();
  done += 1;
  console.log(`[${done}/${todo.length}] ${show}  ${((Date.now() - started) / 1000).toFixed(0)}s  ${summary.trim()}`);
}

console.log(`\nbuilt ${done}, failed ${failed}`);
