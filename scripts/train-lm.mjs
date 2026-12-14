// Trains the shallow-fusion / rescoring language model and exports it to ONNX.
//
// Run it with:  node scripts/train-lm.mjs --epochs 15
//
// Two steps that always belong together. Training writes best.pt, the extension loads
// with-state.onnx, and forgetting the export means every later test silently measures the
// PREVIOUS model - which has happened, and looked exactly like "more epochs did nothing".
// So this runs both, and refuses to finish quietly if the export is missing.
//
// Node rather than PowerShell for the reason build-wordlist.mjs gives: a .ps1 without a BOM
// is read as ANSI on this machine, and the Estonian letters in a path or a corpus name
// would arrive as mojibake. Node is UTF-8 throughout. This file spawns Python and touches
// no file text itself, but the rule is cheaper to keep than to reason about each time.
//
// Uses the SYSTEM Python, not the Docker image: corpus preparation needs pynini and runs in
// the container, training needs CUDA and runs here.

import { spawn } from "node:child_process";
import { existsSync, statSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { parseArgs } from "node:util";

const { values } = parseArgs({
  options: {
    corpus: { type: "string", default: "experiments/asr_lm/out/lm_v3/corpus" },
    "output-dir": { type: "string", default: "experiments/asr_lm/out/lm_v3/model" },
    tokens: { type: "string", default: "models/streaming-zipformer-et-en/tokens.txt" },
    epochs: { type: "string", default: "15" },
    device: { type: "string", default: "cuda" },
    python: { type: "string", default: "python" },
    "batch-size": { type: "string" },
    // Stages the export as the WASM build's LM asset. Off by default: replacing the shipped
    // model is a decision, not a build step - and it costs a WASM rebuild.
    install: { type: "boolean", default: false }
  }
});

const corpusDir = resolve(process.cwd(), values.corpus);
const outputDir = resolve(process.cwd(), values["output-dir"]);
const tokensPath = resolve(process.cwd(), values.tokens);
const train = resolve(corpusDir, "train.jsonl");
const valid = resolve(corpusDir, "valid.jsonl");
const checkpoint = resolve(outputDir, "best.pt");
const onnx = resolve(outputDir, "with-state.onnx");
// The sherpa WASM build bakes everything in `wasm/asr/assets/` into the package's `.data`,
// and the worker asks for `./lm.onnx` inside the WASM filesystem - not for a file served
// from `public/`. Installing next to the acoustic model therefore does nothing: a copy sat
// in `public/sherpa/zipformer-et-en/lm.onnx` for days while the decoder held a different
// model entirely. Changing this file means rebuilding the WASM. See docs/BUILD_WASM.md.
const installTarget = resolve(process.cwd(), ".build/sherpa-onnx/wasm/asr/assets/lm.onnx");

for (const [label, path] of [
  ["train corpus", train],
  ["validation corpus", valid],
  ["token table", tokensPath]
]) {
  if (!existsSync(path)) {
    throw new Error(`Missing ${label}: ${path}`);
  }
}
// An empty validation split trains blind - every epoch reports a loss and none of them can
// be compared. It happens when the corpus holds too few DOCUMENTS for the 5% split to land
// on one, which is easy to do with a handful of large files.
if (statSync(valid).size === 0) {
  throw new Error(`${valid} is empty - the corpus has too few documents to split. Rebuild with more sources.`);
}

// Resolves with the exit code rather than throwing on it: training can finish its work and
// still die on the way out, and that difference matters here. See the checkpoint check.
function run(command, args) {
  return new Promise((done, fail) => {
    console.log(`\n$ ${command} ${args.join(" ")}\n`);
    const child = spawn(command, args, {
      stdio: "inherit",
      shell: false,
      // torch.onnx prints check marks and the console on this machine is CP1257, so without
      // this the export dies on UnicodeEncodeError after doing nothing wrong.
      env: { ...process.env, PYTHONIOENCODING: "utf-8" }
    });
    child.on("error", fail);
    child.on("close", (code) => done(code ?? 0));
  });
}

const startedAt = Date.now();
const elapsed = () => {
  const seconds = Math.round((Date.now() - startedAt) / 1000);
  return `${Math.floor(seconds / 3600)}h ${String(Math.floor((seconds % 3600) / 60)).padStart(2, "0")}m`;
};

const trainCode = await run(values.python, [
  "experiments/asr_lm/scripts/train_rnn_lm.py",
  "--train", train,
  "--valid", valid,
  "--tokens", tokensPath,
  "--output-dir", outputDir,
  "--device", values.device,
  "--epochs", values.epochs,
  ...(values["batch-size"] ? ["--batch-size", values["batch-size"]] : [])
]);

// Judge training by its output, not only by its exit code. On Windows a CUDA run can save
// the checkpoint, print it, and then die during interpreter teardown with 0xC0000409
// (3221226505) - work complete, exit ugly. Treating that as failure skips the export and
// leaves the previous model in place, which is the one thing this script exists to prevent.
// A missing or stale checkpoint is still a hard failure.
if (!existsSync(checkpoint)) {
  throw new Error(`Training exited ${trainCode} and ${checkpoint} is missing.`);
}
if (statSync(checkpoint).mtimeMs < startedAt) {
  throw new Error(`Training exited ${trainCode} and ${checkpoint} predates this run - nothing was trained.`);
}
if (trainCode !== 0) {
  console.warn(`\nTraining exited ${trainCode}, but the checkpoint was written during this run. Continuing to export.`);
}
console.log(`\nTrained in ${elapsed()}. Exporting.`);

const exportCode = await run(values.python, [
  "experiments/asr_lm/scripts/export_onnx.py",
  "--checkpoint", checkpoint,
  "--output", onnx
]);

if (!existsSync(onnx)) {
  throw new Error(`Export exited ${exportCode} and ${onnx} is missing.`);
}

const onnxAt = statSync(onnx).mtimeMs;
const checkpointAt = statSync(checkpoint).mtimeMs;
// The failure this catches is silent and costly: an export older than the checkpoint means
// the model under test is the previous one, and the numbers look like the training did
// nothing rather than like a stale file.
if (onnxAt < checkpointAt) {
  throw new Error(`${onnx} is older than ${checkpoint} - the export did not run against this training.`);
}

console.log(`\nDone in ${elapsed()}.`);
console.log(`  checkpoint: ${checkpoint}`);
console.log(`  onnx:       ${onnx} (${(statSync(onnx).size / 1024 / 1024).toFixed(1)} MiB)`);

if (values.install) {
  const { copyFile } = await import("node:fs/promises");
  // Refuse rather than create the directory. `.build/` is gitignored, so a missing assets
  // directory means the sherpa checkout is not there - and writing the model into a fresh
  // empty path would install it exactly nowhere, which is the failure this target was moved
  // to avoid.
  if (!existsSync(dirname(installTarget))) {
    throw new Error(
      `${dirname(installTarget)} does not exist - the sherpa-onnx checkout is missing. See docs/BUILD_WASM.md.`
    );
  }
  await copyFile(onnx, installTarget);
  console.log(`  installed:  ${installTarget}`);
  console.log("\nThe model is baked into the WASM package, so it is not live yet. Next:");
  console.log("  1. cd .build/sherpa-onnx && ./build-wasm-simd-asr.sh");
  console.log("  2. copy the four build outputs to public/sherpa/zipformer-et-en/ (BUILD_WASM.md step 5)");
  console.log("  3. point lmConfig at ./lm.onnx and select modified_beam_search in");
  console.log("     public/workers/sherpa-asr.worker.js - both were removed on 2026-08-30,");
  console.log("     see docs/TUNING.md for the measurement that removed them");
  console.log("  4. npm run build, then reload the extension");
} else {
  console.log(`\nNot installed. To put this model in the extension:`);
  console.log(`  node scripts/train-lm.mjs --install   (or copy it to ${installTarget})`);
}
