// Build an embedding pool from an audio file, without a browser and without listening.
//
// Every pool in out/pools/ was produced by capturing a broadcast in real time with
// EXPORT_DIARIZATION_EMBEDDINGS on. That is why there are eleven of them and thirty
// annotated episodes: each one costs its own running time, and the batch automation ran
// aground on tab binding. This runs the SAME worker over a file instead.
//
// It does not re-implement the pipeline. It bundles src/workers/speaker.worker.ts as it
// ships and drives it through its real message protocol - INIT, DIARIZE_CHUNK per rolling
// window, then FINALIZE_OFFLINE_DIARIZATION - so what comes out is what a capture would
// have produced. Two things are changed at bundle time and both are environment rather
// than logic, listed in PATCHES below.
//
//   python decode_audio.py show.flac show.f32
//   node make_pool.mjs show.f32 ../out/pools/show.json
//
// The output is shaped like a transcript export (diagnostics.speakers.dump) so every
// existing harness reads it with no changes.
import { mkdirSync, readFileSync, writeFileSync, rmSync } from "node:fs";
import path from "node:path";
import { pathToFileURL, fileURLToPath } from "node:url";
import * as esbuild from "esbuild";

const ROOT = fileURLToPath(new URL("../../../", import.meta.url)).replace(/\\/g, "/").replace(/\/$/, "");
const PUBLIC = `${ROOT}/public`;

const [audioPath, outPath] = process.argv.slice(2);
if (!audioPath || !outPath) {
  throw new Error("usage: node make_pool.mjs <audio.f32> <out.json>");
}

// The chunking the offscreen document performs. Kept as constants here rather than
// imported because they live in offscreen.ts, which is not bundlable on its own.
const SAMPLE_RATE = 16000;
const WINDOW_SECONDS = 5;
const STEP_SECONDS = 0.5;
const FINAL_MIN_SECONDS = 1;

// Both of these are about WHERE FILES ARE, not about what the pass decides.
const PATCHES = [
  {
    // The dump is the whole point here, and the shipped default is off because it adds
    // megabytes to a file a user opens. Forced on for the harness.
    //
    // Matched loosely on purpose. It was pinned to the literal `= false;` and a batch died
    // five episodes from the end because the flag had been switched on in the working tree
    // for an unrelated capture. What this patch needs is the value it ENDS with, not the
    // one it started from.
    file: "speaker/constants.ts",
    from: /export const EXPORT_DIARIZATION_EMBEDDINGS = (true|false);/,
    to: "export const EXPORT_DIARIZATION_EMBEDDINGS = true;"
  },
  {
    // ORT is pointed at the extension's bundled wasm through an absolute URL that means
    // nothing outside a browser. Removed so onnxruntime-web resolves its own binaries the
    // way it does under Node - which is the same wasm build, from node_modules.
    file: "workers/speaker.worker.ts",
    from: /ort\.env\.wasm\.wasmPaths = \{[\s\S]*?\};/,
    to: "/* wasmPaths left to the Node default - see PATCHES in make_pool.mjs */"
  }
];

const scratch = path.join(ROOT, "node_modules", ".pool-harness");
mkdirSync(scratch, { recursive: true });
const bundlePath = path.join(scratch, "worker.mjs");

await esbuild.build({
  entryPoints: [`${ROOT}/src/workers/speaker.worker.ts`],
  bundle: true,
  format: "esm",
  platform: "node",
  outfile: bundlePath,
  // Left for Node to resolve: the bundled copy would drag in the browser wasm loader.
  external: ["onnxruntime-web"],
  logLevel: "silent",
  plugins: [
    {
      name: "harness-patches",
      setup(build) {
        build.onLoad({ filter: /\.ts$/ }, (args) => {
          const file = args.path.replace(/\\/g, "/");
          let text = readFileSync(args.path, "utf8");
          for (const patch of PATCHES) {
            if (!file.endsWith(patch.file)) {
              continue;
            }
            // Whether the pattern was FOUND, not whether the text changed. A patch that
            // rewrites `= true;` to `= true;` changes nothing and is still correct - the
            // point is the value it ends with. Checking for a change instead cost the last
            // episode of a batch, twice.
            if (!(typeof patch.from === "string" ? text.includes(patch.from) : patch.from.test(text))) {
              throw new Error(`patch did not apply in ${patch.file}: ${patch.from}`);
            }
            text = text.replace(patch.from, patch.to);
          }
          return { contents: text, loader: "ts" };
        });
      }
    }
  ]
});

// The worker's whole view of the outside world: a location it never really uses, a message
// listener, a way to post back, and fetch. Everything the worker asks for by absolute path
// is served out of public/ - which is exactly what the extension does.
const posted = [];
const listeners = [];
globalThis.self = {
  location: { href: "file:///worker.js" },
  addEventListener: (type, handler) => {
    if (type === "message") {
      listeners.push(handler);
    }
  },
  postMessage: (message) => posted.push(message)
};
globalThis.fetch = async (input) => {
  const url = new URL(String(input));
  const file = path.join(PUBLIC, decodeURIComponent(url.pathname));
  const bytes = readFileSync(file);
  return {
    ok: true,
    status: 200,
    headers: { get: () => String(bytes.length) },
    arrayBuffer: async () => bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength)
  };
};

await import(pathToFileURL(bundlePath).href);
const send = (message) => {
  for (const handler of listeners) {
    handler({ data: message });
  }
};

const raw = readFileSync(audioPath);
const audio = new Float32Array(raw.buffer, raw.byteOffset, Math.floor(raw.byteLength / 4));
const seconds = audio.length / SAMPLE_RATE;
console.log(`${path.basename(audioPath)}: ${seconds.toFixed(1)}s`);

const sessionId = 1;
send({ type: "CLEAR_CONTEXT", sessionId });
send({ type: "INIT" });
send({ type: "SET_SPEAKER_COUNT", speakerCount: 0 });
send({ type: "SET_SPEAKER_PROFILES", profiles: [] });

// The offscreen document keeps a rolling buffer, submits once it holds WINDOW_SECONDS and
// has STEP_SECONDS of new audio, then retains the window minus the step as overlap. In
// steady state that is a 5 s chunk every 0.5 s, of which the last 0.5 s is committed.
// Reproduced here exactly, minus the ways a live pass can fall behind and submit more.
const windowSamples = SAMPLE_RATE * WINDOW_SECONDS;
const stepSamples = SAMPLE_RATE * STEP_SECONDS;
const msOf = (samples) => (samples / SAMPLE_RATE) * 1000;

let committedTo = 0;
let chunks = 0;
for (let end = windowSamples; end <= audio.length; end += stepSamples) {
  const start = Math.max(0, end - windowSamples);
  send({
    type: "DIARIZE_CHUNK",
    sessionId,
    audio: audio.slice(start, end),
    chunkStartMs: msOf(start),
    commitStartMs: msOf(committedTo)
  });
  committedTo = end;
  chunks += 1;
  if (chunks % 200 === 0) {
    const done = (end / audio.length) * 100;
    process.stdout.write(`\r  ${done.toFixed(0)}%  (${chunks} chunks)`);
  }
}
// The tail the loop could not fill, submitted the way Stop does.
if (audio.length - committedTo >= SAMPLE_RATE * FINAL_MIN_SECONDS) {
  const start = Math.max(0, audio.length - windowSamples);
  send({
    type: "DIARIZE_CHUNK",
    sessionId,
    audio: audio.slice(start),
    chunkStartMs: msOf(start),
    commitStartMs: msOf(committedTo)
  });
  chunks += 1;
}
process.stdout.write(`\r  ${chunks} chunks submitted\n`);

send({ type: "FINALIZE_OFFLINE_DIARIZATION", requestId: 1, sessionId, globalCluster: true, final: true });

// The worker chains chunk work onto one promise and the finalize behind it, so the pass is
// over when the diagnostics arrive. Polled rather than awaited: the chain is internal.
const deadline = Date.now() + 60 * 60 * 1000;
let diagnostics;
while (Date.now() < deadline) {
  diagnostics = posted.find((message) => message.type === "DIARIZATION_DIAGNOSTICS");
  if (diagnostics) {
    break;
  }
  await new Promise((resolve) => setTimeout(resolve, 200));
}
if (!diagnostics) {
  throw new Error("no DIARIZATION_DIAGNOSTICS within the hour");
}

const turns = posted.find((message) => message.type === "OFFLINE_DIARIZATION_TURNS");
// The turns carry the answer, so write them as `lines`. evaluate_der.py reads startMs,
// endMs and speakerId off each line and needs nothing else - the text and the labels
// belong to a transcript this harness never produces. Without this the pool holds the
// embeddings and the times but not which speaker each one was assigned to, and DER cannot
// be computed from it at all.
const lines = (turns?.turns ?? []).map((turn) => ({
  startMs: turn.startMs,
  endMs: turn.endMs,
  speakerId: turn.speakerId,
  speaker: turn.speakerLabel
}));
mkdirSync(path.dirname(outPath), { recursive: true });
writeFileSync(
  outPath,
  JSON.stringify(
    {
      note: "Built offline by make_pool.mjs: embeddings plus diarized turns, no transcript text.",
      source: path.basename(audioPath),
      diagnostics: { speakers: diagnostics.diagnostics },
      lines
    },
    null,
    1
  )
);
rmSync(scratch, { recursive: true, force: true });

const dump = diagnostics.diagnostics.dump;
console.log(
  `  ${diagnostics.diagnostics.clusters} clusters, ${dump?.count ?? 0} segments, ` +
    `${turns?.turns?.length ?? 0} turns -> ${outPath}`
);
