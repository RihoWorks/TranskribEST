// Boots the SHIPPED WASM package in node and transcribes a few seconds of audio.
//
// This exists because scripts/repack_wasm_model.py rewrites a 160 MB binary by hand -
// concatenating payloads and patching byte offsets in the loader's manifest. Byte-for-byte
// verification against the source files proves the packing is consistent; it does not prove
// emscripten's loader accepts it, that the ONNX graphs inside still load, or that a mixed
// int8/fp32 transducer runs at all. Only starting it does that.
//
// Deliberately the shipped package under public/, not the plain .onnx files in models/ -
// the whole point is to exercise the artifact the extension actually ships.
//
// Usage: node wasm_smoke.mjs <audio.wav> [seconds]
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const here = path.dirname(fileURLToPath(import.meta.url));
// Overridable so the ORIGINAL package can be booted as a control: if the pre-repack
// package fails here too, the failure is this harness, not the repack.
const pkgArg = process.argv.indexOf("--pkg");
const PKG = pkgArg >= 0 ? path.resolve(process.argv[pkgArg + 1]) : path.resolve(here, "../../public/sherpa/zipformer-et-en");

const wavPath = process.argv.slice(2).find((a) => !a.startsWith("--") && !path.resolve(a).includes("zipformer"));
const seconds = Number(process.argv[3] ?? 30);
if (!wavPath) {
  console.error("usage: node wasm_smoke.mjs <audio.wav> [seconds]");
  process.exit(1);
}

// Minimal 16-bit PCM WAV reader: this must not depend on sherpa-onnx-node, or the test
// would be reading the model through a different runtime than the one it is testing.
function readWav(file) {
  const buf = readFileSync(file);
  if (buf.toString("latin1", 0, 4) !== "RIFF") throw new Error("not a RIFF file");
  let offset = 12;
  let fmt;
  while (offset + 8 <= buf.length) {
    const id = buf.toString("latin1", offset, offset + 4);
    const size = buf.readUInt32LE(offset + 4);
    if (id === "fmt ") {
      fmt = { channels: buf.readUInt16LE(offset + 10), sampleRate: buf.readUInt32LE(offset + 12), bits: buf.readUInt16LE(offset + 22) };
    } else if (id === "data") {
      if (!fmt) throw new Error("data chunk before fmt");
      if (fmt.bits !== 16) throw new Error(`expected 16-bit PCM, got ${fmt.bits}`);
      const count = Math.floor(size / 2);
      const samples = new Float32Array(count);
      for (let i = 0; i < count; i += 1) samples[i] = buf.readInt16LE(offset + 8 + i * 2) / 32768;
      return { ...fmt, samples };
    }
    offset += 8 + size + (size % 2);
  }
  throw new Error("no data chunk");
}

const wave = readWav(wavPath);
console.log(`${path.basename(wavPath)}  ${wave.sampleRate} Hz  ${wave.channels}ch  using first ${seconds}s`);
console.log(`package: ${PKG}\n`);

// The package's .js files are CommonJS, but this repo's package.json declares "type":
// "module", so node refuses to require() them from here. Copies with a .cjs extension in
// experiments/asr_decoder_ab/cjs/ sidestep that without touching the shipped package;
// locateFile still points every binary lookup back at public/, so the .wasm and .data under
// test are the real ones.
const CJS = path.join(here, "cjs");
const { createOnlineRecognizer } = require(path.join(CJS, "sherpa-onnx-asr.cjs"));

// Mirrors buildRecognizerConfig() in public/workers/sherpa-asr.worker.js.
const config = {
  featConfig: { sampleRate: 16000, featureDim: 80 },
  modelConfig: {
    transducer: { encoder: "./encoder.onnx", decoder: "./decoder.onnx", joiner: "./joiner.onnx" },
    paraformer: { encoder: "", decoder: "" },
    zipformer2Ctc: { model: "" },
    nemoCtc: { model: "" },
    toneCtc: { model: "" },
    tokens: "./tokens.txt",
    numThreads: 1,
    provider: "cpu",
    debug: 0,
    modelType: "",
    modelingUnit: "cjkchar",
    bpeVocab: ""
  },
  decodingMethod: "greedy_search",
  maxActivePaths: 4,
  enableEndpoint: 1,
  rule1MinTrailingSilence: 2.4,
  rule2MinTrailingSilence: 2.2,
  rule3MinUtteranceLength: 20,
  hotwordsFile: "",
  hotwordsScore: 1.5,
  ctcFstDecoderConfig: { graph: "", maxActive: 3000 },
  ruleFsts: "",
  ruleFars: ""
};

const started = Date.now();
const Module = {
  locateFile: (p) => path.join(PKG, p),
  print: () => {},
  // NOT silenced: a model that fails to load says so here and nowhere else.
  printErr: (m) => console.error("[wasm]", m),
  onRuntimeInitialized() {
    console.log(`runtime initialized in ${((Date.now() - started) / 1000).toFixed(1)}s`);
    let recognizer;
    try {
      recognizer = createOnlineRecognizer(Module, config);
    } catch (error) {
      console.error("FAILED to create recognizer:", error);
      process.exit(1);
    }
    const stream = recognizer.createStream();
    const take = Math.min(wave.samples.length, Math.floor(wave.sampleRate * seconds));
    const CHUNK = 1600;
    for (let offset = 0; offset < take; offset += CHUNK) {
      stream.acceptWaveform(wave.sampleRate, wave.samples.subarray(offset, Math.min(offset + CHUNK, take)));
      while (recognizer.isReady(stream)) recognizer.decode(stream);
    }
    stream.acceptWaveform(wave.sampleRate, new Float32Array(Math.floor(wave.sampleRate * 0.6)));
    while (recognizer.isReady(stream)) recognizer.decode(stream);
    const text = recognizer.getResult(stream).text.trim();
    console.log(`\n--- transcript of the first ${seconds}s ---\n${text || "(empty)"}`);
    clearInterval(alive);
    process.exit(text ? 0 : 1);
  }
};
globalThis.Module = Module;
// Emscripten initialises asynchronously and registers no handle node considers work, so
// without this the process reaches the end of the main module and exits 0 having tested
// nothing - which it did, silently, on the first attempt.
const alive = setInterval(() => {}, 1000);
setTimeout(() => {
  console.error("runtime did not initialize within 120s");
  process.exit(1);
}, 120_000);
require(path.join(CJS, "sherpa-onnx-wasm-main-asr.cjs"));
