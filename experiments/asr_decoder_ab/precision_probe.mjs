// Does an fp32 decoder and joiner change the transcript, with the int8 encoder left alone?
//
// The shipped model is int8 throughout: 312 DynamicQuantizeLinear and 344 MatMulInteger in
// the encoder, and one of each in the decoder and joiner. Quantisation error does not spread
// evenly - it costs precision on LOW-MARGIN decisions, which is where rare words, proper
// names and torn words all live.
//
// The encoder is the one that cannot be moved: 155 MB int8 against ~500 MB fp32, in a
// browser. The decoder and joiner are 0.8 and 0.5 MB, and their fp32 versions are 3.1 and
// 2.1 MB - nothing, in a package that already carries 155 MB. And the joiner is where the
// final per-token score is computed, so quantisation error there lands directly on the
// choice between one token and another.
//
// sherpa loads the three as separate ONNX files and passes float tensors between them, so
// mixing precisions needs no conversion and no repackaging - which is the point of measuring
// it here, in node, before anyone rebuilds a WASM bundle.
//
// Usage: node precision_probe.mjs <audio.wav> [--threads 4]
import { existsSync, readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const sherpa = require("sherpa-onnx-node");
const here = path.dirname(fileURLToPath(import.meta.url));
const INT8 = path.resolve(here, "../../models/streaming-zipformer-et-en");
const FP32 = path.resolve(here, "fp32");

const args = process.argv.slice(2);
const wavPath = args.find((a) => !a.startsWith("--"));
const ti = args.indexOf("--threads");
const numThreads = ti >= 0 ? Number(args[ti + 1]) : 4;
const TAIL_PADDING_SECONDS = 0.6; // as shipped
if (!wavPath) {
  console.error("usage: node precision_probe.mjs <audio.wav> [--threads 4]");
  process.exit(1);
}
for (const f of ["decoder.onnx", "joiner.onnx"]) {
  if (!existsSync(path.join(FP32, f))) {
    console.error(`missing ${path.join(FP32, f)} - download the fp32 pair first`);
    process.exit(1);
  }
}

function configFor(decoderDir, joinerDir) {
  return {
    featConfig: { sampleRate: 16000, featureDim: 80 },
    modelConfig: {
      transducer: {
        // The encoder stays int8 in both arms: it is the only one whose size matters.
        encoder: path.join(INT8, "encoder.onnx"),
        decoder: path.join(decoderDir, "decoder.onnx"),
        joiner: path.join(joinerDir, "joiner.onnx")
      },
      tokens: path.join(INT8, "tokens.txt"),
      numThreads,
      provider: "cpu",
      debug: 0
    },
    decodingMethod: "greedy_search",
    maxActivePaths: 4,
    enableEndpoint: true,
    rule1MinTrailingSilence: 2.4,
    rule2MinTrailingSilence: 2.2,
    rule3MinUtteranceLength: 20
  };
}

const wave = sherpa.readWave(wavPath);
const SR = wave.sampleRate;
const CHUNK = 1600;

function transcribe(label, decoderDir, joinerDir) {
  const started = Date.now();
  const recognizer = new sherpa.OnlineRecognizer(configFor(decoderDir, joinerDir));
  const stream = recognizer.createStream();
  const segments = [];
  for (let offset = 0; offset < wave.samples.length; offset += CHUNK) {
    stream.acceptWaveform({ sampleRate: SR, samples: wave.samples.subarray(offset, offset + CHUNK) });
    while (recognizer.isReady(stream)) recognizer.decode(stream);
    if (!recognizer.isEndpoint(stream)) continue;
    // Pad and drain before reading, as finalizeStream() does.
    stream.acceptWaveform({ sampleRate: SR, samples: new Float32Array(Math.floor(SR * TAIL_PADDING_SECONDS)) });
    while (recognizer.isReady(stream)) recognizer.decode(stream);
    const text = (recognizer.getResult(stream).text || "").trim();
    if (text) segments.push(text);
    recognizer.reset(stream);
  }
  stream.acceptWaveform({ sampleRate: SR, samples: new Float32Array(8000) });
  stream.inputFinished();
  while (recognizer.isReady(stream)) recognizer.decode(stream);
  const tail = (recognizer.getResult(stream).text || "").trim();
  if (tail) segments.push(tail);
  return { label, segments, seconds: (Date.now() - started) / 1000 };
}

// Real Estonian words of one to three letters, so they are not counted as debris. Anything
// else that short, sitting in running text, is the tail of a word the decoder tore in half.
const REAL = new Set(
  ("a ah aa ai aga ei et ja jah ju ka kah kas kes kui kus küll ma me mis mu nad nii no nüüd oh oi ok oli on ons " +
    "sa see sel siin siis st su ta te teil tal to tuli va vaid veel viis või üks üle ära ning ega end eks isegi " +
    "kaks kolm neli viis kuus üht ise")
    .split(/\s+/)
);
function tornWords(text) {
  const words = text.split(/\s+/).filter(Boolean);
  const hits = [];
  for (let i = 1; i < words.length; i += 1) {
    const bare = words[i].toLowerCase().replace(/[^\p{L}]/gu, "");
    if (!bare || bare.length > 3 || REAL.has(bare)) continue;
    if (!/^[a-zäöüõšž]/.test(words[i])) continue;
    hits.push(`${words[i - 1]} | ${words[i]}`);
  }
  return hits;
}

const runs = [
  transcribe("int8 (shipped)", INT8, INT8),
  transcribe("fp32 decoder+joiner", FP32, FP32)
];

console.log(`${path.basename(wavPath)}  ${(wave.samples.length / SR).toFixed(1)}s  ${numThreads} threads\n`);
console.log("config                    segs   words   torn words   time");
const texts = {};
for (const r of runs) {
  const text = r.segments.join(" ");
  texts[r.label] = text;
  const torn = tornWords(text);
  console.log(
    `${r.label.padEnd(24)} ${String(r.segments.length).padStart(5)} ${String(text.split(/\s+/).filter(Boolean).length).padStart(7)} ` +
      `${String(torn.length).padStart(12)}   ${r.seconds.toFixed(1)}s`
  );
}
console.log("");
for (const r of runs) {
  const torn = tornWords(texts[r.label]);
  console.log(`  ${r.label}:`);
  console.log(torn.length ? torn.slice(0, 12).map((t) => `    ${t}`).join("\n") : "    (none)");
}

// Word-level differences between the two arms, so the size of the change is visible even
// where it is not a torn word.
const norm = (s) => s.toLowerCase().replace(/[^\p{L}\p{N}\s]/gu, " ").split(/\s+/).filter(Boolean);
const A = norm(texts["int8 (shipped)"]);
const B = norm(texts["fp32 decoder+joiner"]);
const n = A.length;
const m = B.length;
const dp = Array.from({ length: n + 1 }, () => new Int32Array(m + 1));
for (let i = n - 1; i >= 0; i -= 1) {
  for (let j = m - 1; j >= 0; j -= 1) {
    dp[i][j] = A[i] === B[j] ? dp[i + 1][j + 1] + 1 : Math.max(dp[i + 1][j], dp[i][j + 1]);
  }
}
console.log(`\nwords in common: ${dp[0][0]} of ${Math.max(n, m)} (${((dp[0][0] / Math.max(n, m)) * 100).toFixed(1)}%)`);
