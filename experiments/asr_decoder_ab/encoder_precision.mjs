// Does an fp32 ENCODER change the transcript, and what does it cost in time?
//
// precision_probe.mjs moved the decoder and joiner and left the encoder alone, because the
// encoder is the only one whose size decides whether it can ship at all: 155 MB int8 against
// 593 MB fp32, inside a browser. That made it a size question, and it was never measured.
//
// This measures it. Both arms use the shipped fp32 decoder and joiner, so the encoder is the
// only variable.
//
// The timing here answers ONE of the two questions and not the other. This is
// sherpa-onnx-node - native ONNX Runtime - while the extension runs single-threaded WASM, so
// the absolute seconds mean nothing for the browser. The RATIO between the arms does mean
// something: an encoder several times slower natively cannot keep up in WASM either, and the
// browser test can be skipped.
//
// Usage: node encoder_precision.mjs <wav|flac-derived wav> [--threads N]
import { existsSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const sherpa = require("sherpa-onnx-node");
const here = path.dirname(fileURLToPath(import.meta.url));
const SHIPPED = path.resolve(here, "../../models/streaming-zipformer-et-en");
const FP32 = path.resolve(here, "fp32");

const args = process.argv.slice(2);
const wavPath = args.find((a) => !a.startsWith("--"));
const ti = args.indexOf("--threads");
const numThreads = ti >= 0 ? Number(args[ti + 1]) : 1;
const TAIL_PADDING_SECONDS = 0.6; // as shipped
if (!wavPath || !existsSync(path.join(FP32, "encoder.onnx"))) {
  console.error("usage: node encoder_precision.mjs <audio.wav> [--threads N]  (needs fp32/encoder.onnx)");
  process.exit(1);
}

function configFor(encoderDir) {
  return {
    featConfig: { sampleRate: 16000, featureDim: 80 },
    modelConfig: {
      transducer: {
        encoder: path.join(encoderDir, "encoder.onnx"),
        // Both arms take the shipped fp32 decoder and joiner: the encoder is the variable.
        decoder: path.join(SHIPPED, "decoder.onnx"),
        joiner: path.join(SHIPPED, "joiner.onnx")
      },
      tokens: path.join(SHIPPED, "tokens.txt"),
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

function transcribe(label, encoderDir) {
  // Model load is timed apart from decoding: a 593 MB graph takes real time to parse, and
  // that is a startup cost, not a real-time-factor cost.
  const t0 = Date.now();
  const recognizer = new sherpa.OnlineRecognizer(configFor(encoderDir));
  const loadSeconds = (Date.now() - t0) / 1000;
  const t1 = Date.now();
  const stream = recognizer.createStream();
  const segments = [];
  for (let offset = 0; offset < wave.samples.length; offset += CHUNK) {
    stream.acceptWaveform({ sampleRate: SR, samples: wave.samples.subarray(offset, offset + CHUNK) });
    while (recognizer.isReady(stream)) recognizer.decode(stream);
    if (!recognizer.isEndpoint(stream)) continue;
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
  return { label, segments, loadSeconds, seconds: (Date.now() - t1) / 1000 };
}

const audioSeconds = wave.samples.length / SR;
const runs = [transcribe("int8 encoder (shipped)", SHIPPED), transcribe("fp32 encoder", FP32)];

console.log(`${path.basename(wavPath)}  ${audioSeconds.toFixed(1)}s audio  ${numThreads} thread(s)\n`);
console.log("config                     segs   words    load    decode      RTF");
for (const r of runs) {
  const words = r.segments.join(" ").split(/\s+/).filter(Boolean).length;
  console.log(
    `${r.label.padEnd(25)} ${String(r.segments.length).padStart(5)} ${String(words).padStart(7)}  ` +
      `${r.loadSeconds.toFixed(1).padStart(5)}s  ${r.seconds.toFixed(1).padStart(6)}s   ${(r.seconds / audioSeconds).toFixed(3)}`
  );
}
const ratio = runs[1].seconds / runs[0].seconds;
console.log(`\nfp32 encoder is ${ratio.toFixed(2)}x the decode time of int8`);

// Word-level agreement, the same LCS the decoder/joiner probe used.
const norm = (s) => s.toLowerCase().replace(/[^\p{L}\p{N}\s]/gu, " ").split(/\s+/).filter(Boolean);
const A = norm(runs[0].segments.join(" "));
const B = norm(runs[1].segments.join(" "));
const dp = Array.from({ length: A.length + 1 }, () => new Int32Array(B.length + 1));
for (let i = A.length - 1; i >= 0; i -= 1) {
  for (let j = B.length - 1; j >= 0; j -= 1) {
    dp[i][j] = A[i] === B[j] ? dp[i + 1][j + 1] + 1 : Math.max(dp[i + 1][j], dp[i][j + 1]);
  }
}
const common = dp[0][0];
const longest = Math.max(A.length, B.length);
console.log(`words in common: ${common} of ${longest} (${((common / longest) * 100).toFixed(1)}%)`);

if (process.env.DUMP) {
  const { writeFileSync } = await import("node:fs");
  writeFileSync(process.env.DUMP, JSON.stringify({ wav: wavPath, audioSeconds, numThreads, runs }, null, 1), "utf8");
}
