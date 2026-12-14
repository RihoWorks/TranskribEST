// Decodes one time window four ways: {greedy, beam} x {endpointing on, off}.
//
// The question. On the full file, beam search cut a segment in the MIDDLE OF A WORD -
// "...väed ja re" - and the rest of the phrase never appeared in the next segment either.
// An endpoint is supposed to need 2.2 s of trailing silence, so it cannot legitimately fire
// mid-word. Two candidates:
//
//   a) the endpoint decision itself is wrong under beam search. IsEndpoint reads
//      num_trailing_blanks from GetMostProbable(true) - the LENGTH-NORMALISED best
//      hypothesis (hypothesis.h:123-125, log_prob divided by len(ys)). Normalising by
//      length favours shorter hypotheses, and a hypothesis that has been emitting blanks is
//      shorter, so the "best" hypothesis can be one that thinks the speaker stopped while
//      the speaker is still talking. The endpoint then fires mid-word and reset() throws
//      the tail away.
//   b) the harness reads the result too early, and the words are simply not decoded yet.
//
// Turning endpointing OFF distinguishes them. With no endpoints there is no reset, so if
// the phrase comes back intact under beam, the decoder was never the problem and (a) holds.
// If it is still missing, the loss is in decoding and (b) or something worse holds.
//
// Usage: node window_probe.mjs <audio.wav> <startSeconds> <endSeconds> [--threads 4]
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const sherpa = require("sherpa-onnx-node");
const here = path.dirname(fileURLToPath(import.meta.url));
const ASSETS = path.resolve(here, "../../models/streaming-zipformer-et-en");

const args = process.argv.slice(2);
const [wavPath, startArg, endArg] = args.filter((a) => !a.startsWith("--"));
const ti = args.indexOf("--threads");
const numThreads = ti >= 0 ? Number(args[ti + 1]) : 4;
if (!wavPath || !startArg || !endArg) {
  console.error("usage: node window_probe.mjs <audio.wav> <startSeconds> <endSeconds>");
  process.exit(1);
}
const tokenText = readFileSync(path.join(ASSETS, "tokens.txt"), "utf8");
if (!["▁on ", "▁et ", "▁ja "].every((t) => tokenText.includes(t))) {
  console.error("tokens.txt does not look Estonian - wrong model directory.");
  process.exit(1);
}

const wave = sherpa.readWave(wavPath);
const from = Math.max(0, Math.round(Number(startArg) * wave.sampleRate));
const to = Math.min(wave.samples.length, Math.round(Number(endArg) * wave.sampleRate));
const window = wave.samples.subarray(from, to);
console.log(`${path.basename(wavPath)}  ${startArg}s..${endArg}s  (${((to - from) / wave.sampleRate).toFixed(1)}s)\n`);

function configFor(decodingMethod, endpointing) {
  return {
    featConfig: { sampleRate: 16000, featureDim: 80 },
    modelConfig: {
      transducer: {
        encoder: path.join(ASSETS, "encoder.onnx"),
        decoder: path.join(ASSETS, "decoder.onnx"),
        joiner: path.join(ASSETS, "joiner.onnx")
      },
      tokens: path.join(ASSETS, "tokens.txt"),
      numThreads,
      provider: "cpu",
      debug: 0
    },
    decodingMethod,
    maxActivePaths: 4,
    enableEndpoint: endpointing,
    rule1MinTrailingSilence: 2.4,
    rule2MinTrailingSilence: 2.2,
    rule3MinUtteranceLength: 20
  };
}

function run(decodingMethod, endpointing) {
  const recognizer = new sherpa.OnlineRecognizer(configFor(decodingMethod, endpointing));
  const stream = recognizer.createStream();
  const parts = [];
  const cuts = [];
  const CHUNK = 1600;
  for (let offset = 0; offset < window.length; offset += CHUNK) {
    stream.acceptWaveform({ sampleRate: wave.sampleRate, samples: window.subarray(offset, offset + CHUNK) });
    while (recognizer.isReady(stream)) recognizer.decode(stream);
    if (endpointing && recognizer.isEndpoint(stream)) {
      const text = recognizer.getResult(stream).text.trim();
      if (text) {
        parts.push(text);
        cuts.push(offset / wave.sampleRate);
      }
      recognizer.reset(stream);
    }
  }
  stream.acceptWaveform({ sampleRate: wave.sampleRate, samples: new Float32Array(8000) });
  stream.inputFinished();
  while (recognizer.isReady(stream)) recognizer.decode(stream);
  const tail = recognizer.getResult(stream).text.trim();
  if (tail) parts.push(tail);
  return { parts, cuts };
}

for (const method of ["greedy_search", "modified_beam_search"]) {
  for (const endpointing of [true, false]) {
    const { parts, cuts } = run(method, endpointing);
    console.log(`=== ${method}  endpointing=${endpointing ? "ON" : "OFF"} ===`);
    if (cuts.length) {
      console.log(`    cuts at: ${cuts.map((c) => c.toFixed(1) + "s").join(", ")}`);
    }
    parts.forEach((p, i) => console.log(`    [${i}] ${p}`));
    console.log("");
  }
}
