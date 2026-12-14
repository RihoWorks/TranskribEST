// Why does "grouped N words but the text has N-1" still happen?
//
// The worker rejects a batch's word timing when grouping the recognizer's tokens into words
// disagrees with the word count of result.text. A previous fix made the grouping split on
// whitespace instead of on "does this token begin with a space", which removed one cause.
// The rejection rate went UP afterwards, so something else produces the same shape.
//
// This replays the SHIPPED grouping (copied verbatim below, minus the clock handling, which
// cannot change a word COUNT) against real recognizer output and prints the tokens of every
// batch where the two counts disagree. Node runs the same ONNX files the WASM build carries,
// so the tokens are the same tokens.
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const sherpa = require("sherpa-onnx-node");
const here = path.dirname(fileURLToPath(import.meta.url));
const MODEL = path.resolve(here, "../../models/streaming-zipformer-et-en");
const wavPath = process.argv[2];

// As shipped, sherpa-asr.worker.js.
const collapseWhitespace = (text) => text.replace(/\s+/g, " ").trim();

// As shipped, the word-boundary half of timedWordsFor(). Times are irrelevant to the count,
// so this returns the word TEXTS only.
function groupWords(tokens) {
  const words = [];
  let startsWord = true;
  for (let i = 0; i < tokens.length; i += 1) {
    const pieces = tokens[i].split(/\s+/);
    for (let p = 0; p < pieces.length; p += 1) {
      if (p > 0 || pieces[p] === "") startsWord = true;
      if (pieces[p] === "") continue;
      if (startsWord || words.length === 0) words.push(pieces[p]);
      else words[words.length - 1] += pieces[p];
      startsWord = false;
    }
  }
  return words;
}

const recognizer = new sherpa.OnlineRecognizer({
  featConfig: { sampleRate: 16000, featureDim: 80 },
  modelConfig: {
    transducer: {
      encoder: path.join(MODEL, "encoder.onnx"),
      decoder: path.join(MODEL, "decoder.onnx"),
      joiner: path.join(MODEL, "joiner.onnx")
    },
    tokens: path.join(MODEL, "tokens.txt"),
    numThreads: 4,
    provider: "cpu",
    debug: 0
  },
  decodingMethod: "greedy_search",
  maxActivePaths: 4,
  enableEndpoint: true,
  rule1MinTrailingSilence: 2.4,
  rule2MinTrailingSilence: 2.2,
  rule3MinUtteranceLength: 20
});

const wave = sherpa.readWave(wavPath);
const SR = wave.sampleRate;
const CHUNK = 1600;
const stream = recognizer.createStream();

let batches = 0;
let mismatches = 0;
let endpoints = 0;
let emptyEndpoints = 0;
const shapes = new Map();
const byWhere = new Map();
const missWhere = new Map();
const samples = [];

function check(result, where = "final") {
  const tokens = result.tokens || [];
  const times = result.timestamps || [];
  if (tokens.length === 0 || tokens.length !== times.length) return;
  batches += 1;
  byWhere.set(where, (byWhere.get(where) ?? 0) + 1);
  const text = collapseWhitespace(result.text || "");
  const textWords = text ? text.split(" ") : [];
  const grouped = groupWords(tokens);
  if (grouped.length === textWords.length) return;
  mismatches += 1;
  missWhere.set(where, (missWhere.get(where) ?? 0) + 1);
  const delta = grouped.length - textWords.length;
  shapes.set(delta, (shapes.get(delta) ?? 0) + 1);
  if (samples.length >= 12) return;
  // Find the first place the two sequences diverge - that is where the extra boundary is.
  let i = 0;
  while (i < grouped.length && i < textWords.length && grouped[i] === textWords[i]) i += 1;
  samples.push({
    where,
    delta,
    at: i,
    grouped: grouped.slice(Math.max(0, i - 2), i + 4),
    text: textWords.slice(Math.max(0, i - 2), i + 4),
    tokens: tokens.slice(Math.max(0, i - 4), i + 6),
    rawText: JSON.stringify((result.text || "").slice(Math.max(0, text.indexOf(textWords[Math.max(0, i - 2)] ?? "")), 120))
  });
}

// The worker asks for timing at TWO places, and they see different results: the endpoint
// path below, and the mid-utterance soft commit, which reads a result that is still growing.
// Both are checked here, tagged, because the live log shows the soft commit rejecting more.
const VOLATILE_TAIL_WORDS = 3;
const SOFT_SEGMENT_WORDS = 8;
let committedWordCount = 0;

for (let offset = 0; offset < wave.samples.length; offset += CHUNK) {
  stream.acceptWaveform({ sampleRate: SR, samples: wave.samples.subarray(offset, offset + CHUNK) });
  while (recognizer.isReady(stream)) recognizer.decode(stream);
  if (!recognizer.isEndpoint(stream)) {
    // Same trigger the worker uses, so the sample is the same population.
    const partial = recognizer.getResult(stream);
    const words = collapseWhitespace(partial.text || "");
    const count = words ? words.split(" ").length : 0;
    const stableCount = count - VOLATILE_TAIL_WORDS;
    if (stableCount - committedWordCount >= SOFT_SEGMENT_WORDS) {
      check(partial, "soft");
      committedWordCount = stableCount;
    }
    continue;
  }
  committedWordCount = 0;
  stream.acceptWaveform({ sampleRate: SR, samples: new Float32Array(Math.floor(SR * 0.6)) });
  while (recognizer.isReady(stream)) recognizer.decode(stream);
  const fin = recognizer.getResult(stream);
  endpoints += 1;
  const finText = collapseWhitespace(fin.text || "");
  if (!finText) emptyEndpoints += 1;
  check(fin, "final");
  recognizer.reset(stream);
}
stream.acceptWaveform({ sampleRate: SR, samples: new Float32Array(8000) });
stream.inputFinished();
while (recognizer.isReady(stream)) recognizer.decode(stream);
check(recognizer.getResult(stream), "final");

console.log(`endpoints: ${endpoints}, of which EMPTY (no words to time): ${emptyEndpoints} (${((emptyEndpoints/endpoints)*100).toFixed(0)}%)`);
console.log(`${path.basename(wavPath)}: ${batches} batches, ${mismatches} mismatched (${((mismatches / batches) * 100).toFixed(1)}%)`);
console.log(`by call site: ${[...byWhere].map(([w,n])=>`${w} ${missWhere.get(w)??0}/${n}`).join(", ")}`);
console.log(`by delta (grouped - text): ${[...shapes].map(([d, n]) => `${d >= 0 ? "+" : ""}${d}: ${n}`).join(", ") || "(none)"}`);
for (const s of samples) {
  console.log(`\n  delta ${s.delta >= 0 ? "+" : ""}${s.delta}, diverges at word ${s.at}`);
  console.log(`    tokens : ${JSON.stringify(s.tokens)}`);
  console.log(`    grouped: ${JSON.stringify(s.grouped)}`);
  console.log(`    text   : ${JSON.stringify(s.text)}`);
}
