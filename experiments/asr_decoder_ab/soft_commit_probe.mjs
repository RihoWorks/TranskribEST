// What does the live soft-commit cost, compared with reading the settled hypothesis?
//
// The extension does not show what the decoder finally believes. sherpa-asr.worker.js emits
// words as they age out of the tail: stableCount = words.length - VOLATILE_TAIL_WORDS (3),
// flushed once SOFT_SEGMENT_WORDS (8) have piled up, and a committed word is never revised.
// A streaming transducer, though, revises recent words all the time - that is what the
// volatile tail is for - and three words of protection is a guess, not a measurement.
//
// Proper names are exactly the words a decoder revises late: they are rare, and the model
// needs the words after them to settle. So if three words is too few, names are what breaks,
// and the symptom is one name spelled several ways in one transcript. The live sports
// transcript had six spellings of one surname; the offline read of a news episode had all
// the names right. That comparison is worthless on its own - different material, different
// audio path - so this measures the ONE difference that can be isolated.
//
// Both transcripts come from a SINGLE decode pass over the same audio, so nothing else can
// differ: same model, same endpoints, same padding. The only variable is when the text was
// read.
//
//   settled - the utterance's result, read at the endpoint after tail padding
//   live    - the same words, but frozen when the worker would have committed them
//
// Usage: node soft_commit_probe.mjs <audio.wav> [--tail 3] [--batch 8] [--threads 4]
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const sherpa = require("sherpa-onnx-node");
const here = path.dirname(fileURLToPath(import.meta.url));
const ASSETS = path.resolve(here, "../../models/streaming-zipformer-et-en");

const args = process.argv.slice(2);
const wavPath = args.find((a) => !a.startsWith("--"));
const opt = (n, d) => {
  const i = args.indexOf(`--${n}`);
  return i >= 0 ? Number(args[i + 1]) : d;
};
// The shipped values.
const VOLATILE_TAIL_WORDS = opt("tail", 3);
const SOFT_SEGMENT_WORDS = opt("batch", 8);
const TAIL_PADDING_SECONDS = 0.6;
const numThreads = opt("threads", 4);
if (!wavPath) {
  console.error("usage: node soft_commit_probe.mjs <audio.wav> [--tail 3] [--batch 8]");
  process.exit(1);
}
const tokenText = readFileSync(path.join(ASSETS, "tokens.txt"), "utf8");
if (!["▁on ", "▁et ", "▁ja "].every((t) => tokenText.includes(t))) {
  console.error("tokens.txt does not look Estonian - wrong model directory.");
  process.exit(1);
}

const recognizer = new sherpa.OnlineRecognizer({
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
const collapse = (s) => s.replace(/\s+/g, " ").trim();

const stream = recognizer.createStream();
const settled = [];
const live = [];
let committed = []; // words already frozen in this utterance

for (let offset = 0; offset < wave.samples.length; offset += CHUNK) {
  stream.acceptWaveform({ sampleRate: SR, samples: wave.samples.subarray(offset, offset + CHUNK) });
  while (recognizer.isReady(stream)) recognizer.decode(stream);

  if (recognizer.isEndpoint(stream)) {
    stream.acceptWaveform({ sampleRate: SR, samples: new Float32Array(Math.floor(SR * TAIL_PADDING_SECONDS)) });
    while (recognizer.isReady(stream)) recognizer.decode(stream);
    const finalText = collapse(recognizer.getResult(stream).text || "");
    const finalWords = finalText ? finalText.split(" ") : [];
    settled.push(finalWords);
    // The worker emits the remainder past whatever was already committed. Words the
    // decoder revised after committing them are NOT re-sent - the panel keeps the old
    // ones - so the live transcript is the committed prefix plus the fresh remainder.
    live.push([...committed, ...finalWords.slice(committed.length)]);
    committed = [];
    recognizer.reset(stream);
    continue;
  }

  const text = collapse(recognizer.getResult(stream).text || "");
  const words = text ? text.split(" ") : [];
  const stableCount = words.length - VOLATILE_TAIL_WORDS;
  if (stableCount - committed.length >= SOFT_SEGMENT_WORDS) {
    committed = words.slice(0, stableCount);
  }
}
stream.acceptWaveform({ sampleRate: SR, samples: new Float32Array(8000) });
stream.inputFinished();
while (recognizer.isReady(stream)) recognizer.decode(stream);
const tailText = collapse(recognizer.getResult(stream).text || "");
if (tailText) {
  const w = tailText.split(" ");
  settled.push(w);
  live.push([...committed, ...w.slice(committed.length)]);
}

const flat = (a) => a.flat();
const S = flat(settled);
const L = flat(live);
console.log(`${path.basename(wavPath)}  tail=${VOLATILE_TAIL_WORDS} batch=${SOFT_SEGMENT_WORDS}\n`);
console.log(`settled: ${S.length} words   live: ${L.length} words   utterances: ${settled.length}`);

// Word-by-word within each utterance: the live transcript can only differ where a committed
// word was later revised, so a positional comparison is exact here, no alignment needed.
let differing = 0;
const examples = [];
for (let u = 0; u < settled.length; u += 1) {
  const s = settled[u];
  const l = live[u];
  for (let i = 0; i < Math.min(s.length, l.length); i += 1) {
    if (s[i] !== l[i]) {
      differing += 1;
      if (examples.length < 25) {
        examples.push(`utt ${u} word ${i}:  live "${l[i]}"  ->  settled "${s[i]}"`);
      }
    }
  }
}
console.log(`\nwords the decoder revised AFTER the live transcript had frozen them: ${differing}` +
  ` (${((differing / S.length) * 100).toFixed(2)}% of all words)`);
for (const e of examples) console.log(`  ${e}`);

// Capitalised words are a rough stand-in for proper names, and the claim being tested is
// specifically about names, not about words in general.
const isName = (w) => /^[A-ZÄÖÜÕŠŽ][a-zäöüõšž]/.test(w);
let nameWords = 0;
let nameRevised = 0;
for (let u = 0; u < settled.length; u += 1) {
  const s = settled[u];
  const l = live[u];
  for (let i = 0; i < Math.min(s.length, l.length); i += 1) {
    if (!isName(s[i])) continue;
    nameWords += 1;
    if (s[i] !== l[i]) nameRevised += 1;
  }
}
console.log(`\ncapitalised words: ${nameWords}, of which revised after freezing: ${nameRevised}` +
  (nameWords ? ` (${((nameRevised / nameWords) * 100).toFixed(1)}%)` : ""));
