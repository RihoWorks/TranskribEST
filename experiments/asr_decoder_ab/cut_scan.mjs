// How often does a segment cut destroy the words it lands on, and does the decoder matter?
//
// Background. On a full file, beam search ended a segment mid-word ("...väed ja re") and the
// rest of the phrase never appeared in the next segment either - about 2 seconds of speech
// gone. Probing the same passage as an isolated window did NOT reproduce it: with the window
// starting at 235 s, greedy and beam cut at identical points and neither lost anything. So
// the loss depends on WHERE the cut happens to land, which drifts with everything decoded
// before it - not on the decoder in any direct way.
//
// This turns that anecdote into a rate. The same window is decoded from many slightly
// different start offsets, which shifts where the endpoints fall, and each run is checked
// for a phrase known to be in the audio. Two decoders x N offsets gives how often each one
// loses the phrase, and whether the difference between them is real or was one unlucky draw.
//
// Usage: node cut_scan.mjs <audio.wav> <windowStart> <windowEnd> "<phrase>" [--steps 12] [--threads 4]
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const sherpa = require("sherpa-onnx-node");
const here = path.dirname(fileURLToPath(import.meta.url));
const ASSETS = path.resolve(here, "../../models/streaming-zipformer-et-en");

const args = process.argv.slice(2);
const [wavPath, startArg, endArg, phrase] = args.filter((a) => !a.startsWith("--"));
const opt = (name, fallback) => {
  const i = args.indexOf(`--${name}`);
  return i >= 0 ? Number(args[i + 1]) : fallback;
};
const steps = opt("steps", 12);
const numThreads = opt("threads", 4);
if (!wavPath || !startArg || !endArg || !phrase) {
  console.error('usage: node cut_scan.mjs <audio.wav> <windowStart> <windowEnd> "<phrase>" [--steps 12]');
  process.exit(1);
}
const tokenText = readFileSync(path.join(ASSETS, "tokens.txt"), "utf8");
if (!["▁on ", "▁et ", "▁ja "].every((t) => tokenText.includes(t))) {
  console.error("tokens.txt does not look Estonian - wrong model directory.");
  process.exit(1);
}

const wave = sherpa.readWave(wavPath);
const SR = wave.sampleRate;

function configFor(decodingMethod) {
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
    enableEndpoint: true,
    rule1MinTrailingSilence: 2.4,
    rule2MinTrailingSilence: 2.2,
    rule3MinUtteranceLength: 20
  };
}

// One recognizer per decoder, reused across offsets: loading a 155 MB encoder twelve times
// would dominate the runtime and measure nothing.
const recognizers = {
  greedy_search: new sherpa.OnlineRecognizer(configFor("greedy_search")),
  modified_beam_search: new sherpa.OnlineRecognizer(configFor("modified_beam_search"))
};

function run(method, from, to) {
  const recognizer = recognizers[method];
  const stream = recognizer.createStream();
  const window = wave.samples.subarray(from, to);
  const parts = [];
  const cuts = [];
  const CHUNK = 1600;
  for (let offset = 0; offset < window.length; offset += CHUNK) {
    stream.acceptWaveform({ sampleRate: SR, samples: window.subarray(offset, offset + CHUNK) });
    while (recognizer.isReady(stream)) recognizer.decode(stream);
    if (recognizer.isEndpoint(stream)) {
      const text = recognizer.getResult(stream).text.trim();
      if (text) {
        parts.push(text);
        cuts.push(from / SR + offset / SR);
      }
      recognizer.reset(stream);
    }
  }
  stream.acceptWaveform({ sampleRate: SR, samples: new Float32Array(8000) });
  stream.inputFinished();
  while (recognizer.isReady(stream)) recognizer.decode(stream);
  const tail = recognizer.getResult(stream).text.trim();
  if (tail) parts.push(tail);
  return { text: parts.join(" "), cuts };
}

const norm = (s) => s.toLowerCase().replace(/[^\p{L}\p{N}\s]/gu, " ").replace(/\s+/g, " ").trim();
const wanted = norm(phrase);
const startSec = Number(startArg);
const endSec = Number(endArg);
// Sub-second steps: the point is to move where the cut lands, not to change the content.
const STEP = 0.17;

console.log(`window ${startSec}s..${endSec}s, ${steps} offsets ${STEP}s apart, looking for:`);
console.log(`  "${wanted}"\n`);
console.log("offset    greedy                beam");
const score = { greedy_search: 0, modified_beam_search: 0 };
for (let k = 0; k < steps; k += 1) {
  const shift = k * STEP;
  const from = Math.round((startSec + shift) * SR);
  const to = Math.round((endSec + shift) * SR);
  const row = [];
  for (const method of ["greedy_search", "modified_beam_search"]) {
    const { text, cuts } = run(method, from, to);
    const ok = norm(text).includes(wanted);
    if (ok) score[method] += 1;
    row.push(`${ok ? "kept" : "LOST"} (cuts ${cuts.map((c) => c.toFixed(1)).join(",") || "-"})`.padEnd(22));
  }
  console.log(`+${shift.toFixed(2)}s  ${row.join("")}`);
}
console.log("");
console.log(`kept the phrase:  greedy ${score.greedy_search}/${steps}   beam ${score.modified_beam_search}/${steps}`);
