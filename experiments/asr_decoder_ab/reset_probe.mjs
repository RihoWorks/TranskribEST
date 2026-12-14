// Where exactly does beam search lose the word remainder - at the cut, or after it?
//
// The evidence says after. Greedy: "...mikrobioo" then the next segment opens with "m isegi
// kuni". Beam: "...mikrobioo" then the next segment opens with "isegi kuni" - the "m" is
// gone. The finalisation side is identical (both pad and read); it is the RESUMPTION that
// differs, so the suspect is recognizer.reset(stream).
//
// What reset() does (online-recognizer-transducer-impl.h:391): it keeps the encoder state
// and rebuilds the decoder result by truncating every surviving hypothesis to its last
// context_size tokens, carrying the old log_probs across. Greedy has one hypothesis and
// nothing to collapse. Beam has several, and truncating them mid-word can leave a set of
// near-duplicate contexts with stale scores - which would take a moment to recover from,
// and a moment is exactly the missing fragment.
//
// So: compare reset(stream) against throwing the stream away and making a new one. A new
// stream starts with no hypotheses at all, so if the fragment comes back, the poisoned beam
// is the mechanism.
//
// Usage: node reset_probe.mjs <audio.wav> [--threads 4]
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
const ti = args.indexOf("--threads");
const numThreads = ti >= 0 ? Number(args[ti + 1]) : 4;
const tokenText = readFileSync(path.join(ASSETS, "tokens.txt"), "utf8");
if (!["▁on ", "▁et ", "▁ja "].every((t) => tokenText.includes(t))) {
  console.error("tokens.txt does not look Estonian - wrong model directory.");
  process.exit(1);
}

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

const wave = sherpa.readWave(wavPath);
const SR = wave.sampleRate;
const CHUNK = 1600;
const PAD = 0.35; // matches the extension's TAIL_PADDING_SECONDS behaviour closely enough

function transcribe(decodingMethod, strategy) {
  const recognizer = new sherpa.OnlineRecognizer(configFor(decodingMethod));
  let stream = recognizer.createStream();
  const segments = [];
  const started = Date.now();
  for (let offset = 0; offset < wave.samples.length; offset += CHUNK) {
    stream.acceptWaveform({ sampleRate: SR, samples: wave.samples.subarray(offset, offset + CHUNK) });
    while (recognizer.isReady(stream)) recognizer.decode(stream);
    if (!recognizer.isEndpoint(stream)) continue;
    // Pad and drain before reading, so the last word is not bitten off - the extension does
    // the same thing in finalizeStream().
    stream.acceptWaveform({ sampleRate: SR, samples: new Float32Array(Math.floor(SR * PAD)) });
    while (recognizer.isReady(stream)) recognizer.decode(stream);
    const text = (recognizer.getResult(stream).text || "").trim();
    if (text) segments.push(text);
    if (strategy === "reset") {
      recognizer.reset(stream);
    } else {
      stream.free?.();
      stream = recognizer.createStream();
    }
  }
  stream.acceptWaveform({ sampleRate: SR, samples: new Float32Array(8000) });
  stream.inputFinished();
  while (recognizer.isReady(stream)) recognizer.decode(stream);
  const tail = (recognizer.getResult(stream).text || "").trim();
  if (tail) segments.push(tail);
  return { segments, seconds: (Date.now() - started) / 1000 };
}

const words = (segs) => segs.join(" ").split(/\s+/).filter(Boolean).length;
// Probes for word fragments that greedy is known to reassemble across a cut. If beam keeps
// them under one strategy and not the other, the strategy is the mechanism.
const PROBES = ["mikrobioom", "kodanikjuhi", "armeenlaste", "eraldiseisva", "Nahits", "Reformierakond"];

console.log(`${path.basename(wavPath)}  ${numThreads} threads\n`);
console.log("decoder                 resume        segs  words   probes kept  time");
const kept = {};
for (const method of ["greedy_search", "modified_beam_search"]) {
  for (const strategy of ["reset", "new-stream"]) {
    const r = transcribe(method, strategy);
    const joined = r.segments.join(" ").toLowerCase();
    const hits = PROBES.filter((p) => joined.includes(p.toLowerCase()));
    kept[`${method}/${strategy}`] = hits;
    console.log(
      `${method.padEnd(23)} ${strategy.padEnd(13)} ${String(r.segments.length).padStart(4)} ` +
        `${String(words(r.segments)).padStart(6)} ${`${hits.length}/${PROBES.length}`.padStart(12)}  ${r.seconds.toFixed(1)}s`
    );
  }
}
console.log("");
for (const [k, v] of Object.entries(kept)) {
  console.log(`  ${k.padEnd(38)} ${v.join(", ") || "(none)"}`);
}
