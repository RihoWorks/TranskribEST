// Does "wait for a word boundary before resetting" fix the mid-word cuts?
//
// Established by decoder_ab.mjs and cut_scan.mjs: on continuous speech, 30 of 44 segment
// cuts come from rule3MinUtteranceLength - a hard 20 s cap that fires whether or not anyone
// paused, and therefore lands mid-word. Greedy splits the word across the boundary and loses
// nothing; beam drops the remainder, 11 times in 14 minutes. Raising the cap to 300 s removes
// every mid-word cut and every loss, but costs too much latency and CPU to ship.
//
// The rule tested here instead: when the recognizer says "endpoint", only believe it if
// speech has actually stopped. "Stopped" is measured without any clock alignment - the
// number of emitted tokens has not grown for MIN_QUIET_MS of accepted audio. A transducer
// emits a token per subword, so a couple of hundred milliseconds with no new token means we
// are between words, not inside one. If speech has not stopped, keep decoding and re-check
// on the next chunk; a cap stops that deferral running forever.
//
// Usage: node defer_probe.mjs <audio.wav> [--quiet 200] [--cap 10000] [--threads 4]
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
const MIN_QUIET_MS = opt("quiet", 200);
const MAX_DEFER_MS = opt("cap", 10000);
const numThreads = opt("threads", 4);
if (!wavPath) {
  console.error("usage: node defer_probe.mjs <audio.wav> [--quiet 200] [--cap 10000]");
  process.exit(1);
}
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
    // The shipped value, left alone on purpose: the point is to survive the cap, not to
    // move it.
    rule3MinUtteranceLength: 20
  };
}

const wave = sherpa.readWave(wavPath);
const SR = wave.sampleRate;
const CHUNK = 1600;

function transcribe(decodingMethod, defer) {
  const started = Date.now();
  const recognizer = new sherpa.OnlineRecognizer(configFor(decodingMethod));
  const stream = recognizer.createStream();
  const segments = [];
  let acceptedMs = 0;
  let lastTokenCount = 0;
  let lastGrowthMs = 0;
  let endpointSinceMs = -1;
  let deferred = 0;

  for (let offset = 0; offset < wave.samples.length; offset += CHUNK) {
    stream.acceptWaveform({ sampleRate: SR, samples: wave.samples.subarray(offset, offset + CHUNK) });
    acceptedMs += (CHUNK / SR) * 1000;
    while (recognizer.isReady(stream)) recognizer.decode(stream);
    const result = recognizer.getResult(stream);
    // The only signal this needs: did the decoder emit anything new? No clock alignment,
    // no timestamps, so nothing here can be thrown off by the stream's own frame counter.
    if (result.tokens.length !== lastTokenCount) {
      lastTokenCount = result.tokens.length;
      lastGrowthMs = acceptedMs;
    }
    if (!recognizer.isEndpoint(stream)) {
      endpointSinceMs = -1;
      continue;
    }
    if (defer) {
      if (endpointSinceMs < 0) endpointSinceMs = acceptedMs;
      const quietMs = acceptedMs - lastGrowthMs;
      const waitedMs = acceptedMs - endpointSinceMs;
      if (quietMs < MIN_QUIET_MS && waitedMs < MAX_DEFER_MS) {
        deferred += 1;
        continue; // still mid-word: keep decoding, do not reset
      }
    }
    const text = (result.text || "").trim();
    if (text) segments.push(text);
    recognizer.reset(stream);
    lastTokenCount = 0;
    endpointSinceMs = -1;
  }
  stream.acceptWaveform({ sampleRate: SR, samples: new Float32Array(8000) });
  stream.inputFinished();
  while (recognizer.isReady(stream)) recognizer.decode(stream);
  const tail = (recognizer.getResult(stream).text || "").trim();
  if (tail) segments.push(tail);
  return { segments, deferred, seconds: (Date.now() - started) / 1000 };
}

// A join lands mid-word when the previous segment does not end on punctuation and the next
// starts lowercase. Crude, and it over-counts ordinary sentence continuations - but it
// over-counts both columns equally, so the comparison holds.
const midWordJoins = (segs) =>
  segs.slice(0, -1).filter((s, i) => !/[.!?,]$/.test(s.trim()) && /^[a-zäöüõšž]/.test(segs[i + 1].trim())).length;
const wordCount = (segs) => segs.join(" ").split(/\s+/).filter(Boolean).length;

console.log(`${path.basename(wavPath)}  quiet>=${MIN_QUIET_MS}ms  cap ${MAX_DEFER_MS}ms  ${numThreads} threads\n`);
console.log("decoder                defer   segs   words   mid-word joins   deferrals   time");
for (const method of ["greedy_search", "modified_beam_search"]) {
  for (const defer of [false, true]) {
    const r = transcribe(method, defer);
    console.log(
      `${method.padEnd(22)} ${(defer ? "ON " : "off").padEnd(6)} ${String(r.segments.length).padStart(5)} ` +
        `${String(wordCount(r.segments)).padStart(7)} ${String(midWordJoins(r.segments)).padStart(16)} ` +
        `${String(r.deferred).padStart(11)} ${r.seconds.toFixed(1).padStart(6)}s`
    );
  }
}
