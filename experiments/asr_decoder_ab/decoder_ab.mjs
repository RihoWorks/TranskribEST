// greedy_search vs modified_beam_search on the SHIPPED zipformer, same audio, same config.
//
// Why this exists. The decoder was fixed to greedy on 2026-07-18 with the note "beam search
// dropped the odd phrase entirely (recall loss) with little gain here". That measurement was
// taken on 2026-07-19. The silent-sink bug - a throttled monitor eating roughly 35% of the
// captured audio - was not fixed until 2026-08-03. So the decision rests on fifteen-day-old
// evidence gathered through a broken capture, and the symptom it describes is exactly what a
// starved stream would do to a beam search specifically: beam search carries several
// hypotheses and prunes them on score, so audio full of holes prunes on noise and a whole
// phrase disappears. Greedy takes the argmax each frame and barely notices.
//
// It matters beyond tidiness: hotword biasing - the only cheap lever we have for proper
// names, which is this model's worst weakness - is wired up ONLY inside the
// modified_beam_search branch of sherpa-onnx (online-recognizer-transducer-impl.h:109).
// Under greedy, hotwordsFile is read by nobody and fails silently.
//
// This runs offline on a WAV, so it needs no capture and no live listening: the model is on
// disk as plain onnx, not only packed into the WASM.
//
// Usage:
//   node decoder_ab.mjs <audio.wav> [--threads 4]
//
// The WAV must be 16 kHz mono 16-bit. To convert anything else:
//   ffmpeg -i input.mp3 -ac 1 -ar 16000 -c:a pcm_s16le output.wav
import { existsSync, readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const sherpa = require("sherpa-onnx-node");

const here = path.dirname(fileURLToPath(import.meta.url));
// The Estonian model. NOT .build/sherpa-onnx/wasm/asr/assets/ - that directory holds the
// English demo model the sherpa-onnx WASM example ships with, and pointing at it produces
// fluent nonsense rather than an error, which cost one full run to notice. Two checks that
// catch the mistake instantly: this directory totals 156,221,502 bytes against the shipped
// .data's 156,224,624, and tokens.txt below starts with Estonian pieces (on, et, ja, see).
const ASSETS = path.resolve(here, "../../models/streaming-zipformer-et-en");

const args = process.argv.slice(2);
const wavPath = args.find((a) => !a.startsWith("--"));
const threadIndex = args.indexOf("--threads");
// Threads change how fast this runs, not what it says - onnxruntime's output does not
// depend on the pool size. The extension uses 1; 4 is used here purely to save wall time.
const numThreads = threadIndex >= 0 ? Number(args[threadIndex + 1]) : 4;
// The maximum utterance length, in seconds, before sherpa forces a cut whether or not
// anybody stopped talking. The shipped value is 20, and on continuous speech that is what
// actually drives segmentation - it fires mid-word by design. Exposed here because raising
// it is the candidate fix for the tail loss.
const rule3Index = args.indexOf("--rule3");
const rule3 = rule3Index >= 0 ? Number(args[rule3Index + 1]) : 20;

if (!wavPath) {
  console.error("usage: node decoder_ab.mjs <audio.wav> [--threads 4]");
  process.exit(1);
}
for (const file of ["encoder.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt"]) {
  if (!existsSync(path.join(ASSETS, file))) {
    console.error(`missing model file: ${path.join(ASSETS, file)}`);
    process.exit(1);
  }
}
// Refuses to run against the wrong model rather than producing confident English gibberish.
// An Estonian token table contains these; the English demo's 502-token table does not.
const tokenText = readFileSync(path.join(ASSETS, "tokens.txt"), "utf8");
if (!["▁on\t", "▁et\t", "▁ja\t"].every((t) => tokenText.includes(t.replace("\t", " ")))) {
  console.error(`${ASSETS}/tokens.txt does not look Estonian - wrong model directory.`);
  process.exit(1);
}

// Mirrors buildRecognizerConfig() in public/workers/sherpa-asr.worker.js. Every endpoint
// rule is copied deliberately: change one of them and this stops being a decoder
// comparison and becomes a comparison of two different segmenters.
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
    rule3MinUtteranceLength: rule3
  };
}

const wave = sherpa.readWave(wavPath);
if (wave.sampleRate !== 16000) {
  console.error(`expected 16000 Hz, got ${wave.sampleRate}. See the ffmpeg line at the top.`);
  process.exit(1);
}
const durationSec = wave.samples.length / wave.sampleRate;
console.log(`${path.basename(wavPath)}  ${durationSec.toFixed(1)}s  ${numThreads} threads\n`);

// Feeds the whole file through one streaming recognizer exactly as the extension does:
// chunk in, decode what is ready, cut on endpoint. Returns the segments and the wall time.
function transcribe(decodingMethod) {
  const started = Date.now();
  const recognizer = new sherpa.OnlineRecognizer(configFor(decodingMethod));
  const stream = recognizer.createStream();
  const segments = [];
  let last = "";

  // Matches TAIL_PADDING_SECONDS in the worker.
  const TAIL_PADDING_SECONDS = 0.35;
  const CHUNK = 1600; // 0.1 s, small enough that endpointing behaves as it does live
  for (let offset = 0; offset < wave.samples.length; offset += CHUNK) {
    stream.acceptWaveform({
      sampleRate: wave.sampleRate,
      samples: wave.samples.subarray(offset, offset + CHUNK)
    });
    while (recognizer.isReady(stream)) {
      recognizer.decode(stream);
    }
    if (recognizer.isEndpoint(stream)) {
      // Pad with silence and drain BEFORE reading, exactly as finalizeStream() does in
      // public/workers/sherpa-asr.worker.js. Without this the decoder's lookahead has not
      // finished the word the cut landed on, and the result is read one fragment short -
      // which is not what the extension does, and produced a fake beam-search recall loss
      // in the first version of this script.
      stream.acceptWaveform({ sampleRate: wave.sampleRate, samples: new Float32Array(Math.floor(wave.sampleRate * TAIL_PADDING_SECONDS)) });
      while (recognizer.isReady(stream)) {
        recognizer.decode(stream);
      }
      const text = recognizer.getResult(stream).text;
      if (text.trim()) {
        // Where the endpoint fired, so a suspect passage can be cut out of the WAV and
        // re-run on its own instead of paying for the whole file to look at ten seconds.
        segments.push({ at: offset / wave.sampleRate, text: text.trim() });
      }
      recognizer.reset(stream);
      last = "";
    } else {
      last = recognizer.getResult(stream).text;
    }
  }
  // Tail flush: sherpa needs padding to release the last frames, the same reason the
  // extension pads at Stop.
  stream.acceptWaveform({ sampleRate: wave.sampleRate, samples: new Float32Array(8000) });
  stream.inputFinished();
  while (recognizer.isReady(stream)) {
    recognizer.decode(stream);
  }
  const tail = recognizer.getResult(stream).text.trim();
  const endAt = wave.samples.length / wave.sampleRate;
  if (tail) {
    segments.push({ at: endAt, text: tail });
  } else if (last.trim()) {
    segments.push({ at: endAt, text: last.trim() });
  }
  return { segments, seconds: (Date.now() - started) / 1000 };
}

const words = (s) => s.toLowerCase().replace(/[^\p{L}\p{N}\s]/gu, " ").split(/\s+/).filter(Boolean);

// Longest common subsequence over words, so the runs that exist on ONE side only can be
// pulled out. That is the specific claim being tested - not "the text differs" but "a whole
// phrase went missing" - and a word count alone cannot tell those apart.
function diffRuns(a, b) {
  const n = a.length;
  const m = b.length;
  const dp = Array.from({ length: n + 1 }, () => new Int32Array(m + 1));
  for (let i = n - 1; i >= 0; i -= 1) {
    for (let j = m - 1; j >= 0; j -= 1) {
      dp[i][j] = a[i] === b[j] ? dp[i + 1][j + 1] + 1 : Math.max(dp[i + 1][j], dp[i][j + 1]);
    }
  }
  const onlyA = [];
  const onlyB = [];
  let runA = [];
  let runB = [];
  const flush = () => {
    if (runA.length) onlyA.push(runA.join(" "));
    if (runB.length) onlyB.push(runB.join(" "));
    runA = [];
    runB = [];
  };
  let i = 0;
  let j = 0;
  while (i < n && j < m) {
    if (a[i] === b[j]) {
      flush();
      i += 1;
      j += 1;
    } else if (dp[i + 1][j] >= dp[i][j + 1]) {
      runA.push(a[i]);
      i += 1;
    } else {
      runB.push(b[j]);
      j += 1;
    }
  }
  while (i < n) runA.push(a[i++]);
  while (j < m) runB.push(b[j++]);
  flush();
  return { onlyA, onlyB, common: dp[0][0] };
}

const results = {};
for (const method of ["greedy_search", "modified_beam_search"]) {
  process.stdout.write(`running ${method} ... `);
  results[method] = transcribe(method);
  console.log(`${results[method].seconds.toFixed(1)}s`);
}
console.log("");

const g = results.greedy_search;
const b = results.modified_beam_search;
const gw = words(g.segments.map((s) => s.text).join(" "));
const bw = words(b.segments.map((s) => s.text).join(" "));
const { onlyA, onlyB, common } = diffRuns(gw, bw);

const row = (name, r, w) =>
  console.log(
    `  ${name.padEnd(22)} ${String(r.segments.length).padStart(5)} segments  ${String(w.length).padStart(6)} words  ` +
      `${(durationSec / r.seconds).toFixed(1)}x realtime`
  );
console.log("output:");
row("greedy_search", g, gw);
row("modified_beam_search", b, bw);
const longer = Math.max(gw.length, bw.length);
console.log(`\n  words in common: ${common}` + (longer ? `  (${((common / longer) * 100).toFixed(1)}% of the longer side)` : ""));
if (longer === 0) {
  console.log("\n  Both sides are empty - there is no speech here, or the WAV is not what it claims.");
  process.exit(0);
}

// The question this script exists to answer. A recall loss shows up as long runs present in
// greedy and absent from beam search; scattered single words are ordinary decoder disagreement
// and mean nothing either way.
const LONG = 4;
const lostByBeam = onlyA.filter((r) => r.split(" ").length >= LONG);
const gainedByBeam = onlyB.filter((r) => r.split(" ").length >= LONG);
console.log(`\nruns of >=${LONG} words on one side only - this is the recall question:`);
console.log(`  in greedy but NOT in beam: ${lostByBeam.length}  (${lostByBeam.reduce((s, r) => s + r.split(" ").length, 0)} words)`);
console.log(`  in beam but NOT in greedy: ${gainedByBeam.length}  (${gainedByBeam.reduce((s, r) => s + r.split(" ").length, 0)} words)`);
const show = (label, runs) => {
  if (runs.length === 0) return;
  console.log(`\n  ${label}`);
  for (const r of [...runs].sort((x, y) => y.split(" ").length - x.split(" ").length).slice(0, 15)) {
    console.log(`    ${r.split(" ").length.toString().padStart(3)}w  ${r.slice(0, 150)}`);
  }
};
show("lost by beam search (longest first):", lostByBeam);
show("gained by beam search (longest first):", gainedByBeam);

console.log("\n--- greedy_search ---");
for (const s of g.segments) console.log(`[${s.at.toFixed(1)}s] ${s.text}`);
console.log("\n--- modified_beam_search ---");
for (const s of b.segments) console.log(`[${s.at.toFixed(1)}s] ${s.text}`);
