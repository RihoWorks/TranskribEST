// encoder_precision.mjs over a set of episodes, dumping both transcripts per episode so the
// WER against the ERR references can be scored separately.
//
// One recognizer per arm for the whole batch, not one per episode: a 593 MB graph takes
// seconds to parse and that cost belongs to startup, not to any episode.
import { readdirSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const sherpa = require("sherpa-onnx-node");
const here = path.dirname(fileURLToPath(import.meta.url));
const SHIPPED = path.resolve(here, "../../models/streaming-zipformer-et-en");
const FP32 = path.resolve(here, "fp32");
const numThreads = Number(process.argv[2] ?? 1);
const TAIL_PADDING_SECONDS = 0.6;

function configFor(encoderDir) {
  return {
    featConfig: { sampleRate: 16000, featureDim: 80 },
    modelConfig: {
      transducer: {
        encoder: path.join(encoderDir, "encoder.onnx"),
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

function transcribe(recognizer, wave) {
  const SR = wave.sampleRate;
  const CHUNK = 1600;
  const t0 = Date.now();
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
  return { text: segments.join(" "), segments: segments.length, seconds: (Date.now() - t0) / 1000 };
}

const norm = (s) => s.toLowerCase().replace(/[^\p{L}\p{N}\s]/gu, " ").split(/\s+/).filter(Boolean);
function agreement(a, b) {
  const A = norm(a);
  const B = norm(b);
  const dp = Array.from({ length: A.length + 1 }, () => new Int32Array(B.length + 1));
  for (let i = A.length - 1; i >= 0; i -= 1) {
    for (let j = B.length - 1; j >= 0; j -= 1) {
      dp[i][j] = A[i] === B[j] ? dp[i + 1][j + 1] + 1 : Math.max(dp[i + 1][j], dp[i][j + 1]);
    }
  }
  return { common: dp[0][0], a: A.length, b: B.length };
}

const arms = [
  { label: "int8", recognizer: new sherpa.OnlineRecognizer(configFor(SHIPPED)) },
  { label: "fp32", recognizer: new sherpa.OnlineRecognizer(configFor(FP32)) }
];
console.log(`both encoders loaded, ${numThreads} thread(s)\n`);
console.log("episode                                     min   int8 RTF  fp32 RTF  ratio   agree");

const out = [];
for (const file of readdirSync("wav").filter((f) => f.endsWith(".wav")).sort()) {
  const wave = sherpa.readWave(path.join("wav", file));
  const audioSeconds = wave.samples.length / wave.sampleRate;
  const r = {};
  for (const arm of arms) r[arm.label] = transcribe(arm.recognizer, wave);
  const ag = agreement(r.int8.text, r.fp32.text);
  const pct = (ag.common / Math.max(ag.a, ag.b)) * 100;
  console.log(
    `${file.replace(".wav", "").slice(0, 42).padEnd(44)}${(audioSeconds / 60).toFixed(1).padStart(5)}  ` +
      `${(r.int8.seconds / audioSeconds).toFixed(3).padStart(8)}  ${(r.fp32.seconds / audioSeconds).toFixed(3).padStart(8)}  ` +
      `${(r.fp32.seconds / r.int8.seconds).toFixed(2).padStart(5)}  ${pct.toFixed(1).padStart(5)}%`
  );
  out.push({ show: file.replace(".wav", ""), audioSeconds, int8: r.int8, fp32: r.fp32, agreement: ag });
}
writeFileSync("encoder_precision_out.json", JSON.stringify(out, null, 1), "utf8");
const total = (k) => out.reduce((s, o) => s + o[k].seconds, 0);
const audio = out.reduce((s, o) => s + o.audioSeconds, 0);
console.log(`\n${(audio / 60).toFixed(1)} min of audio`);
console.log(`int8 RTF ${(total("int8") / audio).toFixed(3)}, fp32 RTF ${(total("fp32") / audio).toFixed(3)}, ratio ${(total("fp32") / total("int8")).toFixed(2)}x`);
console.log("transcripts -> encoder_precision_out.json");
