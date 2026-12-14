// The same grouping check, but against the WASM package the EXTENSION actually runs.
//
// timing_reject_probe.mjs found zero mismatches over 254 batches - but it used
// sherpa-onnx-node, which reads the native result struct. The extension loads the WASM
// build, whose getResult goes through SherpaOnnxGetOnlineStreamResultAsJson: a different
// code path, and the only place the two could disagree about how `text` relates to `tokens`.
//
// The emscripten glue in public/sherpa/ exports createOnlineRecognizer under node, so the
// shipped package can be driven here without a browser.
const path = require("node:path");
const fs = require("node:fs");

const PKG = path.resolve(__dirname, "../../public/sherpa/zipformer-et-en");
const wavPath = process.argv[2];

const collapseWhitespace = (text) => text.replace(/\s+/g, " ").trim();

// As shipped, the word-boundary half of timedWordsFor().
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

function readWav(file) {
  const buf = fs.readFileSync(file);
  // Minimal RIFF reader: the probe writes these itself, 16-bit PCM mono.
  let offset = 12;
  let sampleRate = 16000;
  let data = null;
  while (offset < buf.length - 8) {
    const id = buf.toString("ascii", offset, offset + 4);
    const size = buf.readUInt32LE(offset + 4);
    if (id === "fmt ") sampleRate = buf.readUInt32LE(offset + 12);
    if (id === "data") {
      data = buf.subarray(offset + 8, offset + 8 + size);
      break;
    }
    offset += 8 + size + (size % 2);
  }
  const samples = new Float32Array(data.length / 2);
  for (let i = 0; i < samples.length; i += 1) samples[i] = data.readInt16LE(i * 2) / 32768;
  return { sampleRate, samples };
}

globalThis.Module = {
  locateFile: (file) => path.join(PKG, file),
  onRuntimeInitialized: () => run()
};

require(path.join(PKG, "sherpa-onnx-asr.js"));
require(path.join(PKG, "sherpa-onnx-wasm-main-asr.js"));

function run() {
  const { createOnlineRecognizer } = require(path.join(PKG, "sherpa-onnx-asr.js"));
  const recognizer = createOnlineRecognizer(globalThis.Module);
  const stream = recognizer.createStream();
  const wave = readWav(wavPath);
  const CHUNK = 1600;

  let batches = 0;
  let mismatches = 0;
  const shapes = new Map();
  const samples = [];

  function check(result, where) {
    const tokens = result.tokens || [];
    const times = result.timestamps || [];
    if (tokens.length === 0 || tokens.length !== times.length) return;
    batches += 1;
    const text = collapseWhitespace(result.text || "");
    const textWords = text ? text.split(" ") : [];
    const grouped = groupWords(tokens);
    if (grouped.length === textWords.length) return;
    mismatches += 1;
    const delta = grouped.length - textWords.length;
    shapes.set(delta, (shapes.get(delta) ?? 0) + 1);
    if (samples.length >= 8) return;
    let i = 0;
    while (i < grouped.length && i < textWords.length && grouped[i] === textWords[i]) i += 1;
    samples.push({
      where,
      delta,
      at: i,
      tokens: tokens.slice(Math.max(0, i - 4), i + 6),
      grouped: grouped.slice(Math.max(0, i - 2), i + 4),
      text: textWords.slice(Math.max(0, i - 2), i + 4)
    });
  }

  const VOLATILE_TAIL_WORDS = 3;
  const SOFT_SEGMENT_WORDS = 8;
  let committedWordCount = 0;
  for (let offset = 0; offset < wave.samples.length; offset += CHUNK) {
    stream.acceptWaveform(wave.sampleRate, wave.samples.subarray(offset, offset + CHUNK));
    while (recognizer.isReady(stream)) recognizer.decode(stream);
    if (!recognizer.isEndpoint(stream)) {
      const partial = recognizer.getResult(stream);
      const t = collapseWhitespace(partial.text || "");
      const count = t ? t.split(" ").length : 0;
      const stableCount = count - VOLATILE_TAIL_WORDS;
      if (stableCount - committedWordCount >= SOFT_SEGMENT_WORDS) {
        check(partial, "soft");
        committedWordCount = stableCount;
      }
      continue;
    }
    committedWordCount = 0;
    stream.acceptWaveform(wave.sampleRate, new Float32Array(Math.floor(wave.sampleRate * 0.6)));
    while (recognizer.isReady(stream)) recognizer.decode(stream);
    check(recognizer.getResult(stream), "final");
    recognizer.reset(stream);
  }

  console.log(`WASM package: ${batches} batches, ${mismatches} mismatched (${((mismatches / batches) * 100).toFixed(1)}%)`);
  console.log(`by delta (grouped - text): ${[...shapes].map(([d, n]) => `${d >= 0 ? "+" : ""}${d}: ${n}`).join(", ") || "(none)"}`);
  for (const s of samples) {
    console.log(`\n  [${s.where}] delta ${s.delta >= 0 ? "+" : ""}${s.delta}, diverges at word ${s.at}`);
    console.log(`    tokens : ${JSON.stringify(s.tokens)}`);
    console.log(`    grouped: ${JSON.stringify(s.grouped)}`);
    console.log(`    text   : ${JSON.stringify(s.text)}`);
  }
}
