# Building the sherpa-onnx WASM package

To use the extension as it ships, this build is not needed: the Estonian + English package is
downloadable prebuilt from the
[releases](https://github.com/RihoWorks/TranskribEST/releases/tag/asr-wasm-et-en). Build it
yourself to change the runtime, its patches or the model.

The browser ASR runtime is a sherpa-onnx WASM package with the ASR model baked
into its `.data` file. The same one-time toolchain step (emscripten) builds either
model we ship:

- **Estonian + English** (default, wired in): TalTech streaming Zipformer, into
  `public/sherpa/zipformer-et-en/`.
- **English only** (LibriSpeech + GigaSpeech): k2-fsa streaming Zipformer, into
  `public/sherpa/zipformer-en/`. Prepared as a build input; actually using it also
  needs the language-switch wiring (the worker's `MODEL_BASE` points at et-en).

It produces four files that drop into the model's folder, after which the
extension uses that model with no code changes beyond `MODEL_BASE`.

The local toolchain lives under `.build/emsdk`; the checked-out sherpa source is under
`.build/sherpa-onnx`. Both are ignored build inputs, not release artifacts.

## 1. Get the model (build input)

Estonian + English - TalTech (MIT), ~161 MB, into `models/streaming-zipformer-et-en/`:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\download_taltech_et_en_model.ps1
```

English only - k2-fsa 2023-06-21 (LibriSpeech + GigaSpeech), int8 ~180 MB, into `models/streaming-zipformer-en/`:

```powershell
```

Both write `encoder.onnx`, `decoder.onnx`, `joiner.onnx`, `tokens.txt`, renamed to
the plain names the WASM build expects.

The Estonian model is **mixed precision on purpose**: an int8 encoder, and an **fp32
decoder and joiner**, because they are 0.8 and 0.5 MB quantised against 3.1 and 2.1 MB -
five megabytes on a package that already carries 155. sherpa loads the three as separate
graphs with float tensors between them, so mixing costs nothing but the download. The
joiner is where the final per-token score is decided, which is where quantisation error
turns into a different word.

Measured before making the change (`experiments/asr_decoder_ab/precision_probe.mjs`,
14-minute Päevakaja capture): the fp32 pair changed 10 words in 1780 and took no
longer. That is not evidence it helps - it is evidence the better precision is free,
and the change was made on that basis. The English model is still int8 throughout;
nobody has looked at it.

### The fp32 encoder: measured 2026-08-22, not worth it

The encoder used to be described here as a size decision - 155 MB int8 against fp32,
inside a browser - taken without a speed or quality measurement. It has now been measured,
and the size is no longer the argument against it.

`experiments/asr_decoder_ab/encoder_precision.mjs` and `batch_encoder_precision.mjs` run
both encoders over the same audio with the shipped fp32 decoder and joiner in both arms, so
the encoder is the only variable. Scored against the ERR reference transcripts with
`score_encoder_wer.py`, on the same normalization `evaluate_asr_against_err.py` uses.

Eight episodes, 107.5 minutes, from a 1994 archive tape to 2023 broadcast:

```
episode                          ref words   int8 WER  fp32 WER    delta
paevakaja-19-03-1994                   640     0.0703    0.0719  +0.0016
paevakaja-nr-21013                    2005     0.1766    0.1771  +0.0005
paevakaja-nr-22143                    2691     0.2129    0.2159  +0.0030
paevakaja-nr-23121                    1753     0.1021    0.1033  +0.0011
kultuuriajaloolane-karl-veski     465     0.2000    0.2000   0.0000
paevakaja-nr-16200-kl-20              1516     0.1352    0.1346  -0.0007
paevakaja-nr-18127-kl-20              1631     0.1012    0.1036  +0.0025
paevakaja-nr-19117                    1889     0.0985    0.0995  +0.0011

int8   1800 errors / 12590 reference words   WER 0.1430
fp32   1817 errors / 12590 reference words   WER 0.1443
```

**No improvement.** Six episodes of eight got worse, one better, one unchanged. The +17
errors are well inside noise on this sample, so the claim is not that fp32 is worse - it is
that there is nothing to buy. Word-level agreement between the arms is 99.2% to 99.8%: fp32
moves about one word in two hundred, and those moves do not favour either side.

The theory failed exactly where it predicted it would win. Quantisation error is supposed to
cost precision on low-margin decisions, so the benefit should appear on hard audio. The
hardest episode here (`nr-22143`, WER 21.3%) has the largest delta of all, in the wrong
direction.

**Resources, native, single thread** (sherpa-onnx-node, so these are not browser numbers):

```
                 file size   model load   RTF     decode, 107.5 min of audio
int8 encoder        155 MB        2.8 s   0.057            6.1 min
fp32 encoder        593 MB        3.1 s   0.105           11.3 min   1.83x
```

1.83x is *less* than the 3.8x size ratio, so a WASM build might in fact have kept up - that
question is simply moot now, since there is nothing on the other side of the ledger. The
`.data` file would have gone from 160 MB to roughly 600 MB, and `repack_wasm_model.py` can
do that swap without a relink if anyone ever wants to retry.

Limits of this measurement, since they are the reason to redo it rather than trust it: the
references are ERR silver/proxy transcripts, so the 14% baseline carries reference noise of
its own; all eight episodes are Päevakaja studio speech; and nobody verified that the repo's
`encoder.onnx` is the exact model `encoder.int8.onnx` was quantised from.

The 593 MB fp32 encoder is not kept in the tree. Fetch it from the same HuggingFace repo as
`encoder.onnx` if this needs redoing; `fp32/decoder.onnx` and `fp32/joiner.onnx` stay,
because `precision_probe.mjs` needs them.

Models:
<https://huggingface.co/TalTechNLP/streaming-zipformer-large.et-en> and
<https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models>.

## 2. Install emscripten (emsdk)

```bash
git clone https://github.com/emscripten-core/emsdk.git
cd emsdk
./emsdk install latest      # or pin the version sherpa-onnx tests against
./emsdk activate latest
source ./emsdk_env.sh        # Windows: emsdk_env.bat
cd ..
```

`cmake` and `git` must also be on PATH.

## 3. Clone sherpa-onnx and drop the model into the ASR assets

```bash
git clone https://github.com/k2-fsa/sherpa-onnx
cd sherpa-onnx

# Required until the online LM config is available in upstream's WASM C API.
git apply /path/to/TranskribEST/patches/sherpa-onnx-online-lm-wasm.patch

# copy the four files from step 1's model dir (streaming-zipformer-et-en or
# streaming-zipformer-en) here, with these plain names:
cp /path/to/MODEL_DIR/encoder.onnx wasm/asr/assets/
cp /path/to/MODEL_DIR/decoder.onnx wasm/asr/assets/
cp /path/to/MODEL_DIR/joiner.onnx  wasm/asr/assets/
cp /path/to/MODEL_DIR/tokens.txt   wasm/asr/assets/
```

For the shallow-fusion decoder, also copy the exported stateful RNN LM as
`wasm/asr/assets/lm.onnx`. The custom online C API/JS binding in our sherpa checkout
passes that path to `OnlineRecognizerConfig::lm_config`. The worker no longer asks for it:
`lmConfig.model` is `""` and the decoder is greedy - see the note below for the measurement
that settled that.

The build bakes whatever is in `wasm/asr/assets/` into the package's `.data`
(loaded into the WASM filesystem as `./encoder.onnx`, `./decoder.onnx`, etc.).
Our worker (`public/workers/sherpa-asr.worker.js`) supplies the recognizer config
itself, so the model just needs to be present under those names.

## 4. Build the online (streaming) ASR WASM package

```bash
./build-wasm-simd-asr.sh
```

**Keep the build machine's paths out of the binary.** Every sherpa-onnx log macro carries
`__FILE__`, so a plain build bakes the absolute source path into the `.wasm` - the 0.3.2
package shipped the build machine's whole checkout path, Windows user name included, in 74
strings, and it prints in the extension's console ("Creating a resampler", once per new
stream). 0.3.3 is the first package built this way.
Before running the script, add these two lines to its `cmake` call, with the checkout's
absolute path written the way the compiler sees it (forward slashes on Windows, and the
trailing slash included):

```bash
  -DCMAKE_C_FLAGS="-ffile-prefix-map=C:/path/to/.build/sherpa-onnx/=" \
  -DCMAKE_CXX_FLAGS="-ffile-prefix-map=C:/path/to/.build/sherpa-onnx/=" \
```

The dependencies fetched under the build directory (`_deps/kaldifst-src` and the rest) sit
inside the checkout, so the same prefix covers them. Check the result - this must print 0:

```bash
grep -c -a "Users/" build-wasm-simd-asr/install/bin/wasm/asr/sherpa-onnx-wasm-main-asr.wasm
```

Paths from GitHub's CI runner will remain: they come from the prebuilt ONNX Runtime static
library and name that build machine, not ours.

The resampler line itself goes away only if the worker is fed 16 kHz: the offscreen
posts the capture's native rate (48 kHz) and sherpa resamples internally, and each new
stream builds a new resampler. The offscreen does make 16 kHz audio for diarization, but
with `resampleLinear` - plain interpolation, no anti-aliasing filter - which is fine for
speaker embeddings and not something to feed the recognizer instead of sherpa's windowed-
sinc resampler without a WER run.

Output (path may vary slightly by version):

```text
build-wasm-simd-asr/install/bin/wasm/asr/
  sherpa-onnx-asr.js
  sherpa-onnx-wasm-main-asr.js
  sherpa-onnx-wasm-main-asr.wasm
  sherpa-onnx-wasm-main-asr.data
  (index.html, app.js - demo, not needed)
```

## 5. Drop the four files into the extension

Use `public/sherpa/zipformer-et-en/` for the Estonian+English build, or
`public/sherpa/zipformer-en/` for the English one:

```bash
mkdir -p public/sherpa/zipformer-et-en   # or zipformer-en
cp .../wasm/asr/sherpa-onnx-asr.js               public/sherpa/zipformer-et-en/
cp .../wasm/asr/sherpa-onnx-wasm-main-asr.js     public/sherpa/zipformer-et-en/
cp .../wasm/asr/sherpa-onnx-wasm-main-asr.wasm   public/sherpa/zipformer-et-en/
cp .../wasm/asr/sherpa-onnx-wasm-main-asr.data   public/sherpa/zipformer-et-en/
```

Copy **all four** from the same build (the glue `.js` and `.wasm` must match).

Then `npm run build` and reload the extension. The worker points at
`../sherpa/zipformer-et-en/` (`MODEL_BASE` in `sherpa-asr.worker.js`); for the
English build, point `MODEL_BASE` at `../sherpa/zipformer-en/` (or add the
language-switch wiring to pick between them at runtime).

## Notes

- **Shallow-fusion LM, removed from the worker:** it was enabled for a time on the strength
  of visible improvement on real material, without a held-out A/B. That A/B was run on
  2026-08-30 - two full episodes, both decoders, both LMs, three scales, scored against
  reference transcripts - and it went the other way: every LM at every scale is worse than
  beam search alone, and beam search bought word boundaries by truncating word endings
  (those turned out to be the twenty-second cut; beam search was rejected again on
  2026-09-29 for deleting unsure words, see TUNING.md, "Beam search again, without the cut"). The
  `ENABLE_SHALLOW_FUSION_LM` and `ENABLE_BEAM_ONLY_ABLATION` flags were deleted with the
  code they gated; `lmConfig.model` is `""` and `decodingMethod` is `"greedy_search"`,
  written out rather than switched. The C API binding and the patch below stay, so putting
  the LM back is an edit to those two fields. See TUNING.md, "The LM measured against a
  reference, and closed".

- **The packed `lm.onnx` is whatever was last copied into the assets directory**, and the
  build bakes it into the `.data` - a copy under `public/sherpa/zipformer-et-en/` is served
  to nobody and changes no decoder. `scripts/train-lm.mjs --install` writes to the assets
  directory for that reason, and a WASM rebuild has to follow it.

- **The LM was taken back out of the package on 2026-08-30**, with
  `repack_wasm_model.py <pkg> -lm.onnx` rather than a relink: the `.data` went from
  166,351,442 to 160,080,063 bytes and the manifest entry went with it, so nothing in the
  WASM filesystem holds the name any more. `wasm/asr/assets/lm.onnx` was deleted at the same
  time, so a fresh `build-wasm-simd-asr.sh` now produces the same file set. The four model
  payloads were hashed out of the repacked `.data` and match `models/streaming-zipformer-et-en/`
  byte for byte.
- **Decoding:** greedy is the fallback the flag turns back on, and it was measured
  faster and with better recall than beam search *without* an LM. That earlier result
  does not carry over: beam alone spends extra paths with nothing to rank them by, which
  is exactly what the LM supplies.
- **Speed:** this is a *large* Zipformer. An int8 encoder on single-thread WASM
  should be roughly comparable to the English package, but verify the real-time
  factor. If it can't keep up, look for a smaller TalTech streaming model. The fp32
  decoder and joiner cost nothing measurable - offline they ran 60.7 s against the
  int8 pair's 62.1 s on the same 14-minute file, which is noise. For reference, the
  int8 encoder runs at RTF 0.057 natively on one thread; a WASM build has to fit
  under 1.0 on the user's machine, and the margin between those two is all the
  headroom there is. See "The fp32 encoder" above for what the unquantised one costs.
- **Version match:** keep all four output files from one build. If a newer
  sherpa-onnx changes the WASM online API, `sherpa-asr.worker.js` may need minor
  tweaks (it uses `isReady`/`decode`/`getResult`/`isEndpoint`/`reset`).
