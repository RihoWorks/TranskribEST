param(
    [string] $OutputDir = "models\streaming-zipformer-et-en"
)

# Downloads the TalTechNLP streaming Zipformer (Estonian + English) ONNX model and
# renames the files to the plain names sherpa-onnx expects when baking a WASM
# package (encoder.onnx / decoder.onnx / joiner.onnx / tokens.txt).
#
# These are the BUILD INPUT for the WASM package - see docs/BUILD_WASM.md.
#
# MIXED PRECISION, on purpose. The encoder is int8: 155 MB against 593 MB in fp32, and
# the fp32 one was measured on 2026-08-22 over eight episodes - no WER improvement at
# 1.83x the decode time. The decoder and joiner are fp32 because there is no reason for
# them not to be - 0.8 and 0.5 MB quantised against 3.1 and 2.1 MB, so 5 MB on top of a
# package that already carries 155. sherpa loads the three as separate graphs and passes
# float tensors between them, so mixing needs no conversion.
# See docs/BUILD_WASM.md, "The fp32 encoder".
#
# The joiner is where the final per-token score is computed, which is exactly where
# quantisation error decides between one token and another. Measured on a 14-minute
# Päevakaja capture, the swap changed 10 words in 1780 (99.4% identical) and cost no
# measurable time - so this is NOT evidence that it helps. It is the reverse: evidence
# that the cheaper precision costs nothing, taken on the principle that where size does
# not matter, the compromise should not be made. Any benefit would show on hard audio,
# where decisions are close, and that was not available to test with.
#
# Pinned to a Hugging Face commit, not main; its four files are the ones baked into the
# shipped WASM package.

$ErrorActionPreference = "Stop"
$repo = "https://huggingface.co/TalTechNLP/streaming-zipformer-large.et-en/resolve/2812262bd4fd5d4327dc09ca0e6c19e8a32a03d6"

# source file on HF -> local name the WASM build expects
$files = @{
    "encoder.int8.onnx" = "encoder.onnx"
    "decoder.onnx"      = "decoder.onnx"
    "joiner.onnx"       = "joiner.onnx"
    "tokens.txt"        = "tokens.txt"
}

New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null

foreach ($source in $files.Keys) {
    $target = Join-Path $OutputDir $files[$source]
    $url = "$repo/$source"
    Write-Host "Downloading $source -> $($files[$source])"
    curl.exe -L --fail --output $target $url
    if ($LASTEXITCODE -ne 0) {
        throw "curl failed for $source with exit code $LASTEXITCODE"
    }
}

Write-Host ""
Write-Host "Model (int8 encoder, fp32 decoder + joiner) written to:"
Write-Host "  $((Resolve-Path $OutputDir).Path)"
Write-Host ""
Write-Host "Next: build the WASM package - see docs/BUILD_WASM.md"
