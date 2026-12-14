param(
    [string] $OutputDir = "public\models\silero"
)

# Downloads the Silero VAD (v5) ONNX model (~2 MB). The speaker worker runs it to
# keep only speech before computing a speaker embedding, so silence and non-speech
# gaps do not corrupt the embedding (better diarization, especially in noise).
#
# Model: https://github.com/snakers4/silero-vad (MIT).

$ErrorActionPreference = "Stop"
$url = "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx"
$file = "silero_vad.onnx"

New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null

$target = Join-Path $OutputDir $file
Write-Host "Downloading $file"
curl.exe -L --fail --output $target $url
if ($LASTEXITCODE -ne 0) {
    throw "curl failed for $file with exit code $LASTEXITCODE"
}

Write-Host ""
Write-Host "Silero VAD written to:"
Write-Host "  $((Resolve-Path $target).Path)"
Write-Host ""
Write-Host "Next: npm run build, then reload the extension."
