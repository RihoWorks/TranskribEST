param(
    [string] $OutputDir = "public\models\ecapa"
)

# Downloads the WeSpeaker ECAPA-TDNN (512) VoxCeleb speaker-embedding model
# (ONNX, 192-dim output) used by the diarizer. It takes 80-dim fbank features
# (computed in the speaker worker) and returns a speaker embedding.
#
# Model: https://huggingface.co/Wespeaker/wespeaker-ecapa-tdnn512-LM (~24 MB).
# Runs the extension fully offline once the file is in place; vite copies it to
# dist/models/ecapa and the worker loads it from the extension URL.
#
# Pinned to a Hugging Face commit, not main, so the file cannot change under the
# thresholds tuned against it. That commit's file is the one the extension ships.

$ErrorActionPreference = "Stop"
$repo = "https://huggingface.co/Wespeaker/wespeaker-ecapa-tdnn512-LM/resolve/a2f3dcb1c8702caccc7a55ceb57f5e8d1842112b"
$file = "voxceleb_ECAPA512_LM.onnx"

New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null

$target = Join-Path $OutputDir $file
Write-Host "Downloading $file"
curl.exe -L --fail --output $target "$repo/$file"
if ($LASTEXITCODE -ne 0) {
    throw "curl failed for $file with exit code $LASTEXITCODE"
}

Write-Host ""
Write-Host "Speaker model written to:"
Write-Host "  $((Resolve-Path $target).Path)"
Write-Host ""
Write-Host "Next: npm run build, then reload the extension."
