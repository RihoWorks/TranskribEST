param(
    [ValidateSet("zh-cn_16k-common", "en_voxceleb_16k", "zh_en_16k-common_advanced")]
    [string] $Model = "zh-cn_16k-common",
    [string] $OutputDir = "public\models\campplus"
)

# Downloads a 3D-Speaker CAM++ speaker-embedding model (ONNX, ~28 MB). Which one
# matters: the architecture is identical across these, the training data is not.
#
#   zh-cn_16k-common          192-dim, ~200k speakers, wide material (telephone,
#                             call centre, read, broadcast). The default.
#   en_voxceleb_16k           512-dim, VoxCeleb2 dev only - the same 5994 YouTube
#                             speakers ECAPA saw. Kept for A/B.
#   zh_en_16k-common_advanced 192-dim, zh+en on the same wide material.
#
# Same interface as the ECAPA in models\ecapa: 80-dim kaldi fbank in (25 ms window /
# 10 ms shift at 16 kHz, computed in the speaker worker), embedding out, dimension
# read off the session. The cosine thresholds are NOT swappable: they live in
# whichever model's embedding scale they were measured on.
#
# Switching models means editing SPEAKER_MODEL_URL in speaker.worker.ts and the
# localModels path in vite.config.ts to match.
#
# Apache-2.0 (3D-Speaker / ModelScope).

$ErrorActionPreference = "Stop"
$repo = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models"
$file = "3dspeaker_speech_campplus_sv_$Model.onnx"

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
