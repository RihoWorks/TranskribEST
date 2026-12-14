param(
    [string] $Config = ".\experiments\paevakaja_30_validation\config.json"
)

$ErrorActionPreference = "Stop"

Write-Host "Paevakaja 30 validation example runner"
Write-Host "This script is intentionally light-weight: it prepares manifests and shows the expected order."
Write-Host "It does not start browser transcription or download large files."
Write-Host ""

$Root = ".\experiments\paevakaja_30_validation"
$Out = Join-Path $Root "out"
New-Item -ItemType Directory -Force -Path $Out | Out-Null

Write-Host "1) Prepare experiment manifest"
python (Join-Path $Root "scripts\prepare_manifest.py") `
  --config $Config `
  --output (Join-Path $Out "manifest.csv")

Write-Host ""
Write-Host "2) Run/export TranskribEST manually for each manifest row."
Write-Host "   Put exported transcript files under:"
Write-Host "   $Out\transcriber_exports"

Write-Host ""
Write-Host "3) Optional ASR silver-reference evaluation example:"
Write-Host "python $Root\scripts\evaluate_asr_against_err.py --pred $Out\transcriber_text.txt --ref $Out\err_text.txt --output $Out\asr_metrics.json"

Write-Host ""
Write-Host "4) Optional diarization evaluation example:"
Write-Host "python $Root\scripts\evaluate_diarization_against_reference.py --pred $Out\transcriber_segments.csv --ref C:\path\to\manual_reference_segments.csv --output $Out\diarization_eval.csv"

