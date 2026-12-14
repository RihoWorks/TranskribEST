$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new()
$OutputEncoding = [System.Text.UTF8Encoding]::new()

$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
$Repo = Resolve-Path (Join-Path $Root "..\..")
$Manifest = Join-Path $Root "out\manifest.csv"
$Out = Join-Path $Root "out\browser_exports"

Write-Host "1) Build extension"
Push-Location $Repo
npm run build
Pop-Location

Write-Host "2) Run one episode through the real browser extension pipeline"
node (Join-Path $Root "browser_harness\run_extension_batch.mjs") `
  --manifest $Manifest `
  --output-dir $Out `
  --limit 1 `
  --skip-existing `
  --channel chrome
  # If extension-id discovery fails, add:
  # --extension-id lelfcnbcdikcflhanlcnfcdaniciapmg

Write-Host ""
Write-Host "For the full 30-episode run, remove --limit 1."
Write-Host "If Chrome is not available, try: --channel msedge"
