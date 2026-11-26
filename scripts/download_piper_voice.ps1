# Download the Piper Bangla voice (bn_BD-google-medium) into agent\models\.
# Run from the project root:  .\scripts\download_piper_voice.ps1
$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$TargetDir = Join-Path $ScriptDir "..\agent\models"
New-Item -ItemType Directory -Force -Path $TargetDir | Out-Null

$BaseUrl = "https://huggingface.co/rhasspy/piper-voices/resolve/main/bn/bn_BD/google/medium"
$Files = @("bn_BD-google-medium.onnx", "bn_BD-google-medium.onnx.json")

foreach ($File in $Files) {
    $Dest = Join-Path $TargetDir $File
    if ((Test-Path $Dest) -and (Get-Item $Dest).Length -gt 0) {
        Write-Host "Already present: $Dest"
        continue
    }
    Write-Host "Downloading $File ..."
    try {
        Invoke-WebRequest -Uri "$BaseUrl/$File" -OutFile $Dest
    } catch {
        Write-Host "ERROR: download failed for $File" -ForegroundColor Red
        Write-Host "Download it manually from:"
        Write-Host "  $BaseUrl/$File"
        Write-Host "and save it as: $Dest"
        exit 1
    }
}

Get-ChildItem $TargetDir | Format-Table Name, Length
Write-Host "Done. Piper voice is ready."
