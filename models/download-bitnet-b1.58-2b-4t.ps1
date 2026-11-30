# Packed BitNet b1.58 2B chat (microsoft/bitnet-b1.58-2B-4T). MIT, not gated.
# Usage (PowerShell):  .\models\download-bitnet-b1.58-2b-4t.ps1

$ErrorActionPreference = 'Stop'

$ModelsRoot = if ($PSScriptRoot) { $PSScriptRoot } else { Split-Path -Parent $MyInvocation.MyCommand.Path }
$Dest = Join-Path $ModelsRoot 'bitnet-b1.58-2B-4T'
$Base = 'https://huggingface.co/microsoft/bitnet-b1.58-2B-4T/resolve/main'

New-Item -ItemType Directory -Force -Path $Dest | Out-Null

function Get-Curl {
    $cmd = Get-Command curl.exe -ErrorAction SilentlyContinue
    if ($null -ne $cmd) {
        return $cmd.Source
    }
    throw 'curl.exe not found. Install curl or use Windows 10+ (curl is included).'
}

$Curl = Get-Curl
. (Join-Path $ModelsRoot '_curl_resume.ps1')

$SmallFiles = @(
    'config.json',
    'generation_config.json',
    'tokenizer.json',
    'tokenizer_config.json',
    'special_tokens_map.json'
)

foreach ($f in $SmallFiles) {
    Write-Host "Downloading $f ..."
    Invoke-CurlResume -Curl $Curl -OutFile (Join-Path $Dest $f) -Url "$Base/$f"
}

Write-Host 'Downloading model.safetensors (~1.2GB) ...'
Invoke-CurlResume -Curl $Curl -OutFile (Join-Path $Dest 'model.safetensors') -Url "$Base/model.safetensors"

Write-Host "Installed to $Dest"
Get-ChildItem $Dest | Format-Table Name, Length, LastWriteTime
Write-Host 'Chat checkpoint. Unpacked float weights need about 12 GB of heap.'
