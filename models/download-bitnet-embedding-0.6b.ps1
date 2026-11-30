# BitNet embedding 0.6B I2_S GGUF (microsoft/bitnet-embedding-0.6b). MIT, not gated.
# Usage:  .\models\download-bitnet-embedding-0.6b.ps1

$ErrorActionPreference = 'Stop'

$ModelsRoot = if ($PSScriptRoot) { $PSScriptRoot } else { Split-Path -Parent $MyInvocation.MyCommand.Path }
$File = 'bitnet-embeddings-0.6b-bf16-i2_s.gguf'
$Dest = Join-Path $ModelsRoot $File
$Base = 'https://huggingface.co/microsoft/bitnet-embedding-0.6b/resolve/main'

function Get-Curl {
    $cmd = Get-Command curl.exe -ErrorAction SilentlyContinue
    if ($null -ne $cmd) {
        return $cmd.Source
    }
    throw 'curl.exe not found. Install curl or use Windows 10+ (curl is included).'
}

$Curl = Get-Curl
. (Join-Path $ModelsRoot '_curl_resume.ps1')

Write-Host "Downloading $File (~410MB) into $ModelsRoot ..."
Invoke-CurlResume -Curl $Curl -OutFile $Dest -Url "$Base/$File"

Write-Host "Installed to $Dest"
Get-Item -LiteralPath $Dest | Format-Table Name, Length, LastWriteTime
Write-Host 'Embedding model. Put the task prefix on the text yourself. The library appends the end-of-sequence token and returns one L2-normalized vector.'
