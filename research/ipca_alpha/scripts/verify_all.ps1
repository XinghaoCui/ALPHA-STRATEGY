$ErrorActionPreference = 'Stop'
$archive = Split-Path $PSScriptRoot -Parent
$root = (Resolve-Path (Join-Path $archive '../../..')).Path
$python = Join-Path $root '.venv_ipca/Scripts/python.exe'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$logId = [guid]::NewGuid().ToString('N')
& $python -B (Join-Path $PSScriptRoot 'verify_archive.py') --full-hashes --json (Join-Path $archive "logs/verify_$logId.json")
exit $LASTEXITCODE
