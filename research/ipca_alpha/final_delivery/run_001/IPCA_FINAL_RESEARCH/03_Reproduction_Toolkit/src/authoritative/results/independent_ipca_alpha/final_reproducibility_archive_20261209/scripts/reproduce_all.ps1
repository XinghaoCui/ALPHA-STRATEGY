param([switch]$ExecuteHistoricalModels)
$ErrorActionPreference = 'Stop'
$archive = Split-Path $PSScriptRoot -Parent
$root = (Resolve-Path (Join-Path $archive '../../..')).Path
$python = Join-Path $root '.venv_ipca/Scripts/python.exe'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$groups = @('phase3_5','phase7_2_3','phase7_4_6')
Push-Location $root
try {
    if (-not $ExecuteHistoricalModels) {
        & (Join-Path $PSScriptRoot 'verify_all.ps1')
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        foreach ($group in $groups) {
            & $python -B (Join-Path $PSScriptRoot 'reproduce_frozen.py') $group --plan
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        }
        exit 0
    }
    & (Join-Path $PSScriptRoot 'verify_all.ps1')
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    foreach ($group in $groups) {
        $id = [guid]::NewGuid().ToString('N')
        $dest = Join-Path $archive "reruns/${group}_$id"
        & $python -B (Join-Path $PSScriptRoot 'reproduce_frozen.py') $group --execute-historical-models --output $dest 2>&1 | Tee-Object -FilePath (Join-Path $archive "logs/${group}_$id.log")
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
} finally { Pop-Location }
