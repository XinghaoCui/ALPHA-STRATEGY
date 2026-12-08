param(
    [Parameter(Mandatory=$true)][string]$ProjectRoot,
    [Parameter(Mandatory=$true)][string]$Python,
    [Parameter(Mandatory=$true)][string]$OutputRoot,
    [ValidateSet(1,2,3)][int]$Level=1,
    [string]$DataRoot
)
$ErrorActionPreference='Stop'
$ProjectRoot=(Resolve-Path -LiteralPath $ProjectRoot).Path
$Python=(Resolve-Path -LiteralPath $Python).Path
$OutputRoot=[System.IO.Path]::GetFullPath($OutputRoot)
$PackageRoot=Split-Path -Parent $PSScriptRoot
$Code=Join-Path $PackageRoot 'code'
if ($Level -gt 1 -and -not $DataRoot) { throw '级别 2 和 3 要求 DataRoot。' }
if (Test-Path -LiteralPath $OutputRoot) { throw '复现输出目录必须是新目录。' }
New-Item -ItemType Directory -Path $OutputRoot | Out-Null
$Log=Join-Path $OutputRoot 'REPRODUCTION_LOG.md'
$env:OPENBLAS_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONIOENCODING='utf-8'
$env:PYTHONUTF8='1'
function Run-Python {
    param([string[]]$Arguments)
    & $Python @Arguments 2>&1 | Tee-Object -FilePath $Log -Append
    if ($LASTEXITCODE -ne 0) { throw "Python 复现步骤失败，退出码 $LASTEXITCODE。日志 $Log" }
}
Push-Location -LiteralPath $ProjectRoot
try {
    foreach ($Row in (Import-Csv -LiteralPath (Join-Path $PSScriptRoot 'SOURCE_CODE_MANIFEST.csv'))) {
        $Hash=(Get-FileHash -LiteralPath (Join-Path $PackageRoot $Row.package_path) -Algorithm SHA256).Hash
        if ($Hash -ne $Row.sha256) { throw "交付代码 SHA-256 不符 $($Row.package_path)" }
    }
    "开始独立复现，级别 $Level" | Set-Content -LiteralPath $Log -Encoding utf8
    $StatsArgs=@((Join-Path $Code 'reproduce.py'),$ProjectRoot,(Join-Path $OutputRoot 'statistics'))
    if ($Level -gt 1) {
        $ModelWork=Join-Path $OutputRoot 'model'
        Run-Python -Arguments @((Join-Path $Code 'rebuild.py'),"$Level",$ProjectRoot,$DataRoot,$ModelWork)
        $StatsArgs+=@('--factor',(Join-Path $ModelWork 'benchmark/FROZEN_AP_TEST_SERIES.csv'))
    }
    Run-Python -Arguments $StatsArgs
    Run-Python -Arguments @((Join-Path $Code 'checks.py'),$OutputRoot)
    '复现通过。' | Add-Content -LiteralPath $Log -Encoding utf8
} finally {
    Pop-Location
}

