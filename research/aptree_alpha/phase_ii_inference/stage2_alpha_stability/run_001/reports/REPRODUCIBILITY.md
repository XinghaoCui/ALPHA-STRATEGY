# Reproduce Stage 2

Use Windows PowerShell at the AP-tree project root. The original run wrote into `run_001`. For a reproduction, the commands below create `run_002` and refuse to reuse an existing destination. They run only the four Stage 2 modules. The runner uses the frozen disk inputs, checks Stage 1 and the freeze hash at each invocation, writes each module before proceeding, and raises on failed validation. The Markdown synthesis files summarize the run and can be checked against the regenerated module artifacts.

```powershell
Set-Location -LiteralPath 'C:/Users/Han/Projects/ALPHA-APTREE'
$root = 'research/aptree_alpha/phase_ii_inference/stage2_alpha_stability'
$dest = Join-Path $root 'run_002'
if (Test-Path -LiteralPath $dest) { throw "Choose an unused reproduction directory" }
New-Item -Path $dest -ItemType Directory -ErrorAction Stop | Out-Null
Copy-Item -LiteralPath "$root/run_001/stage2.py" -Destination $dest -ErrorAction Stop
$env:OPENBLAS_NUM_THREADS = '1'
$python = 'C:/Users/Han/Projects/ALPHA-STRATEGY/.venv_ipca/Scripts/python.exe'
foreach ($stage in @('audit', 'bootstrap', 'rolling', 'beta')) {
    & $python -B "$dest/stage2.py" $stage
    if ($LASTEXITCODE -ne 0) { throw "Stage 2 $stage failed with exit code $LASTEXITCODE" }
}
foreach ($file in @(
    '01_bootstrap/BOOTSTRAP_RESULTS.csv',
    '01_bootstrap/BOOTSTRAP_ALPHA_DISTRIBUTIONS.csv',
    '02_rolling_alpha/ROLLING_60M_ALPHA.csv',
    '02_rolling_alpha/ROLLING_ALPHA_SUMMARY.csv',
    '03_factor_beta/FACTOR_BETA_HAC.csv'
)) {
    $original = (Get-FileHash -LiteralPath "$root/run_001/$file" -Algorithm SHA256).Hash
    $repeat = (Get-FileHash -LiteralPath "$dest/$file" -Algorithm SHA256).Hash
    if ($original -ne $repeat) { throw "Compare numerical values and environment for $file" }
}
```

The runner imports the existing `research/aptree_alpha/baseline.py` for the block sampler and regression and `phase46b_keys.py` for memory telemetry. Stage 1 evidence and the full input path fingerprints are recorded in the Stage 2 manifest. Resampling is deterministic within the recorded environment. Runtime and memory telemetry are environment-dependent. [Runner](../stage2.py) · [Manifest and library versions](../00_input_audit/STAGE2_INPUT_MANIFEST.json) · [Audit resources](audit_resources.json) · [Bootstrap resources](bootstrap_resources.json) · [Rolling resources](rolling_resources.json) · [Beta resources](beta_resources.json)
