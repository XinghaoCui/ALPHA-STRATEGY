# Reproduction | ALPHA-LEV-01

## Portable verification

Work in the published study directory or extract the review ZIP to a short new path. Keep a clean master copy. Use Python 3.12 with NumPy and pandas. Commands are relative to the extracted root, with an interpreter that has the relevant packages installed.

~~~powershell
python -I -B -X utf8 review.py
~~~

The script checks SHA256SUMS if present and verifies 269 series, all monthly fill denominators, FF6 and both IPCA slopes' intercepts and HAC(5) standard errors, the primary and two other paired growth intervals, selected daily balance sheets and stress counts. Expected last line is PASS for aggregate replication only. Reported history begins at the first investable month. A complete account reconstruction requires separate licensed data. The compact package excludes the full account NPZ matrices and stress_paths.csv. No internet or broker connection is required.

## Full account replay

Use a **new, empty output directory** and a separate copy of the scripts from the full archive. The archived paths are checkpoints, so calling run.py in the extracted archive would check and reuse them. It would also update result files and invalidate the frozen member list. Do not run inside the master. Windows x64, research Python 3.12.16 with requirements.txt, bundled local Zig from the authorized Task03 tree. Set LEV_RESEARCH to the root that contains Task03, R1_ALL_8ea0bd0 and ALPHA-FINAL-01. Need access to arrays listed in locks.json, the original P5 weights and SYNTH01. The code reads only local files. Do not download substitutes.

~~~powershell
$py = 'python'
$env:LEV_RESEARCH = '<authorized research root>'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$work = Join-Path $PWD ('replay_' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $work -ErrorAction Stop
Copy-Item -Path *.py,account.c,locks.json,protocol.md,*.txt -Destination $work
Set-Location -LiteralPath $work
& $py -I -B -X utf8 inputs.py
& $py -I -B -X utf8 run.py
& $py -I -B -X utf8 supplement.py
& $py -I -B -X utf8 export_factors.py
& $py -I -B -X utf8 review.py
~~~

Stop on a failed assertion. The first step also calls the pinned SYNTH01 Code/targets.py in a fresh directory and writes clock.csv. The runner verifies hashes again, compiles account.c in the local cache, reproduces 1- and 5-session controls, generates formation and projection paths, statistics and independent checks. Each completed account is an NPZ checkpoint. On interruption inspect logs, existing PID and versions first. Resume run.py only with identical sources, configuration and permissions in the same scratch root. For a different engine or upstream file use a fresh directory. Compare results/metrics.csv, alpha.csv, paired.csv and gates.csv by key and dimensions, allow 1e−9 on rates and 0.01 on dollar totals. NPZ and PDF bytes may differ across environments. recall_revision.csv records a one-time comparison to the old defective selector. Its earlier path matrices are outside the archive. The failure evidence retained in diagnostics is excluded from fitting and inference.

## Publication

After full replay, run figures.py, publish.py and preflight.py with the same interpreter flags. Typst 0.15.1 is required on PATH. User fonts are read from LOCALAPPDATA/Microsoft/Windows/Fonts, with Microsoft YaHei from Windows. See preflight.json for embedded PDF font names. Editable text files use single-letter field tags, pipes separate layout elements, and lines of three equals signs separate pages. No font software is redistributed. This publication uses the Source Han Serif SC substitute specified for proofing.

## Reproduction boundaries

Verified on the original Windows host from signed arrays, including the post-audit selector repair. Both original ZIP packages are separately checked after extraction with review.py. Full raw panel construction, re-estimation of upstream risk models and an independent external audit are outside the reproduction claim. The original R1 research remains immutable. Do not use these files as standing authorization for a further run.
