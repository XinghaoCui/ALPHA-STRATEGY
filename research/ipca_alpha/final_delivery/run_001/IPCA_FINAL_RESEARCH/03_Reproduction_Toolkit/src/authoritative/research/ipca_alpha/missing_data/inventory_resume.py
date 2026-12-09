"""Step 0 only: hash existing derived assets; never execute builders or read CRSP."""
from pathlib import Path
import ast
import csv
import hashlib
import json
import platform
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'results/independent_ipca_alpha/phase2_5_missing_data'
VAL = ROOT / 'results/independent_ipca_alpha/phase3a_inference_validation'
BASE = ROOT / 'results/independent_ipca_alpha/l18_alpha_test'

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def main():
    frozen = json.loads((VAL / 'M0_frozen_inventory.json').read_text(encoding='utf-8'))
    checks = {}
    for name, expected in frozen.items():
        p = BASE / name
        checks[name] = p.exists() and p.stat().st_size == expected['bytes'] and sha(p) == expected['sha256']
    manifest = json.loads((BASE / 'reproducibility_manifest.json').read_text(encoding='utf-8'))
    code_checks = {}
    for group in ('production_hashes', 'research_code_hashes'):
        code_checks[group] = {name: (ROOT / name).exists() and sha(ROOT / name) == expected
                              for name, expected in manifest.get(group, {}).items()}
    panels = []
    with (OUT / 'M0_M5_panel_comparison.csv').open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            p = Path(row['path'])
            pf = pq.ParquetFile(p)
            labels = pf.read(columns=['label_available']).column(0).to_pandas().sum()
            panels.append(dict(model=row['model'], path=str(p), rows=pf.metadata.num_rows,
                               labeled_rows=int(labels), columns=pf.schema_arrow.names,
                               sha256=sha(p), expected_sha256=row['sha256'],
                               rows_match=pf.metadata.num_rows == int(row['rows']),
                               labels_match=int(labels) == int(row['labeled_rows'])))
            panels[-1]['hash_match'] = panels[-1]['sha256'] == row['sha256']
    syntax = {}
    for p in Path(__file__).parent.glob('*.py'):
        try:
            ast.parse(p.read_text(encoding='utf-8-sig'))
            syntax[p.name] = True
        except SyntaxError as e:
            syntax[p.name] = str(e)
    files = []
    for directory in (Path(__file__).parent, OUT, VAL):
        for p in sorted(directory.iterdir()):
            if p.is_file():
                files.append(dict(path=str(p.relative_to(ROOT)), bytes=p.stat().st_size,
                                  modified_ns=p.stat().st_mtime_ns))
    result = dict(date='2026-12-04 Asia/Shanghai', python=platform.python_version(),
                  scope='Step 0; derived-file hashes/metadata only; no CRSP scan or panel build',
                  frozen_checks=checks, code_checks=code_checks, panels=panels,
                  syntax_checks=syntax, inventory=files,
                  limitations=['No fresh raw-data hashing or cold-start reproduction',
                               'Saved numerical validation records reused; no estimator run'])
    target = OUT / 'phase2_5_step0_inventory.json'
    if target.exists():
        raise FileExistsError('Preserve previous Step 0 evidence: ' + str(target))
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(dict(frozen_files=len(checks), frozen_pass=all(checks.values()),
                          code_checks=code_checks,
                          panels=[{k: p[k] for k in ('model','rows','labeled_rows','hash_match','rows_match','labels_match')} for p in panels],
                          syntax=syntax), ensure_ascii=False))

if __name__ == '__main__':
    main()
