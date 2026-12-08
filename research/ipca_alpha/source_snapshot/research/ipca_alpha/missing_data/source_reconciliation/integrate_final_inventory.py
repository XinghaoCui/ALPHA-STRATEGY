"""Inventory the two delivered directories without modifying their contents."""
from pathlib import Path
import hashlib
import json
import shutil
import pandas as pd
import pyarrow.csv as csv
import pyarrow.compute as pc

ROOT = Path(__file__).resolve().parents[4]
DATA = Path(r'E:\Alpha lab data\Data\Data')
OUT = ROOT / 'results/independent_ipca_alpha/phase2_5_missing_data/final_source_integration_20261204'


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def save_json(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding='utf-8')


def inventory():
    assert (ROOT / 'Data').resolve() == DATA.resolve()
    records = []
    for folder, archive in [('Supplement_data_IPCA','supplements/20261204_final'), ('L36_supplement','L36_supplement')]:
        base = DATA / folder
        dest = ROOT / 'research_data/ipca_alpha' / archive
        assert dest.resolve().is_relative_to(ROOT.resolve())
        for path in sorted(base.rglob('*')):
            if not path.is_file():
                continue
            paired = next((p for p in [path.with_suffix('.sql'), path.with_suffix('.sql.sql')] if p.is_file() and p != path), None)
            digest = sha(path)
            r = dict(source=str(path), via_junction=str(ROOT/'Data'/folder/path.relative_to(base)),
                     bytes=path.stat().st_size, sha256=digest, modified_ns=path.stat().st_mtime_ns,
                     download_time=None, release_version=None, sql_path=str(paired) if paired else None,
                     sql=paired.read_text(encoding='utf-8-sig') if paired else None)
            old = path.name.startswith('crsp_endpoint') or path.stem == 'crsp_stkdelists' or path.suffix == '.rar' or path.name in ['query_manifest.json','交付说明.txt']
            r['classification'] = 'HISTORICAL_REPRODUCTION' if old else ('UNKNOWN_KEYS_ONLY' if path.stem=='fyy1n5kspyskvcqk' else 'AUDIT_INPUT_NOT_FORMAL')
            if old:
                old_meta = json.loads((DATA/'Supplement_data_IPCA/query_manifest.json').read_text(encoding='utf-8'))
                match = next((x for x in old_meta['files'] if x['file']==path.name), None)
                if match:
                    r.update(download_time=match['query_started_asia_shanghai'], release_version=old_meta['source'])
            if path.suffix == '.csv':
                reader = csv.open_csv(path, read_options=csv.ReadOptions(block_size=2**22))
                r.update(schema={n:str(reader.schema.field(n).type) for n in reader.schema.names},rows=0)
                names = {n.lower():n for n in reader.schema.names}
                selected = [names[n] for n in ['dlycaldt','delistingdt','secinfostartdt','secinfoenddt','datadate'] if n in names]
                idcol = names.get('permno',names.get('gvkey'))
                ids = set()
                nulls = dict.fromkeys(reader.schema.names,0); bounds={}
                for batch in reader:
                    r['rows'] += batch.num_rows
                    if idcol:
                        ids.update(pc.unique(batch[idcol]).to_pylist())
                    for n in batch.schema.names:
                        nulls[n] += batch[n].null_count
                    for n in selected:
                        lo,hi=pc.min_max(batch[n]).as_py().values()
                        if lo is not None:
                            a,b=bounds.get(n,(lo,hi))
                            bounds[n]=(min(a,lo),max(b,hi))
                r.update(unique_ids=len(ids-{None}),date_bounds=bounds,arrow_null_counts=nulls)
            if path.suffix == '.rar':
                previous = ROOT/'research/ipca_alpha/phase2_5c/archive_inventory.csv'
                r['member_inventory_reference']=str(previous)
            if path.stat().st_size <= 120_000_000:
                backup = dest / path.relative_to(base)
                backup.parent.mkdir(parents=True,exist_ok=True)
                if backup.exists() and sha(backup) != digest:
                    backup = backup.with_name(backup.stem+'__'+digest[:16]+backup.suffix)
                if not backup.exists():
                    shutil.copy2(path,backup)
                assert sha(backup)==digest
                r['backup']=str(backup)
            records.append(r)
            print(path.name,r.get('rows'),r.get('unique_ids'),r.get('date_bounds'),flush=True)
            save_json('data_registry.partial.json',records)
    return records


if __name__ == '__main__':
    inventory()
