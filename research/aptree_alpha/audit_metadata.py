import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

root = Path.cwd()
out = root / "results/aptree_alpha_20261204"
source = Path(os.environ.get("ALPHA_DATA_ROOT", "E:/Alpha lab data/Data"))
archive = Path.home() / "Downloads/ALPHA-STRATEGY-main.zip"

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def stamp(path):
    stat = path.stat()
    return {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}

manifest = {
    "source_root": str(source),
    "inventory": {p.relative_to(source).as_posix(): stamp(p)
                  for p in sorted(source.rglob("*")) if p.is_file()},
    "python": sys.version, "executable": sys.executable,
    "packages": sorted({f"{d.metadata['Name']}=={d.version}"
                        for d in importlib.metadata.distributions()}),
    "archive": {"path": str(archive), "sha256": sha(archive)},
    "parquet": {}, "p03": {}, "source_hashes": {},
}
with zipfile.ZipFile(archive) as z:
    members = {n.partition("/")[2]: n for n in z.namelist() if not n.endswith("/")}
    manifest["archive"].update(file_count=len(members),
        git_history=any(n.startswith(".git/") for n in members),
        missing_local_files=[n for n in members if not (root/n).is_file()],
        p03_members=[n for n in members if "p03_ledger_monthly.csv" in n])
    for name in ["AGENT.md", "AGENTS.md", "aptree.py", "characteristics.py",
                 "data_loader.py", "holdings_ledger.py", "fiveleg_variant_utils.py"]:
        manifest["source_hashes"][name] = {
            "local": sha(root/name),
            "archive": hashlib.sha256(z.read(members[name])).hexdigest() if name in members else None,
        }

schema = []
for rel in manifest["inventory"]:
    if not rel.endswith(".parquet"):
        continue
    path = source / rel
    pf = pq.ParquetFile(path)
    meta = pf.metadata
    info = {"rows": meta.num_rows, "groups": meta.num_row_groups,
            "writer": meta.created_by, "format": meta.format_version,
            "footer_sha256": None, "dates": {}}
    with path.open("rb") as f:
        f.seek(-8, 2)
        size = int.from_bytes(f.read(4), "little")
        f.seek(-8-size, 2)
        info["footer_sha256"] = hashlib.sha256(f.read(size)).hexdigest()
    for i, field in enumerate(pf.schema_arrow):
        stats = [meta.row_group(j).column(i).statistics for j in range(meta.num_row_groups)]
        nulls = sum(s.null_count for s in stats) if all(s is not None and s.has_null_count for s in stats) else None
        bounds = [s for s in stats if s is not None and s.has_min_max]
        if bounds and (field.name.lower().endswith("date") or field.name.lower() in
                       {"rdq", "linkdt", "linkenddt", "caldt", "mthcaldt"}):
            info["dates"][field.name] = {"min": str(min(s.min for s in bounds)),
                "max": str(max(s.max for s in bounds)), "groups_with_bounds": len(bounds)}
        schema.append([rel, field.name, str(field.type), field.nullable, nulls])
    names = set(pf.schema_arrow.names)
    keys = next((k for k in [("permno","date"),("gvkey","datadate"),
                            ("gvkey","permno","linkdt","linkenddt"),("date",)]
                 if set(k) <= names), None)
    if keys:
        small = meta.num_rows <= 100000 or ("clean/comp_fund" in rel)
        table = (pf.read(columns=list(keys), use_threads=False) if small else
                 next(pf.iter_batches(batch_size=8192, columns=list(keys), use_threads=False)))
        frame = table.to_pandas()
        info["key_check"] = {"columns": keys, "rows_checked": len(frame),
            "duplicate_rows_beyond_first": int(frame.duplicated().sum()),
            "null_key_rows": int(frame.isna().any(axis=1).sum())}
    manifest["parquet"][rel] = info

rf_series = {}
for rel in manifest["parquet"]:
    if rel.endswith(("ff_factors_daily.parquet","ff_fivefactors.parquet")):
        frame = pd.read_parquet(source/rel)
        frame.columns = frame.columns.str.lower()
        info = manifest["parquet"][rel]
        info["factor_profile"] = {c: [float(frame[c].min()),float(frame[c].max()),int(frame[c].isna().sum())]
                                  for c in frame.select_dtypes("number")}
        if {"rf","date"} <= set(frame.columns) and rel.endswith("ff_factors_daily.parquet"):
            rf_series[rel] = (1+frame.rf).groupby(pd.to_datetime(frame.date).dt.to_period("M")).prod()-1

for mode in ("pb","regt"):
    folder = root / f"results/fiveleg_improvement_20261201/p03_{mode}"
    ledger = folder / "p03_ledger_monthly.csv"
    config = folder / "p03_config.json"
    x = pd.read_csv(ledger)
    months = pd.to_datetime(x.realized_month).dt.to_period("M")
    expected = pd.period_range("2015-02","2025-12",freq="M")
    e = x.total_net-x.rf
    computed = x.ls_net + x[["cash_interest","proceeds_interest","short_margin_interest",
                             "futures_margin_interest"]].sum(axis=1) - x[["financing_cost",
                             "borrow_fee","unborrowable_cost","futures_basis_roll_cost"]].sum(axis=1)
    info = {"files": {p.relative_to(root).as_posix(): sha(p) for p in (ledger,config)},
        "config": json.loads(config.read_text(encoding="utf-8-sig")), "rows": len(x),
        "first_month": str(months.min()), "last_month": str(months.max()),
        "exact_ordered_window": list(months)==list(expected),
        "formation_plus_one": bool(((pd.to_datetime(x.formation_date).dt.to_period("M")+1)==months).all()),
        "duplicate_months": int(months.duplicated().sum()),
        "finite_numeric": bool(np.isfinite(x.select_dtypes("number")).all().all()),
        "margin_violations": int(x.margin_violation.sum()),
        "excess_error": float((e-x.excess_total).abs().max()),
        "capital_error": float((computed-x.total_net).abs().max()),
        "nav_error": float(((1+x.total_net).cumprod()-x.nav_total).abs().max()),
        "excess_sharpe": float(np.sqrt(12)*e.mean()/e.std()),
        "rf_comparison": {}}
    for rel, rf in rf_series.items():
        aligned = rf.reindex(months).reset_index(drop=True)
        info["rf_comparison"][rel] = {"months_matched": int(aligned.notna().sum()),
            "max_error": float((aligned-x.rf).abs().max())}
    manifest["p03"][mode] = info

with (out/"DATA_SCHEMA.csv").open("x", encoding="utf-8-sig", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["path","column","arrow_type","nullable","footer_null_count"])
    writer.writerows(schema)
with (out/"DATA_VERSION_MANIFEST.json").open("x", encoding="utf-8") as f:
    json.dump(manifest,f,ensure_ascii=False,indent=2,allow_nan=False)
