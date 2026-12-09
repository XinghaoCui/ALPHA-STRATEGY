"""Local metadata and historical-evidence comparison, without loading CRSP observations."""
from datetime import datetime
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import pandas as pd
import pyarrow.parquet as pq


ROOT = Path(r"C:\Users\Han\Projects\ALPHA-STRATEGY")
BASE = ROOT / "results/independent_ipca_alpha"
OLD = ROOT / "results/fiveleg_improvement_20261201"
PH6 = BASE / "phase6_five_leg_portfolio_alpha_20261208/run_001"
OUT = BASE / "phase6_1_local_evidence_recovery_20261208/run_001"


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def sha(p):
    with p.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def table(name, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    path = OUT / name
    content = buffer.getvalue().encode("utf-8")
    if path.exists():
        if path.read_bytes() != content:
            raise RuntimeError(f"Resume output differs: {path}")
    else:
        with path.open("xb") as f:
            f.write(content)


def file_info(path, digest=None):
    s = path.stat()
    return dict(path=str(path), sha256=digest or sha(path), bytes=s.st_size,
                modified_local=datetime.fromtimestamp(s.st_mtime).astimezone().isoformat())


def metadata(path):
    p = pq.ParquetFile(path)
    schema = p.schema_arrow
    date_idx = schema.names.index("date") if "date" in schema.names else None
    dates = []
    if date_idx is not None:
        for group in range(p.num_row_groups):
            stats = p.metadata.row_group(group).column(date_idx).statistics
            if stats is not None and stats.has_min_max:
                dates.append((str(stats.min)[:10], str(stats.max)[:10]))
    return dict(rows=p.metadata.num_rows, columns=len(schema.names), row_groups=p.num_row_groups,
                start=min(x[0] for x in dates) if dates else "", end=max(x[1] for x in dates) if dates else "",
                schema_json=json.dumps({f.name: str(f.type) for f in schema}))


def main():
    assert Path.cwd().resolve() == ROOT and sys.dont_write_bytecode
    data = (ROOT / "Data").resolve(strict=True)
    assert data == Path(r"E:\Alpha lab data\Data\Data")
    preflight = read(PH6 / "00_preflight_isolation.json")
    frozen = dict(preflight["frozen_hashes"])
    for name, digest in read(PH6 / "REPRODUCIBILITY_MANIFEST.json")["outputs_sha256"].items():
        frozen[str(PH6 / name)] = digest
    frozen[str(PH6 / "REPRODUCIBILITY_MANIFEST.json")] = sha(PH6 / "REPRODUCIBILITY_MANIFEST.json")
    for p, digest in frozen.items():
        assert sha(Path(p)) == digest, p
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / "REPRODUCIBILITY_MANIFEST.json").exists()
    history = read(OLD / "baseline_config.json")["data"]["ff"]
    legacy = data / "_legacy/CRSP"
    supp = data / "Supplement_data_IPCA"
    scopes = (data.parent, ROOT / "results")
    pattern = re.compile(r"ff.*factor|crsp_clean|\.(rar|zip|7z)$|daily|manifest|filled|marked|execution|holding|trade|ledger|endpoint|backup|nav", re.I)
    index = []
    for scope in scopes:
        for parent, dirs, names in os.walk(scope, followlinks=False):
            dirs[:] = sorted(d for d in dirs if "apt" not in d.lower()
                             and d not in {"checkpoints", "worker_tmp", "__pycache__", OUT.parent.name})
            for name in sorted(names):
                if pattern.search(name) and "aptree" not in name.lower():
                    index.append(dict(path=str(Path(parent) / name), search_scope=str(scope)))
    table("08_bounded_file_index.csv", index)
    ff_rows, values, tracked = [], {}, {}
    ff_paths = sorted({Path(r["path"]) for r in index if
                       Path(r["path"]).name.lower() in {"ff_factors_daily.parquet", "ff_fivefactors.parquet"}
                       and Path(r["path"]).is_relative_to(data.parent)})
    for path in ff_paths:
        info = file_info(path)
        m = metadata(path)
        df = pd.read_parquet(path)
        date_name = next(k for k in df if k.lower() in {"date", "caldt"})
        df[date_name] = pd.to_datetime(df[date_name])
        df = df.set_index(date_name, verify_integrity=True).sort_index()
        values[path] = df
        exact = info["sha256"].startswith(history["sha256_16"])
        if exact:
            assert len(df) == history["n_rows"] and m["start"] == history["start"] and m["end"] == history["end"]
        tracked[str(path)] = info["sha256"]
        ff_rows.append(info | m | dict(classification="EXACT_MATCH" if exact else "ALTERNATIVE_VERSION",
            factor_fields=",".join(k for k in df if k.lower() != "rf"),
            rf_field=next((k for k in df if k.lower() == "rf"), ""),
            missing_json=json.dumps({k: int(n) for k, n in df.isna().sum().items()}),
            units="decimal daily return" if path.name == "ff_factors_daily.parquet" else "not validated against P01",
            provenance=("P01/P02/P04 historical hash prefix, P01 date/row metadata" if exact else
                        "current CRSP delivery" if path.parent == data / "CRSP" else "Compustat raw _manifest.json / FF5 family")))
    table("01_ff_source_candidates.csv", ff_rows)
    exact = [Path(r["path"]) for r in ff_rows if r["classification"] == "EXACT_MATCH"]
    assert exact and legacy / "ff_factors_daily.parquet" in exact
    original = values[legacy / "ff_factors_daily.parquet"]
    comparisons = []
    for path, candidate in values.items():
        common = original.index.intersection(candidate.index)
        for col in original.columns:
            row = dict(candidate=str(path), column=col, reference_rows=len(original), common_days=len(common),
                       reference_only_days=len(original.index.difference(candidate.index)),
                       candidate_only_days=len(candidate.index.difference(original.index)),
                       field_available=col in candidate, max_abs_difference=None, unequal_nonmissing=None,
                       missing_mask_difference=None)
            if col in candidate and path.name == "ff_factors_daily.parquet":
                a, b = original.loc[common, col], candidate.loc[common, col]
                valid = a.notna() & b.notna()
                a, b = a[valid], b[valid]
                row.update(max_abs_difference=float((a-b).abs().max()) if len(a) else None,
                           unequal_nonmissing=int(a.ne(b).sum()),
                           missing_mask_difference=int((original.loc[common,col].isna() != candidate.loc[common,col].isna()).sum()))
            elif col in candidate:
                row["comparison_limit"] = "FF5 family; units and matching definitions not certified"
            comparisons.append(row)
    table("02_ff_version_comparison.csv", comparisons)

    crsp_rows = []
    for p, extractor, state in (
        (legacy / "crsp_clean_daily.parquet", data / "_legacy/Code/CRSP/DataExtraction.py", "UNVERIFIED"),
        (data / "CRSP/crsp_clean_daily.parquet", data / "Code/_crsp/DataExtraction.py", "ALTERNATIVE_VERSION"),
    ):
        info = file_info(p, frozen.get(str(p)))
        text = extractor.read_text(encoding="utf-8-sig")
        sql = dict(re.findall(r'(SQL_(?:DAILY|CUMFAC))\s*=\s*"""([\s\S]*?)"""', text))
        assert len(sql) == 2
        tracked.update({str(p): info["sha256"], str(extractor): sha(extractor)})
        crsp_rows.append(info | metadata(p) | dict(classification=state, local_extractor=str(extractor),
            source_tables=",".join(sorted(set(re.findall(r"\b(?:FROM|JOIN)\s+(crsp\.\w+)", " ".join(sql.values()), re.I)))),
            local_sql_text_sha256=json.dumps({k: hashlib.sha256(v.encode()).hexdigest() for k,v in sql.items()}),
            production_input_hash="not recorded", production_sql_hash="not recorded",
            provenance="Local script text and candidate footer; neither has historical run linkage"))
    arch_tool = Path(r"C:\Program Files\WinRAR\UnRAR.exe")
    for p in sorted(supp.glob("*.rar")):
        listing = subprocess.run([str(arch_tool), "lb", str(p)], check=True, stdout=subprocess.PIPE).stdout
        names = sorted(listing.decode("gb18030").splitlines())
        info = file_info(p)
        tracked[str(p)] = info["sha256"]
        meta = subprocess.run([str(arch_tool), "p", "-inul", str(p), "_manifest.json"], check=True,
                              stdout=subprocess.PIPE).stdout
        local_manifest = json.loads(meta.decode("utf-8-sig"))
        record = {k: local_manifest[k] for k in ("sql_sha", "download_start", "last_date", "n_months", "updated_at")
                  if k in local_manifest}
        crsp_rows.append(info | dict(classification="UNVERIFIED", production_input_hash="not recorded",
                         archive_members=len(names), manifest_member_sha256=hashlib.sha256(meta).hexdigest(),
                         archive_manifest_json=json.dumps(record, ensure_ascii=False),
                         archive_has_expected_clean_crsp_or_daily_ff=any(Path(n).name in
                             {"crsp_clean_daily.parquet","ff_factors_daily.parquet"} for n in names),
                         provenance="Existing WRDS raw archive; listing and small manifest only"))
    for p in (supp / "crsp_endpoint_daily_with_status.csv", supp / "crsp_daily_239permno_20010718_20251215.csv",
              data / "L36_supplement/crsp_daily_quotes_l36_supplement.csv"):
        s = p.stat()
        with p.open(encoding="utf-8-sig") as handle:
            fields = next(csv.reader(handle))
        crsp_rows.append(dict(path=str(p), bytes=s.st_size, modified_local=datetime.fromtimestamp(s.st_mtime).astimezone().isoformat(),
                              schema_json=json.dumps(fields), classification="ALTERNATIVE_VERSION",
                              provenance="Supplement header only; no portfolio positions or P01/P03 input linkage"))
    table("03_crsp_source_candidates.csv", crsp_rows)
    for p, digest in (frozen | tracked).items():
        assert sha(Path(p)) == digest, p
    with (OUT / "evidence_machine_summary.json").open("x", encoding="utf-8") as f:
        json.dump({"ff_original_path": str(legacy / "ff_factors_daily.parquet"), "ff_historical_prefix": history["sha256_16"],
                   "frozen": frozen, "candidate_hashes": tracked, "scopes": list(map(str, scopes)),
                   "files_indexed": len(index), "crsp_observation_rows_read": 0}, f, indent=2)


if __name__ == "__main__":
    main()
