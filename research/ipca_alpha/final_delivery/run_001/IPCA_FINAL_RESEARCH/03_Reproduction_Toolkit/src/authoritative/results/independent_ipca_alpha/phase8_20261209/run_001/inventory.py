import csv, hashlib, json, subprocess
from pathlib import Path
import duckdb
import pandas as pd
import pyarrow.parquet as pq

OUT = Path(__file__).resolve().parent
ROOT = Path.cwd()
DATA = Path(r"E:\Alpha lab data\Data\Data")
HIST = ROOT / "results/independent_ipca_alpha"
ARCH = HIST / "final_reproducibility_archive_20261209"

def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()

def baseline():
    old = json.loads((ARCH / "05_frozen_hash_registry.json").read_text(encoding="utf8"))
    files = {Path(p) for p in old["files"] if Path(p).is_relative_to(ROOT)}
    files.update(p for p in ARCH.rglob("*") if p.is_file())
    rows = []
    for p in sorted(files):
        entry = old["files"].get(str(p), {})
        digest = sha(p) if p.is_file() else None
        rows.append(dict(path=str(p), bytes=p.stat().st_size if digest else None,
                         sha256=digest, archive_sha256=entry.get("sha256"),
                         status="missing" if digest is None else "archive_file" if not entry else
                         "match" if digest == entry["sha256"] else "historical_mismatch"))
    git = subprocess.run(["git", "status", "--short"], capture_output=True, text=True)
    pd.DataFrame(rows).to_csv(OUT / "BASELINE_INVENTORY.csv", index=False)
    (OUT / "BASELINE_HASH_MANIFEST.json").write_text(
        json.dumps(dict(root=str(ROOT), git=git.stderr.strip(), files=rows), indent=2), encoding="utf8")
    print("baseline", pd.Series([x["status"] for x in rows]).value_counts().to_dict(), flush=True)

def audit():
    con = duckdb.connect(config={"threads": 3})
    history = pd.read_json(ARCH / "16_data_manifest.json")
    previous = history.loc[history.sha256.notna()]
    rows = []
    families = {"CRSP", "Compustat", "Supplement_data_IPCA", "Code"}
    for p in sorted(DATA.rglob("*")):
        rel = p.relative_to(DATA)
        if "_legacy" in rel.parts or not p.is_file() or (len(rel.parts) > 1 and rel.parts[0] not in families):
            continue
        row = dict(path=str(p), relative_path=str(rel), bytes=p.stat().st_size, sha256=sha(p),
                   modified_utc=pd.Timestamp(p.stat().st_mtime, unit="s", tz="UTC").isoformat())
        if p.suffix.lower() in {".csv", ".parquet"}:
            try:
                relation = con.read_parquet(str(p)) if p.suffix.lower()==".parquet" else con.read_csv(str(p), sample_size=20000)
                row["schema"] = json.dumps(dict(zip(relation.columns,map(str,relation.types))))
                cols = [x for x in relation.columns if x.lower() in {
                    "date","dlycaldt","datadate","rdq","pdate","fdate","linkdt","linkenddt","delistingdt",
                    "dlstdt","dlpdt","namedt","nameendt","secinfostartdt","secinfoenddt","mthcaldt"}]
                def identifier(x):
                    return '"' + x.replace('"','""') + '"'
                values = relation.aggregate(",".join(["count(*)", *[f"{agg}({identifier(x)})" for x in cols for agg in ("min","max")]])).fetchone()
                row["rows"] = values[0]
                row["coverage"] = json.dumps({x: list(values[i*2+1:i*2+3]) for i,x in enumerate(cols)}, default=str)
                by_name = {"crsp_clean_daily.parquet": ["permno","date"],
                           "ff_factors_daily.parquet": ["date"], "link.parquet": ["permno","gvkey","linkdt","linkenddt"],
                           "comp_funda.parquet": ["gvkey","datadate"], "comp_fundq.parquet": ["gvkey","datadate"]}
                keys = by_name.get(p.name)
                if keys:
                    projection = ",".join(map(identifier,keys))
                    unique = relation.project(projection).distinct().aggregate("count(*)").fetchone()[0]
                    row.update(candidate_key=projection, duplicate_key_rows=values[0]-unique)
            except Exception as e:
                row["profile_error"] = str(e)
        rows.append(row)
        pd.DataFrame(rows).to_csv(OUT / "NEW_DATA_INVENTORY.csv", index=False)
        print("profiled", rel, flush=True)
    newer = pd.DataFrame(rows)
    diffs = []
    for r in previous.itertuples():
        match = newer[newer.sha256.eq(r.sha256)]
        same_path = newer[newer.path.str.lower().eq(str(r.path).lower())]
        status = ("same_hash" if len(match) and len(same_path) and same_path.sha256.iloc[0]==r.sha256 else
                  "relocated_by_hash" if len(match) else "different_hash" if len(same_path) else "no_hash_match_in_audit")
        diffs.append(dict(historical_path=r.path,historical_sha256=r.sha256,status=status,
                          current_paths=" | ".join(match.path if len(match) else same_path.path)))
    for r in newer[~newer.sha256.isin(previous.sha256)].itertuples():
        diffs.append(dict(current_paths=r.path,status="current_file_without_matching_historical_hash"))
    pd.DataFrame(diffs).to_csv(OUT / "NEW_VS_HISTORICAL_DATA_COMPARISON.csv", index=False)

if __name__ == "__main__":
    import sys
    {"baseline":baseline,"audit":audit}[sys.argv[1]]()
