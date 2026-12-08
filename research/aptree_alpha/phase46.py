"""Read-only Phase 4.6 inventory and targeted delisting reconciliation."""
import hashlib
import json
import os
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from pypdf import PdfReader

NEW = Path(os.environ.get("ALPHA_APTREE_UPDATED_ROOT", "E:/Alpha lab data/Data/Data"))
OUT = Path("results/aptree_alpha_20261204/phase_04_06/run_001")
IDS = [12883, 13791, 45241]

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def inventory(root, exclude=None):
    files = []
    for directory, subdirs, names in os.walk(root):
        subdirs[:] = sorted(d for d in subdirs if Path(directory, d) != exclude)
        for name in sorted(names):
            path = Path(directory, name)
            st = path.stat()
            files.append(dict(path=path.relative_to(root).as_posix(), size_bytes=st.st_size,
                              mtime_ns=st.st_mtime_ns, type=path.suffix.lower()))
    return files

def main():
    previous = json.loads((OUT.parents[1]/"DATA_VERSION_MANIFEST.json").read_text(encoding="utf-8"))
    old = inventory(NEW.parent, NEW)
    new = inventory(NEW)
    pd.DataFrame(old or [],columns=["path","size_bytes","mtime_ns","type"]).to_csv(OUT/"OLD_ROOT_INVENTORY.csv",index=False)
    pd.DataFrame(new).to_csv(OUT/"UPDATED_ROOT_INVENTORY.csv",index=False)
    parquet, schema, csv = {}, [], []
    for item in new:
        rel = item["path"]
        path = NEW/rel
        if item["type"] in {".pdf",".tex",".json",".sql",".py",".txt"}:
            item["sha256"] = sha(path)
        if item["type"] == ".parquet":
            pf = pq.ParquetFile(path)
            with path.open("rb") as stream:
                stream.seek(-8, 2)
                length = int.from_bytes(stream.read(4), "little")
                stream.seek(-8-length, 2)
                footer = hashlib.sha256(stream.read(length)).hexdigest()
            old_version = previous["parquet"].get("Data/"+rel,{})
            meta = dict(rows=pf.metadata.num_rows,groups=pf.metadata.num_row_groups,
                        writer=pf.metadata.created_by,footer_sha256=footer,
                        matches_previous_footer=footer==old_version.get("footer_sha256"),
                        date_bounds={},key_check=old_version.get("key_check") if footer==old_version.get("footer_sha256") else None)
            for i, field in enumerate(pf.schema_arrow):
                stats=[pf.metadata.row_group(j).column(i).statistics for j in range(meta["groups"])]
                nulls=sum(s.null_count for s in stats) if all(s and s.has_null_count for s in stats) else None
                schema.append(dict(path=rel,column=field.name,dtype=str(field.type),nulls=nulls))
                if field.name.lower().endswith("date") or field.name in ("rdq","linkdt","linkenddt"):
                    bounds=[s for s in stats if s and s.has_min_max]
                    if bounds:
                        meta["date_bounds"][field.name]=[str(min(s.min for s in bounds)),
                                                        str(max(s.max for s in bounds)),len(bounds)]
            parquet[rel]=meta
        elif item["type"] == ".csv":
            columns=list(pd.read_csv(path,nrows=0).columns)
            normalized={c.lower():c for c in columns}
            keys=next((k for k in [("permno","delistingdt"),("permno","dlycaldt"),
                                   ("permno","secinfostartdt","secinfoenddt"),
                                   ("gvkey","datadate")] if set(k)<=normalized.keys()),())
            selected=[normalized[k] for k in keys] or columns[:1]
            frame=pd.read_csv(path,usecols=selected,low_memory=False)
            date_ranges={}
            for key in keys:
                if "dt" in key or "date" in key:
                    dates=pd.to_datetime(frame[normalized[key]],errors="coerce")
                    date_ranges[key]=[str(dates.min()),str(dates.max()),int(dates.isna().sum())]
            csv.append(dict(path=rel,rows=len(frame),columns=columns,key=list(keys),
                repeated_keys=int(frame.duplicated().sum()) if keys else None,date_ranges=date_ranges))
    pdf=PdfReader(NEW/"CRSP_Daily_Manual_v10.pdf")
    pages={str(i+1):page.extract_text() for i,page in enumerate(pdf.pages)}
    (OUT/"MANUAL_TEXT_INDEX.json").write_text(json.dumps(
        {"pages":len(pages),"matches":{term:[i for i,t in pages.items() if term in t]
         for term in ["dlydelflg","tot_ret","mvel1","stkdelists","sharetype"]}},indent=2),encoding="utf-8")
    pd.DataFrame(schema).to_csv(OUT/"UPDATED_PARQUET_SCHEMA.csv",index=False)
    (OUT/"MIGRATION_MANIFEST.json").write_text(json.dumps(dict(
        old_root=str(NEW.parent),excluded=str(NEW),updated_root=str(NEW),
        old_files=old,updated_files=new,parquet=parquet,csv=csv),indent=2,ensure_ascii=False),encoding="utf-8")
    supp=NEW/"Supplement_data_IPCA"
    broad=pd.read_csv(supp/"crsp_stkdelists_allpermno_2000_2025.csv")
    details=broad[broad.permno.isin(IDS)].copy()
    daily=pd.read_csv(supp/"crsp_daily_239permno_20010718_20251215.csv",usecols=[
        "PERMNO","DlyCalDt","Ticker","DlyDelFlg","DlyPrc","DlyRet","DlyRetDurFlg","DlyDistRetFlg"])
    dates=pd.to_datetime(daily.DlyCalDt)
    daily[daily.PERMNO.isin(IDS)&dates.between("2014-06-27","2014-07-31")].to_csv(
        OUT/"TARGETED_CIZ_DAILY_CASES.csv",index=False)
    details.to_csv(OUT/"BROAD_DELISTING_CASES.csv",index=False)
    for capital in previous["p03"].values():
        for path, digest in capital["files"].items():
            if sha(Path(path))!=digest:
                raise ValueError(f"Frozen file changed: {path}")
    print("old",len(old),"new",len(new),"parquet",len(parquet),
          "unchanged_footers",sum(p["matches_previous_footer"] for p in parquet.values()),
          "csv",len(csv),"manual_pages",len(pages))
    print(details.to_string(index=False))

if __name__=="__main__":
    main()
