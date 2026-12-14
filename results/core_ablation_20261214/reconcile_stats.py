"""Replay statistics from original monthly output after a floating point tie fix."""
import json
import os
from pathlib import Path
import tempfile
import shutil
import numpy as np
import pandas as pd
from design import require, digest
from metrics import evaluate


def main():
    here=Path(__file__).resolve().parent
    out=here/"out"
    backup=here/".stats_pending"
    files=("pairs.csv","manifest.json")
    def rollback():
        if not backup.exists():
            return
        original=json.loads((backup/"manifest.json").read_text(encoding="utf8"))
        require(digest(backup/"pairs.csv")==original["outputs"]["pairs.csv"],"backup mismatch")
        require(digest(out/"monthly.csv")==original["outputs"]["monthly.csv"],"other run")
        with tempfile.TemporaryDirectory(dir=here) as tmp:
            for f in files:
                shutil.copyfile(backup/f,Path(tmp)/f)
                os.replace(Path(tmp)/f,out/f)
            os.replace(backup,Path(tmp)/"restored")
    rollback()
    manifest=json.loads((out/"manifest.json").read_text(encoding="utf8"))
    if "correction" in manifest:
        require(digest(out/"pairs.csv")==manifest["outputs"]["pairs.csv"],"corrected table differs")
        print("Already corrected")
        return
    lock=out/"lock.json"
    require(digest(lock)==manifest["lock_sha256"],"selection changed")
    for name,sha in manifest["outputs"].items():
        require(digest(out/name)==sha,"changed "+name)
    def load(p):
        return pd.read_csv(p,float_precision="round_trip",low_memory=False)
    rows=load(out/"monthly.csv")
    rows["formation_date"]=pd.to_datetime(rows.formation_date)
    with tempfile.TemporaryDirectory(dir=here) as tmp:
        tmp=Path(tmp)
        evaluate(rows,tmp)
        for f in ["summary.csv","yearly.csv","pairs.csv"]:
            a,b=load(out/f),load(tmp/f)
            if f=="pairs.csv":
                diff=(a.p!=b.p)|(a.holm.fillna(1)!=b.holm.fillna(1))
                changes=a.loc[diff,["mode","portfolio","spec","p","holm"]].copy()
                changes["new_p"]=b.p
                changes["new_holm"]=b.holm
                print(changes.to_string(index=False))
                a,b=[x.drop(columns=["p","holm"]) for x in (a,b)]
            pd.testing.assert_frame_equal(a,b,check_exact=True)
        # Preserve original decimal strings in all non-test fields.
        new=(tmp/"pairs.csv").read_bytes().splitlines(keepends=True)
        old=(out/"pairs.csv").read_bytes().splitlines(keepends=True)
        require(len(new)==len(old) and new[0]==old[0] and old[0].strip().endswith(b",p,holm"),"schema")
        (tmp/"pairs.csv").write_bytes(b"".join(x.rsplit(b",",2)[0]+b","+y.rsplit(b",",2)[1]+b","+
            y.rsplit(b",",2)[2] for x,y in zip(old,new)))
        require(digest(out/"monthly.csv")==manifest["outputs"]["monthly.csv"],"monthly changed")
        manifest["correction"]={"reason":"Count ties within 1e-12 in both tails of centered Sharpe test",
            "original_pairs_sha256":manifest["outputs"]["pairs.csv"],"changed_tests":int(diff.sum()),
            "initial_code":{k:v for k,v in manifest["sources"].items() if k.endswith(("/metrics.py","/audit_saved.py"))}}
        manifest["outputs"]["pairs.csv"]=digest(tmp/"pairs.csv")
        for name in ("metrics.py","audit_saved.py","audit_extra.py","reconcile_stats.py"):
            p=here/name
            manifest["sources"][p.relative_to(here.parents[1]).as_posix()]=digest(p)
        (tmp/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")
        saved=tmp/"before"
        saved.mkdir()
        for f in files:
            shutil.copyfile(out/f,saved/f)
        os.replace(saved,backup)
        try:
            for f in files:
                os.replace(tmp/f,out/f)
            require(digest(out/"pairs.csv")==manifest["outputs"]["pairs.csv"],"commit failed")
            os.replace(backup,saved)
        except BaseException:
            rollback()
            raise


if __name__=="__main__":
    main()
