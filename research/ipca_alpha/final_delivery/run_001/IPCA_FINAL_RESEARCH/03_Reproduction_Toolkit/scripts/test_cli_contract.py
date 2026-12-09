"""Probe CLI rejection behavior without touching frozen paths."""
import argparse
from pathlib import Path
import subprocess
import sys
import pandas as pd
from reproduce import T

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--evidence-root",required=True,type=Path)
    p.add_argument("--data-root",required=True,type=Path)
    a=p.parse_args()
    o=a.output.resolve()
    o.mkdir(parents=True,exist_ok=False)
    e=a.evidence_root.resolve()
    d=a.data_root.resolve()
    primary=[sys.executable,"-B",str(T/"scripts/reproduce.py")]
    roots=["--evidence-root",str(e),"--data-root",str(d)]
    fake=o/"fake_data"
    fake.mkdir()
    contaminated=o/"contaminated"
    contaminated.mkdir()
    (contaminated/"existing.txt").write_text("sentinel")
    wrong=o/"wrong_data"
    (wrong/"CRSP").mkdir(parents=True)
    (wrong/"CRSP/ff_factors_daily.parquet").write_text("fixture, not data")
    cases=[
        ("invalid worker count",["validate_data",*roots,"--output",str(o/"workers"),"--workers","0"],"workers must be positive"),
        ("output contamination",["validate_data",*roots,"--output",str(contaminated)],"output must be empty"),
        ("protect authorized root",["validate_data",*roots,"--output",str(d/"phase9_protection_probe")],"output overlaps protected inputs"),
        ("missing input",["reproduce_p03","--evidence-root",str(fake),"--data-root",str(d),"--output",str(o/"missing")],"AssertionError"),
        ("mismatched daily file",["reproduce_p03","--evidence-root",str(e),"--data-root",str(wrong),"--output",str(o/"wrong")],"SHA256 mismatch"),
    ]
    results=[]
    for i,(title,args,message) in enumerate(cases):
        rc=subprocess.run(primary+args,capture_output=True,text=True,encoding="utf8",errors="replace")
        (o/f"case_{i}.log").write_text(rc.stdout+"\n"+rc.stderr,encoding="utf8")
        results.append(dict(case=title,expected=message,returncode=rc.returncode,
                            status="PASS" if rc.returncode!=0 and message in rc.stderr else "FAIL"))
    result=pd.DataFrame(results)
    result.to_csv(o/"CLI_NEGATIVE_TEST_RESULTS.csv",index=False)
    assert result.status.eq("PASS").all()
    assert (contaminated/"existing.txt").read_text()=="sentinel"
    assert not (d/"phase9_protection_probe").exists()
if __name__=="__main__":
    main()

