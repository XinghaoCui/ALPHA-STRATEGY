"""在独立目录执行冻结基准的两级复现。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

BASE = Path("results/aptree_alpha_20261204")
BENCH = BASE / "phase_04_10_l10/run_002"
SOURCE = BASE / "phase_04_06b/run_001/DATA_SOURCE_MANIFEST_V2.json"
EVENT = Path("cache/aptree_alpha/phase_04_07/run_001/crsp_daily_raw/_delist.parquet")
FREEZE = "42d175e7dc770757a8b438bfe18b740fe5bb4612e0fc75352a110e9bbab44107"
FACTOR = "76a4ebae02bec2e37887198167062a7d0b537aeb9b2fe4d8298bd30728f9c195"

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def verify(path, expected):
    if digest(path) != expected:
        raise ValueError(f"SHA-256 不符 {path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("level", choices=["2","3"])
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    project, data, work = (p.resolve() for p in (args.project,args.data,args.work))
    src = Path(__file__).resolve().parent / "archive/research/aptree_alpha"
    original = project / BENCH
    verify(original/"BENCHMARK_FREEZE_MANIFEST.json",FREEZE)
    verify(original/"FROZEN_AP_TEST_SERIES.csv",FACTOR)
    freeze=json.loads((original/"BENCHMARK_FREEZE_MANIFEST.json").read_text())
    for name, hash_ in freeze["code_sha256"].items():
        verify(src/name,hash_)
    verify(project/SOURCE,freeze["sources_manifest_sha256"])
    manifest=json.loads((project/SOURCE).read_text())
    required=["CRSP/ff_factors_daily.parquet"]
    if args.level=="3":
        required += ["CRSP/crsp_clean_daily.parquet","Compustat/clean/comp_funda.parquet",
                     "Compustat/link.parquet","Compustat/raw/crsp_secinfo.parquet"]
    for name in required:
        entry=manifest["files"].get(name)
        if entry is None:
            entry={"sha256":"babce7bad03211c907ef5e50d6d9e2e662f8251f51bac1dafa9a74d763c6a2ee"}
        verify(data/name,entry["sha256"])
    cfg=Path("research/aptree_alpha/data_sources.json")
    pilot=BASE/"phase_04_08_v12/run_001/PILOT_CONFIG.json"
    work.mkdir(parents=True,exist_ok=False)
    out=work/"benchmark"
    out.mkdir()
    (work/cfg).parent.mkdir(parents=True)
    (work/cfg).write_text(json.dumps({"data_root":data.as_posix()}),encoding="utf-8")
    (work/pilot).parent.mkdir(parents=True)
    (work/pilot).write_bytes((project/pilot).read_bytes())
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1",
             ALPHA_L10_VALIDATION_OUTPUT=str(out))
    def run(script,*extra):
        subprocess.run([sys.executable,str(src/(script+".py")),*extra],cwd=work,env=env,check=True)
    if args.level=="3":
        verify(project/EVENT,"6183966b4edd0c09e0e1123108f6b91b4b71144eb9f3dbcedfff69ebc5691903")
        (work/EVENT).parent.mkdir(parents=True)
        (work/EVENT).write_bytes((project/EVENT).read_bytes())
        run("canonical_market_cache","--years",*map(str,range(1979,2026)))
        run("canonical_panel_cache")
        run("canonical_nodes_fast")
        run("canonical_production_fit","--fit")
        for key, model in freeze["models"].items():
            target,spec=key[2:].split("_",1)
            built=json.loads((out/f"HIERARCHY_{spec}.json").read_text())["models"][target]
            if built["paths"]!=model["paths"]:
                raise ValueError(f"{key} 路径选择不符")
            for field in ("weights","means"):
                np.testing.assert_allclose(built[field],model[field],atol=5e-10,rtol=0)
        print("L3 训练与剪枝参数一致",flush=True)
    (out/"BENCHMARK_FREEZE_MANIFEST.json").write_bytes((original/"BENCHMARK_FREEZE_MANIFEST.json").read_bytes())
    if args.level=="3":
        run("canonical_panel_cache","--test")
    else:
        panel=Path("cache/aptree_alpha/canonical_l10_test_panels_v1")
        dest=work/panel
        dest.mkdir(parents=True)
        for month in pd.period_range("2015-02","2025-12",freq="M"):
            name=f"{month}.parquet"
            (dest/name).write_bytes((project/panel/name).read_bytes())
    run("canonical_benchmark","score")
    a=pd.read_csv(out/"FROZEN_AP_TEST_SERIES.csv")
    b=pd.read_csv(original/"FROZEN_AP_TEST_SERIES.csv")
    pd.testing.assert_frame_equal(a,b,check_exact=False,rtol=0,atol=5e-12)
    print(f"L{args.level} 复算 131 月全部 10 项冻结因子及 SDF，最大绝对差 {(a.iloc[:,1:]-b.iloc[:,1:]).abs().max().max():.3g}",flush=True)

if __name__=="__main__":
    main()


