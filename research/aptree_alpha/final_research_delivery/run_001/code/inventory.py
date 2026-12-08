"""建立终版源代码和冻结输入清单。"""
import hashlib
from pathlib import Path

import pandas as pd

ROOT=Path.cwd()
PACKAGE=Path(__file__).resolve().parent.parent
REPRO=PACKAGE/"reproducibility"
AP=Path("research/aptree_alpha")
STAGES=AP/"phase_ii_inference"
S1=STAGES/"stage1_alignment_gate/run_001"
S2=STAGES/"stage2_alpha_stability/run_001"
CLOSED=AP/"phase_ii_closure_phase_iii_readiness/run_001"
BASE=Path("results/aptree_alpha_20261204")

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()

def main():
    rows=[]
    for path in sorted((PACKAGE/"code").rglob("*.py")):
        relative=path.relative_to(PACKAGE).as_posix()
        original=(S2/"stage2.py" if path.name=="stage2.py" else AP/path.name)
        archived="/archive/" in path.as_posix()
        if archived and sha(ROOT/original)!=sha(path):
            raise ValueError(f"原件与副本不同 {path}")
        rows.append(dict(package_path=relative,original_path=original.as_posix() if archived else relative,
                         sha256=sha(path),role="历史原件" if archived else "交付复算入口"))
    pd.DataFrame(rows).to_csv(REPRO/"SOURCE_CODE_MANIFEST.csv",index=False,encoding="utf-8-sig")
    inputs={}
    for row in pd.read_csv(S1/"01_INPUT_HASH_AUDIT.csv").query("group=='Frozen aggregate'").itertuples():
        path=Path(row.path)
        if sha(path)!=row.sha256 or (pd.notna(row.expected) and row.expected!=row.sha256):
            raise ValueError(f"冻结输入 SHA-256 不符 {path}")
        inputs[path.relative_to(ROOT).as_posix()]=(row.sha256,"历史聚合输入")
    extras=[S1/name for name in ("AUDIT_SUMMARY.json","01_INPUT_HASH_AUDIT.csv","02_PORTFOLIO_ALIGNMENT_AUDIT.csv")]
    extras += [S2/path for path in (
        "01_bootstrap/BOOTSTRAP_RESULTS.csv","01_bootstrap/BOOTSTRAP_ALPHA_DISTRIBUTIONS.csv",
        "02_rolling_alpha/ROLLING_60M_ALPHA.csv","02_rolling_alpha/ROLLING_ALPHA_SUMMARY.csv",
        "02_rolling_alpha/FULL_SAMPLE_ALPHA_YEAR_CONTRIBUTIONS.csv","03_factor_beta/FACTOR_BETA_HAC.csv")]
    extras += sorted((CLOSED/"stage1_attribution").glob("*.csv"))
    extras += [BASE/"phase_04_08_v12/run_001/PILOT_CONFIG.json"]
    for path in extras:
        inputs[path.as_posix()]=(sha(path),"历史审计或缓存运行依赖")
    pd.DataFrame([dict(path=path,sha256=hash_,purpose=role,bytes=(ROOT/path).stat().st_size)
                  for path,(hash_,role) in sorted(inputs.items())]).to_csv(
                      REPRO/"INPUT_DATA_MANIFEST.csv",index=False,encoding="utf-8-sig")

if __name__=="__main__":
    main()

