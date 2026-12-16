"""Publish the research series only after the independent auditors accept both ledgers."""
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT))
from results.k6_repair_20261216 import verify as v
from results.ipca_budget_20261215 import publish as shared
from results.ipca_overlay_20261215 import publish as multi

LABELS = {v.BASE:"原发布账",v.NEW:"修正四腿",v.MATCH:"旧模型同口径"}
sha,need,read = v.sha,v.need,v.a.read


def main():
    tables,src = shared.read_audited(HERE,v.EDGES)
    need(v.signature()==src["manifest"],"signed sources")
    audit = v.prior.document(v.OUT/"audit.json")
    need(audit["early"]["eligible"] and audit["scope"]=="research_only" and audit["rows"]==780
         and audit["daily"]["rows"]==10896 and audit["status"]=="PASS","audit scope")
    paths,scores,_,_ = shared.compare_accounts(tables,v.EDGES)
    wealth = shared.wealth_table(paths)
    metrics = shared.account_table(paths,scores,wealth)
    with patch.object(multi,"LABELS",LABELS):
        ff = multi.factor_table(paths,tables["attribution"],v.EDGES)
    daily,month = v.check_daily.check(v.OUT)
    need(daily==audit["daily"],"daily audit")
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        out = Path(tmp)/"release"
        out.mkdir()
        for mode,file in v.prior.ACCOUNTS.items():
            x = paths[v.NEW,mode].drop(columns="weight_wq40Q")
            x.to_csv(out/file,index=False)
        history = read(v.OUT/"risk_history.csv")
        history.to_csv(out/"risk_history.csv",index=False)
        s = tables["summary"]
        summary = s[(s.spec==v.NEW)&(s["mode"]=="fixed")&(s.period=="full")].copy()
        summary["portfolio"]=summary.portfolio.str.upper()
        summary.to_csv(out/"current_summary.csv",index=False)
        month.to_csv(out/"daily_monthly.csv",index=False)
        wealth.to_csv(out/"wealth.csv",index_label="month")
        metrics.to_csv(out/"metrics.csv")
        ff.to_csv(out/"ff6.csv")
        shared.draw_comparisons(wealth,v.BASE,[(v.MATCH,v.NEW)],LABELS,out/"wealth.png")
        for mode,file in v.prior.ACCOUNTS.items():
            x = read(out/file)
            original = tables["monthly"]
            orig = original[(original.spec==v.NEW)&(original["mode"]==mode)].drop(columns="weight_wq40Q")
            pd.testing.assert_frame_equal(x,orig.reset_index(drop=True),check_exact=True)
        src.update(spec=v.NEW,previous=v.BASE,primary="v10",cost_bp=10,stress_bp=20,
                   sources=list(v.k6.LEGS),ipca_k=6,features=18,ols_months=64,ipca_months=65,
                   annual_inputs="DATA01_local_partial_S2",scope="research_only",
                   unresolved=audit["unresolved"],script=sha(Path(__file__)),
                   outputs={p.name:sha(p) for p in sorted(out.iterdir())})
        (out/"decision.json").write_text(json.dumps(src,indent=2)+"\n",encoding="utf8")
        need(v.signature()==src["manifest"] and sha(v.OUT/"audit.json")==src["audit"],"changed archive")
        out.rename(HERE/"release")
    print("Released",sha(HERE/"release/decision.json"))


if __name__=="__main__":
    main()
