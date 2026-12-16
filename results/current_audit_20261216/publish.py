"""Only use independently verified results. No trading or historical archive writes."""
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from results.current_audit_20261216 import verify
from results.ipca_budget_20261215 import publish as shared
from results.ipca_overlay_20261215 import publish as multi

LABELS = dict(four_iv_k6="原四腿",nav="资本分母",carry="季度延续",aligned="风险同步",labels="训练修正")


def main():
    tables,src = shared.read_audited(HERE,verify.EDGES)
    shared.cs.check(verify.signature()==src["manifest"],"verification")
    paths,scores,pairs,_ = shared.compare_accounts(tables,verify.EDGES)
    shared.reconcile_official(paths,tables["legs"])
    nav = shared.wealth_table(paths)
    stats = shared.account_table(paths,scores,nav)
    with patch.object(multi,"LABELS",LABELS):
        ff = multi.factor_table(paths,tables["attribution"],verify.EDGES)
    with tempfile.TemporaryDirectory(dir=HERE) as temp:
        stage = Path(temp)/"scoring"
        stage.mkdir()
        stats.to_csv(stage/"metrics.csv")
        nav.to_csv(stage/"wealth.csv",index_label="month")
        ff.to_csv(stage/"ff6.csv")
        checked = {}
        verify.validation(checked)
        stamp = json.loads((verify.OUT/"audit.json").read_bytes())
        shared.cs.check(all(stamp[k]==v for k,v in checked.items()),"grid recheck")
        grid = pd.DataFrame(checked["verification_grid"])
        grid.to_csv(stage/"grid.csv",index_label="k")
        shared.draw_comparisons(nav,verify.BASE,[("nav","carry"),("aligned","labels")],
                                LABELS,stage/"wealth.png")
        src.update(outputs={p.name:shared.cs.sha(p) for p in stage.iterdir()},
                   local_publisher=shared.cs.sha(Path(__file__)))
        (stage/"sources.json").write_text(json.dumps(src,indent=2),encoding="utf8")
        shared.cs.check(verify.signature()==src["manifest"] and
                        shared.cs.sha(verify.OUT/"audit.json")==src["audit"],"source changed")
        stage.rename(HERE/"scoring")


if __name__=="__main__":
    main()
