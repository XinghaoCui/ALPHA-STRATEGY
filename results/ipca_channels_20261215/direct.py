"""Supplemental K6 versus current comparison, from audited monthly accounts only."""
from pathlib import Path
import json
import sys
import tempfile
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT))
import compare_strategy as cs
from results.ipca_four_review_20261215 import run as prior


def main():
    cfg,monthly,stats,attr,_ = cs.inputs(HERE/"selected.json")
    audit = json.loads((HERE/"out/audit.json").read_bytes())
    cs.check(audit["winner"]=="k06" and audit["converged_winner"]=="k06","K mismatch")
    cfg.update(old="four_iv",old_label="正式四腿",new_label="财报修正与 K6",
        title="从正式四腿到财报修正与 K6",
        rules=cfg["rules"].split("**本组差异**")[0]+
              "**本组差异**\n\n正式四腿采用原财报和 K9。候选沿用相同 65 期窗口，以本轮可重建的年报修正重估 OLS18 和风险模型。用 OLS 均值及各 K 风险模型的独立 PB 账户在 2007 年 1 月至 2009 年 11 月形成的 35 期比较净超额夏普，选出 K6。最后标签于 2010 年 1 月 4 日结算。",
        mechanism="财报可用时间和普通股权益定义同时影响预期收益与共同风险暴露。改变 K 还会改变模型估计的共振程度，进而影响持仓、逆波动预算和成交。两项变化的合计差异无法分离各自的贡献。请结合[财报对照](../financial/REPORT.md)和[风险维数对照](../selected/REPORT.md)阅读。",
        limits="此项为看到主结果后补充的直接比较，仅作描述，不加入预登记的 11 项主检验。K 的选择发生在 2010 年部署前所能使用的验证窗口。缺少可核验的历史 SEC 逐报告映射，无法证明完整复现 S2。")
    cs.check(cfg["new"]=="selected","case")
    data = cs.aligned(monthly,cfg)
    scores,bands = cs.metrics(data,stats,cfg)
    # Cross-check index resampling against the engine's count-weighted implementation.
    for b in bands.itertuples():
        left,right = (data[b.mode,s] for s in ("old","new"))
        r = np.stack([frame[b.portfolio].to_numpy() for frame in (left,right)])
        sr,cg,n = prior.bt.bootstrap(r,left.rf.to_numpy(),left.month.astype(str).to_numpy(),b.block)
        for x,name in ((sr,"ds"),(cg,"dc")):
            delta = x[:,1]-x[:,0]
            expected = [delta[0],*np.quantile(delta[1+n:],[.025,.975])]
            cs.audit.compare(name,[getattr(b,name+suffix) for suffix in ("","_lo","_hi")],expected)
    models = cs.ff_rows(data,attr,cfg)
    with tempfile.TemporaryDirectory(dir=HERE) as folder:
        stage = Path(folder)/"report"
        stage.mkdir()
        scores.to_csv(stage/"metrics.csv")
        bands.to_csv(stage/"intervals.csv",index=False)
        models.to_csv(stage/"ff6.csv",index=False)
        wealth = cs.nav_chart(data,cfg,stage)
        (stage/"REPORT.md").write_text(cs.report(cfg,data,scores,bands,models,wealth),encoding="utf8")
        src = {p.name:cs.sha(p) for p in (Path(__file__),HERE/"selected.json",HERE/"out/audit.json",
               HERE/"out/manifest.json",Path(cs.__file__))}
        meta = dict(inputs=src,outputs={p.name:cs.sha(p) for p in stage.iterdir()})
        (stage/"sources.json").write_text(json.dumps(meta,indent=2),encoding="utf8")
        stage.rename(HERE/"direct")


if __name__=="__main__":
    main()
