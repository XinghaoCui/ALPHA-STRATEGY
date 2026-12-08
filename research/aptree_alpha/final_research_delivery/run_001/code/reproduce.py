"""使用冻结观察值在新目录复现正式统计与资本桥。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "archive/research/aptree_alpha"
sys.path.insert(0, str(ARCHIVE))

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def verify(path, expected):
    if sha(path) != expected:
        raise ValueError(f"SHA-256 不符 {path}")

def same(a, b, tolerance=1e-12):
    np.testing.assert_allclose(a, b, rtol=0, atol=tolerance)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("project",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--factor",type=Path,help="重建后的逐月因子")
    args=parser.parse_args()
    root=args.project.resolve()
    out=args.output.resolve()
    factor=args.factor.resolve() if args.factor else None
    manifests=HERE.parent/"reproducibility"
    for row in pd.read_csv(manifests/"SOURCE_CODE_MANIFEST.csv").itertuples():
        verify(HERE.parent/row.package_path,row.sha256)
    for row in pd.read_csv(manifests/"INPUT_DATA_MANIFEST.csv").itertuples():
        verify(root/row.path,row.sha256)
    os.chdir(root)
    out.mkdir(parents=True,exist_ok=False)
    os.environ["MPLCONFIGDIR"]=str(out/"matplotlib")
    import stage2 as s
    from baseline import french
    import statsmodels.api as sm
    stage=root/"research/aptree_alpha/phase_ii_inference"
    archive=stage/"stage2_alpha_stability/run_001"
    phase1=stage/"stage1_alignment_gate/run_001"
    closed=root/"research/aptree_alpha/phase_ii_closure_phase_iii_readiness/run_001/stage1_attribution"
    s.STAGE1=phase1
    s.OUTPUT=out
    s.plot_rolling=lambda curve: None  # 交付图由统一的中文制图入口生成。
    summary=json.loads((phase1/"AUDIT_SUMMARY.json").read_text(encoding="utf-8"))
    if summary["gate"]!="PARTIAL PASS":
        raise ValueError("历史输入研究未获汇总口径验收")
    ref=summary["reproduced"]
    ap=s.monthly(s.RUN/"FROZEN_AP_TEST_SERIES.csv")
    ff=s.monthly(s.REF/"ff6_monthly.csv")
    archive_returns=s.monthly(s.REF/"frozen_strategy_monthly.csv")
    table=pd.DataFrame(index=s.MONTHS)
    audit_rows=[]
    for cap,path in s.LEDGERS.items():
        ledger=s.monthly(path)
        same(ledger.excess_total,ledger.total_net-ledger.rf)
        name="pb" if cap=="PB" else "regt"
        np.testing.assert_array_equal(ledger.excess_total,archive_returns[f"{name}_excess_total"])
        table[cap]=ledger.excess_total
        audit_rows.append({"序列":cap,"路径":path.relative_to(root).as_posix(),
                           "RF口径":"账本已扣除","最大恒等式误差":float(
                               abs(ledger.excess_total-ledger.total_net+ledger.rf).max())})
    table=table.join(ff[s.FACTORS]).join(ap.AP10_B.rename("AP_MVE"))
    if not np.isfinite(table).all().all() or table.abs().max().max()>=1:
        raise ValueError("正式输入需要有限的小数收益")
    for factor_name in s.FACTORS:
        audit_rows.append({"序列":factor_name,"路径":(s.REF/"ff6_monthly.csv").relative_to(root).as_posix(),
                           "RF口径":"官方因子原定义"})
    audit_rows.append({"序列":"AP10_B","路径":(s.RUN/"FROZEN_AP_TEST_SERIES.csv").relative_to(root).as_posix(),
                       "RF口径":"节点超额收益"})
    pd.DataFrame(audit_rows).assign(月份数=131,重复=0,缺失=0,开始="2015-02",
                       结束="2025-12",单位="小数").to_csv(out/"FINAL_INPUT_AUDIT.csv",index=False,encoding="utf-8-sig")
    if factor:
        rebuilt=s.monthly(factor)
        same(rebuilt.AP10_B,table.AP_MVE,5e-12)
        table["AP_MVE"]=rebuilt.AP10_B
    official=french(Path("references/aptree/F-F_Research_Data_5_Factors_2x3_CSV.zip"),
                    [*s.FACTORS[:-1],"RF"])[0].join(
             french(Path("references/aptree/F-F_Momentum_Factor_CSV.zip"),["MOM"])[0])
    same(official[s.FACTORS+["RF"]],s.monthly(s.REF/"ff6_monthly.csv")[s.FACTORS+["RF"]])
    fits=s.estimate(table.to_numpy())
    references=s.independent(table.to_numpy())
    labels=["const",*s.FACTORS,"AP10_B"]
    alpha=[]
    exposures=[]
    covariance=[]
    formal=pd.read_csv(s.RUN/"FORMAL_ALPHA.csv")
    archived_beta=pd.read_csv(s.RUN/"FORMAL_BETAS.csv")
    for cap,fit,reference in zip(s.CAPITALS,fits,references):
        for key,val in [("coef",reference.params),("se",reference.bse),
                        ("t",reference.tvalues),("p_two",reference.pvalues),
                        ("residual",reference.resid),("r2",reference.rsquared)]:
            same(fit[key],val)
        same(fit["p_one"],norm.sf(reference.tvalues))
        x=reference.model.exog
        scores=x*reference.resid[:,None]
        meat=scores.T@scores
        for lag in range(1,5):
            term=scores[lag:].T@scores[:-lag]
            meat+=(1-lag/5)*(term+term.T)
        inv=np.linalg.solve(x.T@x,np.eye(x.shape[1]))
        cov=reference.cov_params()
        same(inv@meat@inv,cov)
        a,se=reference.params[0],reference.bse[0]
        lo,hi=12*reference.conf_int()[0]
        result=dict(capital=cap,months=131,alpha_monthly=a,alpha_annual=12*a,
                    nw_se_monthly=se,nw_se_annual=12*se,t=reference.tvalues[0],
                    p_one_sided_positive=fit["p_one"][0],p_two_sided=fit["p_two"][0],
                    ci95_annual_low=lo,ci95_annual_high=hi,r_squared=fit["r2"])
        old_cap="PB" if cap=="PB" else "RegT"
        old=formal.query("benchmark=='AP10_B' and capital==@old_cap and lag==4 and model=='FF6_plus_AP'")
        assert len(old)==1 and old.n.iloc[0]==131
        for name,value in result.items():
            if name in old and name!="capital":
                same(value,old[name].iloc[0])
        prior=archived_beta.query("benchmark=='AP10_B' and capital==@old_cap and lag==4 and model=='FF6_plus_AP'").set_index("factor")
        same(reference.params[1:],prior.loc[[*s.FACTORS,"AP_MVE"],"beta"])
        alpha.append(result)
        for i,name in enumerate(labels):
            for j,column in enumerate(labels):
                covariance.append(dict(capital=cap,row=name,column=column,covariance=cov[i,j]))
            if i:
                exposures.append(dict(capital=cap,factor=name,beta=reference.params[i],
                    hac4_se=reference.bse[i],t=reference.tvalues[i],
                    two_sided_p=reference.pvalues[i],ci95_low=reference.conf_int()[i,0],
                    ci95_high=reference.conf_int()[i,1]))
    def save(name,rows):
        pd.DataFrame(rows).to_csv(out/name,index=False)
    save("FINAL_FORMAL_ALPHA.csv",alpha)
    save("FINAL_FORMAL_BETAS.csv",exposures)
    save("HAC_COVARIANCE.csv",covariance)
    table.iloc[:,2:].rename(columns={"AP_MVE":"AP10_B"}).corr().to_csv(out/"FACTOR_CORRELATION.csv")
    s.bootstrap_stage(table,ref)
    s.rolling_stage(table)
    s.beta_stage(table)
    for path in ("01_bootstrap/BOOTSTRAP_RESULTS.csv","01_bootstrap/BOOTSTRAP_ALPHA_DISTRIBUTIONS.csv",
                 "02_rolling_alpha/ROLLING_60M_ALPHA.csv","02_rolling_alpha/ROLLING_ALPHA_SUMMARY.csv",
                 "02_rolling_alpha/FULL_SAMPLE_ALPHA_YEAR_CONTRIBUTIONS.csv","03_factor_beta/FACTOR_BETA_HAC.csv"):
        pd.testing.assert_frame_equal(pd.read_csv(out/path),pd.read_csv(archive/path),
                                      check_exact=False,rtol=0,atol=1e-11)
    year=pd.read_csv(out/"02_rolling_alpha/FULL_SAMPLE_ALPHA_YEAR_CONTRIBUTIONS.csv")
    same(year[list(s.CAPITALS)].sum(),[a["alpha_annual"] for a in alpha])
    leg=pd.read_csv(closed/"02_LEG_MONTHLY_PNL.csv")
    expected=pd.MultiIndex.from_product([s.MONTHS.astype(str),["core","small","wq40Q","neissQ","ipca"]])
    actual=pd.MultiIndex.from_frame(leg[["realized_month","leg"]])
    assert actual.is_unique and len(actual.symmetric_difference(expected))==0
    same(leg.stock_pnl+leg.hedge_pnl,leg.gross_pnl)
    same(leg.stock_carry+leg.hedge_carry,leg.carry_pnl_in_gross)
    same(leg.gross_pnl-leg.direct_cost,leg.trade_net_before_shared_costs)
    daily=pd.read_csv(closed/"10_LEG_DAILY_PNL.csv")
    daily["realized_month"]=daily.value_date.str[:7]
    fields=["stock_pnl","hedge_pnl","stock_carry","hedge_carry","gross_pnl","carry_pnl_in_gross"]
    rebased=daily.groupby(["realized_month","leg"])[fields].sum().reindex(actual)
    same(rebased,leg[fields])
    order=pd.read_csv(closed/"04_SHARED_ORDER_RECONCILIATION.csv")
    assert not order.duplicated(["realized_month","clock"]).any()
    np.testing.assert_array_equal(order[["direct_parent","shared_parent"]].sum(),[227611,190482])
    same(order.direct_cost+order.shared_cost,order.modeled_order_cost)
    same(order.counterfactual_no_netting_cost-order.modeled_order_cost,order.netting_benefit)
    charges=order.groupby("realized_month")[["direct_cost","shared_cost","netting_benefit"]].sum()
    pnl=leg.groupby("realized_month")[["gross_pnl","direct_cost","trade_net_before_shared_costs"]].sum()
    same(pnl.direct_cost,charges.direct_cost)
    booked=pd.read_csv(closed/"05_PORTFOLIO_COST_ATTRIBUTION.csv")
    rec=[]
    for cap in ("pb","regt"):
        account=booked.query("capital==@cap").set_index("realized_month").reindex(pnl.index)
        frozen=s.monthly(root/f"results/fiveleg_improvement_20261201/p03_{cap}/p03_ledger_monthly.csv")
        income=account[["cash_interest","proceeds_interest","short_margin_interest","futures_margin_interest"]].sum(axis=1,skipna=False)
        expense=account[["financing_cost","violation_spread_cost","borrow_fee","unborrowable_cost"]].sum(axis=1,skipna=False)
        same(income-expense,account.unallocated_capital_net)
        total=pnl.trade_net_before_shared_costs-charges.shared_cost+income-expense+account.identified_core_modeled_basis_roll
        excess=total.to_numpy()-frozen.rf.to_numpy()
        nav=(1+total).cumprod()
        for x,y in [(total,frozen.total_net),(excess,frozen.excess_total),(nav,frozen.nav_total)]:
            same(x,y)
        rec.append(pd.DataFrame(dict(capital=cap,realized_month=pnl.index,total_net=total,
                   excess_total=excess,nav_total=nav,capital_net_ex_basis=income-expense,
                   residual=total.to_numpy()-frozen.total_net.to_numpy())))
    pd.concat(rec,ignore_index=True).to_csv(out/"FINAL_RECONCILIATION.csv",index=False)
    annual=12*leg.groupby("leg")[["gross_pnl","carry_pnl_in_gross","direct_cost","trade_net_before_shared_costs"]].mean()
    annual.to_csv(out/"FINAL_SLEEVE_ATTRIBUTION.csv")
    (12*charges.mean()).to_csv(out/"ANNUAL_ORDER_CHARGES.csv")
    print("通过冻结输入、完整回归、6 组自助法、144 个滚动窗口、因子暴露、年度归因及双资本账本复算",flush=True)

if __name__=="__main__":
    main()


