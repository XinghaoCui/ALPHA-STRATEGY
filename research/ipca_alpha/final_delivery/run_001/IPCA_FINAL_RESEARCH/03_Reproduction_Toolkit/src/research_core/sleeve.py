"""Independently recompute same-month capitalized sleeve comparisons."""
import numpy as np
import pandas as pd
from pathlib import Path
import hashlib
from exclusion import OUT
from config import ROOT, DATA_ROOT as DATA
HIST=ROOT/"results/independent_ipca_alpha"

def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()
from exclusion import draws
from common import OLD, P62, MONTHS, ledger

def metrics(y, rf):
    excess=y-rf
    nav=np.cumprod(1+y)
    mdd=(nav/np.maximum.accumulate(np.r_[1.,nav])[1:]-1).min()
    return dict(cagr=nav[-1]**(12/len(y))-1,arithmetic_ann=12*y.mean(),
                excess_mean_ann=12*excess.mean(),vol_ann=y.std(ddof=1)*np.sqrt(12),
                excess_vol_ann=excess.std(ddof=1)*np.sqrt(12),sharpe=np.sqrt(12)*excess.mean()/excess.std(ddof=1),
                mdd=mdd,cvar95=y[y<=np.quantile(y,.05)].mean(),worst=y.min())

def main():
    ref=HIST/"phase7_4_to_7_6_20261208/run_001/phase7_5"
    control=ROOT/"results/ipca_portfolio_evaluation/frozen_mapping_20261208/p02_ex_ipca_return_control.csv"
    c=pd.read_csv(control)
    month=pd.to_datetime(c.realized_month,format="mixed").dt.to_period("M")
    c=c.set_index(month).loc[MONTHS]
    pb=ledger().loc[MONTHS]
    p02=pd.read_csv(OLD/"p02_variant_returns.csv")
    window=pd.read_csv(OLD/"p02_variant_summary.csv").query("caliber=='total_capital' and window=='comp_common'").set_index("variant")
    seq=p02.c_strict4.to_numpy()
    targets=c.total_net.to_numpy()
    candidates=[i for i in range(len(seq)-len(targets)+1) if np.allclose(seq[i:i+len(targets)],targets,atol=1e-14,rtol=0)]
    assert len(candidates)==1
    q=p02.iloc[candidates[0]:candidates[0]+len(targets)].copy()
    q.index=MONTHS
    ff=pd.read_parquet(DATA/"CRSP/ff_factors_daily.parquet",columns=["date","rf"])
    rf=ff.groupby(ff.date.dt.to_period("M")).rf.agg(lambda x:np.prod(1+x)-1).loc[MONTHS].to_numpy()
    np.testing.assert_allclose(rf,c.rf,atol=1e-12,rtol=0)
    np.testing.assert_allclose(rf,pb.rf,atol=1e-12,rtol=0)
    using=["a_hist_ipca5","c_strict4","b_fixed_rf_ipca5","aux_ipca_mu5","aux_diag_cov5"]
    paired=pd.read_csv(ref/"four_vs_five_leg_comparison.csv").query("lag==4").set_index("component")
    delta=pd.read_csv(ref/"paired_alpha_difference.csv").query("lag==4").iloc[0]
    results=[]
    for name in [*using,"p03_pb_hist5"]:
        y=(q[name] if name in q else pb.total_net).to_numpy()
        row=metrics(y,rf)
        if name in using:
            old=window.loc[name]
            for new,prior in dict(sharpe="sharpe_rf_excess_STANDARD",cagr="port_cagr",mdd="mdd",
                                  vol_ann="vol_annual",cvar95="cvar95").items():
                np.testing.assert_allclose(row[new],old[prior],atol=1e-12,rtol=0)
            row["archived_turnover"]=old.turnover_mean
        if name=="p03_pb_hist5":
            row.update(gross_exposure=pb.gross_exposure.mean(),net_exposure=pb.net_exposure.mean(),
                       financing_bp=pb.financing_cost.mean()*1e4,borrow_fee_bp=pb.borrow_fee.mean()*1e4,
                       unborrowable_bp=pb.unborrowable_cost.mean()*1e4,futures_roll_bp=pb.futures_basis_roll_cost.mean()*1e4,
                       orders_bp=pd.read_parquet(P62/"daily_trading_nav_bridge.parquet").assign(
                           month=lambda x:x.value_date.dt.to_period("M")).groupby("month").transaction_cost.sum().loc[MONTHS].mean()*1e4)
        results.append(dict(variant=name,n=len(y),start=str(MONTHS[0]),end=str(MONTHS[-1]),
                            corr_with_four=float(np.corrcoef(y,targets)[0,1]),**row))
    a=np.asarray(q.a_hist_ipca5)
    boot=[]
    for k in draws(len(rf)):
        u,v=metrics(a[k],rf[k]),metrics(targets[k],rf[k])
        boot.append([u["sharpe"]-v["sharpe"],u["vol_ann"]-v["vol_ann"]])
    lo,hi=np.quantile(boot,[.025,.975],axis=0)
    p=pd.DataFrame(results)
    p["capital_basis"]="PB modeled opening total capital"
    p.to_csv(OUT/"FOUR_VS_FIVE_LEG_MATCHED_COMPARISON.csv",index=False)
    x=p.set_index("variant")
    pd.DataFrame([dict(metric=metric,five=x.loc["a_hist_ipca5",metric],four=x.loc["c_strict4",metric],
                difference=x.loc["a_hist_ipca5",metric]-x.loc["c_strict4",metric],delta_ci_low=l,delta_ci_high=h,
                block_months=12,draws=len(boot)) for metric,l,h in zip(["sharpe","vol_ann"],lo,hi)]).to_csv(
                    OUT/"SHARPE_VOLATILITY_VERIFICATION.csv",index=False)
    sources={"ipca_full.py":"Historical K sweep and OLS expected return with IPCA covariance",
             "ipca_kselect.py":"Published K selection", "ipca_portfolio.py":"Compressed covariance inverse, Fama-MacBeth mean and execution ledger",
             "portfolio_multifactor.py":"Historical overlays and risk-comparison primitives",
             "fiveleg_variant_utils.py":"Combined holding and turnover mechanics",
             "results/fiveleg_improvement_20261201/p01_baseline.py":"Month mapping, Sharpe and historical risk metrics",
             "results/fiveleg_improvement_20261201/p02_ipca_reconnect.py":"P02 frozen comparison, rolling inverse-vol weights, PB cost settings",
             "results/fiveleg_improvement_20261201/p03_capital_ledger.py":"Opening capital, collateral, borrow and financing",
             "results/fiveleg_improvement_20261201/p04_attribution.py":"Frozen leave-one-out and capital risk attribution",
             "results/fiveleg_improvement_20261201/a2_minvar.py":"Separate historical minimum variance investigation"}
    p=pd.DataFrame([dict(path=p,role=role,sha256=sha(ROOT/p)) for p,role in sources.items()])
    p.to_csv(OUT/"IPCA_SLEEVE_SOURCE_CODE_MAP.csv",index=False)
    paths=[*map(lambda a:ROOT/a,sources),control,OLD/"p02_variant_returns.csv",OLD/"p02_variant_summary.csv",
           OLD/"p02_config.json",OLD/"p03_pb/p03_ledger_monthly.csv",ref/"paired_alpha_difference.csv",
           ref/"leg_alpha_attribution.csv",ref/"leg_bootstrap_inference.csv",
           DATA/"CRSP/ff_factors_daily.parquet",P62/"daily_trading_nav_bridge.parquet"]
    pd.DataFrame([dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size) for p in paths]).to_csv(
        OUT/"SLEEVE_EVIDENCE_MANIFEST.csv",index=False)
    print("verified P02 and computed PB metrics",len(results),flush=True)

if __name__=="__main__":
    main()



