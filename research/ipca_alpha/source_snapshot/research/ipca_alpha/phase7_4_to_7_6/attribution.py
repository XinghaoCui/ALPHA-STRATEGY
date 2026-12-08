"""Phase 7.5 accounting, common-factor contribution inference, and P02 contrast."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests
from threadpoolctl import threadpool_limits

from common import (COMP,LEGS,MONTHS,OLD,P62,P71,P72,P73,RES,check_run,frozen,hac_cross,ledger,load,ols,summary)

PLUS=["cash_interest","proceeds_interest","short_margin_interest","futures_margin_interest"]
MINUS=["financing_cost","borrow_fee","unborrowable_cost","futures_basis_roll_cost"]

def build(out):
    p=ledger()
    replay=pd.read_csv(P62/"monthly_replayed_capital.csv",parse_dates=["formation_date"]).set_index("formation_date")
    p_form=p.set_index(pd.to_datetime(p.formation_date))
    np.testing.assert_allclose(p_form.ls_net,replay.loc[p_form.index,"ls_net"],rtol=0,atol=1e-10)
    weights=pd.read_csv(P62/"replayed_capital_weights.csv",index_col=0,parse_dates=True)
    assert weights.index.equals(p_form.index)
    np.testing.assert_allclose(weights.sum(axis=1),1,rtol=0,atol=1e-12)
    events=pd.read_parquet(P62/"05_daily_portfolio_ledger.parquet")
    assert set(events.leg)==set(LEGS)
    events["month"]=events.value_date.dt.to_period("M")
    carry=events.month>events.book_formation_date.dt.to_period("M")+1
    # The existing Phase 6.2 carry is divided by previous trading NAV, before assigning it to this month.
    norm=(1+events.book_formation_date.map(p_form.ls_net)).where(carry,1.)
    assert norm.notna().all()
    events["signed_pnl"]=events.raw_stock_pnl/norm
    legs=events.pivot_table(index="month",columns="leg",values="signed_pnl",aggfunc="sum")[LEGS]
    leg_carry=events.loc[carry].pivot_table(index="month",columns="leg",values="signed_pnl",aggfunc="sum")
    leg_carry=leg_carry.reindex(index=legs.index,columns=LEGS).fillna(0.)
    daily=pd.read_parquet(P62/"daily_trading_nav_bridge.parquet")
    daily["month"]=daily.value_date.dt.to_period("M")
    da=daily.groupby("month")[["stock_pnl","hedge_pnl","hedge_carry","transaction_cost","net_trading_pnl"]].sum()
    assert da.index.equals(legs.index) and legs.index.equals(p.index)
    np.testing.assert_allclose(legs.sum(axis=1),da.stock_pnl,rtol=0,atol=1e-10)
    np.testing.assert_allclose(da.net_trading_pnl,p.ls_net,rtol=0,atol=1e-10)
    legs["core"]+=da.hedge_pnl
    legs["shared_trading"]=-da.transaction_cost
    legs["trading_c"]=legs[LEGS+["shared_trading"]].sum(axis=1)
    np.testing.assert_allclose(legs.trading_c,p.ls_net,rtol=0,atol=1e-10)
    assert not p[PLUS+MINUS+["rf"]].isna().any().any()
    legs[PLUS]=p[PLUS]
    legs[MINUS]=-p[MINUS]
    legs["rf_once"]=-p.rf
    # Financing and borrow charges are portfolio-level after netting; no invented leg allocator.
    legs["shared"]=legs[["shared_trading",*PLUS,*MINUS,"rf_once"]].sum(axis=1)
    legs["nm_b"]=p.excess_total
    legs["accounting_gap"]=legs.nm_b-legs[COMP].sum(axis=1)
    legs["core_hedge"]=da.hedge_pnl
    legs["core_hedge_carry"]=da.hedge_carry
    legs=legs.join(leg_carry.add_suffix("_stock_carry_included"))
    for leg in LEGS:
        legs[f"{leg}_capital_weight"]=weights[leg].to_numpy()
    assert legs.accounting_gap.abs().max()<=1e-10
    v=legs.copy()
    v.index=v.index.astype(str)
    v.index.name="month"
    v.to_parquet(out/"five_leg_monthly_contribution_ledger.parquet")
    v[["nm_b",*COMP,"trading_c","accounting_gap"]].to_csv(out/"five_leg_accounting_reconciliation.csv")
    return legs.loc[MONTHS]

def model(c,f,out):
    tab=[];bs=[];us=[]
    for label in [*COMP,"portfolio"]:
        y=c.nm_b if label=="portfolio" else c[label]
        rows,b,u=summary(y.to_numpy(),f,label)
        tab.extend(rows)
        if label!="portfolio":
            bs.append(b)
            us.append(u)
        else:
            bp,up=b,u
    np.testing.assert_allclose(np.sum(bs,axis=0),bp,atol=1e-12,rtol=0)
    U=np.column_stack(us)
    np.testing.assert_allclose(U.sum(axis=1),up,atol=1e-12,rtol=0)
    a=pd.DataFrame(tab)
    a["p_holm_components"]=np.nan
    for lag,r in a[a.component.isin(COMP)].groupby("lag"):
        a.loc[r.index,"p_holm_components"]=multipletests(r.p,method="holm")[1]
    a["alpha_share"]=a.alpha/bp[0]
    a.to_csv(out/"leg_alpha_attribution.csv",index=False)
    a.query("lag==4")[["component",*[f"beta_F{i}" for i in range(1,6)],"r2"]].to_csv(out/"leg_factor_exposures.csv",index=False)
    rv=np.cov(U,rowvar=False)
    np.testing.assert_allclose(rv.sum(),up.var(ddof=1),rtol=1e-12,atol=1e-14)
    pd.DataFrame(rv,index=COMP,columns=COMP).to_csv(out/"leg_residual_covariance.csv")
    X,_,_,H=ols(c.nm_b.to_numpy(),f)
    cov_rows=[]
    for lag in (4,6,12):
        v=hac_cross(X,U,H,lag)
        np.testing.assert_allclose(v.sum(),hac_cross(X,up[:,None],H,lag)[0,0],atol=1e-14,rtol=1e-10)
        cov_rows.extend(dict(lag=lag,left=j,right=k,covariance=v[i,l]) for i,j in enumerate(COMP) for l,k in enumerate(COMP))
    pd.DataFrame(cov_rows).to_csv(out/"leg_alpha_covariance.csv",index=False)
    pd.DataFrame(U,index=MONTHS.astype(str),columns=COMP).assign(portfolio=up).to_csv(out/"leg_residuals.csv",index_label="month")
    traded=[*LEGS,"shared_trading","trading_c"]
    pd.DataFrame([r for label in traded for r in summary(c[label].to_numpy(),f,label)[0]]).to_csv(
        out/"TRADING_C_supplementary_analysis.csv",index=False)
    return a,U

def p02(c,f,out):
    hist=pd.read_csv(OLD/"p02_variant_returns.csv")
    e=pd.read_csv(RES/"ipca_portfolio_evaluation/frozen_mapping_20261208/p02_ex_ipca_return_control.csv")
    e["month"]=pd.to_datetime(e.realized_month,format="mixed").dt.to_period("M")
    e=e.set_index("month",verify_integrity=True).sort_index()
    assert e.index.equals(MONTHS) and len(hist)==130
    p=ledger().loc[MONTHS]
    np.testing.assert_allclose(hist.a_hist_ipca5,p.total_net,rtol=0,atol=1e-10)
    np.testing.assert_allclose(hist.c_strict4,e.total_net,rtol=0,atol=1e-10)
    np.testing.assert_allclose(e.rf,p.rf,rtol=0,atol=1e-12)
    np.testing.assert_allclose(e.excess_total,e.total_net-e.rf,rtol=0,atol=1e-12)
    assert e.formation_date.tolist()==p.formation_date.tolist()
    y5,y4=p.excess_total.to_numpy(),e.excess_total.to_numpy()
    a,b,u=summary(y5,f,"P03_five")
    x,y,z=summary(y4,f,"P02_c_strict4")
    diff,bd,ud=summary(y5-y4,f,"paired_five_minus_four")
    np.testing.assert_allclose(b-y,bd,rtol=0,atol=1e-12)
    pd.DataFrame(a+x).assign(start=str(MONTHS[0]),end=str(MONTHS[-1])).to_csv(out/"four_vs_five_leg_comparison.csv",index=False)
    pd.DataFrame(diff).assign(start=str(MONTHS[0]),end=str(MONTHS[-1])).to_csv(out/"paired_alpha_difference.csv",index=False)

def char_diag(out):
    p71=P71/"net_session_mapping_diagnostic.parquet"
    x=pd.read_parquet(p71,columns=["formation_date","execution_date_actual","clock","permno","after_capital_weight","map_reason"])
    rel=load(P72/"input_manifest.json")
    names=load(P72/"ipca_model_specification.json")["instruments"]
    a=pd.read_parquet(rel["panel_a"],columns=["formation_date","permno","execution_date","realization_date",*names])
    gids=RES/"independent_ipca_alpha/phase3_replication_20261204/A-K5/fit_K5_unrestricted.npz"
    gamma=np.load(gids,allow_pickle=False)["G"][:,-1]
    usable=x[x.map_reason.isin(["key_and_date_match_next_open","key_and_date_match_next_close"])].copy()
    usable=usable.merge(a,on=["formation_date","permno"],how="left",validate="many_to_one")
    assert usable.execution_date_actual.equals(usable.execution_date)
    usable["matched_char"]=usable[names].to_numpy()@gamma*usable.after_capital_weight
    usable["matched_abs"]=usable.after_capital_weight.abs()
    diag=usable.groupby(["formation_date","execution_date","realization_date","clock"]).agg(
        matched_characteristic_alpha=("matched_char","sum"),matched_abs=("matched_abs","sum"),matched_names=("permno","size"))
    diag.reset_index().assign(scope=lambda a:np.where(a.clock.eq("next_close"),
        "FROZEN_HOLDING_WINDOW_ENTRY_SNAPSHOT_ONLY","OPEN_SNAPSHOT_CLOCK_MISMATCH_DIAGNOSTIC")).to_csv(
        out/"matched_characteristic_alpha_diagnostics.csv",index=False)

def report(a,U,c,out):
    main=a.query("lag==4").set_index("component")
    vals=main.loc[COMP,"alpha_bp"].to_numpy()
    bottoms=np.r_[0,np.cumsum(vals)[:-1]]
    labels=["Core","Small","WQ40Q","NeissQ","IPCA","Shared","Portfolio"]
    with plt.rc_context({"figure.dpi":150}):
        fig,ax=plt.subplots(figsize=(9,4.5))
        ax.bar(labels[:-1],vals,bottom=bottoms,color=np.where(vals>=0,"#177d77","#bb503f"))
        ax.bar(labels[-1],vals.sum(),color="#213c5a")
        for i,(v,h) in enumerate(zip(vals,bottoms)):
            ax.text(i,h+v+(0.4 if v>=0 else -0.4),f"{v:+.2f}",ha="center",va="bottom" if v>=0 else "top")
        ax.axhline(0,color="black",linewidth=.6)
        ax.set(title="Five-leg capital alpha contributions | K5 Restricted | 2015-02–2025-11",ylabel="Alpha contribution (bp/month)")
        fig.tight_layout()
        fig.savefig(out/"alpha_contribution_waterfall.png")
        plt.close(fig)
    r=main.loc["ipca"]
    paired=pd.read_csv(out/"paired_alpha_difference.csv").query("lag==4").iloc[0]
    corr=c[LEGS].corr()
    resid=pd.DataFrame(U,columns=COMP)
    rc=resid.corr()
    corr.to_csv(out/"leg_return_correlation.csv")
    rc.to_csv(out/"leg_residual_correlation.csv")
    other=c[LEGS[:-1]].sum(axis=1).to_numpy()
    other_u=U[:,:4].sum(axis=1)
    ipca_beta=r[[f"beta_F{i}" for i in range(1,6)]].to_numpy(float)
    other_beta=main.loc[LEGS[:-1],[f"beta_F{i}" for i in range(1,6)]].sum().to_numpy(float)
    _,f,_=frozen()
    systematic_corr=float(np.corrcoef(f@ipca_beta,f@other_beta)[0,1])
    (out/"fifth_leg_analysis.md").write_text(f"""# 第五腿直接贡献与四腿对照

所有贡献使用 P03 相同期初资本。IPCA 腿月均直接交易贡献 **{1e4*r.mean_contribution:.2f} bp**，K5 风险调整截距 **{r.alpha_bp:.2f} bp/月**，算术年化 {r.annualized_alpha:.3%}，占组合截距 {r.alpha_share:.2%}。HAC(4) p={r.p:.4e}、Holm p={r.p_holm_components:.4e}，风险因子解释的 R² 为 {r.r2:.3f}。没有历史原规则将净额后的交易费、借券或资金账合理分给单腿。直接贡献和 Shared 同时列示，避免把分腿毛交易归属误当作单腿完全净收益。

与其余四腿组合的收益相关 {np.corrcoef(c.ipca,other)[0,1]:.3f}，残差相关 {np.corrcoef(U[:,4],other_u)[0,1]:.3f}，已拟合因子贡献相关 {systematic_corr:.3f}。条件相关性描述风险共动，不能证明一个可替代、成本和配置恒定的经济反事实。各期及滚动贡献见 Phase 7.6。

P02 c_strict4 与 P03 使用经核验的同 130 个自然月、PB 单位资本及 RF。P02 重新分配四腿资本并重新计其组合成本。在该既有可比实施方案上，五减四的配对截距差 **{paired.alpha_bp:.2f} bp/月**，HAC(4) 双侧 p={paired.p:.4e}。这项比较包含资本重配、费用和相互作用。直接第五腿贡献另列。

原第五腿为历史 K9 载荷和因子协方差加 Fama–MacBeth OLS 预测的多空切线组合，next-close 执行。Core、Small、WQ40Q 和 NeissQ 沿用冻结重放规则，Core 合成对冲及 carry 有明确归属。特征 Alpha 文件仅给已匹配股票快照诊断，原腿层绝对覆盖 95.37%，同会话净额层 94.59%。开盘记录分列为时钟差，现金、对冲和未匹配股票无特征值。
""",encoding="utf8")

def main(d):
    check_run(d)
    out=d/"phase7_5"
    y,f,g=frozen()
    c=build(out)
    np.testing.assert_allclose(c.nm_b,y,rtol=0,atol=1e-12)
    a,U=model(c,f,out)
    p02(c,f,out)
    char_diag(out)
    report(a,U,c,out)
    print("Attribution, characteristic diagnostic, and P02 comparison complete",flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("run",type=Path)
    a=ap.parse_args()
    with threadpool_limits(limits=1):
        main(a.run.resolve())
