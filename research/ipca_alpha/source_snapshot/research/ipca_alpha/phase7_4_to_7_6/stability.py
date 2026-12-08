"""Time stability and predeclared partial exposure removal."""
import argparse
import json
from pathlib import Path

import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from common import COMP,LEGS,MONTHS,P62,P73,check_run,frozen,samples,summary

def time_windows(c,y,f,out):
    left,right,rolling,comp_rows=[],[],[],[]
    for tag,start,end,n in (("P1","2015-02","2019-12",59),("P2","2020-01","2022-12",36),("P3","2023-01","2025-11",35)):
        i=np.asarray((MONTHS>=pd.Period(start,"M"))&(MONTHS<=pd.Period(end,"M")))
        assert i.sum()==n
        a,base,u=summary(y[i],f[i],"NM_B",(4,))
        left.append(a[0]|dict(period=tag,start=start,end=end))
        total=[]
        for label in COMP:
            stat,b,v=summary(c[label].to_numpy()[i],f[i],label,(4,))
            total.append(b)
            right.append(stat[0]|dict(period=tag,start=start,end=end))
        np.testing.assert_allclose(np.sum(total,axis=0),base,atol=1e-12,rtol=0)
    for i in range(len(y)-35):
        t=slice(i,i+36)
        x,z=str(MONTHS[i]),str(MONTHS[i+35])
        a,base,u=summary(y[t],f[t],"NM_B",(4,))
        rolling.append(a[0]|dict(start=x,end=z,identified=True))
        add=[]
        for label in COMP:
            stat,b,v=summary(c[label].to_numpy()[t],f[t],label,(4,))
            add.append(b)
            comp_rows.append(stat[0]|dict(start=x,end=z,identified=True))
        np.testing.assert_allclose(np.sum(add,axis=0),base,atol=1e-12,rtol=0)
    sub,ts=pd.DataFrame(left),pd.DataFrame(rolling)
    sub.to_csv(out/"subperiod_alpha.csv",index=False)
    ts.to_csv(out/"rolling_alpha_36m.csv",index=False)
    pd.DataFrame(right).to_csv(out/"subperiod_leg_attribution.csv",index=False)
    pd.DataFrame(comp_rows).to_csv(out/"rolling_leg_attribution.csv",index=False)
    fig,ax=plt.subplots(figsize=(9,4.4),dpi=145)
    date=pd.to_datetime(ts.end)
    ax.plot(date,ts.alpha_bp,color="#1a6d73",label="36-month alpha")
    ax.fill_between(date,ts.ci_low.to_numpy()*1e4,ts.ci_high.to_numpy()*1e4,color="#1a6d73",alpha=.2,label="95% pointwise HAC(4) CI")
    ax.axhline(0,color="#333",linewidth=.7)
    ax.set(ylabel="Alpha (bp/month)",title="NM_B | K5 Restricted | window ends, 36 months each")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out/"rolling_alpha_plot.png")
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4),dpi=150)
    labels=[f"{r.start}–{r.end}\n({r.n} months)" for r in sub.itertuples()]
    ax.errorbar(labels,sub.alpha_bp,yerr=np.vstack([sub.alpha-sub.ci_low,sub.ci_high-sub.alpha])*1e4,
                fmt="o",capsize=5,color="#1a6d73")
    ax.axhline(0,color="#333",linewidth=.7)
    ax.set(ylabel="Alpha (bp/month)",title="NM_B | K5 Restricted | HAC(4) 95% intervals")
    fig.tight_layout()
    fig.savefig(out/"subperiod_alpha_plot.png")
    plt.close(fig)

def close_exposure(out):
    w=pd.read_csv(P62/"replayed_capital_weights.csv",parse_dates=["formation_date"])
    scale=pd.read_csv(P62/"core_scaling_and_hedge.csv",index_col=0,parse_dates=True)
    w["core"]*=w.formation_date.map(scale.leverage)
    w=w.melt(id_vars="formation_date",value_vars=LEGS,var_name="leg",value_name="sleeve_scale")
    con=duckdb.connect(config={"threads":4,"memory_limit":"3GB","temp_directory":str(out/"scratch")})
    con.register("alloc",w)
    x=con.execute("""
       WITH signed AS (
        SELECT date_trunc('month', p.session_start) AS month,p.session_start,p.permno,
               sum(p.close_mark_dollars * w.sleeve_scale) AS net_capital
        FROM read_parquet(?) p JOIN alloc w ON p.book_formation_date=w.formation_date AND p.leg=w.leg
        WHERE p.session_start BETWEEN DATE '2015-02-01' AND DATE '2025-11-30'
        GROUP BY 1,2,3
       )
       SELECT month,permno,sum(abs(net_capital)) AS exposure,count(*) AS close_marks
       FROM signed WHERE net_capital<>0 GROUP BY 1,2 ORDER BY 1,2
    """,[str(P62/"marked_positions_component_books.parquet")]).df()
    con.close()
    x["month"]=x.month.dt.to_period("M")
    return x

def effects(y,f,g,out):
    h=pd.read_csv(P73/"phase73_actual_held_security_month_keys.csv")
    h["month"]=pd.PeriodIndex(h.month,freq="M")
    held={k:{m:set(data.permno) for m,data in z.groupby("month")} for k,z in
          [("ipca",h[h.leg.eq("ipca")]),("all_known_holdings",h)]}
    exp=close_exposure(out)
    exp.to_csv(out/"observed_close_net_exposure.csv",index=False)
    exp_by={m:z.set_index("permno") for m,z in exp.groupby("month")}
    panels=samples()
    summary_rows,security,partial_rows,selection=[],[],[],[]
    alt={jx:[] for jx in (.05,.10,.20)}
    for i,m in enumerate(MONTHS):
        z,r,ids=panels[m]
        B=z@g
        A=B.T@B
        q=B.T@r
        full=np.linalg.solve(A,q)
        np.testing.assert_allclose(full,f[i],rtol=1e-10,atol=1e-12)
        H=np.linalg.inv(A)
        lev=np.einsum("ij,jk,ik->i",B,H,B)
        np.testing.assert_allclose(lev.sum(),5,rtol=0,atol=1e-10)
        scores=B*r[:,None]
        qnorm=np.dot(q,q)
        masks={"full":np.full(len(ids),True),**{k:np.isin(ids,list(v[m])) for k,v in held.items()}}
        for label,mask in masks.items():
            part=B[mask]
            mat=part.T@part
            k=scores[mask].sum(axis=0)
            summary_rows.append(dict(month=str(m),subset=label,N=len(ids),n=int(mask.sum()),security_share=mask.mean(),
                trace_share=float(np.trace(mat)/np.trace(A)),q_directional_share=float(k@q/qnorm),
                leverage_share=lev[mask].sum()/5,full_factor_condition=np.linalg.cond(A),
                A=json.dumps(mat.tolist()),q=json.dumps(k.tolist())))
        known=masks["all_known_holdings"]
        contributions=scores@q/qnorm
        security.append(pd.DataFrame(dict(month=str(m),permno=ids[known],ipca_holding=masks["ipca"][known],
                                          leverage=lev[known],q_directional_share=contributions[known],
                                          **{f"q_F{j}":scores[known,j-1] for j in range(1,6)})))
        avail=exp_by[m]
        ranked=avail.loc[avail.index.isin(ids[known])].reset_index().sort_values(["exposure","permno"],ascending=[False,True])
        denom=ranked.exposure.sum()
        assert denom>0
        cs=ranked.exposure.cumsum().to_numpy()
        for share in alt:
            count=int(np.searchsorted(cs,share*denom,side="left"))+1
            removed=ranked.iloc[:count].copy()
            remove=np.isin(ids,removed.permno)
            v=B[~remove]
            ret=r[~remove]
            R=np.linalg.matrix_rank(v)
            mat=v.T@v
            cond=np.linalg.cond(mat)
            x=np.linalg.solve(mat,v.T@ret) if R==5 and np.isfinite(cond) else np.full(5,np.nan)
            relative=np.linalg.lstsq(v,ret,rcond=None)[0]
            parity=float(np.max(np.abs(x-relative)))
            ok=bool(R==5 and np.allclose(x,relative,rtol=1e-11,atol=1e-12))
            alt[share].append(x if ok else np.full(5,np.nan))
            partial_rows.append(dict(month=str(m),target=share,observed_eligible_exposure=denom,
                all_observed_exposure=avail.exposure.sum(),actual_deleted_share=cs[count-1]/denom,
                removed=count,remaining=len(ret),rank=int(R),condition=cond,parity_error=parity,
                factor_delta_rms=float(np.sqrt(np.mean((x-full)**2))) if ok else np.nan,identified=ok,
                **{f"F{j}":x[j-1] if ok else np.nan for j in range(1,6)}))
            selection.append(removed.assign(month=str(m),target=share))
    pd.DataFrame(summary_rows).to_csv(out/"portfolio_influence_summary.csv",index=False)
    pd.concat(security,ignore_index=True).to_csv(out/"held_security_factor_influence.csv",index=False)
    pd.concat(selection,ignore_index=True).to_csv(out/"partial_holdout_removed_keys.csv",index=False)
    pd.DataFrame(partial_rows).to_csv(out/"factor_identification_diagnostics.csv",index=False)
    results=[]
    main=summary(y,f,"baseline")[0][0]["alpha"]
    for share,x in alt.items():
        x=np.vstack(x)
        ok=int(np.isfinite(x).all(axis=1).sum())
        if ok==130:
            rows,b,u=summary(y,x,f"delete_{share:.0%}")
            results.extend(i|dict(target=share,identified_months=ok,status="PASS",
                delta_alpha=b[0]-main,all_factor_delta_rms=float(np.sqrt(np.mean((x-f)**2)))) for i in rows)
        else:
            results.append(dict(target=share,identified_months=ok,status="BLOCKED_INCOMPLETE_CLOCK"))
    pd.DataFrame(results).to_csv(out/"partial_holdout_sensitivity.csv",index=False)
    (out/"k9_k5_dependency_update.md").write_text(
        "# 独立性与部分影响\n\n生产第五腿 K9 使用历史训练载荷、因子协方差及 Fama–MacBeth OLS。未发现当期评价标签进入对应预测权重。"
        "K5 为自然月事后风险基准，两线历史数据重叠，K9 逐键训练、协方差和 OLS 档案均不齐，RESTATED 非已认证历史 PIT。"
        "完整留出此前仅 60/130 和 47/130 月可识别，不重新执行。\n\n"
        "排序用已核验收盘后的逐日净股票估值，持仓价值先按 P03 期初资本及 Core 杠杆缩放，"
        "同日同证券跨腿净额，再累加每日绝对值。取每个评价月内有实际持有且收益截面可用的证券，按曝光降序、PERMNO 同值排序。"
        "每个收盘观察等权，缺独立日内时长及会话资本 NAV。"
        "删除到累计首次达到 5%、10%、20%，含边界证券。因子正规方程用完整合格截面中的等股权重，与标准化 Q/W 同解。"
        "A trace、q 的方向投影和截面杠杆皆不是持仓金额比例。部分影响结果不可解释为完全统计独立。\n",encoding="utf8")

def main(d):
    check_run(d)
    out=d/"phase7_6"
    y,f,g=frozen()
    c=pd.read_parquet(d/"phase7_5/five_leg_monthly_contribution_ledger.parquet").loc[MONTHS.astype(str)]
    time_windows(c,y,f,out)
    effects(y,f,g,out)
    print("Subperiod, rolling, and influence analysis complete",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("run",type=Path)
    a=p.parse_args()
    with threadpool_limits(limits=1):
        main(a.run.resolve())
