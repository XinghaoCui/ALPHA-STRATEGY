"""逐月配对归因与图。仅对公开的历史对照作事后分解。"""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent/"out"
sys.path[:0] = [str(OUT.parents[2]),str(OUT.parents[1]/"sharpe_offensive_20261202")]
from ff6_fiveleg_exposure import ff6_monthly, regress_ff6, FF6
LABELS = {"12_15":"原 36 月", "nohedge":"取消", "half":"原值减半",
          "b12":"12 个月", "b24":"24 个月", "hold":"当期持仓", "blend":"两者各半"}
COLORS = ("#204560","#bd5926","#0d8676")


def styles(x):
    ff=ff6_monthly()
    rows=[]
    for s in ("mih","ih"):
        for k in (*LABELS,"industry","size"):
            spec=s+"_"+k
            for mode,port in [("core","v0"),("fixed","v0"),("fixed","v10")]:
                v=x.loc[(x["mode"]==mode)&(x.spec==spec)&x.month.between("2015-02","2025-11")]
                v=v.sort_values("month").copy()
                v.index=pd.PeriodIndex(v.month,freq="M").to_timestamp(how="end")
                y=v[port]-v.rf
                fit=regress_ff6(y,ff,lags=(5,),expected_n=130)[0]
                # 当月状态为事后分组；市场上涨且 UMD < 0 不一定是空头单独反弹。
                flag=(v.mkt>v.rf)&(ff.loc[y.index,"umd"]<0)
                if not 0<flag.sum()<130:
                    raise ValueError("状态样本不足")
                rows.append(dict(spec=spec,mode=mode,portfolio=port.upper(),n_up_mom_down=int(flag.sum()),
                                 mean_excess_up_mom_down=y[flag].mean(),mean_excess_other=y[~flag].mean(),
                                 **{k:fit[k] for f in FF6 for k in ("beta_"+f,"se_"+f,"t_"+f)}))
    pd.DataFrame(rows).to_csv(OUT/"styles.csv",index=False)


def make():
    if json.loads((OUT/"audit.json").read_text(encoding="utf8"))["status"]!="PASS":
        raise ValueError("请先复算月表")
    x = pd.read_csv(OUT/"monthly.csv",float_precision="round_trip")
    styles(x)
    x = x.loc[x["mode"].eq("fixed")].set_index(["spec","month"]).sort_index()
    pairs = pd.read_csv(OUT/"pairs.csv",float_precision="round_trip")
    p = pairs.query("mode=='fixed' and period=='full' and portfolio=='V10'").set_index("spec")
    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","SimHei","DejaVu Sans"],
                         "axes.unicode_minus":False, "font.size":11,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.edgecolor":"#b8c7d0","axes.titlelocation":"left"})
    fig, axs=plt.subplots(2,2,figsize=(13,8.6))
    out=[]
    for j,(s,title) in enumerate([("mih","生产版 · 三信号"),("ih","Core V2 · 双信号")]):
        base=x.loc[s+"_12_15"]
        off=x.loc[s+"_nohedge"]
        market=base.mkt-base.rf
        for key in LABELS:
            v=x.loc[s+"_"+key]
            signed=-v.beta*v.lev*v.core_weight*.9
            diff=v.v10-off.v10
            fit=sm.OLS(diff,sm.add_constant(market.rename("market"))).fit(
                cov_type="HAC",cov_kwds={"maxlags":5,"use_correction":False})
            a,b=fit.params["const"]*12,fit.params["market"]
            err=fit.bse["const"]*12
            total=diff.mean()*12
            market_part=12*b*market.mean()
            np.testing.assert_allclose(total,market_part+a,rtol=0,atol=1e-12)
            out.append(dict(spec=s+"_"+key, reference=s+"_nohedge",mean_signed=signed.mean(),
                long_months=int((signed>0).sum()), short_months=int((signed<0).sum()),
                max_abs=signed.abs().max(),delta_beta=b,ann_net_delta=total,
                ann_market=market_part,ann_alpha=a,lo=a-1.96*err,hi=a+1.96*err,
                ann_extra_trade_cost=10.8*(v.trade_cost-off.trade_cost).mean(),
                ann_extra_roll=10.8*(v.futures_basis_roll_cost-off.futures_basis_roll_cost).mean()))
        ax=axs[0,j]
        for k,col in zip(("12_15","nohedge","hold"),COLORS):
            v=x.loc[s+"_"+k]
            wealth=np.r_[1.,(1+v.v10).cumprod().to_numpy()]
            ax.plot(wealth,lw=2,label=LABELS[k],color=col)
        ax.set_xticks([0,35,71,107,130],["2015.01","2017.12","2020.12","2023.12","2025.11"])
        ax.set_title(title+"  |  扣费后净值",fontweight="bold",pad=12)
        ax.legend(frameon=False,fontsize=10)
        ax.grid(axis="y",alpha=.18)
        ax=axs[1,j]
        keys=list(LABELS)[1:]
        ax.axvline(0,color="#6e7d8a",ls="--",lw=1)
        for i,key in enumerate(keys):
            d=p.loc[s+"_"+key]
            col=COLORS[2] if key=="hold" else COLORS[0]
            ax.hlines(i,d.ds_lo,d.ds_hi,lw=2.5,color=col)
            ax.scatter(d.ds,i,color=col,s=42)
        ax.set_yticks(range(len(keys)),[LABELS[k] for k in keys])
        ax.invert_yaxis()
        ax.grid(axis="x",alpha=.18)
        ax.set_title("超额夏普差及配对 95% 区间  |  各方案减原 36 月",fontweight="bold",pad=12)
    for row in axs:
        for ax in row:
            ax.tick_params(length=0,pad=6)
    for row,axis in [(0,"y"),(1,"x")]:
        lim=[getattr(ax,"get_"+axis+"lim")() for ax in axs[row]]
        for ax in axs[row]:
            getattr(ax,"set_"+axis+"lim")(min(v[0] for v in lim),max(v[1] for v in lim))
    fig.suptitle("Core 对冲比较   /   固定预算五腿加 10% 市场",x=.07,ha="left",fontsize=18,fontweight="bold")
    fig.text(.07,.025,"2015 年 2 月至 2025 年 11 月 · 开发历史 130 个月    |    12 个月圆形区块 · 5,000 次配对重抽 · 逐项区间")
    fig.subplots_adjust(left=.09,right=.98,bottom=.11,top=.87,wspace=.28,hspace=.42)
    fig.savefig(OUT/"comparison.png",dpi=145)
    plt.close(fig)
    pd.DataFrame(out).to_csv(OUT/"effect_vs_off.csv",index=False)


if __name__=="__main__":
    make()
