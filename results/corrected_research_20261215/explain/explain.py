"""Post-audit explanations from frozen monthly outputs; no security-level replay."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE.parent), str(ROOT/"results/window_layer_20261204"), str(ROOT)]
from plot import OUT, verified
from window_layer_experiment import outer_decision_diagnostics
from results.core_choice_20261215.release import verified as verify_current

NAMES = ["ih","ibes","pit","neissQ","ipca"]
FIELDS = ["core_weight","weight_ibes","weight_wq40Q","weight_neissQ","weight_ipca"]
CURRENT = ROOT/"results/core_choice_20261215/out"


def check(x, y):
    np.testing.assert_allclose(x, y, atol=1e-11, rtol=0., equal_nan=False)


def split_risk(legs, base):
    w = base.set_index("formation_date")[FIELDS].set_axis(NAMES,axis=1)
    if not w.index.equals(legs.index[60:]):
        raise ValueError("decision grid")
    risk = outer_decision_diagnostics(legs, w.reindex(legs.index), 36, 60, 6)
    for i in range(60, len(legs), 6):
        x = legs.iloc[i-36:i].to_numpy() * w.iloc[i-60].to_numpy()
        total = x.sum(axis=1)
        z = total-total.mean()
        g = risk.loc[risk.decision_date.eq(legs.index[i])].set_index("leg").loc[NAMES]
        check(g.risk_contribution, (x-x.mean(axis=0)).T @ z / (z @ z))
    for k in ("start", "end"):
        risk["realized_"+k] = risk["estimation_"+k].dt.to_period("M")+1
    return risk


def parts(x):
    pb = (x.cash_interest + x.proceeds_interest + x.short_margin_interest + x.futures_margin_interest
          - x.financing_cost - x.violation_spread_cost - x.unborrowable_cost - x.futures_basis_roll_cost - x.rf)
    frame = .9*pd.DataFrame(dict(gross=x.ls_net+x.trade_cost, trading=-x.trade_cost,
                                  borrow=-x.borrow_fee, other=pb))
    check(frame.sum(axis=1)+.1*(x.mkt-x.rf), x.v10-x.rf)
    return frame


def differences(monthly, base):
    reference = parts(base)
    e = (base.v10-base.rf).to_numpy()
    rows = []
    for name, x in monthly.loc[monthly["mode"].eq("fixed")].groupby("spec"):
        x = x.reset_index(drop=True)
        if not x.month.equals(base.month):
            raise ValueError("period mismatch")
        check(x[["rf","mkt"]], base[["rf","mkt"]])
        delta = (parts(x)-reference).mean()*12
        y = (x.v10-x.rf).to_numpy()
        diff = y-e
        v, cov2 = diff.var(ddof=1)*12, 24*np.cov(e, diff)[0,1]
        check(delta.sum(), diff.mean()*12)
        check(v+cov2, 12*(y.var(ddof=1)-e.var(ddof=1)))
        rows.append(dict(spec=name, **delta.to_dict(), excess_delta=delta.sum(),
                         delta_variance=v, twice_cov=cov2, variance_change=v+cov2,
                         excess_vol=y.std(ddof=1)*np.sqrt(12)))
    return pd.DataFrame(rows)


def break_even(r, rf, traded):
    # Use the already net return at 10 bp. Hold trading volume fixed.
    def gap(bp):
        a = r - (bp-10)*traded/10000
        if (a<=-1).any():
            raise ValueError("insolvent stress")
        return np.log1p(a).sum()-np.log1p(rf).sum()
    bp = brentq(gap, 0., 500.)
    check(np.prod(1+r-(bp-10)*traded/10000), np.prod(1+rf))
    return bp


def benchmarks(base, stress):
    if not stress.month.equals(base.month):
        raise ValueError("stress dates")
    cagr = lambda r: np.prod(1+r)**(12/len(r))-1
    rf, m = (base[k].to_numpy() for k in ("rf","mkt"))
    factor = m-rf
    figures, stats = plt.subplots(1,2,figsize=(12,4.7)), []
    fig, (a,b) = figures
    fig.subplots_adjust(left=.08,bottom=.24,top=.76,right=.97,wspace=.22)
    fig.text(.03,.90,"当前组合  |  相对市场与现金的财富变化、月末回撤",fontsize=16,weight="bold")
    t = pd.period_range("2015-01","2025-11",freq="M").to_timestamp(how="end")
    wealth = lambda r: np.cumprod(np.r_[1.,1.+r])
    for pf, scale, color in [("v0",1.,"#315783"),("v10",.9,"#087f79")]:
        r = base[pf].to_numpy()
        beta = np.cov(r-rf, factor)[0,1]/np.var(factor,ddof=1)
        check(beta, np.linalg.lstsq(np.column_stack([np.ones(len(m)),factor]),r-rf,rcond=None)[0][1])
        traded = 2*scale*base.turnover.to_numpy()
        stats.append(dict(portfolio=pf, beta=beta, matched_cagr=cagr(rf+beta*factor), cagr=cagr(r),
                          market_cagr=cagr(m), rf_cagr=cagr(rf), breakeven_bp=break_even(r,rf,traded),
                          linear20=cagr(r-.001*traded), replay20=cagr(stress[pf].to_numpy())))
        w = wealth(r)
        a.plot(t,w/wealth(m),label=pf.upper()+" / 市场",color=color)
        a.plot(t,w/wealth(rf),"--",label=pf.upper()+" / 现金",color=color)
        b.plot(t,(w/np.maximum.accumulate(w)-1)*100,label=pf.upper(),color=color)
    a.axhline(1,color="#8395a8",lw=.8)
    for ax,name in ((a,"相对财富（起点为 1）"),(b,"较历次月末峰值的跌幅（%）")):
        ax.set_title(name,loc="left",pad=12)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y",alpha=.18)
        ax.legend(frameon=False,ncol=2,fontsize=9,loc="upper center",bbox_to_anchor=(.5,-.12))
    fig.text(.035,.026,"2015 年 1 月末起点，2015 年 2 月至 2025 年 11 月累计 130 个实现月。市场为美国市场总回报，现金按同期无风险收益复利。",fontsize=9)
    fig.savefig(HERE/"wealth.png",dpi=155)
    plt.close(fig)
    return pd.DataFrame(stats)

def main():
    verified()
    verify_current(CURRENT)
    def read(folder, file):
        return pd.read_csv(folder/file, parse_dates=["formation_date"], float_precision="round_trip")
    monthly = read(OUT,"monthly.csv")
    legs = read(OUT,"legs.csv").set_index("formation_date")[NAMES]
    base, stress = (monthly.loc[monthly.spec.eq("base") & monthly["mode"].eq(k)].reset_index(drop=True)
                    for k in ("fixed","stress"))
    official = read(CURRENT,"current_monthly.csv")
    if not official.month.equals(base.month) or not official.formation_date.equals(base.formation_date):
        raise ValueError("current dates")
    fields = ["v0","v10","rf","mkt",*FIELDS]
    check(base[fields], official[fields])
    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","SimHei"],"axes.unicode_minus":False,
                         "text.color":"#17344d","xtick.color":"#415d73","ytick.color":"#17344d"})
    risk = split_risk(legs,base)
    changes = differences(monthly,base)
    bench = benchmarks(base,stress)
    for name, df in (("risk",risk), ("differences",changes), ("benchmarks",bench)):
        df.to_csv(HERE/(name+".csv"),index=False)
    print(risk.groupby("leg").agg({"weight":"mean","risk_contribution":["mean","min","max"]}))
    print(bench.to_string(index=False))


if __name__=="__main__":
    if sys.argv[1:] == ["--test"]:
        check(break_even(np.array([.002,.003]),np.array([0.,.001]),np.array([.5,.5])),50.)
    else:
        main()
