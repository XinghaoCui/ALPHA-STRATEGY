"""Post-audit attribution. Run separately, with only aggregate returns and weights."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE/"out"
sys.path.insert(0, str(HERE.parents[1]))
from results.corrected_research_20261215.explain.explain import differences, break_even, check

LABELS = dict(base="逆波动 36", erc36="风险平价 36", corr36="相关收缩 36",
              iv60="逆波动 60", diag60="方差收缩 60", erc60="协方差收缩 60")
LEGS = ["core", "ibes", "wq40Q", "neissQ", "ipca"]
FIELDS = ["core_weight"]+["weight_"+k for k in LEGS[1:]]


def read(name):
    return pd.read_csv(OUT/(name+".csv"), float_precision="round_trip")


def diagnostics(fixed):
    x = read("legs").set_index("formation_date").iloc[60:]
    unit = x[["ih","ibes","pit","neissQ","ipca"]].to_numpy()
    decisions = read("decisions")
    risks, market = [], []
    for spec in LABELS:
        rows = fixed.loc[fixed.spec.eq(spec)].set_index("formation_date")
        if not x.index.equals(rows.index):
            raise ValueError("Allocation dates")
        w = rows[FIELDS].to_numpy()
        # Independently traded, monthly rescaled sleeves. This is not a PB return.
        pnl = w*unit
        cov = np.cov(pnl.T)
        shares = cov.sum(axis=1)/cov.sum()
        z = pnl.sum(axis=1)
        z -= z.mean()
        check(shares, pnl.T @ z / (z@z))
        avg = decisions.loc[decisions.spec.eq(spec)].groupby("leg").sample36_rc.mean().loc[LEGS]
        check(avg.sum(), 1.)
        for j, leg in enumerate(LEGS):
            risks.append(dict(spec=spec, leg=leg, mean_weight=w[:,j].mean(),
                predicted36=avg.iloc[j], realized_proxy=shares[j],
                ann_unit_contribution=12*pnl[:,j].mean()))
        m, rf = (rows[k].to_numpy() for k in ("mkt","rf"))
        for pf, scale in (("v0",1.), ("v10",.9)):
            r = rows[pf].to_numpy()
            beta = np.cov(r-rf,m-rf)[0,1]/np.var(m-rf,ddof=1)
            rel = np.r_[0., np.cumsum(np.log1p(r)-np.log1p(m))]
            last = np.maximum.accumulate(np.where(rel>=np.maximum.accumulate(rel),np.arange(len(rel)),0))
            market.append(dict(spec=spec, portfolio=pf, beta=beta,
                matched_cagr=np.expm1(12*np.log1p(rf+beta*(m-rf)).mean()),
                rolling_market_win=((rel[36:]-rel[:-36])>0).mean(),
                underwater_months=int((np.arange(len(rel))-last).max()),
                breakeven_bp=break_even(r,rf,2*scale*rows.turnover.to_numpy())))
    return pd.DataFrame(risks), pd.DataFrame(market)


def chart(risk, fixed):
    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","SimHei"], "axes.unicode_minus":False,
                         "font.size":10, "text.color":"#18354c","axes.titlecolor":"#18354c",
                         "xtick.color":"#405b6e","ytick.color":"#405b6e"})
    colors = {"base":"#496789","erc36":"#088479"}
    fig, ((a,b),(c,d)) = plt.subplots(2,2,figsize=(12,7.5))
    fig.subplots_adjust(left=.07,right=.96,bottom=.12,top=.84,hspace=.52,wspace=.22)
    fig.text(.045,.935,"五腿配权  |  相关性会怎样改变组合？",fontsize=17,weight="bold")
    fig.text(.045,.888,"相同的 36 个月风险窗口，每半年更新预算。下排为 V10，单边费率 10 个基点。",fontsize=10)
    for ax in (a,b,c,d):
        ax.grid(axis="y",alpha=.19)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
    for ax, col, title in ((a,"mean_weight","五腿内部平均资金占比（%）"),
                           (b,"realized_proxy","持有期实现风险份额代理（%）")):
        for i, (spec,color) in enumerate(colors.items()):
            frame = risk.loc[risk.spec.eq(spec)].set_index("leg").loc[LEGS]
            bars = ax.bar(np.arange(5)+(i-.5)*.37,frame[col]*100,width=.35,
                          color=color,label=LABELS[spec])
            ax.bar_label(bars,fmt="%.1f",padding=3,fontsize=9)
        ax.margins(y=.2)
        ax.set_xticks(range(5),["核心","分析师","价量","净发行","IPCA"])
        ax.set_title(title,loc="left",pad=12)
    b.axhline(20,color="#bb7528",ls="--",lw=1)
    fig.legend(*a.get_legend_handles_labels(),loc="upper right",bbox_to_anchor=(.97,.961),
               frameon=False,ncol=2)
    series = {}
    for spec,color in colors.items():
        rows = fixed.loc[fixed.spec.eq(spec)]
        dates = pd.period_range("2015-01","2025-11",freq="M").to_timestamp()
        nav = np.cumprod(np.r_[1.,1+rows.v10.to_numpy()])
        series[spec] = nav
        d.plot(dates,100*(nav/np.maximum.accumulate(nav)-1),color=color,lw=1.5)
    c.plot(dates,100*(series["erc36"]/series["base"]-1),color=colors["erc36"],lw=1.8)
    c.axhline(0,color="#496789",ls="--",lw=1)
    c.set_title("风险平价相对逆波动的累计财富差（%）",loc="left",pad=12)
    d.set_title("相对各自月末历史峰值的回撤（%）",loc="left",pad=12)
    fig.text(.045,.032,"2015 年 2 月至 2025 年 11 月，130 个实现月。右上按各腿独立净损益乘当月预算分解方差，未计组合净额与资金费用。虚线为 20%。",fontsize=9)
    fig.savefig(OUT/"parity.png",dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    raw = (OUT/"manifest.json").read_bytes()
    audit = json.loads((OUT/"audit.json").read_bytes())
    files = json.loads(raw)["outputs"]
    if (audit["status"] != "PASS" or audit["manifest_hash"] != hashlib.sha256(raw).hexdigest()
            or any(hashlib.sha256((OUT/k).read_bytes()).hexdigest()!=v for k,v in files.items())):
        raise ValueError("Stale audit")
    monthly = read("monthly")
    fixed = monthly.loc[monthly["mode"].eq("fixed")]
    risk, market = diagnostics(fixed)
    diff = differences(fixed, fixed.loc[fixed.spec.eq("base")].reset_index(drop=True))
    for file, df in (("risk",risk),("market",market),("costs",diff)):
        df.to_csv(HERE/(file+".csv"), index=False)
    chart(risk, fixed)
