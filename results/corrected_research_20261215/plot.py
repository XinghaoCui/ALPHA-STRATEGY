"""Render only the audited matched paths and actual quarterly long targets."""
import json
import hashlib
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent/"out"


def verified():
    manifest, a, b = (json.loads((OUT/f"{s}.json").read_text(encoding="utf8"))
                      for s in ("manifest","audit","flow_audit"))
    files = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.glob("*.csv")}
    if (a.get("status") != "PASS" or b.get("status") != "PASS" or len(files)!=10 or
            not files == manifest["outputs"] == {**a["outputs"], **b["sha256"]}):
        raise ValueError("Missing or stale independent audit")


def plot():
    verified()
    pairs = pd.read_csv(OUT/"pairs.csv")
    full = pairs.loc[pairs.holm.notna()].set_index("spec", verify_integrity=True)
    names = {"drop_core":"去核心","drop_ibes":"去分析师","drop_wq":"去价量","drop_neiss":"去净发行",
             "wq_raw":"价量 · 原值","wq_original":"价量 · 原式","wq_weighted":"价量 · 双秩乘波动",
             "ibes_m12":"分析师 · 十二个月","neiss_n504":"净发行 · 504 日",
             "all_train":"四腿均取训练第一","core_h":"核心 · 只用高点","core_mih":"核心 · 原三项"}
    x = full.loc[list(names)]
    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","SimHei"],"axes.unicode_minus":False,
                         "text.color":"#17344d","xtick.color":"#415d73","ytick.color":"#17344d",
                         "font.size":11})
    fig, (a,b) = plt.subplots(1,2,figsize=(13,6.5),gridspec_kw={"width_ratios":[1.26,1]})
    fig.subplots_adjust(left=.15,right=.965,top=.78,bottom=.215,wspace=.37)
    fig.text(.032,.905,"修正后的五腿组合  |  边际贡献与价量信号的两种方向",fontsize=18,weight="bold")
    a.set_title("相对当前 V10 的超额夏普差与 95% 区间",loc="left",pad=17,fontsize=13)
    a.axvline(0,color="#627b91",lw=1,ls="--")
    for i, r in enumerate(x.itertuples()):
        c = "#2b5986" if i<4 else "#087f79"
        a.plot([r.ds_lo,r.ds_hi],[i,i],color=c,lw=2)
        a.scatter(r.ds,i,s=44,color=c,zorder=3)
        a.text(1.01,i,f"{r.ds:+.3f}",va="center",transform=a.get_yaxis_transform(),color=c)
    a.set_yticks(range(len(names)),list(names.values()))
    a.invert_yaxis()
    a.grid(axis="x",alpha=.15)
    a.set_xlabel("改动后减当前组合，去腿的资金留现金",labelpad=10)
    m = pd.read_csv(OUT/"flow_summary.csv")
    v = m.loc[(m.spec=="pit") & (m.side=="long") & (m.age==1)]
    v = v.pivot(index="period", columns="group", values="share").loc[["train","validation","development"]]
    b.set_title("双秩版多头：前后五日排名变化",loc="left",pad=17,fontsize=13)
    left = np.zeros(len(v))
    for k,label,c in [("down_up","价降量升","#2b5986"),("up_down","价升量降","#087f79"),
                      ("other","其余","#b4c8d2"),("unknown","缺测","#ebd8bc")]:
        w = v[k].to_numpy()*100
        b.barh(range(3),w,left=left,height=.52,label=label,color=c)
        for i,z in enumerate(w):
            if z>=11:
                b.text(left[i]+z/2,i,f"{z:.1f}%",color="white" if k in ("down_up","up_down") else "#17344d",
                       va="center",ha="center",fontsize=10)
        left += w
    b.set_xlim(0,100)
    b.set_yticks(range(3),["训练期","验证期","开发期"])
    b.invert_yaxis()
    b.legend(ncol=2,frameon=False,loc="upper center",bbox_to_anchor=(.5,-.09),fontsize=10)
    for ax in (a,b):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=6)
    fig.text(.032,.053,"左：2015 年 2 月至 2025 年 11 月，单边 10 基点，12 个月配对区块重抽 5,000 次，逐项区间。右：按季度等权，分别为 19、19、42 批目标。",fontsize=10)
    fig.savefig(OUT/"study.png",dpi=158,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    plot()
