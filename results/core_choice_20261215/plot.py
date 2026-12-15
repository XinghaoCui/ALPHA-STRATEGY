"""Render only after the independent audit."""
from pathlib import Path
from .release import verified
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

out = Path(__file__).resolve().parent / "out"
verified(out)
s = pd.read_csv(out/"summary.csv")
s = s.loc[s.period.eq("train") & s.spec.str.endswith("_12_15")].set_index("spec")
y = pd.read_csv(out/"years.csv")
y = y.loc[y.period.eq("train") & y.old.eq("mih_12_15")]
plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","SimHei"],"axes.unicode_minus":False,
                     "text.color":"#17344d","xtick.color":"#415d73","ytick.color":"#17344d",
                     "font.size":11})
fig, axes = plt.subplots(1,2,figsize=(12,4.8))
fig.subplots_adjust(left=.145,right=.965,bottom=.20,top=.76,wspace=.36)
fig.text(.025,.90,"核心动量  |  日内与高点的组合在训练期领先，优势对年份敏感",fontsize=17,weight="bold")
fig.text(.025,.045,"2005 年 1 月至 2009 年 12 月  ·  独立核心使用一半资金，按月扣费后减无风险收益  ·  目标波动 12%，上限 1.5 倍",fontsize=10)
a,b=axes
names=["价格","日内","高点","价格＋日内","价格＋高点","原版 · 三项","新版 · 日内＋高点"]
v=s.loc[[k+"_12_15" for k in ["m","i","h","mi","mh","mih","ih"]],"sharpe"]
teal,blue,red="#087f79","#285785","#b55435"
a.barh(names,v,color=["#99b6cb"]*5+[blue,teal],height=.62)
a.set_xlim(0,1.02)
a.set_title("七组信号的年化超额夏普",loc="left",pad=14)
for i,x in enumerate(v):
    a.text(x+.016,i,f"{x:.3f}",va="center")
b.set_title("每次去掉一年后，新版减原版的夏普差",loc="left",pad=14)
b.barh(y.year.astype(str),y.leave_year_ds,color=np.where(y.leave_year_ds>0,teal,red),height=.55)
b.axvline(0,color="#668298",lw=.8)
b.set_xlim(-.25,.48)
for i,x in enumerate(y.leave_year_ds):
    b.text(x+np.sign(x)*.012,i,f"{x:+.3f}",ha="left" if x>0 else "right",va="center")
for ax in axes:
    ax.invert_yaxis()
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=7)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e3edf3")
fig.savefig(out/"choice.png",dpi=160)
