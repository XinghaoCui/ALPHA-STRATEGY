"""从独立复算表生成最终中文研究图。"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

def main():
    p=argparse.ArgumentParser()
    p.add_argument("results",type=Path)
    p.add_argument("figures",type=Path)
    p.add_argument("--font",type=Path,default=Path("C:/Windows/Fonts/msyh.ttc"))
    a=p.parse_args()
    font_manager.fontManager.addfont(str(a.font))
    plt.rcParams.update({"font.family":font_manager.FontProperties(fname=str(a.font)).get_name(),
                         "axes.unicode_minus":False,"axes.spines.top":False,"axes.spines.right":False,
                         "text.color":"#173047","axes.labelcolor":"#173047"})
    a.figures.mkdir(parents=True,exist_ok=True)
    blue, orange="#16577c","#a5452b"
    colors=[blue,orange]
    def read(path):
        return pd.read_csv(a.results/path)
    def chart(title):
        fig,ax=plt.subplots(figsize=(8.5,4.45),layout="constrained")
        ax.set_title(title,loc="left",fontweight="bold",pad=14)
        ax.set_axisbelow(True)
        ax.grid(axis="y",alpha=.2)
        return fig,ax
    def save(fig,name):
        fig.savefig(a.figures/(name+".png"),dpi=190,facecolor="white")
        plt.close(fig)
    def rate(ax,axis="y"):
        getattr(ax,axis+"axis").set_major_formatter(PercentFormatter(xmax=1,decimals=1))
    fig,ax=chart("冻结基准与 P03 的样本时序")
    for y,left,right,label,color in [
           (2,1985,2005,"训练期\n1985-01 至 2004-12",blue),
           (1,2005,2015,"验证期\n2005-01 至 2014-12","#4b7280"),
           (0,2015+1/12,2026,"留出检验期\n2015-02 至 2025-12",orange)]:
        ax.barh(y,right-left,left=left,color=color,height=.62)
        ax.text((left+right)/2,y,label,ha="center",va="center",color="white")
    ax.set(yticks=[],xlabel="收益实现年份")
    save(fig,"AP_TREE_RESEARCH_DESIGN")
    alpha=read("FINAL_FORMAL_ALPHA.csv")
    fig,ax=chart("联合基准下的年化净 Alpha")
    for idx,row in alpha.iterrows():
        ax.errorbar(row.alpha_annual,idx,xerr=[[row.alpha_annual-row.ci95_annual_low],
                    [row.ci95_annual_high-row.alpha_annual]],fmt="o",capsize=5,color=colors[idx])
    ax.axvline(.01,ls="--",color="#557365",label="1% 经济阈值")
    ax.axvline(0,color="#8693a0",lw=1)
    ax.set(yticks=[0,1],yticklabels=alpha.capital,xlabel="算术年化 Alpha（95% HAC 区间）")
    ax.invert_yaxis()
    rate(ax,"x")
    ax.legend(frameon=False)
    save(fig,"ALPHA_COMPARISON")
    draws=read("01_bootstrap/BOOTSTRAP_ALPHA_DISTRIBUTIONS.csv")
    fig,ax=chart("12 个月移动区块的年化 Alpha 分布")
    subset=draws.query("block_months==12")
    bins=np.histogram_bin_edges(subset.alpha_annual,bins=28)
    for cap,color in zip(alpha.capital,colors):
        ax.hist(subset.loc[subset.capital.eq(cap),"alpha_annual"],bins=bins,
                alpha=.49,label=cap,color=color)
    ax.set(xlabel="算术年化 Alpha",ylabel="抽样次数")
    rate(ax,"x")
    ax.legend(frameon=False)
    save(fig,"BOOTSTRAP_DISTRIBUTIONS")
    rolling=read("02_rolling_alpha/ROLLING_60M_ALPHA.csv")
    fig,ax=chart("60 个月滚动窗口的年化净 Alpha")
    for cap,color in zip(alpha.capital,colors):
        frame=rolling.loc[rolling.capital.eq(cap)]
        ax.plot(pd.PeriodIndex(frame.end_month,freq="M").to_timestamp("M"),frame.annual_alpha,
                color=color,label=cap,lw=2)
    ax.axhline(.01,ls="--",color="#557365",label="1% 经济阈值")
    ax.set(xlabel="滚动窗口结束月份",ylabel="算术年化 Alpha")
    rate(ax)
    ax.legend(frameon=False,ncols=3)
    save(fig,"ROLLING_ALPHA")
    beta=read("FINAL_FORMAL_BETAS.csv")
    fig,ax=chart("七项因子暴露及 95% HAC 区间")
    for (cap,color,shift) in zip(alpha.capital,colors,[-.13,.13]):
        g=beta.loc[beta.capital.eq(cap)]
        ax.errorbar(g.beta,np.arange(len(g))+shift,xerr=[g.beta-g.ci95_low,g.ci95_high-g.beta],
                    fmt="o",capsize=3,label=cap,color=color)
    ax.axvline(0,color="#8693a0",lw=1)
    ax.set(yticks=np.arange(len(g)),yticklabels=g.factor,xlabel="因子回归系数")
    ax.invert_yaxis()
    ax.legend(frameon=False,loc="lower right")
    save(fig,"FACTOR_BETA")
    sleeves=read("FINAL_SLEEVE_ATTRIBUTION.csv").set_index("leg")
    sleeves=sleeves.loc[["core","small","wq40Q","neissQ","ipca"]]
    fig,ax=chart("五腿交易贡献（分摊共享费用前）")
    ax.barh(["核心动量","小盘隔夜反转","WQ40Q","NeissQ","IPCA"],
            100*sleeves.trade_net_before_shared_costs,color=blue)
    ax.invert_yaxis()
    ax.set(xlabel="年化贡献（百分点）")
    save(fig,"SLEEVE_ATTRIBUTION")
    year=read("02_rolling_alpha/FULL_SAMPLE_ALPHA_YEAR_CONTRIBUTIONS.csv")
    fig,ax=chart("实现年份对全样本截距的贡献")
    for cap,color,shift in zip(alpha.capital,colors,[-.19,.19]):
        ax.bar(year.calendar_year+shift,100*year[cap],width=.35,color=color,label=cap)
    ax.axhline(0,color="#8693a0",lw=1)
    ax.set(xticks=year.calendar_year,ylabel="年化截距贡献（百分点）",xlabel="实现年份")
    ax.legend(frameon=False)
    save(fig,"CALENDAR_YEAR_ATTRIBUTION")

if __name__=="__main__":
    main()

