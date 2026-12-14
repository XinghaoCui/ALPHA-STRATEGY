"""Render audited comparisons, in preregistered order only."""
from pathlib import Path
import base64
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from design import BASE, GROUPS, digest, require

OUT=Path(__file__).resolve().parent/"out"
LABEL=dict(m="价格",i="日内",h="高点",mi="价格＋日内",mh="价格＋高点",ih="日内＋高点",
           mih="三项复合",none="移除核心")
EXTRA=dict(mih_equal="三项等权",mih_iv60="信号权重用 60 月",mih_vol63="估波 63 日",
           mih_vol252="估波 252 日",mih_nohedge="取消对冲",mih_plain="取消对冲和缩放",
           cash="移除核心，留现金")


def display(spec):
    if spec in EXTRA:
        return EXTRA[spec]
    sig,*r=spec.split("_")
    suffix={"common":"共同覆盖","flat":"不缩放"}.get(r[0])
    if suffix is None:
        cap=f"{int(r[1])/10:g} 倍" if r[1]!="0" else "无上限"
        suffix=f"{r[0]}% ／ {cap}"
    return LABEL[sig]+" · "+suffix


def main():
    read=lambda name:pd.read_csv(OUT/(name+".csv"),float_precision="round_trip")
    audit=json.loads((OUT/"audit.json").read_text(encoding="utf8"))
    man=json.loads((OUT/"manifest.json").read_text(encoding="utf8"))
    require(audit["status"]=="PASS" and digest(OUT/"lock.json")==man["lock_sha256"]
            and all(digest(OUT/p)==h for p,h in man["outputs"].items()),"unaudited results")
    summary=read("summary").set_index(["mode","portfolio","period","spec"])
    pairs=read("pairs").set_index(["mode","portfolio","period","spec"])
    point=summary.loc[("fixed","V10","full")]
    comp=pairs.loc[("fixed","V10","full")]
    monthly=read("monthly")
    fixed=monthly[monthly["mode"]=="fixed"].sort_values("month")
    b=fixed.loc[fixed.spec==BASE]
    sig=[s+"_12_15" for s in GROUPS]
    risk=[k for k in read("registry").spec if k.startswith("mih_") and k.split("_")[1].isdigit()]
    paths=sig+["cash"]
    model=audit["choices"]
    leverage=fixed.groupby("spec").agg(lev_mean=("lev","mean"),peak=("lev","max"),
                                        hits=("cap_hit","sum"),budget=("core_weight","mean"))
    leverage.to_csv(OUT/"scaling.csv")
    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","SimHei","DejaVu Sans"],
                         "axes.unicode_minus":False,"font.size":10,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.edgecolor":"#c9d5df",
                         "text.color":"#17324a","axes.titleweight":"bold","axes.titlepad":14})
    fig,axes=plt.subplots(2,2,figsize=(13.6,8.2),layout="constrained")
    ax=axes[0,0]
    for y,k in enumerate(paths[1:]):
        r=comp.loc[k]
        ax.plot([r.ds_lo,r.ds_hi],[y,y],c="#7ba8b5",lw=2)
        ax.scatter(r.ds,y,c="#007c73" if r.ds>0 else "#b64f32",s=34,zorder=3)
    ax.axvline(0,color="#64778d",ls="--",lw=1)
    ax.set_yticks(range(7),[LABEL[k.split("_")[0]] if k!="cash" else "移除核心" for k in paths[1:]])
    ax.invert_yaxis()
    ax.set_title("换掉三项复合后，组合超额夏普变了多少？",loc="left")
    ax.set_xlabel("相对现行规格的差值，线段为逐项 95% 区间")
    ax=axes[0,1]
    grid=point.loc[risk,"sharpe"].to_numpy().reshape(4,4)
    ax.imshow(grid,aspect="auto",cmap="Blues",vmin=grid.min()-.07,vmax=grid.max()+.02)
    ax.set_yticks(range(4),["8%","10%","12%","15%"])
    ax.set_xticks(range(4),["1 倍","1.5 倍","2 倍","无上限"])
    for (j,k),v in np.ndenumerate(grid):
        ax.text(k,j,("%.3f"%v)+(" *" if (j,k)==(2,1) else ""),ha="center",va="center",
                color="white" if ax.images[0].norm(v)>.57 else "#17324a")
    ax.set_title("三项复合下的组合超额夏普",loc="left")
    ax.set_xlabel("核心缩放上限    * 现行规格")
    ax.set_ylabel("目标波动率")
    for ax,title in zip(axes[1],["相对现金的累计财富（起点 1）","从前期高点算起的回撤"]):
        for key,name,color in [(BASE,"现行","#007c73"),("mi_12_15","去掉高点","#bc6335"),
                                ("mih_flat","不缩放","#445588"),("cash","移除核心","#82929c")]:
            v=fixed.loc[fixed.spec==key]
            nav=np.r_[1.,(1+v.v10).cumprod().values]
            cash=np.r_[1.,(1+v.rf).cumprod().values]
            dates=pd.period_range("2015-01","2025-11",freq="M").to_timestamp("M")
            curve=nav/cash if ax is axes[1,0] else nav/np.maximum.accumulate(nav)-1.
            ax.plot(dates,curve,lw=2 if key==BASE else 1.35,label=name,c=color)
        ax.set_title(title,loc="left")
        ax.grid(axis="y",alpha=.2)
        ax.legend(loc="best",ncol=2,fontsize=9,frameon=False)
    axes[1,1].yaxis.set_major_formatter(PercentFormatter(1,decimals=2))
    fig.suptitle("五腿组合加 10% 市场  ｜  2015 年 2 月至 2025 年 11 月  ·  仅作历史评价",fontsize=15)
    fig.savefig(OUT/"overview.png",dpi=155,bbox_inches="tight")
    plt.close(fig)
    def stat(mode,portfolio,period,s):
        return summary.loc[(mode,portfolio,period,s),"sharpe"]
    def rows(keys):
        data=[]
        for k in keys:
            r=point.loc[k]
            alt=k!=BASE
            p=comp.loc[k] if alt else None
            data.append([display(k),f"{r.sharpe:.3f}",f"{p.ds:+.3f}" if alt else "基准",
                         f"[{p.ds_lo:+.3f}, {p.ds_hi:+.3f}]" if alt else "—",
                         f"{p.holm:.3f}" if alt else "—",f"{r.cagr:.2%}",f"{r.geo_rf:+.2%}",
                         f"{r.mdd:.2%}",f"{stat('adaptive','V10','full',k):.3f}" if k!="cash" else "—",
                         f"{stat('stress','V10','full',k):.3f}",
                         f"{leverage.loc[k,'lev_mean']:.2f}" if k!="cash" else "—",
                         int(leverage.loc[k,'hits']) if k!="cash" else "—"])
        return pd.DataFrame(data,columns=["核心设置","夏普","差值","差值区间","校正概率","年化",
            "超现金","回撤","重配夏普","双费夏普","均倍数","触顶月"]).to_html(index=False,border=0)
    channels=[]
    for key,name in {"primary":"主规则","signal":"只选信号","risk":"只选风险","joint":"联合最大值"}.items():
        k=model[key]
        channels.append([name,display(k),*(f"{stat('core','V0',p,k):.3f}" for p in ("train","validation","full")),
                         f"{point.loc[k,'sharpe']:.3f}"])
    ch=pd.DataFrame(channels,columns=["训练规则","锁定设置","训练核心","验证核心","后段核心","后段五腿"]).to_html(index=False,border=0)
    supplement=""
    if (OUT/"audit_evidence.json").exists():
        proof=json.loads((OUT/"audit_evidence.json").read_text(encoding="utf8"))
        require(proof["status"]=="PASS" and digest(OUT/"evidence.csv")==proof["sha256"]["evidence.csv"],
                "unverified supplemental table")
        ev=read("evidence")
        ev=ev[(ev.block==12)&(ev.portfolio=="V10")&(ev["mode"]=="fixed")].set_index("label")
        comparison=[]
        for k in sig[1:]+["cash","mih_8_15","mih_15_15","mih_flat","mih_equal","mih_iv60","ih_8_20"]:
            e=ev.loc[k]
            comparison.append([display(k),f"{e.ds:+.3f}",f"{e.sh_win:.1%}",f"{e.cagr_win:.1%}",
                f"{e.both_win:.1%}",f"{int(e.loo_positive)} / {int(e.loo_count)}",
                f"[{e.loo_low:+.3f}, {e.loo_high:+.3f}]"])
        distribution=pd.DataFrame(comparison,columns=["核心设置","夏普差","夏普改善","年化改善",
            "两者改善","删年后夏普改善","删年夏普差范围"]).to_html(index=False,border=0)
        supplement=f"""<h2>一次检验不足以淘汰一个方案</h2>
<p>补充分析：以下百分比是 5,000 次配对重抽中高于现行方案的频率，按连续 12 个月为一个区块。它反映历史样本稳定性，不是未来胜率。最后两列每次删除一个自然年，首尾按实际覆盖月。所有候选均保留，原训练锁只约束选参。</p><section>{distribution}</section>"""
    picture=base64.b64encode((OUT/"overview.png").read_bytes()).decode()
    html=f"""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>核心动量与风险预算复核</title><style>
body{{background:#f5f8fa;color:#142f42;font:16px/1.65 "Microsoft YaHei",sans-serif;max-width:1230px;margin:auto;padding:3vw}}
h1{{font-size:clamp(26px,4vw,40px);letter-spacing:.03em;line-height:1.25}}h2{{font-size:21px;margin:34px 0 10px}}
b,small{{color:#006b63}} section{{overflow:auto;margin:16px 0 28px}}table{{background:white;border-collapse:collapse;width:100%;white-space:nowrap;font-size:14px;font-variant-numeric:tabular-nums}}
td,th{{padding:9px 10px;text-align:right;border-bottom:1px solid #e0e8ed}}td:first-child,th:first-child{{text-align:left}}th{{background:#183a50;color:white}}
tr:hover{{background:#e3f4f1}}img{{width:100%;height:auto}}p{{max-width:66em}}summary{{cursor:pointer;font-weight:bold}}</style>
<small>策略研究　／　2026 年 12 月 14 日　／　独立月表复算通过</small><h1>核心动量的三个信号和两个风险参数</h1>
<p>只用 2009 年底以前的收益做选择。主规则锁定 <b>{display(model["primary"])}</b>。22 项单轴变更中有 {len(audit['primary_passed'])} 项通过门槛。
后段从 2015 年 2 月至 2025 年 11 月，共 130 个月，属于反复研究过的历史。后段只评价，不参与选参。</p>
<h2>锁定结果与后续表现</h2><p>前三个数字列为独立核心以一半预算运行的无风险超额夏普，时间依次为 2005–2009、2010–2014 和后段。最后一列含其余四条腿和 10% 市场。主规则以外的三行用于检查追逐训练最高值的代价。</p>
<section>{ch}</section>
<img src="data:image/png;base64,{picture}" alt="信号消融的夏普差、风险缩放对照、相对财富和回撤">
<h2>三个信号各自起什么作用</h2>
<p>价格看过去一年的走势，跳过最近约一个月；日内看较早约五个月的开盘至收盘收益；高点看当前收盘离过去一年最高价有多近。先按历史波动反比分配打分权重，再将复合得分最高和最低的各一成股票组成多空组合。</p>
<p>表内默认沿用原五腿预算，90% 五腿加 10% 市场。夏普按月净收益减现金收益计算，超现金指两者复合年化收益之差。区间为配对区块重抽的逐项 95% 区间，校正概率对 132 次比较做霍尔姆校正。重配按各版本重算外层预算，双费按单边 20 个基点计费。</p>
<section>{rows(paths)}</section>{supplement}
<h2>波动目标与上限分开看</h2><p>以三项复合为例，现行目标是对冲前多空日收益的 12% 年化波动。过去 126 日估波为 24% 时，仓位减到 0.5 倍；为 6% 时，理论要放大到 2 倍，上限把它压到 1.5 倍。触顶月计理论倍数严格超过上限的次数。</p>
<section>{rows(risk+["mih_flat"])}</section>
<h2>同一股票池、权重、估波窗口与对冲</h2><section>{rows([s+"_common" for s in GROUPS]+list(EXTRA)[:-1])}</section>
<details><summary>展开全部 119 组交叉实验（登记顺序）</summary><section>{rows(read("registry").query("family=='grid'").spec)}</section></details>
<p>交易模型沿用次日收盘、同证券净额、借券分档与保证金账本。缺报价成交、实际可借性及历史数据版本仍属模型限制。完整方法及证据见同目录研究报告。</p></html>"""
    (OUT/"index.html").write_text(html,encoding="utf8")
    print("Saved audited figures and Chinese report",flush=True)


if __name__=="__main__":
    main()
