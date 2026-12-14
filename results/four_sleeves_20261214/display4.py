"""离线中文页。仅在独立审计通过后读盘。"""
import base64
import json
import hashlib
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D=Path(__file__).resolve().parent/"out"
LEGS={"core":"核心动量","ibes":"盈利预测修订","wq40Q":"价量关系","neissQ":"净发行","joint":"组合互动"}
NAMES={"legacy":"原生产参照","pit":"双排名","raw":"原值","weighted":"双排名 × 波动","original":"原值 × 波动（论文）"}
REF=dict(core="mih",ibes="base",wq40Q="legacy",neissQ="base",joint="all15")


def main():
    report=json.loads((D/"independent.json").read_text(encoding="utf8"))
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    if report["status"]!="PASS" or digest(D/"manifest.json")!=report["manifest_hash"]:
        raise ValueError("复算未通过或清单已改变")
    m=json.loads((D/"manifest.json").read_text(encoding="utf8"))
    for name,h in {"lock.json":m["lock_sha256"],**m["outputs"]}.items():
        if digest(D/name)!=h:
            raise ValueError(name+" 校验失败")
    s=pd.read_csv(D/"summary.csv")
    s=s[s.period=="full"]
    p=pd.read_csv(D/"pairs.csv")
    p=p[(p.portfolio=="V10")&(p["mode"]=="fixed")&(p.block==12)&(p.period=="full")]
    reg=pd.read_csv(D/"registry.csv")
    hits=json.loads((D/"lock.json").read_text(encoding="utf8"))["chosen"]
    def value(leg,spec,mode="fixed",metric="sharpe"):
        df=s[(s.leg==leg)&(s.spec==spec)&(s["mode"]==mode)&(s.portfolio==("V0" if mode=="solo" else "V10"))]
        return df[metric].item() if len(df) else float("nan")
    def delta(leg,spec,ref):
        a=p[(p.leg==leg)&(p.spec==spec)&(p.ref==ref)]
        return [0.]*3 if spec==ref else a[["ds","ds_lo","ds_hi"]].iloc[0].tolist()
    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","SimHei","DejaVu Sans"],
        "axes.unicode_minus":False,"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
        "axes.edgecolor":"#cbd5e1","text.color":"#163047","axes.titleweight":"bold"})
    fig,ax=plt.subplots(2,2,figsize=(14,8.4),layout="constrained")
    for axis in ax.flat:
        axis.grid(axis="x",alpha=.18)
        axis.set_axisbelow(True)
    def intervals(axis,items,title):
        for i,(label,leg,spec,ref) in enumerate(items):
            ds,lo,hi=delta(leg,spec,ref)
            axis.plot([lo,hi],[i,i],color="#6e93a0",lw=3,solid_capstyle="round")
            axis.scatter(ds,i,color="#087572" if ds>=0 else "#b44a2c",s=50,zorder=3)
            axis.annotate(f"{ds:+.3f}",(ds,i),xytext=(4,6),textcoords="offset points")
        axis.set_yticks(range(len(items)),[x[0] for x in items])
        axis.axvline(0,color="#a0aab5",ls="--")
        axis.set_ylim(len(items)-.45,-.55)
        axis.set_title(title,loc="left")
        axis.set_xlabel("组合超额夏普差，线段为逐项 95% 区间")
    intervals(ax[0,0],[(LEGS[k],k,"cash",REF[k]) for k in hits],"移除单腿留现金，减去现行组合")
    intervals(ax[0,1],[(NAMES[k],"wq40Q",k,"pit") for k in ("raw","weighted","original")],
        "在相同时点股票池下，减去双排名不乘波动")
    wealth=pd.read_csv(D/"wealth.csv")
    a=ax[1,0]
    for key,label,color in (("all15","现行组合","#183d60"),("locked","四腿训练优胜者","#be6033")):
        x=wealth[(wealth.leg=="joint")&(wealth.spec==key)]
        a.plot(pd.to_datetime(x.month),x.v10,label=label,color=color)
    a.plot(pd.to_datetime(x.month),x.rf,label="现金",color="#8f99a1")
    a.set_title("组合累计净值｜期初 1 元",loc="left")
    a.legend(frameon=False)
    b=ax[1,1]
    z=pd.read_csv(D/"decay.csv")
    end=z.loc[z.age==6,"formation_date"].max()
    for key,color in (("pit","#087572"),("original","#be6033"),("weighted","#7380ac"),("raw","#a39556")):
        a=z[(z.spec==key)&(z.formation_date<=end)].groupby(["age","bucket"]).increment.mean().unstack()
        b.plot(a.index,(a[10]-a[1])*10000,marker="o",label=NAMES[key],color=color)
    b.axhline(0,color="#8090a0",lw=.8)
    b.set_title("每月形成的价量组合｜最高组减最低组，毛损益",loc="left")
    b.set_xlabel("形成后第几个执行月（共同起点样本）")
    b.set_ylabel("基点 / 初始单侧本金")
    b.legend(frameon=False,ncol=2,fontsize=9)
    fig.savefig(D/"overview.png",dpi=145)
    plt.close(fig)
    png=base64.b64encode((D/"overview.png").read_bytes()).decode()
    html="""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
    <title>五腿组合 · 四腿复核</title><style>
    body{margin:auto;max-width:1180px;padding:26px;font:15px/1.65 'Microsoft YaHei',sans-serif;color:#193449}
    table{border-collapse:collapse;font-variant-numeric:tabular-nums;width:100%;font-size:14px}
    th,td{padding:8px 10px;text-align:right;border:0;border-bottom:1px solid #d6dee4;white-space:nowrap}
    th:first-child,td:first-child{text-align:left}th{background:#e1f0ef}section{overflow:auto}
    nav{position:sticky;top:0;background:white;padding:10px 0}a{color:#086e67;padding-right:20px}
    img{width:100%}h2{margin-top:36px;scroll-margin-top:58px}summary{cursor:pointer}</style>
    <h1>四条股票腿，分别为组合贡献了什么？</h1>
    <p>2005–2009 年独立腿选参，2010–2014 年只验证。以下是反复使用的 2015 年 2 月至 2025 年 11 月开发历史。已通过月账独立复算。</p>
    <p>组合为 90% 五腿加 10% 市场。夏普按实现月扣费净收益减同期现金计算。单独一腿只投一半预算。方括号为 12 个月圆形区块配对 5,000 次的逐项区间。</p>"""
    html+="<nav>"+"".join(f'<a href="#{k}">{v}</a>' for k,v in LEGS.items())+"</nav>"
    html+=f'<img alt="移除实验、价量公式、净值和衰减" src="data:image/png;base64,{png}">'
    for leg,text in LEGS.items():
        rows=[]
        for row in reg.loc[reg.leg==leg].itertuples():
            k=row.spec
            ds,lo,hi=delta(leg,k,REF[leg])
            rows.append({"实验":row.description,"预先锁定":"是" if hits.get(leg)==k else "",
             "独立夏普":value(leg,k,"solo"),"组合夏普":value(leg,k),
             "净年化":f'{value(leg,k,metric="cagr"):.2%}',"回撤":f'{value(leg,k,metric="mdd"):.2%}',
             "夏普差及95%区间":f"{ds:+.3f} [{lo:+.3f}, {hi:+.3f}]" if k!=REF[leg] else "原对照",
             "双费夏普":value(leg,k,"stress"),"重配夏普":value(leg,k,"adaptive"),
             "时点修正夏普":value(leg,k,"clean")})
        html+=f'<h2 id="{leg}">{text}</h2><section>'+pd.DataFrame(rows).to_html(
            index=False,na_rep="—",float_format=lambda x:f"{x:.3f}")+"</section>"
    html+="<p>时点修正：逐日沿用最近已知月末股票池，重新生成价量基准与预算。重配：使用修订腿自身净损益估计外层风险。时点修正列的旧参照行用修正基准占位。衰减图基于逐股毛损益，独立月表审计仅校验其文件版本。未证明实盘成交能力。详见研究报告及完整校正表。</p>"
    (D/"index.html").write_text(html,encoding="utf8")


if __name__=="__main__":
    main()
