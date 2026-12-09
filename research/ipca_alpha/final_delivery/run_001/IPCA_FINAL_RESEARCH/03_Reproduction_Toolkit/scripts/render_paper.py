"""Generate the Chinese paper, matched summary, figures, HTML and PDF."""
from pathlib import Path
import html
import os
import re
import shutil
import subprocess
import numpy as np
import pandas as pd

def tab(headers,rows):
    return "\n".join(["| "+" | ".join(headers)+" |","| "+" | ".join(["---"]*len(headers))+" |",
                      *["| "+" | ".join(str(x) for x in r)+" |" for r in rows]])

def html_document(md):
    def fmt(x):
        return re.sub(r"\*\*(.+?)\*\*",r"<strong>\1</strong>",html.escape(x))
    content=[]
    table=[]
    def finish():
        if not table:
            return
        content.append("<table><thead>"+table[0]+"</thead><tbody>"+"".join(table[1:])+"</tbody></table>")
        table.clear()
    for line in md.splitlines():
        if line.startswith("|"):
            c=[x.strip() for x in line.strip("|").split("|")]
            if all(re.fullmatch("[: -]+",x) for x in c):
                continue
            tag="td" if table else "th"
            table.append("<tr>"+"".join(f"<{tag}>{fmt(x)}</{tag}>" for x in c)+"</tr>")
            continue
        finish()
        if line.startswith("## "):
            content.append(f"<h2>{fmt(line[3:])}</h2>")
        elif line.startswith("# "):
            content.append(f"<h1>{fmt(line[2:])}</h1>")
        elif line.startswith("!["):
            m=re.fullmatch(r"!\[(.*)\]\((.*)\)",line)
            content.append(f'<figure><img src="{html.escape(m[2],quote=True)}"><figcaption>{fmt(m[1])}</figcaption></figure>')
        elif line.strip():
            content.append(f"<p>{fmt(line)}</p>")
    finish()
    return """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<style>
@page{size:A4;margin:19mm 19mm 18mm}
body{font-family:"Microsoft YaHei","Noto Sans CJK SC",sans-serif;color:#18293a;font-size:10.1pt;line-height:1.65;max-width:175mm;margin:auto}
h1{font-size:23pt;line-height:1.35;color:#112b43;margin:22px 0 12px;border-bottom:3px solid #196466;padding-bottom:13px}
h2{font-size:13.2pt;color:#195d63;margin:16px 0 5px;break-after:avoid}
p{margin:0 0 9px;overflow-wrap:anywhere;widows:2;orphans:2}
table{width:100%;border-collapse:collapse;font-size:9pt;margin:9px 0 15px;break-inside:avoid}
td,th{border-bottom:1px solid #cbdadf;text-align:left;padding:5px 7px}
th{color:#14374b;background:#e8f2f2;print-color-adjust:exact}
figure{break-inside:avoid;margin:12px 0}
img{width:100%;display:block}
figcaption{color:#375264;font-size:8.5pt}
</style><body>"""+"\n".join(content)+"</body></html>"

def produce_pdf(htmlfile,dst,out):
    opts=[os.environ.get("IPCA_BROWSER"),shutil.which("msedge"),shutil.which("chromium"),shutil.which("chrome")]
    pfx=os.environ.get("ProgramFiles(x86)")
    if pfx:
        opts.append(str(Path(pfx)/"Microsoft/Edge/Application/msedge.exe"))
    browser=next((Path(x) for x in opts if x and Path(x).is_file()),None)
    if browser is None:
        raise RuntimeError("No supported browser. Supply IPCA_BROWSER for the available Chromium executable.")
    flags=getattr(subprocess,"CREATE_NO_WINDOW",0)
    args=[str(browser),"--headless","--disable-gpu","--no-first-run","--no-default-browser-check",
          "--disable-background-networking","--disable-component-update","--no-pdf-header-footer",
          f"--user-data-dir={out/'pdf_profile'}",f"--print-to-pdf={dst}",htmlfile.as_uri()]
    with (out/"pdf_generation.log").open("a",encoding="utf8") as log:
        subprocess.run(args,stdout=log,stderr=log,check=True,timeout=90,creationflags=flags)
    assert dst.is_file() and dst.read_bytes().startswith(b"%PDF"),dst

def generate(d,out):
    d=d.resolve();out=out.resolve()
    f=d/"05_Final_Results"
    out.mkdir(parents=True,exist_ok=True)
    (out/"figures").mkdir(exist_ok=True)
    read=lambda sub:pd.read_csv(f/sub)
    p=read("portfolio/portfolio_alpha_B.csv").query("lag==4 and term=='alpha'").set_index("K")
    cc=read("characteristic/block_bootstrap_inference_summary.csv").query("panel=='A' and K==5 and L==12").iloc[0]
    iid_file=f/"characteristic/bootstrap_inference_summary.csv"
    if iid_file.exists():
        ii=pd.read_csv(iid_file).query("panel=='A' and K==5").iloc[0]
        numeric=[v for k,v in ii.items() if k in {"p_plus_one","p_adjusted","p_adjusted_with_ties"}]
        iid=f"{numeric[0]:.6f}" if numeric else "见股票推断表"
    else:
        iid="见历史 IID 验收表"
    b=read("historical/bootstrap_pvalues.csv").query("L==12").set_index("method")
    c=read("phase8/CROSS_FITTING_INFERENCE.csv").query("comparison!='zero'")
    point=read("phase8/CF1_RESULTS.csv").query("fold=='sum'")
    point=pd.concat([point,read("phase8/CF2_RESULTS.csv").query("fold=='sum'")]).set_index(["spec","folds"])
    s=read("phase8/FOUR_VS_FIVE_LEG_MATCHED_COMPARISON.csv").set_index("variant")
    a=s.loc["a_hist_ipca5"]; v=s.loc["c_strict4"]
    leg=read("historical/leg_alpha_attribution.csv").query("lag==4 and component=='ipca'").iloc[0]
    delta=read("historical/paired_alpha_difference.csv").query("lag==4").iloc[0]
    dec=read("phase8/DECEMBER_2025_HISTORY_EXTENSION.csv").query("K==5").iloc[0]
    main=tab(["规格","Alpha","HAC t","双侧 p","95% 区间","算术年化"],[
        [f"K{k}",f"{r.estimate*1e4:.2f}",f"{r.t:.3f}",f"{r.p:.6f}",f"[{r.ci_low*1e4:.2f}, {r.ci_high*1e4:.2f}]",f"{r.annualized_alpha*100:.3f}%"]
        for k,r in p.iterrows()])
    cf=tab(["方法","折数","截距和","匹配差","差异 95% 区间"],[[r.spec,r.folds,f"{point.loc[(r.spec,r.folds),'alpha_bp']:.2f}",
        f"{r.estimate_bp:+.2f}",f"[{r.ci_low_bp:.2f}, {r.ci_high_bp:.2f}]"] for r in c.itertuples()])
    m=p.loc[5]
    repl=dict(K5=f"{m.estimate*1e4:.2f}",K5ANN=f"{m.annualized_alpha*100:.3f}",K5P=f"{m.p:.6f}",
              W=f"{cc.observed_W_alpha:.8g}",IID=iid,CHAR12=f"{cc.p_plus_one:.6f}",MAIN_TABLE=main,CF_TABLE=cf,
              B12P=f"{b.loc['centered_two_sided','corrected_p']:.6f}",B12T=f"{b.loc['studentized_two_sided','corrected_p']:.6f}",
              VOL4=f"{v.vol_ann*100:.2f}",VOL5=f"{a.vol_ann*100:.2f}",S4=f"{v.sharpe:.3f}",S5=f"{a.sharpe:.3f}",
              LEG=f"{leg.alpha_bp:+.2f}",DELTA=f"{delta.alpha_bp:+.2f}",DELTAP=f"{delta.p:.5f}",EXT=f"{dec.alpha_bp:.2f}")
    text=(d/"03_Reproduction_Toolkit/docs/paper_template.md").read_text(encoding="utf-8-sig")
    for k,val in repl.items():
        text=text.replace("{{"+k+"}}",val)
    assert "{{" not in text
    summary=f"""# IPCA 研究执行摘要

北京大学 Alpha Lab ｜ 历史研究结果及复现验收

## 主要结果
K5 主规格使用 130 个自然月。组合净 Alpha {repl['K5']} bp/月，算术年化 {repl['K5ANN']}%，HAC(4) 双侧 p={repl['K5P']}。股票层与组合层检验的估计对象不同，分别见正式论文。

## 数据和独立性
Gate D 仍为 FAIL。90507 错窗确认，严格路径及风险键排除的自然月敏感性变动有限。两种持仓删除到 90% 保持正点估计，完全删除无法识别。两折 CF-1/CF-2 的同股票损益差异区间均跨零，完整资本净交叉拟合受共享资本和对冲约束。

## 第五腿经济价值
匹配历史五腿的年化波动由 {repl['VOL4']}% 降至 {repl['VOL5']}%，超额 Sharpe 从 {repl['S4']} 到 {repl['S5']}。证据支持指定 PB 资本模型下的历史分散和风险效率。2025-12 独立历史扩展的 131 月 Alpha 为 {repl['EXT']} bp/月。

## 验收
历史结论与第三方执行边界分列。R0–R5 完成度、未解决事项、数据准备条件见最终验收报告和中文复现手册。
"""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt, font_manager
    fonts={font.name for font in font_manager.fontManager.ttflist}
    font=next((z for z in ("Microsoft YaHei","Noto Sans CJK SC","SimHei") if z in fonts),"DejaVu Sans")
    plt.rcParams.update({"font.family":font,"axes.unicode_minus":False})
    fig,ax=plt.subplots(figsize=(8,3.15),layout="constrained")
    ex=read("phase8/EXTENDED_EXCLUSION_RESULTS.csv")
    for scope,label,col in (("A_ipca","第五腿","#2d7186"),("B_p03","五腿净敞口","#b76b44")):
        sub=ex[ex.scope.eq(scope)]
        ax.plot(sub.target_pct,sub.alpha_bp,"o-",label=label,color=col,ms=4)
        ax.fill_between(sub.target_pct,sub.ci_low*1e4,sub.ci_high*1e4,color=col,alpha=.15)
    ax.axhline(0,color="#526878",lw=.6)
    ax.set(xlabel="目标删除敞口（%）",ylabel="Alpha（基点/月）",xticks=range(0,101,10),xlim=(-2,102))
    ax.text(98,9,"100% 不可识别",ha="right",fontsize=8)
    ax.spines[["top","right"]].set_visible(False)
    ax.legend(loc="upper right",frameon=False)
    fig.savefig(out/"figures/exclusion.png",dpi=165)
    plt.close(fig)
    for name,md in [("FINAL_IPCA_RESEARCH_REPORT_CN",text),("EXECUTIVE_SUMMARY_CN",summary)]:
        (out/f"{name}.md").write_text(md,encoding="utf8")
        htmlfile=out/f"{name}.html"
        htmlfile.write_text(html_document(md),encoding="utf8")
        from pdf_typeset import export
        count=export(md,out/f"{name}.pdf")
        print(name,count,"PDF pages",flush=True)

