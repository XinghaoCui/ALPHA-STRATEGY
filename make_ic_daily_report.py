# -*- coding: utf-8 -*-
"""把 results/factor_ic_daily.csv 整理成中文交付表格（HTML 可排序 + PDF 打印版）。

负责人 2026-11-15：「把每个因子的 IC RankIC ICIR 计算后整理一个表格发给我」。
本脚本只读衍生 CSV，生成：
  results/factor_ic_daily_zh.html  自包含、可按列排序、颜色编码（浏览器打开）
  results/factor_ic_daily_zh.pdf   reportlab + 微软雅黑，按来源分组（项目报告口径）

三指标定义（与既有月频 CSV 的「IC=Spearman」口径不同，本表两者分开）：
  IC    = Pearson 线性相关（对异常值敏感）
  RankIC= Spearman 秩相关（抗异常值，项目既有「IC」列即此）
  ICIR  = mean(RankIC 序列)/std(RankIC 序列)（信息比，越高越稳）
用法：py make_ic_daily_report.py
"""
from __future__ import annotations

import html
from pathlib import Path

import numpy as np
import pandas as pd

from labels_zh import ROW_ZH

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
CSV = RESULTS / "factor_ic_daily.csv"

# batch-3 中文名（labels_zh.ROW_ZH 未收录的补充）
B3_ZH = {
    "net_equity_iss": "净股权融资", "f_score": "皮氏F分数", "idio_vol": "特质波动",
    "max_ret": "MAX效应", "amihud": "Amihud非流动性", "high52w": "52周高",
    "bab": "BAB(做空贝塔)", "realized_skew": "已实现偏度", "low_vol": "低波动",
    "qmj_safety": "QMJ安全性", "wq_alpha101": "WQ公式alpha101",
    "wq_alpha12": "WQ公式alpha12", "range_vol": "范围波动",
    "asset_growth": "资产增长", "capital_inv": "资本投资",
}
ZH = {**ROW_ZH, **B3_ZH}

# 来源分组顺序（与引擎 SRC 一致）
SRC_ORDER = ["T0 量价", "基本面(characteristics)", "batch-1 alpha", "batch-2 alpha",
             "A 学术论文", "B 机构研报", "C 量化赛事", "D Kaggle+因子库", "behavioral 隔夜"]


def zh_name(k: str) -> str:
    return ZH.get(k, k)


def load(path: Path = CSV) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["中文名"] = df["factor"].map(zh_name)
    df["方向"] = df["expect_sign"].map(
        lambda s: "" if pd.isna(s) else ("做多(＋)" if s > 0 else "做空(－)"))
    # 来源排序键
    df["_src"] = pd.Categorical(df["source"], categories=SRC_ORDER, ordered=True)
    return df


# ----------------------------------------------------------------------
# HTML（自包含、可排序、颜色编码）
# ----------------------------------------------------------------------
def build_html(df: pd.DataFrame) -> str:
    d = df.sort_values(["_src", "factor"]).reset_index(drop=True)
    n = len(d)
    # 排行榜
    by_icir = d.reindex(d["ICIR"].abs().sort_values(ascending=False).index).head(12)
    by_rank = d.reindex(d["RankIC"].abs().sort_values(ascending=False).index).head(12)
    # Pearson vs Spearman 分歧最大的（符号翻转或差距大）
    d["div"] = (d["IC"] - d["RankIC"]).abs()
    diverge = d.sort_values("div", ascending=False).head(8)

    def rows_html(sub):
        out = []
        for _, r in sub.iterrows():
            ic_c = "pos" if r["IC"] > 0 else "neg"
            rk_c = "pos" if r["RankIC"] > 0 else "neg"
            ir_c = "pos" if r["ICIR"] > 0 else "neg"
            out.append(
                f"<tr><td class='name'>{html.escape(r['中文名'])}"
                f"<span class='en'>{html.escape(r['factor'])}</span></td>"
                f"<td>{r['freq']}</td><td class='src'>{html.escape(r['source'])}</td>"
                f"<td class='num'>{int(r['n_days'])}</td>"
                f"<td class='num {ic_c}'>{r['IC']:+.4f}</td>"
                f"<td class='num {rk_c}'>{r['RankIC']:+.4f}</td>"
                f"<td class='num {ir_c}'>{r['ICIR']:+.3f}</td>"
                f"<td class='num'>{r['ICIR_pearson']:+.3f}</td>"
                f"<td class='num'>{r.get('IC_t_NW', r['IC_t']):+.2f}</td>"
                f"<td class='num'>{r.get('RankIC_t_NW', r['RankIC_t']):+.2f}</td>"
                f"<td>{r['方向']}</td></tr>")
        return "\n".join(out)

    def mini(sub, col, fmt):
        return "".join(
            f"<tr><td class='name'>{html.escape(r['中文名'])}</td>"
            f"<td class='num'>{fmt(r[col])}</td></tr>" for _, r in sub.iterrows())

    f4 = lambda x: f"{x:+.4f}"
    f3 = lambda x: f"{x:+.3f}"
    return f"""<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>全因子日频 IC / RankIC / ICIR 表</title>
<style>
:root{{--navy:#16324f;--accent:#1967d2;--gray:#5f6368;--line:#d7dbe0;--good:#137333;--bad:#c5221f;--light:#f1f3f4}}
*{{box-sizing:border-box}}
body{{font-family:"Microsoft YaHei","Segoe UI",sans-serif;margin:0;color:#1c1e21;background:#fafbfc;line-height:1.5}}
.wrap{{max-width:1180px;margin:0 auto;padding:28px 20px 60px}}
h1{{color:var(--navy);font-size:26px;margin:0 0 4px}}
.sub{{color:var(--gray);font-size:13px;margin-bottom:18px}}
h2{{color:var(--navy);font-size:18px;border-left:4px solid var(--accent);padding-left:10px;margin:30px 0 10px}}
.box{{background:#fff;border:1px solid var(--line);border-radius:8px;padding:16px 18px;margin:12px 0}}
.box p{{margin:6px 0;font-size:13.5px}}
.defs{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:12px 0}}
.def{{background:#fff;border:1px solid var(--line);border-radius:8px;padding:12px 14px}}
.def b{{color:var(--accent);font-size:15px}}
.def span{{display:block;color:var(--gray);font-size:12.5px;margin-top:4px}}
table{{border-collapse:collapse;width:100%;background:#fff;font-size:13px}}
th,td{{border:1px solid var(--line);padding:6px 9px;text-align:left}}
th{{background:var(--navy);color:#fff;cursor:pointer;position:sticky;top:0;white-space:nowrap;font-weight:600}}
th:hover{{background:var(--accent)}}
tr:nth-child(even) td{{background:var(--light)}}
td.num{{text-align:right;font-variant-numeric:tabular-nums;font-family:"Consolas",monospace}}
td.name{{font-weight:600}}
.en{{display:block;color:var(--gray);font-weight:400;font-size:11px}}
.src{{color:var(--gray);font-size:12px}}
.pos{{color:var(--good)}} .neg{{color:var(--bad)}}
.grid2{{display:grid;grid-template-columns:1fr 1fr;gap:16px}}
.mini td,.mini th{{font-size:12.5px;padding:4px 8px}}
.note{{color:var(--gray);font-size:12px;margin-top:8px}}
.scroll{{overflow-x:auto;border:1px solid var(--line);border-radius:8px}}
.tag{{display:inline-block;background:var(--light);border-radius:4px;padding:1px 7px;font-size:11px;color:var(--gray);margin-left:6px}}
</style></head><body><div class="wrap">
<h1>全因子日频 IC / RankIC / ICIR 汇总表</h1>
<div class="sub">CRSP 美股 2000–2025 · top3000 股票池 · <b>日频</b>（信号 t 收盘 → 次日收益 t+1）· {n} 个唯一因子 · 生成于 {pd.Timestamp.now():%Y-%m-%d} · 严格无前视</div>

<div class="defs">
<div class="def"><b>IC（Pearson）</b><span>信号与次日收益的<b>线性</b>截面相关。对异常值敏感（如 amihud 被极值主导）。</span></div>
<div class="def"><b>RankIC（Spearman）</b><span>信号与次日收益的<b>秩</b>相关。抗异常值，项目既有月频「IC」列即此口径。</span></div>
<div class="def"><b>ICIR</b><span>mean(RankIC 序列)/std(RankIC 序列)，信息比。绝对值越大＝预测力越稳定。</span></div>
</div>

<div class="box">
<p><b>口径与方法</b>（与既有月频流水线的三点区别）：</p>
<p>① <b>三指标齐全</b>：既有 CSV 的「IC」其实只是 Spearman，从未算 Pearson；本表两者分开重算。</p>
<p>② <b>日频</b>：前向收益 fwd[t]=tot_ret[t+1]（含退市），每个交易日做一次截面相关；ICIR 基于日频 RankIC 序列。月频 IC 累积约 21 天收益，故慢信号（动量/价值）的日频 IC 天然远小于月频——这是<b>期限效应</b>，非信号失效。</p>
<p>③ <b>统一 top3000</b>：滞后市值 mvel1 逐日排名、价≥$5、exchcd∈{{1,2,3}}。价量因子逐日更新；基本面因子月频 PIT（年报+6mo/季报+4mo）后 forward-fill 到日频（用 ≤t 的最近月末值，无前视）。</p>
<p class="note">已去重：ag=asset_growth、capx_at=capital_inv、mom=raw_momentum、rev=short_term_reversal；周频 behavioral 与日频同源合并；comomentum 为市场级择时（非横截面）剔除。方向列＝经济先验（仅 batch-3 有），非用实现 IC 挑向。</p>
</div>

<h2>排行榜</h2>
<div class="grid2">
<div class="box"><b>按 |ICIR| 排序（预测稳定性 Top 12）</b>
<table class="mini"><tr><th>因子</th><th>ICIR</th></tr>{mini(by_icir,'ICIR',f3)}</table></div>
<div class="box"><b>按 |RankIC| 排序（日频预测力 Top 12）</b>
<table class="mini"><tr><th>因子</th><th>RankIC</th></tr>{mini(by_rank,'RankIC',f4)}</table></div>
</div>
<div class="box"><b>Pearson 与 Spearman 分歧最大（异常值敏感 Top 8）</b>
<table class="mini"><tr><th>因子</th><th>IC(Pearson)</th><th>RankIC(Spearman)</th></tr>
{''.join(f"<tr><td class='name'>{html.escape(r['中文名'])}</td><td class='num'>{r['IC']:+.4f}</td><td class='num'>{r['RankIC']:+.4f}</td></tr>" for _,r in diverge.iterrows())}
</table>
<p class="note">分歧大＝信号分布偏斜/有极值（amihud、rd_q 等），Pearson 被少数极值主导甚至变号，RankIC 更稳健。这正是同时算两个指标的价值。</p></div>

<h2>全因子明细（点击表头排序）</h2>
<div class="scroll"><table id="main">
<thead><tr>
<th>因子</th><th>频率</th><th>来源</th><th>有效天数</th><th>IC(Pearson)</th><th>RankIC(Spearman)</th>
<th>ICIR(Rank)</th><th>ICIR(Pear)</th><th>IC t(NW)</th><th>RankIC t(NW)</th><th>方向</th>
</tr></thead>
<tbody>
{rows_html(d)}
</tbody></table></div>
<p class="note">频率 D=逐日更新价量；M=月频 PIT/月频价量（ffill 到日频）。ICIR(Rank) 为项目主口径；ICIR(Pear) 附供对照。
t 值＝Newey-West HAC（Bartlett 核，M类 lags=21 / D类 lags=5；审计 P1-G：日频 IC 强自相关，M类月内 ffill≈MA(21)，
naive iid t=mean/std×√n 高估有效样本约√21≈4.6×，仅作对照保留于 CSV，显著性以 NW-t 为准）。</p>

<script>
document.querySelectorAll('#main th').forEach((th,i)=>{{
  let asc=true;
  th.addEventListener('click',()=>{{
    const tb=document.querySelector('#main tbody');
    const rows=[...tb.rows];
    rows.sort((a,b)=>{{
      let x=a.cells[i].innerText,y=b.cells[i].innerText;
      let nx=parseFloat(x),ny=parseFloat(y);
      if(!isNaN(nx)&&!isNaN(ny))return asc?nx-ny:ny-nx;
      return asc?x.localeCompare(y,'zh'):y.localeCompare(x,'zh');
    }});
    asc=!asc; rows.forEach(r=>tb.appendChild(r));
  }});
}});
</script>
</div></body></html>"""


# ----------------------------------------------------------------------
# PDF（reportlab + 微软雅黑，按来源分组）
# ----------------------------------------------------------------------
def build_pdf(df: pd.DataFrame, out: Path = RESULTS / "factor_ic_daily_zh.pdf") -> None:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT, TA_RIGHT, TA_CENTER
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import (HRFlowable, PageBreak, Paragraph,
                                    SimpleDocTemplate, Spacer, Table, TableStyle)

    try:
        pdfmetrics.registerFont(TTFont("YaHei", "C:/Windows/Fonts/msyh.ttc", subfontIndex=0))
        pdfmetrics.registerFont(TTFont("YaHei-Bold", "C:/Windows/Fonts/msyhbd.ttc", subfontIndex=0))
    except Exception:
        pdfmetrics.registerFont(TTFont("YaHei", "C:/Windows/Fonts/simhei.ttf"))
        pdfmetrics.registerFont(TTFont("YaHei-Bold", "C:/Windows/Fonts/simhei.ttf"))
    pdfmetrics.registerFontFamily("YaHei", normal="YaHei", bold="YaHei-Bold",
                                  italic="YaHei", boldItalic="YaHei-Bold")
    NAVY = colors.HexColor("#16324f"); ACCENT = colors.HexColor("#1967d2")
    GRAY = colors.HexColor("#5f6368"); LIGHT = colors.HexColor("#f1f3f4")
    LINE = colors.HexColor("#d7dbe0"); GOOD = colors.HexColor("#137333"); BAD = colors.HexColor("#c5221f")
    PAGE_W, PAGE_H = landscape(A4)
    ML = MR = 36; MT = MB = 40; CW = PAGE_W - ML - MR
    ss = getSampleStyleSheet()

    def st(name, **kw):
        base = dict(fontName="YaHei", wordWrap="CJK", textColor=colors.HexColor("#1c1e21"))
        base.update(kw); return ParagraphStyle(name, **base)
    S = {"title": st("title", fontName="YaHei-Bold", fontSize=20, leading=25, textColor=NAVY, spaceAfter=3),
         "sub": st("sub", fontSize=10, leading=14, textColor=GRAY, spaceAfter=2),
         "h1": st("h1", fontName="YaHei-Bold", fontSize=13, leading=17, textColor=NAVY, spaceBefore=10, spaceAfter=4),
         "h2": st("h2", fontName="YaHei-Bold", fontSize=10.5, leading=14, textColor=ACCENT, spaceBefore=7, spaceAfter=3),
         "body": st("body", fontSize=9, leading=14, spaceAfter=4),
         "small": st("small", fontSize=7.8, leading=11, textColor=GRAY, spaceAfter=3),
         "cell": st("cell", fontSize=8, leading=10.5),
         "cellc": st("cellc", fontSize=8, leading=10.5, alignment=TA_CENTER),
         "head": st("head", fontName="YaHei-Bold", fontSize=8, leading=10.5, textColor=colors.white, alignment=TA_CENTER)}

    def P(t, s="body"): return Paragraph(t, S[s])

    def table(headers, rows, widths, aligns=None, fs=8, colorcols=None):
        aligns = aligns or ([TA_LEFT] + [TA_RIGHT] * (len(headers) - 1))
        data = [[Paragraph(h, S["head"]) for h in headers]]
        for r in rows:
            cells = []
            for j, v in enumerate(r):
                sty = ParagraphStyle(f"c{j}", parent=S["cell"], alignment=aligns[j], fontSize=fs)
                if colorcols and j in colorcols:
                    txt = str(v)
                    col = GOOD if txt.startswith("+") else (BAD if txt.startswith("-") else colors.HexColor("#1c1e21"))
                    sty = ParagraphStyle(f"c{j}", parent=sty, textColor=col)
                cells.append(Paragraph(str(v), sty))
            data.append(cells)
        t = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), NAVY), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ("GRID", (0, 1), (-1, -1), 0.4, LINE),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT])]))
        return t

    def footer(cv, doc):
        cv.saveState(); cv.setStrokeColor(LINE); cv.setLineWidth(0.5)
        cv.line(ML, MB - 10, PAGE_W - MR, MB - 10)
        cv.setFont("YaHei", 7.5); cv.setFillColor(GRAY)
        cv.drawString(ML, MB - 21, "ALPHA STRATEGY · 全因子日频 IC 表 · 仅供研究参考，不构成投资建议")
        cv.drawRightString(PAGE_W - MR, MB - 21, f"第 {doc.page} 页")
        cv.restoreState()

    d = df.sort_values(["_src", "factor"]).reset_index(drop=True)
    story = [Spacer(1, 4), P("全因子日频 IC / RankIC / ICIR 汇总表", "title"),
             P(f"CRSP 美股 2000–2025 · top3000 · 日频（信号 t 收盘→次日收益 t+1）· {len(d)} 个唯一因子 · 生成于 {pd.Timestamp.now():%Y-%m-%d} · 严格无前视", "sub"),
             HRFlowable(width="100%", thickness=0.8, color=LINE, spaceBefore=3, spaceAfter=6)]

    story.append(P("口径与三指标定义", "h1"))
    story.append(P("<b>IC（Pearson）</b>＝信号与次日收益的线性截面相关（对异常值敏感）；<b>RankIC（Spearman）</b>＝秩相关"
                   "（抗异常值，项目既有月频「IC」列即此）；<b>ICIR</b>＝mean(RankIC 序列)/std(RankIC 序列)（信息比，越高越稳）。", "body"))
    story.append(P("与既有月频流水线三点区别：① 三指标齐全（既有 CSV 的「IC」只是 Spearman，从未算 Pearson，本表两者分开重算）；"
                   "② 日频 fwd[t]=tot_ret[t+1]（含退市），逐日截面相关，ICIR 基于日频序列；③ 统一 top3000（滞后市值逐日排名、价≥$5）。"
                   "价量因子逐日更新；基本面月频 PIT（年报+6mo/季报+4mo）后 ffill 到日频（用 ≤t 最近月末值，无前视）。", "body"))
    story.append(P("<b>期限效应</b>：月频 IC 累积约 21 天收益，故慢信号（动量/价值/盈利）的日频 IC 天然远小于月频——非信号失效，是 1 天 vs 1 月的期限差。"
                   "已去重 ag=asset_growth、capx_at=capital_inv、mom=raw_momentum、rev=short_term_reversal；周频 behavioral 合并；comomentum（市场级择时）剔除。", "small"))

    # 排行榜
    by_icir = d.reindex(d["ICIR"].abs().sort_values(ascending=False).index).head(10)
    by_rank = d.reindex(d["RankIC"].abs().sort_values(ascending=False).index).head(10)
    story.append(P("排行榜（左：预测稳定性 |ICIR| Top10；右：日频预测力 |RankIC| Top10）", "h2"))
    lb = [[zh_name(r["factor"]), f'{r["ICIR"]:+.3f}', f'{r["RankIC"]:+.4f}'] for _, r in by_icir.iterrows()]
    rb = [[zh_name(r["factor"]), f'{r["RankIC"]:+.4f}', f'{r["ICIR"]:+.3f}'] for _, r in by_rank.iterrows()]
    half = (CW - 16) / 2
    t1 = table(["因子", "ICIR", "RankIC"], lb, [half * 0.5, half * 0.25, half * 0.25],
               aligns=[TA_LEFT, TA_RIGHT, TA_RIGHT], colorcols={1, 2})
    t2 = table(["因子", "RankIC", "ICIR"], rb, [half * 0.5, half * 0.25, half * 0.25],
               aligns=[TA_LEFT, TA_RIGHT, TA_RIGHT], colorcols={1, 2})
    story.append(Table([[t1, "", t2]], colWidths=[half, 16, half], hAlign="LEFT"))
    story.append(PageBreak())

    # 全表按来源分组
    story.append(P("全因子明细（按来源分组）", "h1"))
    headers = ["因子", "频率", "有效天数", "IC(Pearson)", "RankIC(Spearman)", "ICIR(Rank)", "ICIR(Pear)", "IC t(NW)", "RankIC t(NW)", "方向"]
    widths = [150, 34, 52, 78, 92, 66, 66, 50, 56, CW - 644]
    aligns = [TA_LEFT, TA_CENTER, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_CENTER]
    for src in SRC_ORDER:
        sub = d[d["source"] == src]
        if sub.empty:
            continue
        story.append(P(f"{src}（{len(sub)} 个）", "h2"))
        rows = [[f'{zh_name(r["factor"])} <font size=7 color="#5f6368">{r["factor"]}</font>',
                 r["freq"], str(int(r["n_days"])), f'{r["IC"]:+.4f}', f'{r["RankIC"]:+.4f}',
                 f'{r["ICIR"]:+.3f}', f'{r["ICIR_pearson"]:+.3f}', f'{r.get("IC_t_NW", r["IC_t"]):+.1f}',
                 f'{r.get("RankIC_t_NW", r["RankIC_t"]):+.1f}', r["方向"]] for _, r in sub.iterrows()]
        story.append(table(headers, rows, widths, aligns=aligns, fs=7.8, colorcols={3, 4, 5, 6}))
        story.append(Spacer(1, 4))
    story.append(Spacer(1, 6))
    story.append(P("频率 D=逐日更新价量；M=月频 PIT/月频价量（ffill 到日频）。ICIR(Rank) 为项目主口径，ICIR(Pear) 附供对照。"
                   "t 值＝Newey-West HAC（M类lags=21/D类lags=5；naive iid t 高估显著性，仅CSV对照）。方向＝经济先验（仅 batch-3）。"
                   "完整数值见 results/factor_ic_daily.csv；可排序交互版见 factor_ic_daily_zh.html。", "small"))

    doc = SimpleDocTemplate(str(out), pagesize=landscape(A4), leftMargin=ML, rightMargin=MR,
                            topMargin=MT, bottomMargin=MB, title="全因子日频 IC 表", author="ALPHA STRATEGY")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(f"已生成 {out}（{out.stat().st_size/1024:.0f} KB）")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="factor_ic_daily.csv")
    ap.add_argument("--tag", default="factor_ic_daily_zh", help="输出文件名（不含扩展名）")
    args = ap.parse_args()
    df = load(RESULTS / args.csv)
    html_path = RESULTS / f"{args.tag}.html"
    html_path.write_text(build_html(df), encoding="utf-8")
    print(f"已生成 {html_path}（{html_path.stat().st_size/1024:.0f} KB）")
    build_pdf(df, RESULTS / f"{args.tag}.pdf")
    print(f"\n共 {len(df)} 因子。|ICIR| Top5:")
    top = df.reindex(df["ICIR"].abs().sort_values(ascending=False).index).head(5)
    for _, r in top.iterrows():
        print(f"  {zh_name(r['factor']):16s} ICIR={r['ICIR']:+.3f} RankIC={r['RankIC']:+.4f}")


if __name__ == "__main__":
    main()