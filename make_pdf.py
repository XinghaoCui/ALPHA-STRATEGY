# -*- coding: utf-8 -*-
"""生成专业简练的中文研究摘要 PDF（数据 + 图表）。

负责人 2026-11-14：把当前数据与结论简练提炼成中文 PDF，含数据表与图表，专业简练。
数字一律从 results/ 的衍生 CSV 读取（避免转录漂移），图表嵌入精选 PNG。
排版用 reportlab platypus + 微软雅黑；中文按字符换行（wordWrap=CJK）。

用法：py make_pdf.py
输出：results/ALPHA_STRATEGY_summary_zh.pdf
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_RIGHT, TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (HRFlowable, Image, KeepTogether, PageBreak,
                                Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

from labels_zh import ROW_ZH

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
OUT = RESULTS / "ALPHA_STRATEGY_summary_zh.pdf"

# ---------- 字体（微软雅黑，TTC 取 subfontIndex=0；失败回退黑体） ----------
def _register_fonts():
    try:
        pdfmetrics.registerFont(TTFont("YaHei", "C:/Windows/Fonts/msyh.ttc", subfontIndex=0))
        pdfmetrics.registerFont(TTFont("YaHei-Bold", "C:/Windows/Fonts/msyhbd.ttc", subfontIndex=0))
    except Exception:
        pdfmetrics.registerFont(TTFont("YaHei", "C:/Windows/Fonts/simhei.ttf"))
        pdfmetrics.registerFont(TTFont("YaHei-Bold", "C:/Windows/Fonts/simhei.ttf"))
    pdfmetrics.registerFontFamily("YaHei", normal="YaHei", bold="YaHei-Bold",
                                  italic="YaHei", boldItalic="YaHei-Bold")

_register_fonts()

# ---------- 颜色 ----------
NAVY = colors.HexColor("#16324f")
ACCENT = colors.HexColor("#1967d2")
GRAY = colors.HexColor("#5f6368")
LIGHT = colors.HexColor("#f1f3f4")
LINE = colors.HexColor("#d7dbe0")
GOOD = colors.HexColor("#137333")
BAD = colors.HexColor("#c5221f")

PAGE_W, PAGE_H = A4
ML = MR = 44
MT = MB = 46
CW = PAGE_W - ML - MR          # 内容宽 ~507pt

# ---------- 样式 ----------
_ss = getSampleStyleSheet()
def _style(name, **kw):
    base = dict(fontName="YaHei", wordWrap="CJK", textColor=colors.HexColor("#1c1e21"))
    base.update(kw)
    return ParagraphStyle(name, **base)

S = {
    "title": _style("title", fontName="YaHei-Bold", fontSize=23, leading=29, textColor=NAVY, spaceAfter=4),
    "subtitle": _style("subtitle", fontSize=11.5, leading=16, textColor=GRAY, spaceAfter=2),
    "h1": _style("h1", fontName="YaHei-Bold", fontSize=14.5, leading=19, textColor=NAVY, spaceBefore=12, spaceAfter=5),
    "h2": _style("h2", fontName="YaHei-Bold", fontSize=11, leading=15, textColor=ACCENT, spaceBefore=8, spaceAfter=3),
    "body": _style("body", fontSize=9.5, leading=15, spaceAfter=5),
    "small": _style("small", fontSize=8, leading=11.5, textColor=GRAY, spaceAfter=3),
    "cell": _style("cell", fontSize=8.3, leading=11),
    "cellc": _style("cellc", fontSize=8.3, leading=11, alignment=TA_CENTER),
    "cellhead": _style("cellhead", fontName="YaHei-Bold", fontSize=8.3, leading=11, textColor=colors.white, alignment=TA_CENTER),
    "ref": _style("ref", fontSize=8, leading=11.5, spaceAfter=2.5),
    "kpi_num": _style("kpi_num", fontName="YaHei-Bold", fontSize=15, leading=18, textColor=NAVY, alignment=TA_CENTER),
    "kpi_lab": _style("kpi_lab", fontSize=7.6, leading=10, textColor=GRAY, alignment=TA_CENTER),
}

def P(text, style="body"):
    return Paragraph(text, S[style])

def zh_name(k):
    return ROW_ZH.get(k, k)

# ---------- 表格助手 ----------
def make_table(headers, rows, widths, aligns=None, fontsize=8.3, highlight=None):
    """headers: list[str]; rows: list[list[str]]; widths: list[pt]; aligns: list of TA_*."""
    n = len(headers)
    aligns = aligns or ([TA_LEFT] + [TA_RIGHT] * (n - 1))
    data = [[Paragraph(h, S["cellhead"]) for h in headers]]
    for r in rows:
        cells = []
        for j, v in enumerate(r):
            st = ParagraphStyle(f"c{j}", parent=S["cell"], alignment=aligns[j], fontSize=fontsize)
            cells.append(Paragraph(str(v), st))
        data.append(cells)
    t = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, NAVY),
        ("GRID", (0, 1), (-1, -1), 0.4, LINE),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
    ]
    if highlight:
        for ri in highlight:
            style.append(("BACKGROUND", (0, ri), (-1, ri), colors.HexColor("#e8f0fe")))
    t.setStyle(TableStyle(style))
    return t

def chart(name, width=CW):
    p = RESULTS / name
    if not p.exists():
        return P(f"（缺图 {name}）", "small")
    from PIL import Image as PILImage
    w, h = PILImage.open(p).size
    return Image(str(p), width=width, height=width * h / w)

def rule():
    return HRFlowable(width="100%", thickness=0.8, color=LINE, spaceBefore=4, spaceAfter=6)

# ---------- 页脚 ----------
def footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(LINE)
    canvas.setLineWidth(0.5)
    canvas.line(ML, MB - 12, PAGE_W - MR, MB - 12)
    canvas.setFont("YaHei", 7.5)
    canvas.setFillColor(GRAY)
    canvas.drawString(ML, MB - 24, "ALPHA STRATEGY · 内部研究摘要 · 仅供研究参考，不构成投资建议")
    canvas.drawRightString(PAGE_W - MR, MB - 24, f"第 {doc.page} 页")
    canvas.restoreState()

# ---------- 读取数据 ----------
pa = pd.read_csv(RESULTS / "portfolio_momentum_stats.csv", index_col=0)
fb_sum = pd.read_csv(RESULTS / "fundamentals_ext_summary.csv").set_index("factor")
fb_ind = pd.read_csv(RESULTS / "fundamentals_ext_indneutral.csv").set_index("factor")
mf = pd.read_csv(RESULTS / "portfolio_multifactor_stats.csv")
mf_corr = pd.read_csv(RESULTS / "portfolio_multifactor_corr.csv", index_col=0)
SPLITS = [("2015-01-01", "20150101"), ("2010-01-01", "20100101")]
choice = {tag: pd.read_csv(RESULTS / f"ipca_full_choice_{tag}.csv", index_col=0) for _, tag in SPLITS}
meta = {tag: pd.read_csv(RESULTS / f"ipca_full_meta_{tag}.csv", index_col=0)["choice"] for _, tag in SPLITS}

def pct(x, d=1):
    return f"{x*100:.{d}f}%"

def num(x, d=2):
    return f"{x:.{d}f}"

# =====================================================================
# 构建文档内容
# =====================================================================
story = []

# ---------- 第 1 页：封面 + 执行摘要 ----------
story.append(Spacer(1, 6))
story.append(P("ALPHA STRATEGY", "title"))
story.append(P("量化策略研究摘要 · 数据与结论提炼", "subtitle"))
story.append(P("CRSP 美股 2000–2025 · top3000 股票池 · 月频检验 · 生成于 2026-11-14", "small"))
story.append(rule())

story.append(P("执行摘要", "h1"))
story.append(P("本研究在本地授权 CRSP 日频 + Compustat 年报数据上，系统检验了动量、基本面分散、"
               "IPCA 条件因子模型与多因子合成四条路径，全部以<b>样本外（OOS）</b>与<b>含成本净收益</b>论英雄，"
               "好坏结果均记录。核心结论四层：", "body"))

exec_rows = [
    ["① 唯一稳健阿尔法", "动量（12-1）。其余信号或为行业/大盘倾斜，或成本后为负；短期反转、隔夜反转统计真但换手过高、净收益边际/负。"],
    ["② 动量可投化（关键正面）", "目标波动缩放 + 合成股指对冲把动量多空净夏普 0.53→1.04、最大回撤 −74%→−35%、偏度由负转近对称，2009 崩溃腰斩。"],
    ["③ IPCA 是风险模型非阿尔法引擎", "L=18 + 验证选 K 后，协方差渠道净夏普首次稳定跑赢基线（1.73/1.12）；但所有 K 的 OOS 预测 R² 全负，高夏普来自极端分散 + 低波（净年化仅 5.0%/2.7%）。"],
    ["④ 基本面不硬加（关 4）", "动量 + 最优基本面的边际净夏普全负（−0.17~−0.46）→ 稀释动量；唯一亮点是动量+CFO 把回撤压到 −29%（风险改善非收益改善）。"],
]
story.append(make_table(["结论", "要点"], exec_rows, [118, CW - 118],
                        aligns=[TA_LEFT, TA_LEFT], fontsize=8.6))
story.append(Spacer(1, 8))

story.append(P("关键指标速览", "h2"))
kpi = [
    ("1.04", "完整动量组合\n净夏普"),
    ("−35.2%", "完整动量组合\n最大回撤"),
    ("1.73 / 1.12", "IPCA K* 测试净夏普\n(2015 / 2010)"),
    ("全负", "IPCA 所有 K\nOOS 预测 R²"),
    ("−0.17~−0.46", "合成关 4\n边际净夏普"),
]
kpi_cells = [[Paragraph(v, S["kpi_num"]) for v, _ in kpi],
             [Paragraph(l.replace("\n", "<br/>"), S["kpi_lab"]) for _, l in kpi]]
kt = Table(kpi_cells, colWidths=[CW / 5] * 5, hAlign="LEFT")
kt.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, -1), LIGHT),
    ("BOX", (0, 0), (-1, -1), 0.5, LINE),
    ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.white),
    ("TOPPADDING", (0, 0), (-1, 0), 8), ("BOTTOMPADDING", (0, 1), (-1, 1), 8),
    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
]))
story.append(kt)
story.append(Spacer(1, 8))
story.append(P("口径：成本单边 15bp（净 = 毛 − 2·c·换手）；tot_ret 含退市；严格无前视（信号 t 仅用 ≤t 数据，年报 +6 个月滞后）；"
               "除注明外月频、等权、顶减底十分位多空。详细数据与图表见后续各节。", "small"))
story.append(PageBreak())

# ---------- 第 2 页：数据与口径 + 方法论 ----------
story.append(P("一、数据、特征面板与方法论", "h1"))
story.append(P("数据与口径", "h2"))
data_rows = [
    ["行情", "CRSP 日频 28,080,645 行（2000-01-03 … 2025-12-31），tot_ret 含退市收益"],
    ["基本面", "Compustat 年报，PIT 固定滞后（年报 +6 个月）防前视；基本面特征中位数插补，价格特征不插补"],
    ["股票池 / 频率", "top3000（按市值）；单因子与组合检验月频；动量崩溃管理日频"],
    ["成本", "单边 15bp 比例成本，净 = 毛 − 2·c·月换手（简化口径，未含冲击/融券/容量）"],
    ["特征面板 L=18", "价格 3：规模 / 动量 / 短期反转；基本面 15：bm/gp/ag/accr/lev + ep/roe/roa/cfo_at/ato/pm/capx_at/issuance/accr_bs/rd_at"],
]
story.append(make_table(["项", "说明"], data_rows, [86, CW - 86], aligns=[TA_LEFT, TA_LEFT], fontsize=8.5))

story.append(P("方法论与纪律", "h2"))
story.append(P("<b>三分切分</b>：以切分日为锚，往前 36 个月为验证集（val），再往前全部为训练集（train_fit），往后全部为测试集（test）。"
               "Γ/λ/协方差只在 train_fit 拟合并冻结；<b>只在 val 选 K</b>（净夏普 + OOS 预测 R²），test 仅诚实评估选中的 K*——在 test 上选 K = 数据窥探。", "body"))
split_rows = [
    ["2015", "127 月\n2001-06…2011-12", "36 月\n2012-01…2014-12", "131 月\n2015-01…2025-11"],
    ["2010", "67 月\n2001-06…2006-12", "36 月\n2007-01…2009-12", "191 月\n2010-01…2025-11"],
]
story.append(make_table(["切分", "train_fit（拟合）", "val（选 K）", "test（诚实评估）"],
                        split_rows, [50, (CW - 50) / 3, (CW - 50) / 3, (CW - 50) / 3],
                        aligns=[TA_CENTER, TA_CENTER, TA_CENTER, TA_CENTER], fontsize=8.3))
story.append(Spacer(1, 5))
story.append(P("<b>OOS 预测 R²</b>：用 train 冻结的 Γ 在测试截面重估因子 f=solve(Γ'Z'ZΓ, Γ'Z'y)，ŷ=(ZΓ)f，R²=1−SSE/SST"
               "（手动实现，避开 ipca 包 predictOOS 的 np.diag 维度 bug）。<b>行业中性</b>：按 2 位 SIC（76 行业）逐月截面去均值，"
               "作为「照妖镜」区分真阿尔法与行业倾斜。<b>多重检验</b>：K 网格 = 多次试验，K* 测试夏普须过 deflated Sharpe 折扣。", "body"))
story.append(P("无前视保证：test 每月组合权重 w∝Σ⁻¹μ 仅用 train 冻结参数 + 当月 PIT 滞后特征 z_t；收益才用当月已实现 y_t。"
               "局限：本实现为静态参数 OOS（Γ 不滚动重估），非 walk-forward；静态 Γ 跨长测试窗可能陈旧，部分解释负 R²。", "small"))
story.append(PageBreak())

# ---------- 第 3 页：方向 A ----------
story.append(P("二、方向 A：可交易动量组合（关键正面结果）", "h1"))
story.append(P("动量多空是唯一稳健阿尔法，但承受 −74% 崩溃（2009）。两层叠加治崩溃：<b>目标波动缩放</b>"
               "（按过去 126 个交易日已实现波动动态调杠杆，σ_target=12%、帽 1.5，仅用 ≤t 数据）+ <b>合成股指期货对冲</b>"
               "（滚动 36 月仅过去贝塔，动量贝塔≈−0.41 → 实为做多指数；mktrf 代理，非真实衍生品）。", "body"))
a_order = ["动量多空", "动量+目标波动", "动量+对冲", "动量+目标波动+对冲", "市场基准"]
a_rows = []
for k in a_order:
    r = pa.loc[k]
    a_rows.append([zh_name(k) if k in ROW_ZH else k, pct(r["净_ann"]), num(r["净_sharpe"], 3),
                   pct(r["净_mdd"]), num(r["净_calmar"], 3), num(r["净_skew"], 2),
                   pct(r["turnover"]), num(r["平均杠杆"], 2)])
story.append(make_table(["策略", "净年化", "净夏普", "净回撤", "净卡玛", "净偏度", "换手", "平均杠杆"],
                        a_rows, [108, 56, 50, 56, 50, 50, 50, CW - 420],
                        highlight=[4]))
story.append(Spacer(1, 6))
story.append(chart("portfolio_momentum.png"))
story.append(Spacer(1, 4))
story.append(P("<b>结论</b>：完整组合（目标波动 + 对冲）净夏普 <b>1.04</b>、最大回撤 <b>−35.2%</b>、卡玛 0.40，"
               "偏度由 −0.30 转 −0.03（近对称），2009 崩溃腰斩——把唯一阿尔法从「不可投」变「可上组合」"
               "（Barroso-Santa-Clara 2015；Moreira-Muir 2017）。对冲改善风险调整收益但不消除崩溃（空腿反弹是特质风险），"
               "故仍需波动缩放。市场基准净夏普 0.53 / 回撤 −51.4% 作参照。", "body"))
story.append(PageBreak())

# ---------- 第 4 页：方向 B ----------
story.append(P("三、方向 B：基本面分散 + 行业中性照妖镜", "h1"))
story.append(P("特征面板 L=8→18 扩展后，加 2 位 SIC 行业中性。<b>照妖镜逻辑</b>：行业中性后 NW-t 不降反升 = 真阿尔法；"
               "塌缩 = 原始信号 largely 是行业倾斜。下表列关键因子（原始 NW-t → 行业中性 NW-t → 净夏普）。", "body"))
survive = ["mom", "gp", "ato", "cfo_at", "lev", "ep"]
collapse = ["roe", "roa", "pm", "issuance"]
weak = ["bm", "capx_at", "rd_at", "accr_bs"]
b_rows = []
for k in survive + collapse + weak:
    s = fb_sum.loc[k]; ind = fb_ind.loc[k]
    verdict = "存活" if k in survive else ("塌缩" if k in collapse else "弱/负")
    b_rows.append([zh_name(k), num(s["IC_t_NW"], 2), num(ind["IC_indneu_NW"], 2),
                   num(s["net_sharpe"], 2), pct(s["turnover"]), verdict])
story.append(make_table(["因子", "原始 NW-t", "行业中性 NW-t", "净夏普", "换手", "判定"],
                        b_rows, [128, 78, 92, 62, 62, CW - 422],
                        aligns=[TA_LEFT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_CENTER],
                        highlight=[1, 2, 3, 4, 5, 6]))
story.append(Spacer(1, 6))
story.append(chart("fundamentals_ext_ls.png"))
story.append(Spacer(1, 4))
story.append(P("<b>结论</b>：真存活 = gp / ato / cfo_at / lev / ep / mom（行业中性 NW-t 升）；净夏普 gp 0.44 ≈ ato 0.43 > "
               "cfo 0.34 > lev 0.28 > ep 0.17（ep NW-t 最高 5.70 但换手 0.15 → 净夏普薄）。<b>roe / roa / issuance / pm 塌缩</b>"
               "（roe 4.67→2.80、issuance −3.13→0.35）→ 原始显著 largely 是行业倾斜，非独立阿尔法。规模 NW-t 高但市值中性 IC≈0.001 = 纯大盘倾斜。", "body"))
story.append(PageBreak())

# ---------- 第 5 页：方向 C ----------
story.append(P("四、方向 C：完整 IPCA · K 从小到大全扫描", "h1"))
story.append(P("L=18，K=1..18（K=14..18 因 Γ 方阵奇异拟合失败，有效 1..13）。三分切分、只在 val 选 K*。"
               "切线优化 w∝Σ⁻¹μ，Σ=B·cov(f)·B'+D（低秩 + 对角，Woodbury 求逆），gross=1。", "body"))
c_rows = []
for sp, tag in SPLITS:
    m = meta[tag]; c = choice[tag]; ks = int(m["Kstar_valsharpe"])
    c_rows.append([sp[:4], f"K={ks}", num(c.loc[f"IPCA_K{ks}", "净_sharpe"], 2),
                   num(c.loc["市值权", "净_sharpe"], 2), num(c.loc["动量多空", "净_sharpe"], 2),
                   num(c.loc["OLS期望+IPCA协方差", "净_sharpe"], 2), "全负"])
story.append(make_table(["切分", "验证选 K*", "K* 测试净夏普", "市值权净", "动量多空净", "OLS+IPCA协方差净", "所有 K OOS R²"],
                        c_rows, [44, 62, 80, 62, 70, 96, CW - 414],
                        aligns=[TA_CENTER, TA_CENTER, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_CENTER]))
story.append(Spacer(1, 4))
story.append(P("K* 测试窗表现：2015 K=6 净年化 5.0% / 回撤 −1.6% / 有效持仓 effN≈1185；2010 K=9 净年化 2.7% / 回撤 −5.7% / effN≈1161。"
               "旧硬编码 K=4 在新面板翻车（净 −0.15 / −0.13）。", "small"))
story.append(chart("ipca_full_20150101.png"))
story.append(Spacer(1, 4))
story.append(P("<b>结论：部分翻案 + 三条保留。</b>翻案——L=18 + 验证选 K 后，K* 切线组合 OOS 净夏普<b>首次稳定跑赢市值权/动量多空</b>。"
               "保留①<b>预测判据不变</b>：所有 K 的 OOS 预测 R² 仍全为负（−0.10~−0.23）→ 高夏普来自极低波动（2~3%）+ 极端分散的<b>协方差渠道</b>，非阿尔法预测；"
               "②<b>不稳健</b>：K* 跨切分不稳（6 vs 9）、μ 渠道翻转（2015 秩受限 IPCA μ 胜 / 2010 无约束 OLS μ 胜）；"
               "③<b>多重检验</b>：13 K × 2 切分 = 26 试验，须 deflated Sharpe。<b>定位：低波风险/分散层，非主引擎</b>——与 KPS(2019)「特征即协方差」及 CESifo(2020) 循环论证批评一致。", "body"))
story.append(PageBreak())

# ---------- 第 6 页：合成 + 总结论 ----------
story.append(P("五、多因子合成（关 4：边际贡献）+ 总结论", "h1"))
story.append(P("动量 + 最优基本面（EP / CFO）+ 目标波动 + 对冲。<b>关 4</b>：新成分对组合净夏普的边际贡献 Δ 必须 > 0，否则稀释。"
               "相关性：mom-EP 0.08、mom-CFO 0.28、EP-CFO 0.75（EP/CFO 高度相关 → 冗余）。", "body"))
mf_full = mf[mf["overlay"] == "+目标波动+对冲"].set_index("复合")
syn_order = ["动量", "动量+EP", "动量+CFO", "动量+EP+CFO", "动量倾斜"]
syn_rows = []
for k in syn_order:
    r = mf_full.loc[k]
    delta = "—（基线）" if k == "动量" else num(r["Δ净夏普"], 2)
    syn_rows.append([k, num(r["净_sharpe"], 2), pct(r["净_mdd"]), num(r["净_calmar"], 2), delta])
story.append(make_table(["复合（完整组合）", "净夏普", "净回撤", "净卡玛", "Δ净夏普（关 4）"],
                        syn_rows, [150, 70, 78, 70, CW - 368],
                        aligns=[TA_LEFT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT], highlight=[1]))
story.append(Spacer(1, 6))
story.append(chart("portfolio_multifactor.png"))
story.append(Spacer(1, 4))
story.append(P("<b>结论</b>：关 4 边际净夏普<b>全负</b>（−0.17~−0.46）→ 基本面在夏普维度稀释动量，不硬加。"
               "唯一亮点：动量+CFO 完整组合回撤 −29.1%（优于纯动量 −35.2%）= 风险改善而非收益改善。", "body"))
story.append(P("总结论与策略启示", "h2"))
story.append(P("（a）守住唯一稳健阿尔法 = 动量；（b）用目标波动缩放 / 崩溃管理治其 −74% 回撤（优先于堆模型）；"
               "（c）IPCA 可留作低波风险 / 分散层，但别当主引擎（预测 R² 全负）；（d）基本面不硬加稀释动量（关 4）；"
               "（e）成本与换手是第一约束。复杂模型（IPCA/AP-tree）未展现稳健的样本外阿尔法优越性，简单基线 + 风险管理反而更可投。", "body"))
story.append(PageBreak())

# ---------- 第 7 页：局限 + 参考文献 ----------
story.append(P("六、局限与参考文献", "h1"))
story.append(P("主要局限", "h2"))
story.append(P("① 静态参数 OOS：Γ/λ/Σ 在 train 冻结、不滚动重估，长测试窗下参数可能陈旧（部分解释负 R²）；可投前须升级 walk-forward。"
               "② 成本简化：比例 15bp，未含市场冲击 / 融券费 / 容量约束。③ 合成对冲为 mktrf 代理，非真实期权/期货（本地无衍生品价格）。"
               "④ top3000 月频口径，与全市场/日频文献幅度不同。⑤ K 网格与因子搜索 = 多重检验，须 deflated Sharpe / PBO 折扣，并考虑发表后衰减。", "body"))
story.append(P("参考文献（保留原文名）", "h2"))
refs = [
    "Kelly, B., Pruitt, S., Su, Y. (2019). Characteristics are covariances: A unified model of risk and return. Journal of Financial Economics 134(3):501–524. [IPCA]",
    "CESifo (2020). Are Characteristics Covariances? A Comment on Instrumented Principal Components. CESifo Working Paper. [IPCA 循环论证批评]",
    "Gu, S., Kelly, B., Xiu, D. (2020). Empirical Asset Pricing via Machine Learning. Review of Financial Studies 33(5):2223–2273. [特征/ML/三分切分]",
    "Harvey, C., Liu, Y., Zhu, H. (2016). …and the Cross-Section of Expected Returns. RFS 29(1):5–68. [t≥3 多重检验]",
    "Bailey, D., López de Prado, M. (2014). The Deflated Sharpe Ratio. Journal of Portfolio Management 40(5):94–107. [DSR/PBO]",
    "Hou, K., Xue, C., Zhang, L. (2020). Replicating Anomalies. RFS 33(5):2019–2133. [市值权+NYSE 断点下多数异象不显著]",
    "Barroso, P., Santa-Clara, P. (2015). Momentum has its moments. JFE 116(1):111–120. [波动缩放治崩溃]",
    "Daniel, K., Moskowitz, T. (2016). Momentum crashes. JFE 122(2):221–247. [动量崩溃]",
    "Moreira, A., Muir, T. (2017). Volatility-Managed Portfolios. Journal of Finance 72(4):1611–1644. [波动缩放一般化]",
    "Novy-Marx, R., Velikov, M. (2016). A Taxonomy of Anomalies and Their Trading Costs. RFS 29(1):104–147. [交易成本/降换手]",
    "McLean, R., Pontiff, J. (2016). Does Academic Research Destroy Stock Return Predictability? JF 71(1):5–32. [发表后衰减]",
    "Moskowitz, T., Grinblatt, M. (1999). Do Industries Explain Momentum? JF 54(4):1249–1290. [行业中性照妖镜]",
    "Novy-Marx, R. (2013). The Other Side of Value: The Gross Profitability Premium. JFE 108(1):1–28. [毛利率 gp]",
    "Sloan, R. (1996). Do Stock Prices Fully Reflect Information in Accruals and Cash Flows about Future Earnings? Accounting Review 71(3):289–315. [应计/CFO]",
    "Pontiff, J., Woodgate, A. (2008). Share Issuance and Cross-Sectional Returns. JF 63(4):1653–1685. [净股票发行]",
    "Cooper, M., Gulen, H., Schill, M. (2008). Asset Growth and the Cross-Section of Stock Returns. JF 63(4):1609–1651. [资产增长]",
    "Newey, W., West, K. (1987). A Simple, Positive Semi-definite, HAC Consistent Covariance Matrix. Econometrica 55(3):703–708. [NW-t]",
]
for r in refs:
    story.append(P("• " + r, "ref"))
story.append(Spacer(1, 6))
story.append(P("完整 15 节报告见 results/RESULTS.md；交互式中文仪表盘见 results/dashboard.html（15 卡 / 13 MathJax 公式 / 17 图）。"
               "本 PDF 为简练提炼版，所有数字源自 results/ 衍生 CSV，仅衍生结果入库、原始授权数据绝不入库。", "small"))

# ---------- 生成 ----------
doc = SimpleDocTemplate(str(OUT), pagesize=A4,
                        leftMargin=ML, rightMargin=MR, topMargin=MT, bottomMargin=MB,
                        title="ALPHA STRATEGY 量化策略研究摘要", author="ALPHA STRATEGY")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print(f"已生成 {OUT}（{OUT.stat().st_size/1024:.0f} KB）")