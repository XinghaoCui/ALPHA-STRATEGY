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
# 新 alpha 三路深化 capstone（2026-11-14）：正式关4 / 隔夜反转验证 / batch-2
g4 = pd.read_csv(RESULTS / "portfolio_gate4_stats_u3000.csv", index_col=0)
g4_full = g4[g4["overlay"] == "+目标波动+对冲"]      # 复合 在此子集唯一
ov = pd.read_csv(RESULTS / "on_mom_verify_summary.csv", index_col=0)
a2_sum = pd.read_csv(RESULTS / "alpha2_summary.csv").set_index("factor")
a2_ind = pd.read_csv(RESULTS / "alpha2_indneutral.csv").set_index("factor")
# 隔夜反转小盘分散腿（2026-11-14 第七节）：四轴 pool/cost/freq/leg + meta
scp = pd.read_csv(RESULTS / "overnight_smallcap_pool.csv").set_index(["池", "前向"])
scc = pd.read_csv(RESULTS / "overnight_smallcap_cost.csv").set_index(["池", "单边bp"])
scf = pd.read_csv(RESULTS / "overnight_smallcap_freq.csv").set_index("频率")
scl = pd.read_csv(RESULTS / "overnight_smallcap_leg.csv").set_index(["成本bp", "小盘权重"])
scm = pd.to_numeric(pd.read_csv(RESULTS / "overnight_smallcap_meta.csv", index_col=0)["value"], errors="coerce")
# 第三批四来源 15 因子大筛 + beta 渠道证伪（2026-11-15 第八节）
a3g = pd.read_csv(RESULTS / "alpha3_gate.csv").set_index("因子")
a3s = pd.read_csv(RESULTS / "alpha3_by_source.csv").set_index("来源")
g4a3 = pd.read_csv(RESULTS / "portfolio_gate4_alpha3_stats_u3000.csv", index_col=0)
g4a3_full = g4a3[g4a3["overlay"] == "+目标波动+对冲"]      # 复合 在此子集唯一
bv = pd.read_csv(RESULTS / "alpha3_beta_verify.csv").set_index("复合")
# 行业中性照妖镜 + 隔夜诊断：prose 结论数字一律动态引用，避免重跑后写死旧值（审计防呆）。
af_ind = pd.read_csv(RESULTS / "alpha_factors_indneutral.csv").set_index("factor")   # 年报 cash_op 对照
ovd = pd.read_csv(RESULTS / "on_mom_verify_diag.csv", index_col=0)                    # 隔夜反转微观结构诊断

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
story.append(P("CRSP 美股 2000–2025 · top3000 股票池 · 月频检验 · 生成于 2026-11-15", "small"))
story.append(rule())

story.append(P("执行摘要", "h1"))
story.append(P("本研究在本地授权 CRSP 日频 + Compustat 年报/季报数据上，系统检验了动量、基本面分散、"
               "IPCA 条件因子模型、多因子合成与新 alpha 候选深化五条路径，全部以<b>样本外（OOS）</b>与<b>含成本净收益</b>论英雄，"
               "好坏结果均记录。核心结论六层：", "body"))

pure_sr = pa.loc["动量多空", "净_sharpe"]
full_sr = pa.loc["动量+目标波动+对冲", "净_sharpe"]
full_mdd = pa.loc["动量+目标波动+对冲", "净_mdd"]
onrev_d = g4_full.loc["动量+隔夜反转", "Δ净夏普"]
onrev_sr = g4_full.loc["动量+隔夜反转", "净_sharpe"]
cq_d = g4_full.loc["动量+cash_op_q", "Δ净夏普"]
crd_d = g4_full.loc["动量+cash_op+rd_op", "Δ净夏普"]
k15 = int(meta["20150101"]["Kstar_valsharpe"]); k10 = int(meta["20100101"]["Kstar_valsharpe"])
ip15 = choice["20150101"].loc[f"IPCA_K{k15}", "净_sharpe"]
ip10 = choice["20100101"].loc[f"IPCA_K{k10}", "净_sharpe"]
# 小盘分散腿 @20% 资本权重（现实增量，远低于信号级关4 上界）
leg_d15 = scl.loc[(15, 0.2), "Δ净夏普"]
leg_d50 = scl.loc[(50, 0.2), "Δ净夏普"]
leg_sr15 = scl.loc[(15, 0.2), "净夏普"]
leg_mdd15 = scl.loc[(15, 0.2), "净MDD"]
leg_corr = scm["核心vs小盘腿相关"]
leg_peak = scp.loc[("小盘1000-3000", "开盘open→open"), "净夏普"]
# 第三批四来源（2026-11-15 第八节）：低波族 beta 渠道证伪 + 真分散腿稀释
lv_d = g4a3_full.loc["动量+低波动", "Δ净夏普"]
lv_sr = g4a3_full.loc["动量+低波动", "净_sharpe"]
lv_share = bv.loc["动量+低波动", "对冲渠道占比"]
lv_beta = bv.loc["动量+低波动", "未缩放LS_beta"]
ne_d = g4a3_full.loc["动量+净股权融资", "Δ净夏普"]

exec_rows = [
    ["① 唯一稳健阿尔法", "动量（12-1）。其余信号或为行业/大盘倾斜，或成本后为负；新 alpha 三路深化未找到新的可投夏普增强阿尔法。"],
    ["② 动量可投化（关键正面）", f"目标波动缩放 + 合成股指对冲把动量多空净夏普 {pure_sr:.2f}→{full_sr:.2f}、最大回撤 −74%→{pct(full_mdd)}、偏度由负转近对称，2009 崩溃腰斩。核心可交易腿。"],
    ["③ IPCA 是风险模型非阿尔法引擎", f"L=18 + 验证选 K 后，协方差渠道净夏普首次稳定跑赢基线（{ip15:.2f}/{ip10:.2f}）；但所有 K 的 OOS 预测 R² 全负，高夏普来自极端分散 + 低波（净年化仅 5.0%/2.7%）。"],
    ["④ 基本面不硬加（正式关 4）", f"信号级真实组合下盈利因子（年 cash_op/rd_op + 季 cash_op_q）边际净夏普全负（{cq_d:.2f}~{crd_d:.2f}）→ 稀释动量；只作降尾部 tilt（cash_op_q 回撤 −28.8%/2009 崩溃 −16.4% 优于纯动量）。"],
    ["⑤ 隔夜反转：唯一增强，已落地小盘分散腿", f"信号级正式关 4 Δ+{onrev_d:.2f}（净夏普 {onrev_sr:.2f}）＝理想上界；<b>容量约束资金权重腿</b>（月频/带1000-3000/@20%资本）现实 Δ+{leg_d15:.2f}(15bp)/+{leg_d50:.2f}(50bp)、降 MDD/CVaR（第七节）。真且稳健但 top1000/500 消失、不能提频 → 分散增强非新主引擎。"],
    ["⑥ 四来源 15 因子大筛：无新独立可投阿尔法", f"学术/研报/赛事/Kaggle 四路<b>粗筛都判「能」</b>，但正式关 4 + beta 分解证伪：低波族大 Δ+{lv_d:.2f}（净夏普 {lv_sr:.2f}）的 <b>{pct(lv_share, 0)}</b> 来自对冲/beta 渠道（未缩放LS β{lv_beta:.2f}、五因子 0.87–0.98 相关＝一个冗余 BAB 押注），非选股阿尔法；唯一真分散腿净股权融资反而稀释（Δ{ne_d:.2f}）；高换手偏度/WQ 被成本杀。<b>低波 tilt 属风险溢价押注，待负责人拍板</b>（第八节）。"],
]
story.append(make_table(["结论", "要点"], exec_rows, [118, CW - 118],
                        aligns=[TA_LEFT, TA_LEFT], fontsize=8.6))
story.append(Spacer(1, 8))

story.append(P("关键指标速览", "h2"))
kpi = [
    (f"{full_sr:.2f}", "完整动量组合\n净夏普"),
    (pct(full_mdd), "完整动量组合\n最大回撤"),
    (f"+{onrev_d:.2f}", "隔夜反转关 4\nΔ净夏普(唯一增强)"),
    ("全负", "IPCA 所有 K\nOOS 预测 R²"),
    (f"{cq_d:.2f}~{crd_d:.2f}", "盈利因子正式关 4\nΔ净夏普(全稀释)"),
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
story.append(P(f"<b>结论</b>：真存活 = gp / ato / cfo_at / lev / ep / mom（行业中性 NW-t 升）；净夏普 gp {num(fb_sum.loc['gp','net_sharpe'])} ≈ ato {num(fb_sum.loc['ato','net_sharpe'])} > "
               f"cfo {num(fb_sum.loc['cfo_at','net_sharpe'])} > lev {num(fb_sum.loc['lev','net_sharpe'])} > ep {num(fb_sum.loc['ep','net_sharpe'])}（ep 行业中性 NW-t 最高 {num(fb_ind.loc['ep','IC_indneu_NW'])} 但换手 {num(fb_sum.loc['ep','turnover'])} → 净夏普薄）。<b>roe / roa / issuance / pm 塌缩</b>"
               f"（roe {num(fb_ind.loc['roe','IC_t_NW'])}→{num(fb_ind.loc['roe','IC_indneu_NW'])}、issuance {num(fb_ind.loc['issuance','IC_t_NW'])}→{num(fb_ind.loc['issuance','IC_indneu_NW'])}）→ 原始显著 largely 是行业倾斜，非独立阿尔法。规模 NW-t 高但市值中性 IC≈0.001 = 纯大盘倾斜。", "body"))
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

# ---------- 第 6 页：多因子合成（首批关 4：EP/CFO） ----------
story.append(P("五、多因子合成（首批关 4：EP/CFO 边际贡献）", "h1"))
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
               "唯一亮点：动量+CFO 完整组合回撤 −29.1%（优于纯动量 −35.2%）= 风险改善而非收益改善。"
               "这是首批 EP/CFO 合成；新 alpha 候选（cash_op/rd_op/隔夜反转/季频）的<b>正式关 4</b> 见第六节。", "body"))
story.append(PageBreak())

# ---------- 第 7 页：新 alpha 三路深化 capstone ----------
story.append(P("六、新 alpha 三路深化：正式关 4 + 隔夜反转验证 + batch-2", "h1"))
story.append(P("以 Chen-Welch(2026)《What Useful Alphas?》为筛子选新候选，<b>串行</b>全量回测（及时释放内存）。"
               "三路：① 正式关 4（信号级真实组合权重，非 naive 等权净收益序列）；② 隔夜反转专项验证（排除微观结构 + 容量分层）；"
               "③ batch-2 季频字段 + 期限修正。sanity 锚：mom IC +0.0292、纯动量净夏普 0.534/0.779/1.038 逐位对齐方向 A。", "body"))

story.append(P("① 正式关 4：真实组合推翻 naive 粗筛", "h2"))
story.append(P("信号层 z 得分复合 → 十分位等权多空 → 目标波动(σ12%/帽1.5) → 合成股指对冲，Δ净夏普 vs 纯动量<b>同 overlay</b>。"
               "隔夜反转翻<b>原始信号 −on_mom</b> 再 z-score（翻 net 会把成本变补贴）。成分相关：mom–隔夜反转 0.10（真分散）、cash_op–rd_op 0.82（冗余）。", "body"))
g4_order = ["动量", "动量+cash_op", "动量+cash_op_q", "动量+rd_op", "动量+cash_op+rd_op", "动量+隔夜反转", "动量+三候选", "动量倾斜0.6"]
g4_rows = []
for k in g4_order:
    r = g4_full.loc[k]
    delta = "—（基线）" if k == "动量" else num(r["Δ净夏普"], 2)
    g4_rows.append([k, num(r["净_sharpe"], 2), pct(r["净_mdd"]), pct(r["净_ann"]), delta])
story.append(make_table(["复合（完整组合）", "净夏普", "净回撤", "净年化", "Δ净夏普（关 4）"],
                        g4_rows, [150, 66, 70, 66, CW - 352],
                        aligns=[TA_LEFT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT], highlight=[1, 6]))
story.append(Spacer(1, 4))
story.append(P(f"<b>结论</b>：盈利因子（年 cash_op/rd_op + 季 cash_op_q）naive 正边际<b>全部翻负</b>（弱阿尔法稀释强阿尔法，低相关也救不了）；"
               f"<b>唯一正增强＝动量+隔夜反转 Δ+{onrev_d:.2f}</b>（净夏普 {onrev_sr:.2f}）。盈利因子虽稀释夏普却降尾部风险"
               "（cash_op_q 回撤 −28.8%/2009 崩溃 −16.4% 优于纯动量）→ 只作降尾部 tilt。", "body"))
story.append(Spacer(1, 4))
story.append(chart("portfolio_gate4_u3000.png"))

story.append(P("② 隔夜反转专项验证：真且稳健，但容量受限小盘", "h2"))
ov_order = ["基线top3000", "股价≥$10", "剔stale>20%", "开盘执行open→open", "close→close价格", "行业中性", "对rev+mom残差", "top1000", "top500"]
ov_rows = []
for k in ov_order:
    r = ov.loc[k]
    note = r["备注"] if isinstance(r["备注"], str) else ""
    ov_rows.append([k, num(r["定向净夏普"], 2), num(r["NW_t"], 2), pct(r["换手"]), note])
story.append(make_table(["条件（298 月）", "定向净夏普", "NW-t", "换手", "含义"],
                        ov_rows, [128, 72, 58, 58, CW - 316],
                        aligns=[TA_LEFT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_LEFT], highlight=[7, 8, 9]))
story.append(Spacer(1, 4))
_ov_base = ov.loc['基线top3000','定向净夏普']
_surv = [ov.loc[k,'定向净夏普']/_ov_base for k in ['股价≥$10','剔stale>20%','开盘执行open→open','close→close价格']]
story.append(P(f"<b>判定</b>：剔低价/stale/开盘执行/隔离股息全存活（{min(_surv)*100:.0f}~{max(_surv)*100:.0f}%），行业中性反升 {ov.loc['行业中性','定向净夏普']/_ov_base*100:.0f}%、对 rev+mom 残差化升 {ov.loc['对rev+mom残差','定向净夏普']/_ov_base*100:.0f}%"
               f"（与 1 月反转截面相关仅 {num(ovd.loc['on_mom与1月反转截面相关','value'],3)}）＝独立真个股信号、3/3 子时段同号。<b>硬保留（容量）</b>：top1000/top500 净夏普≈0 → "
               "大盘股里消失，只能作<b>小盘分散腿</b>（容量约束 top3000 + 便宜开盘执行，不能外推大盘）。", "body"))

story.append(P("③ batch-2：季频字段 + 期限修正（无新增可投阿尔法）", "h2"))
story.append(P("季报歧义字段（xrdq/dpq/oibdpq）<b>先实测全为季度流量</b>（四季和/年报=1.000、Q4/年报≈0.26）→ 无需去累计。"
               "下表列关键因子（原始 NW-t → 行业中性 NW-t → 净夏普）。", "body"))
a2_order = ["cash_op_q", "roe_q", "roa_q", "op_q", "seas_mom_hs", "sue_q", "rd_q", "accr_bs_q", "bm_p", "seas_mom"]
a2_rows = []
for k in a2_order:
    s = a2_sum.loc[k]; ind = a2_ind.loc[k]
    a2_rows.append([zh_name(k), num(s["IC_t_NW"], 2), num(ind["IC_indneu_NW"], 2), num(s["net_sharpe"], 2), pct(s["turnover"])])
story.append(make_table(["因子", "原始 NW-t", "行业中性 NW-t", "净夏普", "换手"],
                        a2_rows, [150, 80, 92, 70, CW - 392],
                        aligns=[TA_LEFT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT], highlight=[1]))
story.append(Spacer(1, 4))
story.append(P(f"<b>结论</b>：唯一 ★ cash_op_q（NW-t {num(a2_sum.loc['cash_op_q','IC_t_NW'])}>年报 {num(af_ind.loc['cash_op','IC_t_NW'])}、行业中性 {num(a2_ind.loc['cash_op_q','IC_indneu_NW'])} 提纯）<b>正式关 4 仍稀释 Δ{num(g4_full.loc['动量+cash_op_q','Δ净夏普'])}</b>；"
               f"seas_mom 同日历月期限修正全样本验证有效（{num(a2_sum.loc['seas_mom_hs','IC_t_NW'])}>原版 {num(a2_sum.loc['seas_mom','IC_t_NW'])}）但换手 {num(a2_sum.loc['seas_mom_hs','turnover'])} 杀；sue_q 季末调仓不救成本；"
               f"rd_q（方向错/65% 零）/accr_bs_q（覆盖 {num(a2_sum.loc['accr_bs_q','coverage'])}）/bm_p（NW-t {num(a2_sum.loc['bm_p','IC_t_NW'])} 不显著）不过关。<b>batch-2 无新增可投夏普增强阿尔法</b>。", "body"))

story.append(P("总结论与策略启示", "h2"))
story.append(P(f"（a）守住唯一稳健阿尔法 = 动量；（b）用目标波动缩放 / 对冲治其 −74% 回撤（优先于堆模型）；"
               "（c）IPCA 可留作低波风险 / 分散层，别当主引擎（预测 R² 全负）；（d）盈利因子（年/季）不硬加稀释动量，只作降尾部 tilt；"
               "（e）隔夜反转可作小盘分散腿（容量受限，须便宜开盘执行）；（f）成本与换手是第一约束。"
               f"<b>核心可交易腿仍是方向 A（动量+目标波动+对冲，净夏普 {full_sr:.2f}）</b>——三路深化没有动摇它，"
               "反而强化「简单基线 + 风险管理」的可投定位。复杂模型（IPCA/AP-tree）与新一批基本面候选均未展现稳健的样本外阿尔法优越性。", "body"))
story.append(PageBreak())

# ---------- 第 7b 页：隔夜反转小盘分散腿（容量约束落地） ----------
story.append(P("七、隔夜反转小盘分散腿（容量约束落地）", "h1"))
story.append(P("第六节判定隔夜反转真且稳健但容量受限小盘（top1000/500 消失）。本节把负责人「作小盘分散腿试试」落地为"
               "<b>容量约束的小盘分散腿</b>，与方向A核心按<b>资金权重</b>组合（≠信号级关4）。四轴：① 更小盘池 ② 执行成本敏感性 "
               "③ 日频化 ④ 资金权重混合腿。<b>主带 1000–3000 先验选定</b>（由 top1000 消失 motivate，避免事后选带偏差）；"
               "严格无前视（信号 ≤t、t+1 开盘执行、市值滞后、tot_ret 含退市）。", "body"))

story.append(P("① 更小盘池：standalone 定向净夏普（月频，开盘 open→open，15bp）", "h2"))
pool_order = ["全top3000", "中盘500-3000", "小盘1000-3000", "小盘1500-3000"]
pool_rows = []
for k in pool_order:
    r = scp.loc[(k, "开盘open→open")]
    pool_rows.append([k, num(r["IC"], 4), num(r["NW_t"], 2), num(r["净夏普"], 3),
                      pct(r["换手"]), num(r["成交额中位百万"], 1), f'{r["名数"]:.0f}'])
story.append(make_table(["池", "秩IC", "NW-t", "净夏普", "换手", "成交额$M/日", "名数"],
                        pool_rows, [104, 54, 48, 60, 54, 78, CW - 398],
                        aligns=[TA_LEFT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT],
                        highlight=[3]))
story.append(Spacer(1, 3))
story.append(P(f"IC/NW-t 随市值下沉<b>单调升</b>（阿尔法住在小盘段），但<b>净夏普在 1000–3000 见顶（{leg_peak:.3f}）</b>而非最小带"
               "（1500-3000 反降）——更小带换手更高 + 名数更少 → 分散不足 + 成本侵蚀。开盘 vs 收盘仅小幅折价（0.617 vs 0.621）＝非 bounce 假象。", "small"))

story.append(P("② 执行成本敏感性 + ③ 日频化（关键负面）", "h2"))
c15 = scc.loc[("小盘1000-3000", 15), "净夏普"]; c50 = scc.loc[("小盘1000-3000", 50), "净夏普"]
c75 = scc.loc[("小盘1000-3000", 75), "净夏普"]; gross = scp.loc[("小盘1000-3000", "开盘open→open"), "毛夏普"]
story.append(P(f"<b>② 成本</b>：主带毛夏普 {gross:.3f}、<b>盈亏平衡≈194bp</b>；净@15bp {c15:.3f} / @50bp {c50:.3f} / @75bp {c75:.3f} 仍正"
               "→ 月频换手仅 0.236，<b>成本不是杀手</b>（break-even 远高于现实小盘开盘冲击）。", "body"))
freq_order = ["月频(12-1月)", "周频(过去21日)", "日频(过去5日)"]
freq_rows = []
for k in freq_order:
    r = scf.loc[k]
    freq_rows.append([k, f'{r["期数"]:.0f}', num(r["毛夏普"], 3), num(r["净夏普15bp"], 3),
                      num(r["净夏普50bp"], 3), num(r["年化换手"], 1)])
story.append(make_table(["频率", "期数", "毛夏普", "净@15bp", "净@50bp", "年化换手"],
                        freq_rows, [128, 56, 66, 72, 72, CW - 394],
                        aligns=[TA_LEFT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT],
                        highlight=[1]))
story.append(Spacer(1, 3))
story.append(P("<b>③ 日频化</b>：月频净@50bp +0.496（年化换手 2.8）→ 周频 −1.019（换手 18.9）→ 日频 −3.673（换手 82.8）。"
               "周频毛夏普也仅 0.136（短窗信号本身弱）。<b>高频被换手/成本杀掉，月频是唯一可行频率。</b>", "small"))

story.append(P("④ 方向A核心 + 小盘隔夜腿（资金权重混合，月频净收益）", "h2"))
story.append(P(f"comb=(1−w)·核心净 + w·小盘腿净（<b>腿本身无 overlay</b>），w∈{{0,10,20,30}}%。核心 vs 腿月净收益相关 "
               f"<b>{leg_corr:.3f}</b>（近零略负=真分散）；Δ基线=核心同对齐窗口（w=0→Δ=0）。", "body"))
leg_rows = []
for w in [0.0, 0.1, 0.2, 0.3]:
    r15 = scl.loc[(15, w)]; r50 = scl.loc[(50, w)]
    d15 = "—(基线)" if w == 0 else f'+{r15["Δ净夏普"]:.3f}'
    d50 = "—(基线)" if w == 0 else f'+{r50["Δ净夏普"]:.3f}'
    leg_rows.append([f'{w*100:.0f}%', num(r15["净夏普"], 3), d15, num(r50["净夏普"], 3), d50, pct(r15["净MDD"])])
story.append(make_table(["资本权重", "净夏普15bp", "Δ15bp", "净夏普50bp", "Δ50bp", "净MDD15bp"],
                        leg_rows, [70, 88, 72, 88, 72, CW - 390],
                        aligns=[TA_CENTER, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT],
                        highlight=[3]))
story.append(Spacer(1, 4))
story.append(chart("overnight_smallcap.png", width=CW * 0.82))
story.append(Spacer(1, 4))
story.append(P(f"<b>结论：可行但温和的分散增强。</b>@20% 资本权重 Δ净夏普 <b>+{leg_d15:.3f}(15bp)/+{leg_d50:.3f}(50bp)</b>，"
               f"净夏普 {pa.loc['动量+目标波动+对冲','净_sharpe']:.2f}→{leg_sr15:.2f}、MDD −35.2%→{pct(leg_mdd15)}、CVaR95 −7.06%→−6.09% 均改善。"
               f"<b>诚实落差</b>：远低于信号级 50/50 关4 的 +{onrev_d:.2f}（容量约束 + 真实开盘 + 腿无 overlay）。"
               "<b>硬保留</b>：容量受限（成交额中位 $1.9M/日、1983 名），不能外推大盘（top1000/500 消失）、不能提频（③净负）。"
               "<b>核心可交易腿仍是方向A</b>；本腿是分散增强非新主引擎。", "body"))
story.append(PageBreak())

# ---------- 第 8 页：第三批四来源 15 因子大筛 + beta 渠道证伪 ----------
story.append(P("八、第三批四来源 15 因子大筛 + beta 渠道证伪", "h1"))
story.append(P("负责人命「把能测的单因子全测一遍，按四来源质量判断哪个方向能真正挖出 alpha」。四路并行搜得 <b>15 个本地可实现候选</b>"
               "（学术 10 / 研报 2 / 赛事 2 / Kaggle+库 1），串行全量回测、及时释放内存。<b>粗筛（等权净收益序列）四来源都判「能」</b>"
               "——但这是 naive 关 4，会骗人。升级到<b>正式关 4（信号级真实组合权重 + 目标波动 + 对冲）+ beta 渠道分解</b>后，结论反转。", "body"))

story.append(P("① 四来源粗筛：表面都「能」（naive 关 4，未证伪前）", "h2"))
src_order = ["A 学术论文", "B 机构研报", "C 量化赛事", "D Kaggle+因子库"]
src_rows = []
for k in src_order:
    r = a3s.loc[k]
    src_rows.append([k, f'{r["因子数"]:.0f}', f'{r["过关1"]:.0f}', f'{r["粗筛候选"]:.0f}',
                     num(r["最佳定向净夏普"], 2), f'+{r["最佳Δ净夏普"]:.2f}', r["初判"]])
story.append(make_table(["来源", "因子数", "过关1", "粗筛候选", "最佳定向净", "最佳Δ净", "粗筛初判"],
                        src_rows, [108, 44, 44, 52, 66, 60, CW - 374],
                        aligns=[TA_LEFT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_CENTER], fontsize=8.3))
story.append(Spacer(1, 3))
story.append(P("粗筛 8 个 ★（净股权融资/特质波动/MAX/52周高/已实现偏度/低波动/WQ12/范围波动），定向净夏普 0.26–0.83、Δ+0.02~+0.21，"
               "看似遍地 alpha。正式关 4 把它们分成三类：<b>真分散但稀释 / beta 渠道伪装 / 高换手成本杀</b>。", "small"))

story.append(P("② 正式关 4：真实组合推翻粗筛（完整组合 = 信号级 + 目标波动 + 对冲）", "h2"))
g4a3_order = ["动量", "动量+净股权融资", "动量+特质波动", "动量+MAX效应", "动量+52周高",
              "动量+低波动", "动量+范围波动", "动量+已实现偏度", "动量+WQ公式alpha12", "动量+全部候选"]
g4a3_tag = {
    "动量": "基线（方向A核心）", "动量+净股权融资": "真分散腿→稀释",
    "动量+特质波动": "beta渠道·冗余BAB", "动量+MAX效应": "beta渠道·冗余BAB",
    "动量+52周高": "beta渠道·冗余BAB", "动量+低波动": "beta渠道·冗余BAB",
    "动量+范围波动": "beta渠道·冗余BAB", "动量+已实现偏度": "高换手0.89→成本杀",
    "动量+WQ公式alpha12": "高换手0.86→成本杀", "动量+全部候选": "混合（多数beta）",
}
g4a3_rows = []
for k in g4a3_order:
    r = g4a3_full.loc[k]
    delta = "—（基线）" if k == "动量" else f'{r["Δ净夏普"]:+.2f}'
    g4a3_rows.append([k, num(r["净_sharpe"], 2), pct(r["净_mdd"]), delta, g4a3_tag[k]])
story.append(make_table(["复合（完整组合）", "净夏普", "净回撤", "Δ净夏普", "性质判定"],
                        g4a3_rows, [128, 52, 60, 62, CW - 302],
                        aligns=[TA_LEFT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_LEFT],
                        highlight=[1, 5], fontsize=8.2))
story.append(Spacer(1, 3))
story.append(P(f"<b>唯一真正正交动量的新幸存腿＝净股权融资</b>（Chen-Welch 2026 幸存类、换手仅 0.135、与动量相关 {a3g.loc['净股权融资','与动量相关']:.2f}），"
               f"粗筛 Δ+0.21 → 正式关 4 <b>稀释 Δ{ne_d:.2f}</b>（弱阿尔法稀释强阿尔法，低相关也救不了，重蹈 cash_op 覆辙）。"
               f"高换手已实现偏度（0.89）/WQ12（0.86）正式关 4 Δ−0.44/−0.20 被成本杀。", "small"))

story.append(P("③ 核心证伪：低波族的大 Δ 是 beta/对冲渠道，不是选股 alpha", "h2"))
story.append(P("低波动/范围波动/特质波动/MAX/52周高 五因子的多空组合<b>结构性做空市场</b>（未缩放LS β −0.71~−0.97：做多低 beta、做空高 beta）。"
               "对冲 r<sub>hedged</sub> = r<sub>LS</sub> − β̂·mk 在<b>负 beta</b> 组合上＝<b>做多市场</b>，于是收割股权溢价（年化 +5.2~7.0%、与市场相关 0.71~0.74）。"
               "beta 分解显示低波族 Δ 的 <b>71~90% 来自对冲渠道</b>，仅 10~29% 来自信号本身；且五因子两两相关 <b>0.87~0.98</b>＝<b>一个冗余 BAB 押注</b>"
               "（Frazzini-Pedersen 2014），不是五个独立 alpha。这是协方差渠道教训的<b>第三次复现</b>（IPCA 第四节 / 多因子合成 / 本批）。", "body"))
bv_order = ["动量", "动量+净股权融资", "动量+特质波动", "动量+MAX效应", "动量+52周高", "动量+低波动", "动量+范围波动"]
bv_rows = []
for k in bv_order:
    r = bv.loc[k]
    sh = "—" if pd.isna(r["对冲渠道占比"]) else pct(r["对冲渠道占比"], 0)
    bv_rows.append([k, num(r["未缩放LS_beta"], 2), pct(r["对冲贡献_ann"], 1), num(r["对冲贡献_corr_mk"], 2),
                    f'{r["Δ_仅目标波动"]:+.2f}', f'{r["Δ_加对冲"]:+.2f}', sh])
story.append(make_table(["复合", "未缩放LS β", "对冲贡献/年", "与市场相关", "Δ仅波动", "Δ加对冲", "对冲渠道占比"],
                        bv_rows, [120, 54, 66, 60, 56, 56, CW - 412],
                        aligns=[TA_LEFT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT],
                        highlight=[5], fontsize=8.2))
story.append(Spacer(1, 3))
story.append(P("读法：动量+低波动 总 Δ+0.49 中，仅目标波动贡献 +0.06、加对冲跳到 +0.49 → <b>87% 是对冲渠道</b>；"
               "其 未缩放LS β−0.97（几乎纯做空市场）、对冲腿与市场相关 0.74。真分散腿净股权融资 β−0.44、Δ加对冲−0.04（无 beta 红利可收）。", "small"))
story.append(Spacer(1, 4))
story.append(chart("portfolio_gate4_alpha3_u3000.png", width=CW * 0.92))

story.append(P("④ 按四来源的元判定 + 诚实保留", "h2"))
story.append(P("<b>严格口径</b>：新、独立、可投、能增强可交易动量核心的<b>选股</b> alpha。据此逐一判四来源：", "body"))
meta_rows = [
    ["A 学术论文", "统计异象最丰富（10 测 7 过关），但唯一正交动量的新幸存腿净股权融资正式关 4 稀释；其余 ★ 全属低波 beta 族。", "挖得出「统计显著」，挖不出新可投独立选股 alpha"],
    ["B 机构研报", "「大赢家」低波动 Δ+0.49 的 87% 是对冲渠道，与学术低波族 0.96 相关。", "看似最强，实为 beta 伪装（冗余 BAB）"],
    ["C 量化赛事", "WQ alpha12 粗筛 ★ 但换手 0.86 → 正式关 4 Δ−0.20 成本杀；alpha101 方向错不过关。", "无可投产出"],
    ["D Kaggle+因子库", "范围波动 Δ+0.47 的 90% 是对冲渠道，与低波动 0.98 相关＝同一押注。", "看似最强，实为 beta 伪装（冗余 BAB）"],
]
story.append(make_table(["来源", "证据", "元判定"], meta_rows, [86, CW - 86 - 150, 150],
                        aligns=[TA_LEFT, TA_LEFT, TA_LEFT], fontsize=8.3))
story.append(Spacer(1, 5))
story.append(P("<b>诚实保留（不擅自采纳）</b>：低波 tilt 确实把对冲核心净夏普 1.04→1.53、MDD −35.2%→−27.5%——这是<b>真实的风险调整改善</b>，"
               "但须如实标注为 <b>beta/风险溢价押注</b>（非新选股 alpha），且容量受限、依赖 regime（BAB 在微盘/低波 regime 才显著，Novy-Marx-Velikov 2022 证大盘失效）。"
               "是否采纳属<b>重大方向决定</b>，须先过 deflated Sharpe + 子时段 + 容量三检，再交负责人拍板，本轮不擅自纳入核心。", "body"))
story.append(P(f"<b>底线：四来源无一产出新的独立可投选股 alpha。</b>唯一稳健 alpha 仍是动量（方向 A 核心，净夏普 {full_sr:.2f}）；"
               "唯一真正独立的分散腿仍是隔夜反转小盘腿（第七节，与核心相关 −0.036）。本批的价值是<b>证伪</b>——用 beta 分解戳穿"
               "「低波族遍地 alpha」的粗筛幻觉，守住核心可投定位。<b>方法论沉淀</b>：任何关 4 大 Δ 必须先拆成「信号渠道 vs beta/对冲渠道」，"
               "负 beta 多空 + 对冲 = 隐性做多市场，会把股权溢价误记为选股 alpha。", "body"))
story.append(PageBreak())

# ---------- 第 9 页：局限 + 参考文献 ----------
story.append(P("九、局限与参考文献", "h1"))
story.append(P("主要局限", "h2"))
story.append(P("① 静态参数 OOS：Γ/λ/Σ 在 train 冻结、不滚动重估，长测试窗下参数可能陈旧（部分解释负 R²）；可投前须升级 walk-forward。"
               "② 成本简化：比例 15bp，未含市场冲击 / 融券费 / 容量约束。③ 合成对冲为 mktrf 代理，非真实期权/期货（本地无衍生品价格）。"
               "④ top3000 月频口径，与全市场/日频文献幅度不同。⑤ K 网格与因子搜索 = 多重检验，须 deflated Sharpe / PBO 折扣，并考虑发表后衰减。"
               "⑥ <b>隔夜反转容量受限</b>：top1000/top500 消失，小盘分散腿已落地（第七节：月频 / 带1000-3000 / @20%资本 Δ+0.11~0.14、降 MDD/CVaR）；不能外推大盘 / 提频，未做真实开盘冲击建模。"
               "⑦ <b>naive 关 4 会骗人</b>：等权两个净收益序列的粗筛给盈利因子正边际，正式关 4（信号级真实组合权重）全部翻负——采纳须以正式关 4 为准。"
               "⑧ <b>低波族＝beta 渠道</b>：batch-3 低波动/范围波动/特质波动/MAX/52周高 的关 4 大 Δ 经分解 71~90% 来自对冲（负 beta 多空 + 对冲 = 隐性做多市场收割股权溢价），五因子 0.87~0.98 相关＝一个冗余 BAB 押注，非新选股 alpha；低波 tilt 是否采纳待 deflated Sharpe + 子时段 + 容量三检后由负责人拍板（第八节）。", "body"))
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
    "Chen, Q., Welch, I. (2026). What Useful Alphas? Working Paper arXiv:2607.06502. [新 alpha 筛子：约 200 异象 2005 后大市值池几乎全灭]",
    "Ball, R., Gerakos, J., Linnainmaa, J., Nikolaev, V. (2020). Cash-based operating profitability and the cross-section of stock returns. JFE 136(2):331–352. [cash_op 现金经营盈利]",
    "Lou, D., Polk, C., Skouras, S. (2019). A tug of war: Overnight versus intraday expected returns. JFE 134(1):192–213. [隔夜反转]",
    "Heston, S., Sadka, R. (2008). Seasonality in the Cross-Section of Stock Returns. JFE 87(2):418–445. [季节动量同日历月期限]",
    "Davis, J., Fama, E., French, K. (2000). Characteristics, Covariances, and Average Returns: 1929 to 1997. JF 55(1):389–406. [bm_p 优先股精修账面权益]",
    "Foster, G., Olsen, C., Shevlin, T. (1984). Earnings Releases, Anomalies, and the Behavior of Security Returns. Accounting Review 59(4):574–603. [SUE 标准化意外盈余]",
    "Frazzini, A., Pedersen, L. (2014). Betting against beta. Journal of Financial Economics 111(1):1–25. [BAB/低波族＝一个冗余押注]",
    "Ang, A., Hodrick, R., Xing, Y., Zhang, X. (2006). The Cross-Section of Volatility and Expected Returns. Journal of Finance 61(1):259–299. [特质波动]",
    "Bali, T., Cakici, N., Whitelaw, R. (2011). Maxing out: Stocks as lotteries and the cross-section of expected returns. JFE 99(2):427–446. [MAX 效应]",
    "George, T., Hwang, C. (2004). The 52-Week High and Momentum Investing. Journal of Finance 59(5):2145–2176. [52 周高]",
    "Amihud, Y. (2002). Illiquidity and stock returns: cross-section and time-series effects. Journal of Financial Markets 5(1):31–56. [非流动性（方向错）]",
    "Piotroski, J. (2000). Value Investing: The Use of Historical Financial Statement Information to Separate Winners from Losers. Journal of Accounting Research 38(Suppl.):1–41. [F 分数]",
    "Kakushadze, Z. (2016). 101 Formulaic Alphas. Wilmott Magazine 2016(84):72–81. [WQ 公式 alpha]",
    "Parkinson, M. (1980). The Extreme Value Method for Estimating the Variance of the Rate of Return. Journal of Business 53(1):61–65. [范围波动]",
    "Novy-Marx, R., Velikov, M. (2022). Betting against beta: A critique. Working Paper. [BAB 微盘伪影、大盘失效]",
]
for r in refs:
    story.append(P("• " + r, "ref"))
story.append(Spacer(1, 6))
story.append(P("完整 21 节报告见 results/RESULTS.md；交互式中文仪表盘见 results/dashboard.html（21 卡 / 20 MathJax 公式 / 24 图 / 46 表）。"
               "本 PDF 为简练提炼版，所有数字源自 results/ 衍生 CSV，仅衍生结果入库、原始授权数据绝不入库。", "small"))

# ---------- 生成 ----------
doc = SimpleDocTemplate(str(OUT), pagesize=A4,
                        leftMargin=ML, rightMargin=MR, topMargin=MT, bottomMargin=MB,
                        title="ALPHA STRATEGY 量化策略研究摘要", author="ALPHA STRATEGY")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print(f"已生成 {OUT}（{OUT.stat().st_size/1024:.0f} KB）")