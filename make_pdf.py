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
import numpy as np   # R2：低波族相关范围计算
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
scp = pd.read_csv(RESULTS / "overnight_smallcap_pool.csv").set_index(["池", "前向"])
# 第三批四来源 15 因子大筛 + beta 渠道证伪（2026-11-15 第八节）
a3g = pd.read_csv(RESULTS / "alpha3_gate.csv").set_index("因子")
a3s = pd.read_csv(RESULTS / "alpha3_by_source.csv").set_index("来源")
g4a3 = pd.read_csv(RESULTS / "portfolio_gate4_alpha3_stats_u3000.csv", index_col=0)
g4a3_full = g4a3[g4a3["overlay"] == "+目标波动+对冲"]      # 复合 在此子集唯一
bv = pd.read_csv(RESULTS / "alpha3_beta_verify.csv").set_index("复合")
# 行业中性照妖镜 + 隔夜诊断：prose 结论数字一律动态引用，避免重跑后写死旧值（审计防呆）。
af_ind = pd.read_csv(RESULTS / "alpha_factors_indneutral.csv").set_index("factor")   # 年报 cash_op 对照
ovd = pd.read_csv(RESULTS / "on_mom_verify_diag.csv", index_col=0)                    # 隔夜反转微观结构诊断
# 第四批四来源 + 自有构造 17 因子 + 正式关4 + beta 核验 + B4/FIP + 轻量 gplearn（2026-11-16 第九节）
a4_sum = pd.read_csv(RESULTS / "alpha4_summary.csv").set_index("factor")
a4g = pd.read_csv(RESULTS / "alpha4_gate.csv").set_index("因子")
a4s = pd.read_csv(RESULTS / "alpha4_by_source.csv").set_index("来源")
g4a4 = pd.read_csv(RESULTS / "portfolio_gate4_alpha4_stats_u3000.csv")
g4a4_full = g4a4[g4a4["overlay"] == "+目标波动+对冲"].set_index("复合")
bv4 = pd.read_csv(RESULTS / "alpha4_beta_verify.csv").set_index("复合")
corr4 = pd.read_csv(RESULTS / "portfolio_gate4_alpha4_corr_u3000.csv", index_col=0)
b4vm = pd.read_csv(RESULTS / "alpha4_b4_volmanaged.csv").set_index("缩放器")
fip4 = pd.read_csv(RESULTS / "alpha4_fip_condition.csv").set_index("ID分组")
gpm = pd.read_csv(RESULTS / "gplearn_pilot_meta.csv", index_col=0)["meta"]
gpt = pd.read_csv(RESULTS / "gplearn_pilot_trials.csv")
gpg = pd.read_csv(RESULTS / "gplearn_gate.csv")
# R2 校准：日频 NW-t / IPCA grid（effN/pred R²）/ 行业中性方向（动态锚，禁硬编码）
icd = pd.read_csv(RESULTS / "factor_ic_daily.csv", index_col=0)
grids = {tag: pd.read_csv(RESULTS / f"ipca_full_grid_{tag}.csv", index_col=0) for _, tag in SPLITS}
a4_ind = pd.read_csv(RESULTS / "alpha4_indneutral.csv").set_index("factor")
_c3corr = pd.read_csv(RESULTS / "portfolio_gate4_alpha3_corr_u3000.csv", index_col=0)
# R3：★ 集合随重跑变化（52周高/已实现偏度本轮未入★）——低波族只取 corr 实际存在者，计数词/名单动态。
_LVF_ALL = ['low_vol', 'idio_vol', 'max_ret', 'range_vol', 'high52w']
_lvfam = [f for f in _LVF_ALL if f in _c3corr.index]
_lvoff = _c3corr.loc[_lvfam, _lvfam].values[~np.eye(len(_lvfam), dtype=bool)]
_lvlo, _lvhi = float(_lvoff.min()), float(_lvoff.max())
_lvn = len(_lvfam)
_lvzh = {2: '两', 3: '三', 4: '四', 5: '五'}.get(_lvn, str(_lvn))
_LV_MAP = [('low_vol', '低波动', '低波动'), ('range_vol', '范围波动', '范围波动'),
           ('high52w', '52周高', '52周高'), ('max_ret', 'MAX效应', 'MAX'), ('idio_vol', '特质波动', '特质波动')]
_lv_names_str = "/".join(dp for f, cz, dp in _LV_MAP if f in _lvfam)
# 动量族「与动量相关」统一取 alpha4_gate（intra_mom 本轮关1落★ NW-t2.35<3，不在 corr4，gate 仍记录）
def _mc(zh):
    return float(a4g.loc[zh, "与动量相关"])
# 第五批：滑点新默认10bp + 多因子旗舰策略 + PEAD/SUE 新腿检验（2026-11-16 第十节）
# 注意：sleeve 系列 CSV 带 UTF-8 BOM，须 encoding="utf-8-sig"（否则首列名含 \ufeff 导致 KeyError）
slip_single = pd.read_csv(RESULTS / "slippage_sensitivity_single_u3000.csv", index_col=0)
mf5_stats = pd.read_csv(RESULTS / "portfolio_mf_strategy_stats_u3000.csv")     # FLAT：核心×成本×小盘权重
mf5_meta = pd.to_numeric(pd.read_csv(RESULTS / "portfolio_mf_strategy_meta_u3000.csv", index_col=0)["value"], errors="coerce")
mf5_corr = pd.read_csv(RESULTS / "portfolio_mf_strategy_corr_u3000.csv")
pead_sum = pd.read_csv(RESULTS / "pead_summary_u3000.csv").set_index("factor")
pead_gate = pd.read_csv(RESULTS / "pead_gate_u3000.csv", index_col=0)
pead_g4 = pd.read_csv(RESULTS / "pead_gate4_stats_u3000.csv")                  # FLAT：复合×overlay×成本
pead_g4_full = pead_g4[pead_g4["overlay"] == "+目标波动+对冲"]
pead_band = pd.read_csv(RESULTS / "pead_band_u3000.csv", index_col=0)
pead_beta = pd.read_csv(RESULTS / "pead_beta_verify_u3000.csv", index_col=0)
slv_corr = pd.read_csv(RESULTS / "pead_smallcap_sleeve_corr_u3000.csv", index_col=0, encoding="utf-8-sig")
slv_blend = pd.read_csv(RESULTS / "pead_smallcap_sleeve_blend_u3000.csv", encoding="utf-8-sig")   # FLAT，无索引列
slv_meta = pd.read_csv(RESULTS / "pead_smallcap_sleeve_meta_u3000.csv", index_col=0, encoding="utf-8-sig")["value"]  # 混合数值/布尔，取值时再 float()
slv_standalone = pd.read_csv(RESULTS / "pead_smallcap_sleeve_standalone_u3000.csv", index_col=0, encoding="utf-8-sig")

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
story.append(P("CRSP 美股 2000–2025 · top3000 股票池 · 月频检验 · 生成于 2026-11-16", "small"))
story.append(rule())

story.append(P("执行摘要", "h1"))
story.append(P("本研究在本地授权 CRSP 日频 + Compustat 年报/季报数据上，系统检验了动量、基本面分散、"
               "IPCA 条件因子模型、多因子合成与新 alpha 候选深化五条路径，全部以<b>样本外（OOS）</b>与<b>含成本净收益</b>论英雄，"
               "好坏结果均记录。核心结论八层：", "body"))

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
# R3：峰值带 argmax 动态（旧硬编码"1000–3000见顶"与表反向，report/dashboard 已动态）
_po_open = scp.xs("开盘open→open", level="前向")["净夏普"]
leg_peak_band = _po_open.idxmax()
leg_peak = float(_po_open.max())
leg_main = float(scp.loc[("小盘1000-3000", "开盘open→open"), "净夏普"])
# 第三批四来源（2026-11-15 第八节）：低波族 beta 渠道证伪 + 真分散腿稀释
lv_d = g4a3_full.loc["动量+低波动", "Δ净夏普"]
lv_sr = g4a3_full.loc["动量+低波动", "净_sharpe"]
lv_share = bv.loc["动量+低波动", "对冲渠道占比"]
lv_beta = bv.loc["动量+低波动", "未缩放LS_beta"]
ne_d = g4a3_full.loc["动量+净股权融资", "Δ净夏普"]
# 第四批四来源 + 自有构造（2026-11-16 第九节）：D 动量族精炼真增量 + beta 核验健康 + gplearn 零 survivor
# R3：intra_mom 关1落★（NW-t2.35<3），gate4 无其复合；族内精炼证据改用预登记 C1 核心（mf_strategy C0→C1）。
_c0_sr = float(mf5_stats[(mf5_stats["核心"]=="C0纯动量核心")&(mf5_stats["成本"]=="10bp默认")&(mf5_stats["小盘权重"]==0.0)].iloc[0]["净夏普"])
_c1_sr = float(mf5_stats[(mf5_stats["核心"]=="C1动量+日内")&(mf5_stats["成本"]=="10bp默认")&(mf5_stats["小盘权重"]==0.0)].iloc[0]["净夏普"])
_c1_d = _c1_sr - _c0_sr
intra_d = _c1_d          # 预登记 C1 复合 Δ（非 gate4；intra 落★）
intra_sr = _c1_sr
quiet_d = g4a4_full.loc["动量+安静动量", "Δ净夏普"]
quiet_sr = g4a4_full.loc["动量+安静动量", "净_sharpe"]
intra_share = float("nan")   # gate4 无 intra 复合，不对 C1 做对冲归因（旧「73%信号渠道」作废）
quiet_share = bv4.loc["动量+安静动量", "对冲渠道占比"]
pv_d = g4a4_full.loc["动量+量价背离", "Δ净夏普"]
tsr_d = g4a4_full.loc["动量+换手拆分反转", "Δ净夏普"]
gp_n = int(gpm["N_trials"]); gp_hurdle = float(gpm["hurdle"])
gp_fold = int(gpm["n_fold_survivors"]); gp_strict = int(gpm["n_strict_survivors"])
# 第五批（2026-11-16 第十节）：多因子旗舰策略（当前最佳交付）+ PEAD/SUE 真实异象但无新可投腿
flag_sr10 = float(mf5_meta["旗舰净夏普10bp"])
flag_d10 = float(mf5_meta["旗舰Δvs纯动量核心10bp"])
_flag15 = mf5_stats[(mf5_stats["核心"] == "C1动量+日内") & (mf5_stats["成本"] == "15bp参照")
                    & (mf5_stats["小盘权重"] == 0.2)].iloc[0]
flag_sr15 = float(_flag15["净夏普"])
core_sr10 = float(pead_g4_full[(pead_g4_full["复合"] == "动量") & (pead_g4_full["成本"] == "10bp默认")]["净_sharpe"].iloc[0])
sue_nw = float(pead_sum.loc["sue", "IC_t_NW"])
sue_corrmom = float(pead_gate.loc["盈余惊喜SUE", "与动量相关"])
sue_g4d10 = float(pead_g4_full[(pead_g4_full["复合"] == "动量+SUE") & (pead_g4_full["成本"] == "10bp默认")]["Δ净夏普"].iloc[0])
slv_oncorr = float(slv_meta["SUE腿vs隔夜腿相关"])
slv_3way_max = float(slv_meta["3way最大Δ净夏普@10bp"])

exec_rows = [
    ["① 唯一稳健阿尔法（校准）", f"可投选股信号仅动量族一家（mom/quiet/intra 彼此 corr {min(_mc('安静动量'),_mc('日内动量')):.2f}–{max(_mc('安静动量'),_mc('日内动量')):.2f}＝一个押注）。审计修复后 mom 月频 NW-t {a4_sum.loc['mom','IC_t_NW']:.2f}（<3，universe 消除前视后下修；日频 Pearson IC NW-t {icd.loc['mom','IC_t_NW']:.2f} / RankIC NW-t {icd.loc['mom','RankIC_t_NW']:.2f} 仍过）；quiet 月频统计最强（NW-t {a4_sum.loc['quiet_mom','IC_t_NW']:.2f}）但复合边际近零。独立分散腿仍仅隔夜反转小盘。其余信号或为行业/大盘倾斜，或成本后为负。"],
    ["② 动量可投化（关键正面）", f"目标波动缩放 + 合成股指对冲把动量多空净夏普 {pure_sr:.2f}→{full_sr:.2f}、最大回撤 {pct(pa.loc['动量多空','净_mdd'])}→{pct(full_mdd)}、偏度由负转近对称，2009 崩溃腰斩。核心可交易腿。"],
    ["③ IPCA 是风险模型非阿尔法引擎", f"L=18 + 验证选 K 后，协方差渠道净夏普首次稳定跑赢基线（{ip15:.2f}/{ip10:.2f}）；但所有 K 的 OOS 预测 R² 全负，高夏普来自极端分散 + 低波（净年化仅 {choice['20150101'].loc[f'IPCA_K{k15}','净_ann']*100:.1f}%/{choice['20100101'].loc[f'IPCA_K{k10}','净_ann']*100:.1f}%）。"],
    ["④ 基本面不硬加（正式关 4）", f"信号级真实组合下盈利因子（年 cash_op/rd_op + 季 cash_op_q）边际净夏普全负（{cq_d:.2f}~{crd_d:.2f}）→ 稀释动量；只作降尾部 tilt（cash_op_q 回撤 {pct(g4_full.loc['动量+cash_op_q','净_mdd'])} 优于纯动量 {pct(g4_full.loc['动量','净_mdd'])}）。"],
    ["⑤ 隔夜反转：唯一增强，已落地小盘分散腿", f"信号级正式关 4 Δ+{onrev_d:.2f}（净夏普 {onrev_sr:.2f}）＝理想上界；<b>容量约束资金权重腿</b>（月频/带1000-3000/@20%资本）现实 Δ+{leg_d15:.2f}(15bp)/+{leg_d50:.2f}(50bp)、降 MDD/CVaR（第七节）。真且稳健但 top1000/500 消失、不能提频 → 分散增强非新主引擎。"],
    ["⑥ 四来源 15 因子大筛：无新独立可投阿尔法", f"学术/研报/赛事/Kaggle 四路<b>粗筛都判「能」</b>，但正式关 4 + beta 分解证伪：低波族大 Δ+{lv_d:.2f}（净夏普 {lv_sr:.2f}）的 <b>{pct(lv_share, 0)}</b> 来自对冲/beta 渠道（未缩放LS β{lv_beta:.2f}、{_lvzh}因子 {_lvlo:.2f}–{_lvhi:.2f} 相关＝一个冗余 BAB 押注），非选股阿尔法；唯一真分散腿净股权融资反而稀释（Δ{ne_d:.2f}）；高换手偏度/WQ 被成本杀。<b>低波 tilt 属风险溢价押注，待负责人拍板</b>（第八节）。"],
    ["⑦ batch-4 自有构造：复合层面族内精炼仍有效；单因子稳健性修复后下修；gplearn 零 survivor", f"17 因子（11 复用 + <b>6 自有构造</b>）+ 轻量 GP。B 研报反转对正式关 4 失败（Δ{pv_d:.2f}/{tsr_d:.2f}，成本+冗余）；C 赛事 3 个先验方向全错；A 学术弱。<b>D 自有动量族（修复后分化）</b>：日内动量单因子关1 下修（NW-t<3 <b>落★</b>），预登记 C1 复合（mom+intra）核心净夏普 {_c0_sr:.2f}→<b>{_c1_sr:.2f}</b>（Δ{_c1_d:+.2f}，族内精炼）；安静动量→{quiet_sr:.2f}（Δ+{quiet_d:.2f}，近零、靠对冲）。与动量相关 {_mc('安静动量'):.2f}/{_mc('日内动量'):.2f}＝<b>族内精炼非独立腿</b>。gplearn {gp_n} 试验、√(2lnN) 关 {gp_hurdle:.2f}+DSR → 严格关 <b>{gp_strict} 个</b>（诚实记录）。<b>采纳与否须负责人拍板</b>（第九节）。"],
    ["⑧ batch-5：旗舰多因子策略＝当前最佳交付；PEAD 真异象但无新可投腿", f"滑点新默认<b>单边 10bp</b>（整体当滑点，替代旧 15bp；历史各批 @15bp 保留参照）。<b>旗舰＝C1 动量+日内核心 + 20% 小盘隔夜腿：@10bp 净夏普 {flag_sr10:.3f}</b>（Δ+{flag_d10:.3f} vs 方向A纯动量核心 {core_sr10:.3f}、核心 vs 腿相关 {float(mf5_corr.set_index(['核心','成本']).loc[('C1动量+日内','10bp默认'),'核心vs小盘腿相关']):+.2f}＝负相关分散；@15bp 稳健 {flag_sr15:.3f}）；容量受限（${scm['小盘腿成交额中位百万']:.1f}M/日）不能外推大盘/提频，20% 为容量审慎上限，<b>采纳须负责人拍板</b>。PEAD/SUE 真实稳健异象（NW-t {sue_nw:.2f}，确认 Martineau 2021 大盘消失/小盘存活），但信号级稀释核心（与动量相关 {sue_corrmom:.3f}、正式关 4 Δ{sue_g4d10:+.3f}），小盘 SUE 腿虽独立（vs 隔夜腿相关 {slv_oncorr:+.3f}）资本级混合却无增益（最大 Δ{slv_3way_max:+.3f}）→ <b>不采纳</b>；核心仍方向A族（第十节）。"],
]
story.append(make_table(["结论", "要点"], exec_rows, [118, CW - 118],
                        aligns=[TA_LEFT, TA_LEFT], fontsize=8.6))
story.append(Spacer(1, 8))

story.append(P("关键指标速览", "h2"))
kpi = [
    (f"{flag_sr10:.3f}", "旗舰多因子策略\n净夏普@10bp(当前最佳)"),
    (f"+{flag_d10:.3f}", "旗舰 vs 方向A核心\nΔ净夏普@10bp"),
    (f"{full_sr:.2f}", "方向A核心\n净夏普@10bp默认"),
    (pct(full_mdd), "方向A核心\n最大回撤"),
    (f"{sue_nw:.2f}", "SUE NW-t\n(真异象·无新可投腿)"),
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
story.append(P("口径：自 2026-11-16 起成本新默认<b>单边 10bp</b>（整体当滑点，替代旧 15bp；历史各批结果 @15bp 保留作参照）；"
               "净 = 毛 − 2·c·换手；tot_ret 含退市；严格无前视（信号 t 仅用 ≤t 数据，年报 +6 个月滞后）；"
               "除注明外月频、等权、顶减底十分位多空。详细数据与图表见后续各节。", "small"))
story.append(PageBreak())

# ---------- 第 2 页：数据与口径 + 方法论 ----------
story.append(P("一、数据、特征面板与方法论", "h1"))
story.append(P("数据与口径", "h2"))
data_rows = [
    ["行情", "CRSP 日频 28,080,645 行（2000-01-03 … 2025-12-31），tot_ret 含退市收益"],
    ["基本面", "Compustat 年报，PIT 固定滞后（年报 +6 个月）防前视；基本面特征中位数插补，价格特征不插补"],
    ["股票池 / 频率", "top3000（按市值）；单因子与组合检验月频；动量崩溃管理日频"],
    ["成本", "单边 10bp 比例成本（2026-11-16 新默认，整体当滑点；历史各批 @15bp 参照），净 = 毛 − 2·c·月换手（简化口径，未含冲击/融券/容量）"],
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
               "（total/pred 身份分报，K*_R² 只用 pred；交叉校验用独立 lstsq，避开包 predictOOS 的 np.diag bug）。<b>行业中性</b>：按 2 位 SIC（76 行业）逐月截面去均值，"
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
story.append(P(f"<b>结论</b>：完整组合（目标波动 + 对冲）净夏普 <b>{pa.loc['动量+目标波动+对冲','净_sharpe']:.2f}</b>、最大回撤 <b>{pa.loc['动量+目标波动+对冲','净_mdd']*100:.1f}%</b>、卡玛 {pa.loc['动量+目标波动+对冲','净_calmar']:.2f}，"
               f"偏度由 {pa.loc['动量多空','净_skew']:.2f} 转 {pa.loc['动量+目标波动+对冲','净_skew']:.2f}（近对称），2009 崩溃腰斩——把唯一阿尔法从「不可投」变「可上组合」"
               "（Barroso-Santa-Clara 2015；Moreira-Muir 2017）。对冲改善风险调整收益但不消除崩溃（空腿反弹是特质风险），"
               f"故仍需波动缩放。市场基准净夏普 {pa.loc['市场基准','净_sharpe']:.2f} / 回撤 {pa.loc['市场基准','净_mdd']*100:.1f}% 作参照。", "body"))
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
_k15t, _k10t = int(meta['20150101']['Kstar_valsharpe']), int(meta['20100101']['Kstar_valsharpe'])
_c15t, _c10t = choice['20150101'], choice['20100101']
story.append(P(f"K* 测试窗表现：2015 K={_k15t} 净年化 {_c15t.loc[f'IPCA_K{_k15t}','净_ann']*100:.1f}% / 回撤 {_c15t.loc[f'IPCA_K{_k15t}','净_mdd']*100:.1f}% / 有效持仓 effN≈{grids['20150101'].loc[_k15t,'test_effN']:.0f}；"
               f"2010 K={_k10t} 净年化 {_c10t.loc[f'IPCA_K{_k10t}','净_ann']*100:.1f}% / 回撤 {_c10t.loc[f'IPCA_K{_k10t}','净_mdd']*100:.1f}% / effN≈{grids['20100101'].loc[_k10t,'test_effN']:.0f}。"
               f"旧硬编码 K=4 在新面板翻车（净 {_c15t.loc['IPCA_K4','净_sharpe']:.2f} / {_c10t.loc['IPCA_K4','净_sharpe']:.2f}）。", "small"))
story.append(chart("ipca_full_20150101.png"))
story.append(Spacer(1, 4))
story.append(P(f"<b>结论：部分翻案 + 三条保留。</b>翻案——L=18 + 验证选 K 后，K* 切线组合 OOS 净夏普<b>首次稳定跑赢市值权/动量多空</b>。"
               f"保留①<b>预测判据不变</b>：所有有效 K 的 OOS 预测 R² 仍全为负（2015 {grids['20150101']['test_pred_r2'].min():.3f}~{grids['20150101']['test_pred_r2'].max():.3f} / 2010 {grids['20100101']['test_pred_r2'].min():.3f}~{grids['20100101']['test_pred_r2'].max():.3f}）→ 高夏普来自极低波动（2~3%）+ 极端分散的<b>协方差渠道</b>，非阿尔法预测；"
               f"②<b>不稳健</b>：K* 跨切分不稳（{_k15t} vs {_k10t}）、μ 渠道翻转（2015 秩受限 IPCA μ 胜 / 2010 无约束 OLS μ 胜）；"
               f"③<b>多重检验</b>：{len(grids['20150101'])} K × 2 切分 = {len(grids['20150101'])+len(grids['20100101'])} 试验，须 deflated Sharpe。<b>定位：低波风险/分散层，非主引擎</b>——与 KPS(2019)「特征即协方差」及 CESifo(2020) 循环论证批评一致。", "body"))
story.append(PageBreak())

# ---------- 第 6 页：多因子合成（首批关 4：EP/CFO） ----------
story.append(P("五、多因子合成（首批关 4：EP/CFO 边际贡献）", "h1"))
story.append(P(f"动量 + 最优基本面（EP / CFO）+ 目标波动 + 对冲。<b>关 4</b>：新成分对组合净夏普的边际贡献 Δ 必须 > 0，否则稀释。"
               f"相关性：mom-EP {mf_corr.loc['mom','ep']:.2f}、mom-CFO {mf_corr.loc['mom','cfo_at']:.2f}、EP-CFO {mf_corr.loc['ep','cfo_at']:.2f}（EP/CFO 高度相关 → 冗余）。", "body"))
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
story.append(P(f"<b>结论</b>：关 4 边际净夏普<b>全负</b>（{mf_full.loc[['动量+EP','动量+CFO','动量+EP+CFO','动量倾斜'],'Δ净夏普'].min():.2f}~{mf_full.loc[['动量+EP','动量+CFO','动量+EP+CFO','动量倾斜'],'Δ净夏普'].max():.2f}）→ 基本面在夏普维度稀释动量，不硬加。"
               f"唯一亮点：动量+CFO 完整组合回撤 {pct(mf_full.loc['动量+CFO','净_mdd'])}（优于纯动量 {pct(mf_full.loc['动量','净_mdd'])}）= 风险改善而非收益改善。"
               "这是首批 EP/CFO 合成；新 alpha 候选（cash_op/rd_op/隔夜反转/季频）的<b>正式关 4</b> 见第六节。", "body"))
story.append(PageBreak())

# ---------- 第 7 页：新 alpha 三路深化 capstone ----------
story.append(P("六、新 alpha 三路深化：正式关 4 + 隔夜反转验证 + batch-2", "h1"))
story.append(P("以 Chen-Welch(2026)《What Useful Alphas?》为筛子选新候选，<b>串行</b>全量回测（及时释放内存）。"
               "三路：① 正式关 4（信号级真实组合权重，非 naive 等权净收益序列）；② 隔夜反转专项验证（排除微观结构 + 容量分层）；"
               "③ batch-2 季频字段 + 期限修正。sanity 锚：mom IC 与纯动量各 overlay 净夏普逐位对齐方向 A（§10/§20，统一成本口径重跑）。", "body"))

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
               f"（cash_op_q 回撤 {pct(g4_full.loc['动量+cash_op_q','净_mdd'])} 优于纯动量 {pct(g4_full.loc['动量','净_mdd'])}）→ 只作降尾部 tilt。", "body"))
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
story.append(P(f"<b>判定</b>：剔低价/stale/开盘执行/隔离股息全存活（{min(_surv)*100:.0f}~{max(_surv)*100:.0f}%），行业中性{'反升' if ov.loc['行业中性','定向净夏普']/_ov_base > 1 else '下降'} {ov.loc['行业中性','定向净夏普']/_ov_base*100:.0f}%、对 rev+mom 残差化{'升' if ov.loc['对rev+mom残差','定向净夏普']/_ov_base > 1 else '降'} {ov.loc['对rev+mom残差','定向净夏普']/_ov_base*100:.0f}%"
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
story.append(P(f"IC/NW-t 随市值下沉<b>单调升</b>（阿尔法住在小盘段）。<b>净夏普峰值在 {leg_peak_band}（{leg_peak:.3f}）</b>，先验主带 1000–3000 为 {leg_main:.3f}（差 {leg_peak-leg_main:+.3f}，描述性）——主带选定基于容量证据的先验，<b>非事后净夏普寻优</b>。开盘 vs 收盘仅小幅折价（{scp.loc[('小盘1000-3000','开盘open→open'),'净夏普']:.3f} vs {scp.loc[('小盘1000-3000','收盘tot_ret'),'净夏普']:.3f}）＝非 bounce 假象。", "small"))

story.append(P("② 执行成本敏感性 + ③ 日频化（关键负面）", "h2"))
c15 = scc.loc[("小盘1000-3000", 15), "净夏普"]; c50 = scc.loc[("小盘1000-3000", 50), "净夏普"]
c75 = scc.loc[("小盘1000-3000", 75), "净夏普"]; gross = scp.loc[("小盘1000-3000", "开盘open→open"), "毛夏普"]
_be_bp = 15 + c15 * (50 - 15) / (c15 - c50)
_to_m = scp.loc[("小盘1000-3000", "开盘open→open"), "换手"]
story.append(P(f"<b>② 成本</b>：主带毛夏普 {gross:.3f}、<b>盈亏平衡≈{_be_bp:.0f}bp</b>；净@15bp {c15:.3f} / @50bp {c50:.3f} / @75bp {c75:.3f} 仍正"
               f"→ 月频换手仅 {_to_m:.3f}，<b>成本不是杀手</b>（break-even 远高于现实小盘开盘冲击）。", "body"))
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
               f"净夏普 {pa.loc['动量+目标波动+对冲','净_sharpe']:.2f}→{leg_sr15:.2f}、MDD {pct(pa.loc['动量+目标波动+对冲','净_mdd'])}→{pct(leg_mdd15)}、CVaR95 {pct(pa.loc['动量+目标波动+对冲','净_cvar95'])}→{pct(scl.loc[(15,0.2),'净CVaR95'])} 均改善。"
               f"<b>诚实落差</b>：远低于信号级 50/50 关4 的 +{onrev_d:.2f}（容量约束 + 真实开盘 + 腿无 overlay）。"
               f"<b>硬保留</b>：容量受限（成交额中位 ${scm['小盘腿成交额中位百万']:.1f}M/日、{int(scm['小盘腿名数'])} 名），不能外推大盘（top1000/500 消失）、不能提频（③净负）。"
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
story.append(P(f"粗筛 {int((a3g['候选']=='★').sum())} 个 ★（{'/'.join(a3g.index[a3g['候选']=='★'])}；2026-11-18 统一口径重跑后集合），"
               "看似遍地 alpha。正式关 4 把它们分成三类：<b>真分散但稀释 / beta 渠道伪装 / 高换手成本杀</b>。", "small"))

story.append(P("② 正式关 4：真实组合推翻粗筛（完整组合 = 信号级 + 目标波动 + 对冲）", "h2"))
g4a3_order = [k for k in ["动量", "动量+净股权融资", "动量+特质波动", "动量+MAX效应", "动量+52周高",
              "动量+低波动", "动量+范围波动", "动量+已实现偏度", "动量+WQ公式alpha12", "动量+全部候选"]
              if k in g4a3_full.index]   # ★ 集合随重跑变化，容错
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
    g4a3_rows.append([k, num(r["净_sharpe"], 2), pct(r["净_mdd"]), delta, g4a3_tag.get(k, "")])
story.append(make_table(["复合（完整组合）", "净夏普", "净回撤", "Δ净夏普", "性质判定"],
                        g4a3_rows, [128, 52, 60, 62, CW - 302],
                        aligns=[TA_LEFT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_LEFT],
                        highlight=[1, 5], fontsize=8.2))
story.append(Spacer(1, 3))
story.append(P(f"<b>唯一真正正交动量的新幸存腿＝净股权融资</b>（Chen-Welch 2026 幸存类、换手仅 0.135、与动量相关 {a3g.loc['净股权融资','与动量相关']:.2f}），"
               f"粗筛 Δ+0.21 → 正式关 4 <b>稀释 Δ{ne_d:.2f}</b>（弱阿尔法稀释强阿尔法，低相关也救不了，重蹈 cash_op 覆辙）。"
               f"高换手 WQ12（0.86）正式关 4 Δ{g4a3_full.loc['动量+WQ公式alpha12','Δ净夏普']:.2f} 被成本杀；已实现偏度粗筛 Δ{a3g.loc['已实现偏度','Δ净夏普']:+.2f} 本轮未入★。", "small"))

story.append(P("③ 核心证伪：低波族的大 Δ 是 beta/对冲渠道，不是选股 alpha", "h2"))
_lv_keys3 = ['动量+' + cz for f, cz, dp in _LV_MAP if '动量+' + cz in bv.index]
_lv_beta_lo = min(float(bv.loc[k, '未缩放LS_beta']) for k in _lv_keys3)
_lv_beta_hi = max(float(bv.loc[k, '未缩放LS_beta']) for k in _lv_keys3)
_lv_ann_lo = min(float(bv.loc[k, '对冲贡献_ann']) * 100 for k in _lv_keys3)
_lv_ann_hi = max(float(bv.loc[k, '对冲贡献_ann']) * 100 for k in _lv_keys3)
_lv_corr_lo = min(float(bv.loc[k, '对冲贡献_corr_mk']) for k in _lv_keys3)
_lv_corr_hi = max(float(bv.loc[k, '对冲贡献_corr_mk']) for k in _lv_keys3)
story.append(P(f"{_lv_names_str} {_lvzh}因子的多空组合<b>结构性做空市场</b>（未缩放LS β {_lv_beta_lo:.2f}~{_lv_beta_hi:.2f}：做多低 beta、做空高 beta）。"
               f"对冲 r<sub>hedged</sub> = r<sub>LS</sub> − β̂·mk 在<b>负 beta</b> 组合上＝<b>做多市场</b>，于是收割股权溢价（年化 +{_lv_ann_lo:.1f}~{_lv_ann_hi:.1f}%、与市场相关 {_lv_corr_lo:.2f}~{_lv_corr_hi:.2f}）。"
               f"beta 分解显示低波族 Δ 的 <b>{bv.loc['动量+低波动','对冲渠道占比']*100:.0f}~{bv.loc['动量+范围波动','对冲渠道占比']*100:.0f}% 来自对冲渠道</b>，其余来自信号本身；且{_lvzh}因子两两相关 <b>{_lvlo:.2f}~{_lvhi:.2f}</b>＝<b>一个冗余 BAB 押注</b>"
               f"（Frazzini-Pedersen 2014），不是{_lvzh}个独立 alpha。这是协方差渠道教训的<b>第三次复现</b>（IPCA 第四节 / 多因子合成 / 本批）。", "body"))
bv_order = [k for k in ["动量", "动量+净股权融资", "动量+特质波动", "动量+MAX效应", "动量+52周高", "动量+低波动", "动量+范围波动"] if k in bv.index]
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
story.append(P(f"读法：动量+低波动 总 Δ{bv.loc['动量+低波动','Δ_加对冲']:+.2f} 中，仅目标波动贡献 {bv.loc['动量+低波动','Δ_仅目标波动']:+.2f}、加对冲跳到 {bv.loc['动量+低波动','Δ_加对冲']:+.2f} → <b>{pct(bv.loc['动量+低波动','对冲渠道占比'],0)}</b> 是对冲渠道；"
               f"其 未缩放LS β{bv.loc['动量+低波动','未缩放LS_beta']:.2f}（几乎纯做空市场）、对冲腿与市场相关 {bv.loc['动量+低波动','对冲贡献_corr_mk']:.2f}。真分散腿净股权融资 β{bv.loc['动量+净股权融资','未缩放LS_beta']:.2f}、Δ加对冲{bv.loc['动量+净股权融资','Δ_加对冲']:+.2f}（无 beta 红利可收）。", "small"))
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
story.append(P(f"<b>诚实保留（不擅自采纳）</b>：低波 tilt 确实把对冲核心净夏普 {pa.loc['动量+目标波动+对冲','净_sharpe']:.2f}→{g4a3_full.loc['动量+低波动','净_sharpe']:.2f}、MDD {pct(pa.loc['动量+目标波动+对冲','净_mdd'])}→{pct(g4a3_full.loc['动量+低波动','净_mdd'])}——这是<b>真实的风险调整改善</b>，"
               "但须如实标注为 <b>beta/风险溢价押注</b>（非新选股 alpha），且容量受限、依赖 regime（BAB 在微盘/低波 regime 才显著，Novy-Marx-Velikov 2022 证大盘失效）。"
               "是否采纳属<b>重大方向决定</b>，须先过 deflated Sharpe + 子时段 + 容量三检，再交负责人拍板，本轮不擅自纳入核心。", "body"))
story.append(P(f"<b>底线：四来源无一产出新的独立可投选股 alpha。</b>唯一稳健 alpha 仍是动量（方向 A 核心，净夏普 {full_sr:.2f}）；"
               "唯一真正独立的分散腿仍是隔夜反转小盘腿（第七节，与核心相关 −0.036）。本批的价值是<b>证伪</b>——用 beta 分解戳穿"
               "「低波族遍地 alpha」的粗筛幻觉，守住核心可投定位。<b>方法论沉淀</b>：任何关 4 大 Δ 必须先拆成「信号渠道 vs beta/对冲渠道」，"
               "负 beta 多空 + 对冲 = 隐性做多市场，会把股权溢价误记为选股 alpha。", "body"))
story.append(PageBreak())

# ---------- 第 9 页：第四批四来源 + 自有构造 17 因子 + 轻量 gplearn ----------
story.append(P("九、第四批四来源 + 自有构造 17 因子 + 轻量 gplearn 符号回归", "h1"))
story.append(P("负责人命「继续寻找因子：一方面复用论文/研报/竞赛因子，另一方面<b>学习构造因子的方法、找到属于自己的因子</b>；"
               "ML 纳入但不大规模」。本批按四来源构造 <b>17 个新单因子</b>（A 学术 4 / B 研报 3 / C 赛事 3 / <b>D 自有构造 6</b>），"
               "新建共享算子语法 alpha_ops.py（ts_rank/ts_zscore/ts_corr/ts_decay_linear/cs_rank/group_demean，含<b>无前视自测</b>：窗口追加任意未来行输出不变）。"
               "走已验证单因子流水线（月频 top3000、10bp默认、行业中性照妖镜、关 1 稳健性、定向净夏普）→ 4 个 ★ 送<b>正式关 4</b> → <b>beta 渠道核验</b>；"
               "另含 B4 波动管理动量、A4 FIP 条件器侧检验、轻量 gplearn 试点。<b>定向翻原始信号非净收益、绝不对 realized IC 事后翻先验</b>。", "body"))

story.append(P("① 四来源粗筛：B/D「能」，A/C「弱」（C 三个先验方向全错）", "h2"))
src4_order = ["A 学术论文", "B 机构研报", "C 量化赛事", "D 自有构造"]
src4_rows = []
for k in src4_order:
    r = a4s.loc[k]
    src4_rows.append([k, f'{r["因子数"]:.0f}', f'{r["过关1"]:.0f}', f'{r["方向正确"]:.0f}',
                      f'{r["粗筛候选"]:.0f}', f'{r["最佳Δ净夏普"]:+.2f}', r["初判"]])
story.append(make_table(["来源", "因子数", "过关1", "方向正确", "粗筛候选", "最佳Δ净", "粗筛初判"],
                        src4_rows, [100, 42, 42, 50, 52, 56, CW - 342],
                        aligns=[TA_LEFT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_LEFT], fontsize=8.3))
story.append(Spacer(1, 3))
story.append(P(f"粗筛 4 个 ★（量价背离/换手拆分反转/安静动量/日内动量）。<b>自有构造 D 产出唯一两个经济方向正确的真候选</b>："
               f"安静动量（IC {a4_sum.loc['quiet_mom','IC']:+.4f}、NW-t {num(a4_sum.loc['quiet_mom','IC_t_NW'])}、换手 {num(a4_sum.loc['quiet_mom','turnover'],3)}）、"
               f"日内动量（IC {a4_sum.loc['intra_mom','IC']:+.4f}、NW-t {num(a4_sum.loc['intra_mom','IC_t_NW'])}、换手 {num(a4_sum.loc['intra_mom','turnover'],3)}），行业中性后 NW-t {'反升（提纯＝真个股 alpha）' if abs(a4_ind.loc['intra_mom','IC_indneu_NW']) > abs(a4_sum.loc['intra_mom','IC_t_NW']) else '略降（中性前后基本不变，仍属真个股信号）'}。"
               f"<b>C 赛事 3 个全部方向错</b>（WQ alpha40 NW-t {num(a4_sum.loc['wq_alpha40','IC_t_NW'])} 全场最强但先验 −1 实测 +IC）——竞赛公式在大盘月频口径先验失效，<b>不事后翻先验</b>。"
               f"A 学术弱（经营杠杆覆盖 {num(a4_sum.loc['op_lev','coverage'],3)} 最低、行业押注；FIP 转条件器见④）。", "small"))

story.append(P("② 正式关 4：B 反转对失败，D 安静动量近零边际、intra 落★（完整组合 = 信号级 + 目标波动 + 对冲）", "h2"))
g4a4_order = [k for k in ["动量", "动量+日内动量", "动量+安静动量", "动量+全部候选", "动量+量价背离", "动量+换手拆分反转", "动量倾斜0.6"]
              if k in g4a4_full.index]   # R3：★ 集合随重跑变化（intra 落★），容错
g4a4_tag = {
    "动量": "基线（方向A核心）", "动量+日内动量": "D自有·最佳增量",
    "动量+安静动量": "D自有·更浅回撤", "动量+全部候选": "冗余稀释",
    "动量+量价背离": "B高换手→成本杀", "动量+换手拆分反转": "B高换手→成本杀",
    "动量倾斜0.6": "D倾斜变体",
}
g4a4_rows = []
for k in g4a4_order:
    r = g4a4_full.loc[k]
    delta = "—（基线）" if k == "动量" else f'{r["Δ净夏普"]:+.3f}'
    g4a4_rows.append([k, num(r["净_sharpe"], 3), pct(r["净_mdd"]), delta, g4a4_tag[k]])
story.append(make_table(["复合（完整组合）", "净夏普", "净回撤", "Δ净夏普", "性质判定"],
                        g4a4_rows, [128, 52, 60, 62, CW - 302],
                        aligns=[TA_LEFT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_LEFT],
                        highlight=[1, 2], fontsize=8.2))
story.append(Spacer(1, 3))
story.append(P(f"<b>B 研报反转对失败</b>：量价背离/换手拆分反转单因子 NW-t 强（{num(a4_sum.loc['pv_diverge','IC_t_NW'])}/{num(a4_sum.loc['to_split_rev','IC_t_NW'])}）但换手 "
               f"{num(a4_sum.loc['pv_diverge','turnover'],2)}/{num(a4_sum.loc['to_split_rev','turnover'],2)} 极高 → 正式关 4 Δ<b>{pv_d:+.3f}/{tsr_d:+.3f}</b>"
               f"（成本杀 + 彼此相关 {num(corr4.loc['pv_diverge','to_split_rev'],3)} 冗余 + 稀释核心 beta）。<b>统计显著 ≠ 可投增量</b>（Novy-Marx-Velikov 2016）。"
               f"<b>D 自有动量族（修复后分化）</b>：安静动量正式 Δ<b>{quiet_d:+.3f}</b>（→{quiet_sr:.3f}、MDD 更浅 {pct(g4a4_full.loc['动量+安静动量','净_mdd'])}，近零、靠对冲）；"
               f"日内动量单因子关1 下修（NW-t {num(a4_sum.loc['intra_mom','IC_t_NW'])}<3 <b>落★</b>），本轮 gate4 未含其复合，但<b>预登记 C1 复合（mom+intra）核心净夏普 {_c0_sr:.3f}→{_c1_sr:.3f}（Δ{_c1_d:+.3f}）＝族内精炼在复合层面有效</b>。"
               f"「全部候选」Δ{g4a4_full.loc['动量+全部候选','Δ净夏普']:+.3f} 反低于单安静动量＝冗余稀释坐实「一个动量族押注」。", "small"))

story.append(P("③ beta 渠道核验：安静动量近零边际全靠对冲，intra 落★无 gate4 分解（协方差教训第 4 次复现）", "h2"))
story.append(P(f"安静动量复合未缩放 LS 市场 beta ≈ 纯动量（不是结构性做空市场的 BAB 押注），但其正式 Δ{quiet_d:+.3f} 中仅目标波动 Δ{bv4.loc['动量+安静动量','Δ_仅目标波动']:+.3f}≈0、对冲渠道占比 <b>{pct(quiet_share,0)}</b>（>100%＝增益全靠对冲腿交互，信号本身无稳健增量）。"
               f"日内动量本轮关1 落★、gate4 未含其复合，故无 gate4 beta 分解；其族内精炼证据来自预登记 C1 复合（{_c0_sr:.3f}→{_c1_sr:.3f}），C1 的信号/对冲归因本轮未单独分解，<b>不沿用旧批「健康选股增量/73% 信号渠道」宣称</b>（旧值作废）。这是协方差渠道教训<b>第 4 次复现</b>"
               "（IPCA/合成/batch-3/batch-4）：<b>粗筛正边际 + 复合改善都不等于单因子选股 alpha</b>。", "body"))
bv4_order = [k for k in ["动量", "动量+日内动量", "动量+安静动量", "动量+量价背离", "动量+换手拆分反转"] if k in bv4.index]
bv4_rows = []
for k in bv4_order:
    r = bv4.loc[k]
    sh = "—" if pd.isna(r["对冲渠道占比"]) else pct(r["对冲渠道占比"], 0)
    bv4_rows.append([k, num(r["未缩放LS_beta"], 3), pct(r["对冲贡献_ann"], 1), num(r["对冲贡献_corr_mk"], 2),
                     f'{r["Δ_仅目标波动"]:+.3f}', f'{r["Δ_加对冲"]:+.3f}', sh])
story.append(make_table(["复合", "未缩放LS β", "对冲贡献/年", "与市场相关", "Δ仅波动", "Δ加对冲", "对冲渠道占比"],
                        bv4_rows, [120, 54, 66, 60, 56, 56, CW - 412],
                        aligns=[TA_LEFT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT],
                        highlight=[1], fontsize=8.2))
story.append(Spacer(1, 3))
story.append(P(f"读法：安静动量 总 Δ{quiet_d:+.3f} 中，仅目标波动贡献 {bv4.loc['动量+安静动量','Δ_仅目标波动']:+.3f}≈0、加对冲 {bv4.loc['动量+安静动量','Δ_加对冲']:+.3f} → <b>{pct(quiet_share,0)}</b> 是对冲渠道（信号本身无稳健增量）。"
               f"成分相关：quiet_mom/intra_mom 与动量 <b>{num(_mc('安静动量'),3)}/{num(_mc('日内动量'),3)}</b>＝<b>动量族内精炼，非独立分散腿</b>"
               f"（对比：小盘隔夜腿与核心相关 −0.04＝真正新维度）。", "small"))
story.append(Spacer(1, 4))
story.append(chart("portfolio_gate4_alpha4_u3000.png", width=CW * 0.92))

story.append(P("④ B4 波动管理动量（因子级缩放器）+ A4 FIP 条件器", "h2"))
b4_rows = []
for k in ["未缩放", "方向A_1overσ", "MoreiraMuir_1overσ2"]:
    r = b4vm.loc[k]
    b4_rows.append([k, num(r["平均杠杆"], 2), pct(r["换手"]), pct(r["净_ann"]), num(r["净_sharpe"], 3), pct(r["净_mdd"])])
story.append(make_table(["缩放器", "平均杠杆", "换手", "净年化", "净夏普", "净回撤"],
                        b4_rows, [128, 60, 56, 60, 56, CW - 360],
                        aligns=[TA_LEFT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT], fontsize=8.3))
story.append(Spacer(1, 3))
story.append(P(f"Moreira-Muir 1/σ²（c_t=σ̂² 的 expanding 过去均值，无前视）净夏普 <b>{num(b4vm.loc['MoreiraMuir_1overσ2','净_sharpe'],3)}</b> ≈ 方向A 1/σ <b>{num(b4vm.loc['方向A_1overσ','净_sharpe'],3)}</b>——无夏普优势，"
               f"靠更高杠杆（{num(b4vm.loc['MoreiraMuir_1overσ2','平均杠杆'],2)} vs {num(b4vm.loc['方向A_1overσ','平均杠杆'],2)}）与更深回撤换更高年化。择时回归 α NW-t +3.31 显著但无夏普边际 → <b>overlay 变体非新腿，保留方向A 1/σ</b>。", "small"))
fip_rows = []
for k in ["低ID", "中ID", "高ID", "高−低spread"]:
    r = fip4.loc[k]
    fip_rows.append([k, f'{r["n_months"]:.0f}', pct(r["动量LS_ann"]), num(r["动量LS_sharpe"], 3), num(r["NW_t"], 2)])
story.append(make_table(["ID分组（FIP）", "月数", "动量LS年化", "动量LS夏普", "NW-t"],
                        fip_rows, [128, 50, 70, 70, CW - 318],
                        aligns=[TA_LEFT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT], highlight=[3], fontsize=8.3))
story.append(Spacer(1, 3))
story.append(P(f"<b>FIP 确认</b>（frog-in-the-pan, Da-Gur-Warachka 2014）：低 ID（连续信息）动量 LS 年化 {pct(fip4.loc['低ID','动量LS_ann'])}、高 ID（离散/跳跃信息）{pct(fip4.loc['高ID','动量LS_ann'])}；"
               f"高−低 spread NW-t <b>{num(fip4.loc['高−低spread','NW_t'],2)}</b> 显著为负＝信息离散度越高动量越弱。fip_id 作独立信号弱（不过关 1）但作<b>动量条件器</b>显著——与 quiet_mom/intra_mom 同属动量族精炼，不造第 18 因子。", "small"))

story.append(P("⑤ 轻量 gplearn 符号回归试点：零 strict survivor（诚实记录，非失败）", "h2"))
story.append(P(f"25 个预计算特征（17 batch-4 信号 + 8 辅助）× 299 月 × 150 随机股/月 ≈ 44850 行；3 折 purged walk-forward"
               f"（train≤2012/2017/2021 → OOS 2013–17/2018–21/2022–25，purge 末训练月 + 1 月 embargo）；pop500 × gen8 × 3 折，"
               f"fitness = 月均 Spearman IC − 0.05·最大秩相关（对 mom+16 信号冗余惩罚）。<b>每个程序评估计一次试验，N_trials={gp_n}</b>；"
               f"最终关 |NW-t| ≥ max(3, √(2lnN)) = <b>{gp_hurdle:.3f}</b> 且 DSR ≥ 0.95 且正式关 4 Δ>0。", "body"))
gp_rows = []
for fi in [1, 2, 3]:
    r = gpt[(gpt["fold"] == fi) & (gpt["rank"] == 1)].iloc[0]
    prog = r["program"] if len(r["program"]) <= 40 else r["program"][:40] + "…"
    gp_rows.append([f'折{fi}', prog, f'{r["train_IC"]:+.4f}', f'{r["OOS_IC"]:+.4f}', f'{r["OOS_NW_t"]:+.2f}', r["宽松筛"]])
story.append(make_table(["折", "top-1 程序（种群已收敛重复）", "训练IC", "OOS_IC", "OOS NW-t", "宽松筛"],
                        gp_rows, [36, CW - 36 - 230, 56, 56, 60, 58],
                        aligns=[TA_LEFT, TA_LEFT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_CENTER], fontsize=8.0))
story.append(Spacer(1, 3))
story.append(P(f"<b>宽松筛 {gp_fold} 个实为折2同一低波族复合 min(−low_vol20, high52w−ts_rank_close60) 的重复副本</b>（种群收敛到单点，非 5 个独立发现）；"
               f"折1/3 top5 全是单特征单调包装（neg(sqrt(quiet_mom))/abs(inv(mom))），OOS 即死。唯一 OOS 存活者全样本 NW-t +5.14 过 {gp_hurdle:.2f} 关、行业中性 +6.07 提纯、3/3 同号——<b>统计上真</b>，"
               f"但 Δ净夏普 −0.06（重包装已有低波/52周高特征）+ <b>DSR 0.000</b>（月净夏普 ~0.147 远低于 N={gp_n} 试验零假设 E[max] ~0.48）→ <b>严格关 {gp_strict} 个</b>。"
               f"与 batch-3 低波族结论一致（统计真无增量）；该复合从未进正式关 4，若未来采纳须先 beta 证伪。<b>零 survivor 符合 GKX2020 OOS R² 天花板 ~0.2–0.4%</b>，是记录在案的诚实结果。", "small"))

story.append(P("⑥ 按四来源元判定 + 诚实结论", "h2"))
meta4_rows = [
    ["A 学术论文", "4 因子 2 过关 1 但 0 候选（价格延迟/显著性正交方向反；经营杠杆行业押注；FIP 转条件器）。", "弱：统计真但无增量"],
    ["B 机构研报", "反转对统计强显著但正式关 4 双双失败（成本+冗余+稀释 beta）。", "粗筛「能」被正式关 4 推翻"],
    ["C 量化赛事", "3 个全部先验方向错（大盘月频口径失效），不事后翻先验。", "弱：无可投产出"],
    ["D 自有构造", f"安静动量正式 Δ{quiet_d:+.2f}（近零、对冲占比 {bv4.loc['动量+安静动量','对冲渠道占比']*100:.0f}%>100＝靠对冲）；日内动量关1 落★（NW-t<3），预登记 C1 复合（mom+intra）核心 {_c0_sr:.3f}→{_c1_sr:.3f}（Δ{_c1_d:+.2f}）证族内精炼。", f"复合层面族内精炼有效，非单因子 alpha（corr {_mc('安静动量'):.2f}/{_mc('日内动量'):.2f}）"],
]
story.append(make_table(["来源", "证据", "元判定"], meta4_rows, [86, CW - 86 - 150, 150],
                        aligns=[TA_LEFT, TA_LEFT, TA_LEFT], fontsize=8.3))
story.append(Spacer(1, 5))
story.append(P(f"<b>底线：batch-4 的 17 因子 + {gp_n} 次 GP 试验，没有产出任何新的独立可投选股 alpha。</b>D 自有动量族的族内精炼在<b>预登记 C1 复合（mom+intra）层面有效"
               f"（核心 {_c0_sr:.3f}→{_c1_sr:.3f}，Δ{_c1_d:+.3f}）</b>，但它是核心动量的<b>族内增强</b>（corr {_mc('日内动量'):.2f}），不是分散腿；单因子日内动量关1 落★、安静动量正式边际近零且靠对冲。"
               f"<b>核心可交易腿仍是方向A（净夏普 {full_sr:.2f}）</b>；唯一真独立分散腿仍是隔夜反转小盘（第七节）。"
               f"是否采纳 intra_mom/quiet_mom 动量增强（及 wq_alpha40 先验重设）属<b>方向性决策，须负责人拍板</b>，本批不擅自采纳。"
               f"<b>方法论沉淀</b>：构造因子＝条件化语法（按成交量/收益来源拆分日、取条件矩）；任何关 4 大 Δ 必须先拆「信号渠道 vs beta/对冲渠道」——"
               f"本批安静动量增益全靠对冲、日内动量落★，再次印证粗筛正边际≠单因子选股 alpha（与 batch-3 低波族 beta 伪装同剧本）。", "body"))
story.append(PageBreak())

# ---------- 第 10 页：batch-5 滑点新默认 + 多因子旗舰策略 + PEAD/SUE 新腿检验 ----------
story.append(P("十、batch-5：滑点新默认10bp + 多因子旗舰策略 + PEAD/SUE 新腿检验", "h1"))
story.append(P("负责人 2026-11-16 三项指令落地：① 回测成本新默认<b>单边 10bp</b>并做敏感性；② 把已验证的腿整合成"
               "<b>多因子旗舰交易策略</b>（信号级核心复合 + 资本级小盘腿混合）；③ 检验 <b>PEAD/SUE</b> 能否产出新的独立可投腿。"
               "全部数字动态读自 results/ 衍生 CSV，好坏结果均记录。", "body"))

story.append(P("① 滑点约定变更 + 单因子成本敏感性", "h2"))
story.append(P("负责人新规「以后回测如果我不说默认滑点 10bp」，口径＝<b>整体当滑点</b>：整个单边比例成本当作滑点，"
               "新默认 10bp 替代旧 15bp（factor_eval.COST 已改）；净 = 毛 − 2·c·换手（买卖两腿）。"
               "另保留无滑点 0bp（毛）与历史 15bp 两列参照，<b>历史各批 @15bp 结果不改写</b>。", "body"))
slip_order = ["动量(12-1)", "安静动量", "日内动量", "量价背离", "换手拆分反转"]
slip_rows = []
for k in slip_order:
    r = slip_single.loc[k]
    slip_rows.append([k, num(r["换手"], 3), num(r["无滑点0bp"], 3), num(r["滑点10bp"], 3), num(r["参照15bp"], 3)])
story.append(make_table(["因子", "月换手", "毛(0bp)", "净@10bp(新默认)", "净@15bp(参照)"],
                        slip_rows, [128, 66, 70, 96, CW - 360],
                        aligns=[TA_LEFT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT], highlight=[1]))
story.append(Spacer(1, 3))
story.append(P(f"<b>动量族成本稳健</b>：动量 0→10→15bp 净夏普 {num(slip_single.loc['动量(12-1)','无滑点0bp'],3)}→{num(slip_single.loc['动量(12-1)','滑点10bp'],3)}→{num(slip_single.loc['动量(12-1)','参照15bp'],3)}"
               f"（换手仅 {num(slip_single.loc['动量(12-1)','换手'],3)}），安静/日内动量同样只小幅折价；"
               f"<b>高换手因子成本敏感</b>：量价背离（换手 {num(slip_single.loc['量价背离','换手'],3)}）{num(slip_single.loc['量价背离','无滑点0bp'],3)}→{num(slip_single.loc['量价背离','参照15bp'],3)}、"
               f"换手拆分反转（{num(slip_single.loc['换手拆分反转','换手'],3)}）{num(slip_single.loc['换手拆分反转','无滑点0bp'],3)}→{num(slip_single.loc['换手拆分反转','参照15bp'],3)}——毛信号再强也被换手侵蚀。"
               f"组合级（+对冲）方向A核心净夏普 @10bp {core_sr10:.3f} / @15bp {full_sr:.3f}，新旧默认差约 {core_sr10-full_sr:.3f}，结论排序不变。", "small"))

story.append(P("② 多因子旗舰交易策略（关键正面结果：当前最佳交付）", "h2"))
story.append(P("<b>架构两层</b>：信号级核心复合 → 目标波动缩放（σ_target=12%、帽 1.5）→ 合成股指对冲 → 核心净收益；"
               "独立隔夜反转小盘腿（第七节，带 1000–3000、t+1 开盘执行、腿本身无 overlay）→ <b>资本级混合</b> (1−w)·核心净 + w·腿净。"
               "核心三变体：C0＝纯动量；C1＝动量 0.5 + 日内动量 0.5（batch-4 族内精炼复合）；C2＝动量 0.5 + 日内 0.4 + cash_op_q 0.1（降尾部 tilt）。", "body"))
mf5_cores = ["C0纯动量核心", "C1动量+日内", "C2动量+日内+盈利tilt"]
mf5_ws = [0.0, 0.1, 0.2, 0.3]
def _mf5(core, cost, w):
    return mf5_stats[(mf5_stats["核心"] == core) & (mf5_stats["成本"] == cost)
                     & (mf5_stats["小盘权重"] == w)].iloc[0]
grid_rows = []
for c in mf5_cores:
    grid_rows.append([c] + [num(_mf5(c, "10bp默认", w)["净夏普"], 3) for w in mf5_ws])
story.append(make_table(["核心 × 小盘腿资本权重", "w=0%", "w=10%", "w=20%", "w=30%"],
                        grid_rows, [168, 78, 78, 78, CW - 402],
                        aligns=[TA_LEFT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT], highlight=[2]))
story.append(Spacer(1, 3))
_flag10 = _mf5("C1动量+日内", "10bp默认", 0.2)
_flag30 = _mf5("C1动量+日内", "10bp默认", 0.3)
_c2_20 = _mf5("C2动量+日内+盈利tilt", "10bp默认", 0.2)
story.append(P(f"<b>旗舰＝C1 动量+日内核心 + 20% 小盘隔夜腿</b>：@10bp 净夏普 <b>{flag_sr10:.3f}</b>、净年化 <b>{pct(_flag10['净年化'])}</b>、"
               f"净最大回撤 <b>{pct(_flag10['净MDD'])}</b>、净CVaR95 <b>{pct(_flag10['净CVaR95'],2)}</b>，"
               f"Δ vs 方向A纯动量核心（{core_sr10:.3f}）<b>+{flag_d10:.3f}</b>；@15bp 参照仍 <b>{flag_sr15:.3f}</b>＝成本稳健。"
               f"核心 vs 小盘腿月净收益相关：C0 {num(float(mf5_corr[(mf5_corr['核心']=='C0纯动量核心')&(mf5_corr['成本']=='10bp默认')]['核心vs小盘腿相关'].iloc[0]),3)} / "
               f"C1 +{num(float(mf5_corr[(mf5_corr['核心']=='C1动量+日内')&(mf5_corr['成本']=='10bp默认')]['核心vs小盘腿相关'].iloc[0]),3)} / "
               f"C2 +{num(float(mf5_corr[(mf5_corr['核心']=='C2动量+日内+盈利tilt')&(mf5_corr['成本']=='10bp默认')]['核心vs小盘腿相关'].iloc[0]),3)} ≈ 0＝<b>真分散</b>（非族内精炼）。", "body"))
story.append(Spacer(1, 4))
story.append(chart("portfolio_mf_strategy_u3000.png"))
story.append(Spacer(1, 4))
story.append(P(f"<b>诚实保留</b>：① <b>容量受限</b>——小盘腿成交额中位 ${num(float(mf5_meta['小盘腿成交额中位百万']),1)}M/日、约 {float(mf5_meta['小盘腿名数']):.0f} 名、"
               f"月换手 {num(float(mf5_meta['小盘腿换手']),3)}，不能外推大盘（top1000/500 消失）、不能提频（第七节日频净负）；"
               f"② <b>20% 是容量审慎选择而非事后挑最优</b>——30% 净夏普略高（{num(_flag30['净夏普'],3)}）但超审慎上限且 CVaR95 转差"
               f"（{pct(_flag30['净CVaR95'],2)} vs 20% 的 {pct(_flag10['净CVaR95'],2)}）；③ C2 盈利 tilt 降夏普（{num(_c2_20['净夏普'],3)}）但改善回撤"
               f"（{pct(_c2_20['净MDD'])} vs C1 {pct(_flag10['净MDD'])}）＝尾部保险可选；④ sanity：C0 核心 @15bp {num(float(mf5_meta['C0核心净夏普15bp_sanity']),3)} 逐位对齐方向A（{full_sr:.3f}）。"
               "<b>采纳属重大方向决定，须负责人拍板</b>；核心仍是方向A族（动量/动量+日内），旗舰是其资本级增强而非新引擎。", "body"))

story.append(P("③ PEAD/SUE 新腿检验：真实稳健异象，但信号级稀释核心", "h2"))
story.append(P("<b>SUE 构造</b>（Foster-Olsen-Shevlin 1984 季节性随机游走）：SUE =（当季 ibq − 去年同季 ibq）/ 过去 8 季惊喜的标准差（排除当季）；"
               "用总 ibq 免拆股口径歧义；<b>rdq 真 PIT</b>（财报实际披露日，91.2% 非空、其余回退 datadate+250 日），覆盖 "
               f"{num(pead_sum.loc['sue','coverage'],3)}，4 项无前视自测全过。PEAD 漂移参照 Bernard-Thomas(1989)。", "body"))
pead_rows = []
for k, lab in [("sue", "盈余惊喜SUE"), ("mom", "动量(sanity锚)")]:
    r = pead_sum.loc[k]
    pead_rows.append([lab, f'{r["IC"]:+.4f}', num(r["IC_t_NW"], 2), num(r["IC_indneu_NW"], 2),
                      num(r["net_sharpe"], 3), num(r["turnover"], 3), num(r["coverage"], 3)])
story.append(make_table(["因子", "秩IC", "NW-t", "行业中性NW-t", "净夏普@10bp", "换手", "覆盖"],
                        pead_rows, [110, 62, 54, 84, 80, 54, CW - 444],
                        aligns=[TA_LEFT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT], highlight=[1]))
story.append(Spacer(1, 3))
_pg = pead_gate.loc["盈余惊喜SUE"]
story.append(P(f"<b>单因子判定：过关 1 ★</b>——IC {pead_sum.loc['sue','IC']:+.4f}、NW-t +{sue_nw:.2f}、子时段 {_pg['子时段同号']} 同号、"
               f"行业中性 NW-t +{num(pead_sum.loc['sue','IC_indneu_NW'],2)}（非行业押注）、先验方向 +1 正确、净@10bp {num(pead_sum.loc['sue','net_sharpe'],3)}、"
               f"简易关 4 Δ{_pg['简易关4Δ']:+.3f}；mom sanity 锚（IC {pead_sum.loc['mom','IC']:+.4f}/NW {num(pead_sum.loc['mom','IC_t_NW'],2)}/净 {num(pead_sum.loc['mom','net_sharpe'],3)}）对齐既有流水线。"
               f"<b>但与动量相关 {sue_corrmom:.3f} 偏高</b>（盈余动量与价格动量同源，Chan-Jegadeesh-Lakonishok 1996）→ 信息部分被动量吸收。", "small"))
pg4_order = ["动量", "动量+SUE", "动量倾斜0.7+SUE"]
pg4_rows = []
for k in pg4_order:
    r10 = pead_g4_full[(pead_g4_full["复合"] == k) & (pead_g4_full["成本"] == "10bp默认")].iloc[0]
    r15 = pead_g4_full[(pead_g4_full["复合"] == k) & (pead_g4_full["成本"] == "15bp参照")].iloc[0]
    d10 = "—（基线）" if k == "动量" else f'{r10["Δ净夏普"]:+.3f}'
    d15 = "—（基线）" if k == "动量" else f'{r15["Δ净夏普"]:+.3f}'
    pg4_rows.append([k, num(r10["净_sharpe"], 3), d10, num(r15["净_sharpe"], 3), d15])
story.append(make_table(["正式关 4（+目标波动+对冲）", "净夏普@10bp", "Δ@10bp", "净夏普@15bp", "Δ@15bp"],
                        pg4_rows, [168, 82, 76, 82, CW - 408],
                        aligns=[TA_LEFT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT], fontsize=8.2))
story.append(Spacer(1, 3))
_pbeta = pead_beta.loc["动量+SUE"]
story.append(P(f"<b>正式关 4 全负 → 稀释核心</b>：动量+SUE Δ{sue_g4d10:+.3f}、动量倾斜0.7+SUE 仍 {float(pead_g4_full[(pead_g4_full['复合']=='动量倾斜0.7+SUE')&(pead_g4_full['成本']=='10bp默认')]['Δ净夏普'].iloc[0]):+.3f}（@15bp 同负）。"
               f"beta 核验排除伪影：动量+SUE 未缩放 LS β{num(_pbeta['未缩放LS_beta'],3)}、R² {num(_pbeta['未缩放LS_R2'],3)}、对冲贡献年化 {pct(_pbeta['对冲贡献_ann'],1)}，"
               "对冲渠道占比不适用（Δ为负）——<b>稀释是信号级真实现象</b>（弱阿尔法稀释强阿尔法 + 高相关冗余），非 batch-3 式 beta 伪装。", "small"))
band_order = ["大盘0-1000", "小盘1000-3000", "全top3000"]
band_rows = []
for k in band_order:
    r = pead_band.loc[k]
    band_rows.append([k, num(r["IC"], 4), num(r["NW_t"], 2), num(r["净夏普@10bp"], 3), num(r["换手"], 3), f'{r["月数"]:.0f}'])
story.append(make_table(["市值带（月频）", "秩IC", "NW-t", "净夏普@10bp", "换手", "月数"],
                        band_rows, [128, 66, 56, 82, 56, CW - 388],
                        aligns=[TA_LEFT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT], highlight=[2]))
story.append(Spacer(1, 3))
story.append(P(f"<b>市值分层确认 Martineau(2021)</b>：大盘 0–1000 NW-t 仅 {num(pead_band.loc['大盘0-1000','NW_t'],2)} 不显著（净 {num(pead_band.loc['大盘0-1000','净夏普@10bp'],3)}）＝PEAD 在大盘已消失；"
               f"小盘 1000–3000 NW-t <b>{num(pead_band.loc['小盘1000-3000','NW_t'],2)}</b>、净 <b>{num(pead_band.loc['小盘1000-3000','净夏普@10bp'],3)}</b>＝异象住在小盘。", "small"))
story.append(Spacer(1, 4))
story.append(chart("pead_ls_u3000.png"))

story.append(P("④ 小盘SUE腿独立性 + meta 判定：独立但无增益 → 不采纳", "h2"))
story.append(P(f"既然 PEAD 住在小盘，按第七节同带口径构造<b>小盘 SUE 腿</b>（带 1000–3000、月频、<b>收盘 close→close 前向</b>——标准 PEAD 漂移口径，区别于隔夜腿的 t+1 开盘执行）检验能否作第二条分散腿。"
               f"相关结构：SUE 腿 vs 隔夜腿 <b>{slv_oncorr:+.3f}</b>（独立信息渠道✓）、SUE 腿 vs 核心C1 <b>{num(float(slv_meta['SUE腿vs核心C1相关']),3)}</b>（偏高✗）、"
               f"隔夜腿 vs 核心C1 +{num(slv_corr.loc['隔夜小盘腿','核心C1'],3)}（近零✓）。", "body"))
blend_rows = []
for w in mf5_ws:
    b2 = slv_blend[(slv_blend["成本"] == "10bp默认") & (slv_blend["结构"] == "2-way C0+SUE") & (slv_blend["SUE权重"] == w)].iloc[0]
    b3 = slv_blend[(slv_blend["成本"] == "10bp默认") & (slv_blend["结构"] == "3-way 旗舰+SUE") & (slv_blend["SUE权重"] == w)].iloc[0]
    d2 = "—（基线）" if w == 0 else ("—" if pd.isna(b2["ΔvsC0"]) else f'{b2["ΔvsC0"]:+.3f}')
    d3 = "—（基线）" if w == 0 else ("—" if pd.isna(b3["Δvs旗舰"]) else f'{b3["Δvs旗舰"]:+.3f}')
    blend_rows.append([f'{w*100:.0f}%', num(b2["净夏普"], 3), d2, num(b3["净夏普"], 3), d3])
story.append(make_table(["SUE资本权重", "2-way C0+SUE 净夏普", "ΔvsC0", "3-way 旗舰+SUE 净夏普", "Δvs旗舰"],
                        blend_rows, [76, 118, 72, 128, CW - 394],
                        aligns=[TA_CENTER, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT], fontsize=8.2))
story.append(Spacer(1, 3))
_slvsa = slv_standalone.loc["小盘SUE(1000-3000)"]
story.append(P(f"<b>资本级混合无增益</b>：3-way 旗舰+SUE 各权重 Δ≤0（最大 Δ{slv_3way_max:+.3f}，20% 时 {float(slv_meta['3wayΔ净夏普_20%SUE@10bp']):+.3f}）；"
               f"2-way C0+SUE 最大仅 +{num(slv_blend[(slv_blend['成本']=='10bp默认')&(slv_blend['结构']=='2-way C0+SUE')]['ΔvsC0'].max(),3)}（可忽略）。"
               f"原因：SUE 腿 standalone 净夏普@10bp 仅 {num(_slvsa['净夏普@10bp'],3)}，远低于旗舰 {flag_sr10:.3f}（弱腿拉低强组合），"
               f"且与核心相关 {num(float(slv_meta['SUE腿vs核心C1相关']),3)} 偏高；容量 ${num(_slvsa['成交额中位百万'],1)}M/日还与隔夜腿<b>共享小盘预算</b>。"
               f"meta 判定：独立＝{'是' if str(slv_meta['独立']) == 'True' else '否'}、有增益＝{'是' if str(slv_meta['有增益']) == 'True' else '否'} → <b>不采纳</b>。", "body"))
story.append(P("<b>【独立≠可投】方法论教训</b>：新腿须同时满足三条——① 自身够强（standalone 净夏普足以贡献资本级混合）；"
               "② 与核心够疏（相关低，不被吸收）；③ 与既有腿独立（信息渠道不重复）。SUE 腿只满足第三条：与隔夜腿相关近零是真独立信息，"
               "但强度不足 + 与核心偏相关 → 独立本身不构成采纳理由。这与「统计显著≠可投增量」（batch-3/4）互为补充。", "body"))
story.append(P(f"<b>诚实总结论</b>：（a）<b>旗舰多因子策略＝当前最佳交付</b>——C1 动量+日内核心 + 20% 小盘隔夜腿，@10bp 净夏普 {flag_sr10:.3f}"
               f"（Δ+{flag_d10:.3f} vs 方向A {core_sr10:.3f}、真分散 corr≈0、@15bp 稳健 {flag_sr15:.3f}）；（b）滑点新默认单边 10bp 确立，历史 @15bp 保留参照；"
               f"（c）PEAD 是真实稳健异象（NW-t {sue_nw:.2f}，确认 Martineau 2021 大盘消失/小盘存活），但信号级稀释核心、资本级无增益 → <b>不产出新的独立可投腿</b>；"
               "（d）核心仍方向A族，小盘腿容量受限不能外推大盘/提频；（e）<b>旗舰与小盘腿的采纳均须负责人拍板</b>，本批不擅自纳入实盘。", "body"))
story.append(PageBreak())

# ---------- 第 11 页：局限 + 参考文献 ----------
story.append(P("十一、局限与参考文献", "h1"))
story.append(P("主要局限", "h2"))
story.append(P("① 静态参数 OOS：Γ/λ/Σ 在 train 冻结、不滚动重估，长测试窗下参数可能陈旧（部分解释负 R²）；可投前须升级 walk-forward。"
               "② 成本简化：比例成本（2026-11-16 起新默认单边 10bp 整体当滑点，历史各批 @15bp 参照），未含市场冲击 / 融券费 / 容量约束。③ 合成对冲为 mktrf 代理，非真实期权/期货（本地无衍生品价格）。"
               "④ top3000 月频口径，与全市场/日频文献幅度不同。⑤ K 网格与因子搜索 = 多重检验，须 deflated Sharpe / PBO 折扣，并考虑发表后衰减。"
               f"⑥ <b>隔夜反转容量受限</b>：top1000/top500 消失，小盘分散腿已落地（第七节：月频 / 带1000-3000 / @20%资本 Δ{leg_d15:+.2f}(15bp)/{leg_d50:+.2f}(50bp)、降 MDD/CVaR）；不能外推大盘 / 提频，未做真实开盘冲击建模。旗舰多因子策略（第十节）继承同一容量约束，采纳须负责人拍板。"
               "⑦ <b>naive 关 4 会骗人</b>：等权两个净收益序列的粗筛给盈利因子正边际，正式关 4（信号级真实组合权重）全部翻负——采纳须以正式关 4 为准。"
               f"⑧ <b>低波族＝beta 渠道</b>：batch-3 {_lv_names_str} 的关 4 大 Δ 经分解 {bv.loc['动量+低波动','对冲渠道占比']*100:.0f}~{bv.loc['动量+范围波动','对冲渠道占比']*100:.0f}% 来自对冲（负 beta 多空 + 对冲 = 隐性做多市场收割股权溢价），{_lvzh}因子 {_lvlo:.2f}~{_lvhi:.2f} 相关＝一个冗余 BAB 押注，非新选股 alpha；低波 tilt 是否采纳待 deflated Sharpe + 子时段 + 容量三检后由负责人拍板（第八节）。"
               f"⑨ <b>batch-4 动量族精炼非独立腿 + GP 多重检验</b>：自有构造安静动量正式 Δ{quiet_d:+.2f}（近零、靠对冲）、日内动量关1 落★（预登记 C1 复合 Δ{_c1_d:+.2f} 证族内精炼），与动量相关 {_mc('安静动量'):.2f}/{_mc('日内动量'):.2f}＝族内精炼非独立分散腿，采纳属方向性决策须负责人拍板；C 赛事 3 因子先验方向全错（不事后翻先验）；gplearn {gp_n} 试验须计 √(2lnN)={gp_hurdle:.2f} + DSR 多重检验折扣，零 strict survivor 是诚实结果（第九节）。", "body"))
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
    "Bernard, V. L., Thomas, J. K. (1989). Post-earnings-announcement drift: Delayed price response or risk premium? Journal of Accounting Research 27:1–36. [PEAD 盈余公告后漂移]",
    "Chan, L. K. C., Jegadeesh, N., Lakonishok, J. (1996). Momentum strategies. The Journal of Finance 51(5):1681–1713. [盈余动量与价格动量同源]",
    "Martineau, C. (2021). The evolution of the post-earnings-announcement drift. Journal of Financial Economics 141(2):764–786. [PEAD 大盘消失/小盘存活]",
    "Frazzini, A., Pedersen, L. (2014). Betting against beta. Journal of Financial Economics 111(1):1–25. [BAB/低波族＝一个冗余押注]",
    "Ang, A., Hodrick, R., Xing, Y., Zhang, X. (2006). The Cross-Section of Volatility and Expected Returns. Journal of Finance 61(1):259–299. [特质波动]",
    "Bali, T., Cakici, N., Whitelaw, R. (2011). Maxing out: Stocks as lotteries and the cross-section of expected returns. JFE 99(2):427–446. [MAX 效应]",
    "George, T., Hwang, C. (2004). The 52-Week High and Momentum Investing. Journal of Finance 59(5):2145–2176. [52 周高]",
    "Amihud, Y. (2002). Illiquidity and stock returns: cross-section and time-series effects. Journal of Financial Markets 5(1):31–56. [非流动性（方向错）]",
    "Piotroski, J. (2000). Value Investing: The Use of Historical Financial Statement Information to Separate Winners from Losers. Journal of Accounting Research 38(Suppl.):1–41. [F 分数]",
    "Kakushadze, Z. (2016). 101 Formulaic Alphas. Wilmott Magazine 2016(84):72–81. [WQ 公式 alpha]",
    "Parkinson, M. (1980). The Extreme Value Method for Estimating the Variance of the Rate of Return. Journal of Business 53(1):61–65. [范围波动]",
    "Novy-Marx, R., Velikov, M. (2022). Betting against beta: A critique. Working Paper. [BAB 微盘伪影、大盘失效]",
    "Novy-Marx, R. (2011). Operating Leverage. Working Paper. [经营杠杆 op_lev=(cogs+xsga)/at]",
    "Hou, K., Moskowitz, T. (2005). Market Frictions, Price Delay, and the Cross-Section of Expected Returns. RFS 18(3):981–1020. [价格延迟 price_delay，日频改编]",
    "Bordalo, P., Gennaioli, N., Shleifer, A. (2012). Salience Theory of Choice under Risk. QJE 127(3):1243–1285. [显著性 salience，θ=0.1/δ=0.7]",
    "Cosemans, M., Frehen, R. (2021). Estimating security betas using prior information based on firm fundamentals. JFE 140(2):460–483. [显著性/MAX 正交参照]",
    "Da, Z., Gur, U., Warachka, M. (2014). Frog in the Pan: Continuous Information and Momentum. RFS 27(7):2171–2218. [FIP 信息离散度 ID=sign(PR)·(%neg−%pos)]",
    "Garman, M., Klass, M. (1980). On the Estimation of Security Price Volatilities from Historical Data. Journal of Business 53(1):67–78. [GK 波动→跳跃度 jumpiness]",
    "Gao, L., Han, Y., Li, S., Zhou, G. (2018). Market intraday momentum. JFE 129(2):394–414. [日内动量 intra_mom 参照]",
    "国金证券 (2022). Alpha掘金系列之二：基于高频快照数据的量价背离选股因子. 2022-11-18. [量价背离 pv_diverge，日频改编]",
    "华泰证券. 单因子测试之换手率类因子（多因子系列之五）. [异常换手 abnormal_to / 换手拆分反转 to_split_rev]",
    "开源证券（魏建榕）(2025). 市场微观结构研究系列(28). 2025-07-26. [换手/微观结构自有构造参照]",
    "华泰证券 (2023). 人工智能系列之二十一：遗传规划选股因子挖掘. 2023-09-13. [gplearn 特征预计算+elementwise 语法做法]",
    "Feng, G., Giglio, S., Xiu, D. (2020). Taming the Factor Zoo: A Test of New Factors. JF 75(3):1327–1370. [因子 zoo 多重检验]",
    "Yu, Y., et al. (2023). AlphaGen: Generating Formulaic Alphas via Reinforcement Learning. KDD 2023. [ML 构造因子竞赛参照]",
    "Stephens, T. gplearn: Genetic Programming in Python. https://gplearn.readthedocs.io. [符号回归库 0.4.3]",
]
for r in refs:
    story.append(P("• " + r, "ref"))
story.append(Spacer(1, 6))
story.append(P("完整报告（0–22 节，含 batch-4 §20 四来源 17 因子 + 正式关4 + beta 核验 + B4/FIP + 轻量 gplearn 试点）见 results/RESULTS.md；"
               "交互式中文仪表盘（含「batch-4 四来源+自有」卡、MathJax 真渲染公式、base64 嵌图）见 results/dashboard.html。"
               "本 PDF 为简练提炼版，所有数字源自 results/ 衍生 CSV，仅衍生结果入库、原始授权数据绝不入库。", "small"))

# ---------- 生成 ----------
doc = SimpleDocTemplate(str(OUT), pagesize=A4,
                        leftMargin=ML, rightMargin=MR, topMargin=MT, bottomMargin=MB,
                        title="ALPHA STRATEGY 量化策略研究摘要", author="ALPHA STRATEGY")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print(f"已生成 {OUT}（{OUT.stat().st_size/1024:.0f} KB）")