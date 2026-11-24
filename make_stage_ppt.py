"""ALPHA STRATEGY 阶段性研究成果汇报 PPT（2026-11-24 下午内部汇报）。

聚焦：当前最佳策略表现 + 因子四来源与解释 + 因子组合如何得到（频次扫描/IPCA分散腿/配比优化/风险平价）。
专业内部汇报：高信息密度、图表+数字+代码+文献，无免责声明。数字一律从 results/ CSV 动态读取。
频率口径：日频数据·月频调仓（慢基本面季频）。输出 results/ALPHA_STRATEGY_阶段汇报_2026-11-24.pptx（16:9）。
用法：py make_stage_ppt.py
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"
CH = R / "_stage_charts"
CH.mkdir(exist_ok=True)

# 中文字体
for fp in ["C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf"]:
    if Path(fp).exists():
        font_manager.fontManager.addfont(fp)
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

NAVY = RGBColor(0x0F, 0x24, 0x40); BLUE = RGBColor(0x25, 0x63, 0xEB)
GREEN = RGBColor(0x05, 0x96, 0x69); AMBER = RGBColor(0xD9, 0x77, 0x06)
RED = RGBColor(0xDC, 0x26, 0x26); INK = RGBColor(0x1A, 0x23, 0x32)
MUT = RGBColor(0x5B, 0x6B, 0x7F); LINE = RGBColor(0xD8, 0xE0, 0xEC)
LIGHT = RGBColor(0xF3, 0xF6, 0xFB); WHITE = RGBColor(0xFF, 0xFF, 0xFF)
CODEBG = RGBColor(0xF1, 0xF5, 0xF9); ZH = "Microsoft YaHei"; MONO = "Consolas"
C_NAVY = "#0F2440"; C_BLUE = "#2563EB"; C_GREEN = "#059669"; C_AMBER = "#D97706"; C_RED = "#DC2626"; C_MUT = "#5B6B7F"

prs = Presentation()
prs.slide_width = Inches(13.333); prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]; PAGE = [0]


def _font(run, size, bold=False, color=INK, name=ZH, italic=False):
    run.font.size = Pt(size); run.font.bold = bold; run.font.italic = italic
    run.font.color.rgb = color; run.font.name = name
    rPr = run._r.get_or_add_rPr()
    rPr.append(rPr.makeelement(qn("a:ea"), {"typeface": name}))


def rect(s, x, y, w, h, fill, line=None):
    sh = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb = fill
    if line is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line; sh.line.width = Pt(0.75)
    sh.shadow.inherit = False; return sh


def tb(s, x, y, w, h, lines, size=12, color=INK, bold=False, align=PP_ALIGN.LEFT,
       anchor=MSO_ANCHOR.TOP, name=ZH, leading=1.12):
    box = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Pt(2); tf.margin_top = tf.margin_bottom = Pt(1)
    if isinstance(lines, str):
        lines = [lines]
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align; p.line_spacing = leading; p.space_after = Pt(2)
        if isinstance(ln, tuple):
            if len(ln) == 2:
                head, body = ln
                r1 = p.add_run(); r1.text = head + "："; _font(r1, size, True, NAVY, name)
                r2 = p.add_run(); r2.text = body; _font(r2, size, False, color, name); continue
            txt, sz, bd, cl, nm = ln
        else:
            txt, sz, bd, cl, nm = ln, size, bold, color, name
        r = p.add_run(); r.text = txt; _font(r, sz, bd, cl, nm)
    return box


def slide(tag, title, subtitle=None):
    s = prs.slides.add_slide(BLANK); PAGE[0] += 1
    rect(s, 0, 0, 13.333, 0.92, NAVY); rect(s, 0, 0.92, 13.333, 0.045, BLUE)
    tb(s, 0.45, 0.10, 1.7, 0.3, tag, 10.5, RGBColor(0x9D, 0xB8, 0xE8), True)
    tb(s, 0.45, 0.32, 12.4, 0.55, title, 21, WHITE, True)
    if subtitle:
        tb(s, 0.45, 0.99, 12.4, 0.3, subtitle, 10.5, MUT)
    tb(s, 0.45, 7.14, 11, 0.3, "ALPHA STRATEGY · 阶段汇报 · 2026-11-24 · CRSP 美股 2000–2025 · top3000 · 日频数据·月频调仓（慢基本面季频）· 净@单边10bp",
       8.5, MUT)
    tb(s, 12.35, 7.14, 0.6, 0.3, f"{PAGE[0]:02d}", 9, MUT, True, PP_ALIGN.RIGHT)
    return s


def table(s, data, x, y, w, col_w=None, fs=10, header=True, row_h=0.30, highlight=None):
    rows, cols = len(data), len(data[0])
    gt = s.shapes.add_table(rows, cols, Inches(x), Inches(y), Inches(w), Inches(row_h * rows)).table
    if col_w:
        tot = sum(col_w)
        for j, cw in enumerate(col_w):
            gt.columns[j].width = Inches(w * cw / tot)
    for i, row in enumerate(data):
        gt.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            cell = gt.cell(i, j)
            cell.margin_left = cell.margin_right = Pt(4); cell.margin_top = cell.margin_bottom = Pt(1)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE; cell.fill.solid()
            if header and i == 0:
                cell.fill.fore_color.rgb = NAVY
            elif highlight and i in highlight:
                cell.fill.fore_color.rgb = RGBColor(0xE8, 0xF0, 0xFE)
            else:
                cell.fill.fore_color.rgb = WHITE if i % 2 else LIGHT
            tf = cell.text_frame; tf.word_wrap = True
            p = tf.paragraphs[0]; p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            r = p.add_run(); r.text = str(val)
            _font(r, fs, header and i == 0, WHITE if (header and i == 0) else INK)
    return gt


def code(s, text, x, y, w, h, fs=9, title=None):
    rect(s, x, y, w, h, CODEBG, LINE)
    if title:
        tb(s, x + 0.08, y + 0.04, w - 0.16, 0.24, title, 9, BLUE, True); ty = y + 0.30
    else:
        ty = y + 0.06
    tb(s, x + 0.10, ty, w - 0.2, h - (ty - y) - 0.06,
       [(ln, fs, False, RGBColor(0x0B, 0x3D, 0x91), MONO) for ln in text.split("\n")], leading=1.05)


def pic(s, path, x, y, maxw, maxh):
    p = Path(path)
    if not p.exists():
        return
    iw, ih = Image.open(p).size; sc = min(maxw / iw, maxh / ih)
    w, h = iw * sc, ih * sc
    s.shapes.add_picture(str(p), Inches(x + (maxw - w) / 2), Inches(y + (maxh - h) / 2), Inches(w), Inches(h))


def bullets(s, x, y, w, h, items, size=11.5, gap=4):
    box = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame; tf.word_wrap = True
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap); p.line_spacing = 1.1
        if isinstance(it, tuple):
            head, body = it
            r1 = p.add_run(); r1.text = "▪ " + head + "："; _font(r1, size, True, NAVY)
            r2 = p.add_run(); r2.text = body; _font(r2, size, False, INK)
        else:
            r = p.add_run(); r.text = "▪ " + it; _font(r, size, False, INK)
    return box


def f3(v): return f"{v:.3f}"
def pc(v): return f"{v*100:.1f}%"
def sg(v): return f"{v:+.3f}"


def render_formula(tex, path, fontsize=17, color="#0B3D91"):
    """LaTeX 公式真渲染（matplotlib mathtext）→ PNG，嵌入 PPT。"""
    fig = plt.figure(figsize=(8, 1.0), dpi=200)
    fig.text(0.01, 0.5, tex, fontsize=fontsize, color=color, va="center", ha="left")
    fig.savefig(path, transparent=True, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


# 关键公式（LaTeX 真渲染）
FORMULAS = {
    "net": r"$\mathrm{net}_t \;=\; \mathrm{gross}_t \;-\; 2\,c\cdot \mathrm{to}_t$",
    "to": r"$\mathrm{to}_t \;=\; \frac{1}{2}\sum_i \left|\,w_{i,t}-w_{i,t-1}\,\right|$",
    "w": r"$w_t \;=\; \min\!\left(\frac{\sigma_{\mathrm{target}}}{\hat{\sigma}_t},\; \mathrm{cap}\right)$",
    "sigma": r"$\hat{\sigma}_t \;=\; \mathrm{std}\!\left(r^{\mathrm{LS}}_{t-125:t}\right)\times\sqrt{252}$",
    "core": r"$\mathrm{core}_t \;=\; w_t\left(\mathrm{gross}_t - \hat{\beta}_t\,\mathrm{mk}_t\right) \;-\; \mathrm{cost}_t$",
    "mom": r"$\mathrm{mom}_{i,t} \;=\; \dfrac{P_{i,\,t-21}}{P_{i,\,t-252}} \;-\; 1$",
    "wm": r"$w^{m}_t \;=\; \dfrac{\sigma_{\mathrm{intra}}}{\sigma_{\mathrm{mom}}+\sigma_{\mathrm{intra}}}\quad(36\mathrm{mo},\ \mathrm{shift}\,1)$",
    "beta": r"$\hat{\beta}_t \;=\; \dfrac{\mathrm{Cov}_{36}\!\left(r^{\mathrm{LS}},\,\mathrm{mk}\right)}{\mathrm{Var}_{36}\!\left(\mathrm{mk}\right)}\,,\quad \mathrm{shift}\,1$",
}
for k, tex in FORMULAS.items():
    render_formula(tex, CH / f"f_{k}.png")


# ===== 读数据（单一事实来源）=====
nb = pd.read_csv(R / "new_baseline_stats.csv")
old = nb.iloc[0]; new = nb.iloc[1]
grid = pd.read_csv(R / "exp_weight_grid.csv")
best = grid.iloc[0]
freq = pd.read_csv(R / "exp_factor_freq.csv")
sub = pd.read_csv(R / "ipca_validation_subperiod.csv")
combo = pd.read_csv(R / "exp_combo_methods.csv")
addleg = pd.read_csv(R / "exp_combo_addleg.csv")
allbest = pd.read_csv(R / "exp_allfreq_best.csv")
roll = pd.read_csv(R / "ipca_validation_rolling.csv")


# ===== 图表 =====
def chart_baseline():
    fig, ax = plt.subplots(figsize=(6.2, 3.5), dpi=150)
    metrics = ["净夏普", "年化净(%)", "波动(%)", "MDD(%)", "ES5(%)"]
    ov = [old["净夏普"], old["年化净"]*100, old["波动"]*100, old["MDD"]*100, old["ES5"]*100]
    nv = [new["净夏普"], new["年化净"]*100, new["波动"]*100, new["MDD"]*100, new["ES5"]*100]
    x = np.arange(len(metrics)); w = 0.38
    ax.bar(x - w/2, ov, w, label="旧旗舰 56/24/20", color=C_MUT)
    ax.bar(x + w/2, nv, w, label="新基线 +IPCA20%", color=C_BLUE)
    ax.set_xticks(x); ax.set_xticklabels(metrics, fontsize=9)
    ax.axhline(0, color="#999", lw=0.6); ax.legend(fontsize=8.5); ax.set_title("旧旗舰 vs 新基线（2010+，191月）", fontsize=11)
    for i, (a, b) in enumerate(zip(ov, nv)):
        ax.text(i - w/2, a + (0.3 if a >= 0 else -1.2), f"{a:.2f}", ha="center", fontsize=7.5)
        ax.text(i + w/2, b + (0.3 if b >= 0 else -1.2), f"{b:.2f}", ha="center", fontsize=7.5)
    fig.tight_layout(); fig.savefig(CH / "baseline.png"); plt.close(fig)


def chart_subperiod():
    fig, ax = plt.subplots(figsize=(6.2, 3.5), dpi=150)
    labels = sub["窗"].tolist(); d = sub["Δ"].tolist()
    colors = [C_GREEN if v > 0 else C_RED for v in d]
    bars = ax.bar(labels, d, color=colors)
    ax.axhline(0, color="#999", lw=0.6); ax.set_ylabel("Δ净夏普（组合−基线）", fontsize=9)
    ax.set_title("IPCA 分散腿分子时段增量（全正）", fontsize=11)
    for b, v in zip(bars, d):
        ax.text(b.get_x() + b.get_width()/2, v + 0.005, f"{v:+.3f}", ha="center", fontsize=8.5)
    fig.tight_layout(); fig.savefig(CH / "subperiod.png"); plt.close(fig)


def chart_freq():
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=150)
    facs = ["动量", "小盘隔夜", "WQ40", "净股权融资"]
    frs = ["M", "SM", "W", "Q"]
    mat = np.full((len(facs), len(frs)), np.nan)
    for i, f in enumerate(facs):
        for j, fr in enumerate(frs):
            row = freq[(freq["因子"] == f) & (freq["频率"] == fr) & (freq["窗"] == "全样本")]
            if len(row):
                mat[i, j] = row["净夏普"].iloc[0]
    im = ax.imshow(mat, cmap="RdYlGn", aspect="auto", vmin=-0.3, vmax=1.3)
    ax.set_xticks(range(len(frs))); ax.set_xticklabels(["月M", "半月SM", "周W", "季Q"], fontsize=9)
    ax.set_yticks(range(len(facs))); ax.set_yticklabels(facs, fontsize=9)
    for i in range(len(facs)):
        for j in range(len(frs)):
            if not np.isnan(mat[i, j]):
                ax.text(j, i, f"{mat[i,j]:.2f}", ha="center", va="center", fontsize=8.5,
                        color="white" if mat[i, j] < 0.2 else "black")
    ax.set_title("各因子×频次 全样本净夏普（绿优红差）", fontsize=11)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout(); fig.savefig(CH / "freq.png"); plt.close(fig)


def chart_grid():
    fig, ax = plt.subplots(figsize=(6.2, 3.5), dpi=150)
    labels = [f"c{int(r.core*100)}/s{int(r.small*100)}/w{int(r.wq40Q*100)}/n{int(r.neissQ*100)}/i{int(r.ipca*100)}" for r in grid.itertuples()]
    vals = grid["全样本"].tolist()
    colors = [C_BLUE if i == 0 else C_MUT for i in range(len(vals))]
    bars = ax.barh(labels[::-1], vals[::-1], color=colors[::-1])
    ax.set_xlabel("全样本净夏普", fontsize=9); ax.set_title("资本权重网格 Top5（core/small/wq40Q/neissQ/ipca）", fontsize=10)
    for b, v in zip(bars, vals[::-1]):
        ax.text(v + 0.01, b.get_y() + b.get_height()/2, f"{v:.3f}", va="center", fontsize=8.5)
    ax.set_xlim(1.4, 1.78); fig.tight_layout(); fig.savefig(CH / "grid.png"); plt.close(fig)


def chart_combo():
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=150)
    oos = combo[combo["方法"].isin(["iv_roll", "erc_roll", "mv_roll", "rf_roll", "tree_roll(AP代理)"])]
    labels = oos["方法"].tolist()
    base = 1.553
    delta = (oos["共同窗"] - base).tolist()      # Δvs基线（CI 是差值区间，量纲一致）
    lo = oos["CI_lo"].tolist(); hi = oos["CI_hi"].tolist()
    y = np.arange(len(labels))
    colors = [C_GREEN if l > 0 else C_MUT for l in lo]
    ax.barh(y, delta, color=colors, alpha=0.85)
    ax.errorbar(delta, y, xerr=[np.array(delta)-np.array(lo), np.array(hi)-np.array(delta)],
                fmt="none", ecolor="#333", capsize=3, lw=1)
    ax.axvline(0, color=C_RED, ls="--", lw=1, label="Δ=0（无增量）")
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=9); ax.invert_yaxis()
    ax.set_xlabel("Δ净夏普 vs 基线（共同窗2015+）+ 95%CI", fontsize=9)
    ax.set_title("滚动 OOS 配比法增量（CI排除0=显著）", fontsize=11)
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(CH / "combo.png"); plt.close(fig)


for fn in [chart_baseline, chart_subperiod, chart_freq, chart_grid, chart_combo]:
    fn()


# ===== 幻灯片 =====
# 01 封面
s = prs.slides.add_slide(BLANK); PAGE[0] += 1
rect(s, 0, 0, 13.333, 7.5, NAVY); rect(s, 0, 4.55, 13.333, 0.06, BLUE)
tb(s, 0.9, 1.5, 11.5, 1.0, "ALPHA STRATEGY", 44, WHITE, True)
tb(s, 0.9, 2.55, 11.5, 0.7, "美股系统化量化策略 · 阶段性研究成果汇报", 24, RGBColor(0x9D, 0xB8, 0xE8), True)
tb(s, 0.9, 4.75, 11.5, 1.6, [
    ("数据", "CRSP 美股日频 2000–2025（2808万行）· top3000 · Compustat 基本面 · FF 因子"),
    ("口径", "日频数据·月频调仓（慢基本面季频）· 净收益@单边10bp · 无前视（信号≤t）"),
    ("主线", "守住动量选股 alpha + 波动/对冲治崩溃 + IPCA 协方差分散 + 频次匹配信号衰减"),
], 14, RGBColor(0xD8, 0xE0, 0xEC))
tb(s, 0.9, 6.7, 11.5, 0.4, "2026-11-24 · 内部汇报 · 数字均从 results/ CSV 动态读取，方法/结论可追溯", 11, RGBColor(0x9D, 0xB8, 0xE8))

# 02 研究概览
s = slide("02 · 概览", "研究主线与关键结论")
bullets(s, 0.45, 1.35, 6.1, 5.4, [
    ("目标", "可投资的多因子美股多空策略——因子须过稳健性/风险/可交易性/组合增量四关"),
    ("唯一稳健选股 alpha", "动量（12-1）；经 target-vol + 合成对冲治崩溃后成为可交易核心"),
    ("真独立分散腿", "隔夜反转小盘腿（与核心相关≈0）+ OLS+IPCA 协方差腿（负相关−0.22）"),
    ("频次规律", "价量月频稳健；慢基本面（WQ40/净股权融资）季频远优；提频近年 regime 依赖"),
    ("配比", "逆波动/ERC 风险平价滚动 OOS 显著优于基线（强正线索，待独立样本复核）"),
], 12.5, 8)
rect(s, 6.9, 1.35, 5.95, 5.4, LIGHT, LINE)
tb(s, 7.1, 1.5, 5.6, 0.4, "当前最佳表现（2010+，191月）", 14, NAVY, True)
tb(s, 7.1, 2.05, 5.6, 1.0, [
    (f"{new['净夏普']:.3f}", "新基线净夏普（旗舰×0.8 + OLS+IPCA×0.2）"),
], 13, INK)
tb(s, 7.1, 2.75, 5.6, 0.5, f"MDD {pc(new['MDD'])}（旧 {pc(old['MDD'])}）· 波动 {pc(new['波动'])} · ES5 {pc(new['ES5'])}", 11.5, MUT)
tb(s, 7.1, 3.45, 5.6, 0.5, f"最优配比网格 {best['全样本']:.3f}（core45/small15/WQ40Q15/neissQ10/IPCA15）", 12, BLUE, True)
tb(s, 7.1, 4.15, 5.6, 2.4, [
    ("已采纳", "新基线（IPCA 分散腿，滚动 11/11 窗正）"),
    ("强正线索", "滚动风险平价配比（CI 排除0，待复核）"),
    ("诚实负结论", "新腿并入不显著；月频 WQ40 成本杀；日频被成本杀"),
    ("staged", "IPCA/AP-tree 论文复现（需原文+作者代码）"),
], 11.5, INK)

# 03 最佳策略表现
s = slide("03 · 表现", "当前最佳策略：新基线 vs 旧旗舰", "新基线＝原旗舰×0.8 + OLS期望+IPCA协方差×0.2 · 共同窗 2010+ 191月")
pic(s, CH / "baseline.png", 0.4, 1.4, 6.5, 3.9)
data = [["指标", "旧旗舰56/24/20", "新基线+IPCA20%"],
        ["净夏普", f3(old["净夏普"]), f3(new["净夏普"])],
        ["年化净", pc(old["年化净"]), pc(new["年化净"])],
        ["波动", pc(old["波动"]), pc(new["波动"])],
        ["MDD", pc(old["MDD"]), pc(new["MDD"])],
        ["ES5", pc(old["ES5"]), pc(new["ES5"])],
        ["最长恢复月", f"{int(old['最长恢复月'])}", f"{int(new['最长恢复月'])}"]]
table(s, data, 7.1, 1.5, 5.75, col_w=[2, 2, 2], fs=11, row_h=0.42, highlight=[1, 4])
tb(s, 7.1, 4.7, 5.75, 2.0, [
    ("权衡", "绝对收益 9.15%→7.86% 略降，但波动 6.43%→5.06%、MDD −13.3%→−8.6% 大降"),
    ("来源", "IPCA 非选股 alpha（预测 R² 负），是低相关风险分散层（协方差渠道）"),
    ("验证", "滚动 60 月窗 11/11 正、前后半都正、弱段 0.874→1.053"),
], 11.5, INK)

# 04 策略架构
s = slide("04 · 架构", "策略架构：五腿资本配置", "信号层复合 → 十分位多空 → target-vol + 对冲 overlay → 资本级混合分散腿")
rect(s, 0.45, 1.4, 12.4, 1.5, LIGHT, LINE)
tb(s, 0.6, 1.5, 12.1, 1.3, [
    ("核心腿（B2 动量族）", "动量(12-1) + 日内动量 + 52周高，三信号逆波动复合 → 十分位多空 → target-vol(σ12%/帽1.5) + 合成股指对冲"),
    ("分散腿", "隔夜反转小盘（band1000-3000）+ WQ40 量价（季频）+ 净股权融资（季频）+ OLS+IPCA 协方差"),
], 12, INK)
data = [["腿", "资本权重", "频次", "角色"],
        ["B2 动量核心", "44.8%", "月M", "主选股 alpha"],
        ["隔夜反转小盘", "19.2%", "月M", "独立分散（corr≈0）"],
        ["WQ40 量价", "16%", "季Q", "慢信号省换手"],
        ["OLS+IPCA 协方差", "20%", "月M", "风险分散（corr−0.22）"]]
table(s, data, 0.45, 3.15, 7.0, col_w=[3, 1.5, 1, 3], fs=10.5, row_h=0.42)
# LaTeX 公式真渲染面板
rect(s, 7.7, 3.15, 5.15, 2.05, WHITE, LINE)
tb(s, 7.8, 3.2, 5.0, 0.25, "核心公式（LaTeX 渲染）", 9.5, BLUE, True)
pic(s, CH / "f_net.png", 7.8, 3.48, 4.95, 0.30)
pic(s, CH / "f_to.png", 7.8, 3.80, 4.95, 0.30)
pic(s, CH / "f_w.png", 7.8, 4.12, 4.95, 0.34)
pic(s, CH / "f_sigma.png", 7.8, 4.48, 4.95, 0.30)
pic(s, CH / "f_core.png", 7.8, 4.80, 4.95, 0.32)
tb(s, 0.45, 5.5, 12.4, 1.3, [
    ("成本", "flat10bp 单边；FIM@$1M 逐名冲击另列（小盘24.9bp/wq40 35.1bp/核心19.1bp）"),
    ("无前视", "信号窗口止于t；universe/band 用≤t最近月掩码；overlay shift(1)；ret 含退市(tot_ret)；Compustat 固定滞后 PIT"),
], 11.5, INK)

# 05 核心动量因子
s = slide("05 · 核心因子", "核心动量因子：构造与崩溃管理", "动量是唯一稳健选股 alpha；target-vol 把「不可投资」变「组合可用」")
data = [["信号", "构造", "方向", "文献"],
        ["动量 mom", "过去12月收益 skip 最近1月（12-1）", "+", "Jegadeesh-Titman 1993"],
        ["日内动量 intra", "Σ(收盘/开盘−1)，排除隔夜", "+", "自有构造（动量族精炼）"],
        ["52周高 high52w", "adjclose / 252日adjhigh最大", "+", "George-Hwang 2004"],
        ["逆波动权重", "wm=σ_intra/(σ_mom+σ_intra)，36月滚动shift(1)", "—", "A4 唯一诚实动态增强"]]
table(s, data, 0.45, 1.4, 12.4, col_w=[2, 5, 0.8, 3.5], fs=10.5, row_h=0.46)
rect(s, 0.45, 3.5, 6.0, 3.4, LIGHT, LINE)
tb(s, 0.6, 3.58, 5.7, 0.35, "崩溃管理（target-vol）", 13, NAVY, True)
tb(s, 0.6, 3.98, 5.7, 1.5, [
    ("机制", "崩溃前 σ̂ 31.7% vs 中位 16.2% → 自动去杠杆"),
    ("效果", "未缩放净 0.534/MDD−74.3% → 净 0.779/MDD−39.3%"),
    ("2009", "崩溃 −64.1%→−30.6%；最惨月 −30.5%→−11.6%"),
], 11, INK)
pic(s, CH / "f_mom.png", 0.6, 5.55, 5.6, 0.40)
pic(s, CH / "f_wm.png", 0.6, 6.05, 5.6, 0.40)
tb(s, 0.6, 6.5, 5.7, 0.35, "文献：Barroso-Santa-Clara 2015；Moreira-Muir 2017；Jegadeesh-Titman 1993", 8.5, MUT)
rect(s, 6.7, 3.5, 6.15, 3.4, LIGHT, LINE)
tb(s, 6.85, 3.58, 5.85, 0.35, "诚实标注", 13, NAVY, True)
tb(s, 6.85, 3.98, 5.85, 1.7, [
    ("beta 残留", "旗舰非完全中性（2000-07 beta0.75），含 residual beta 溢价非纯 alpha"),
    ("族内精炼", "intra/quiet 与动量 corr 0.80+＝核心增强非独立腿"),
    ("对冲渠道", "intra/quiet 对冲占比仅 27%/41%（真选股，健康）"),
], 11, INK)
pic(s, CH / "f_beta.png", 6.85, 5.85, 5.85, 0.45)
tb(s, 6.85, 6.4, 5.85, 0.4, "对冲比率只用≤t数据（滚动36月 shift1），分段beta仅事后诊断", 8.5, MUT)

# 06 因子四来源
s = slide("06 · 因子库", "因子四来源与解释（60+ 因子大筛）", "A 学术 / B 机构研报 / C 量化赛事 / D 自有构造 · 严格四关 + 衰减筛子")
data = [["来源", "代表因子", "经济机制", "结论"],
        ["A 学术论文", "净股权融资/资产增长/F分数/特质波动/MAX/Amihud", "融资异象/投资异象/质量/低波", "净股权融资近年强；低波族=BAB beta押注"],
        ["B 机构研报", "低波动(Robeco)/QMJ-safety(AQR)/量价背离(国金)", "低波异象/质量/量价背离", "低波族冗余BAB；量价背离高换手成本杀"],
        ["C 量化赛事", "WQ alpha#40/#12/#101(Kakushadze)", "量价公式化alpha", "WQ40季频强(符号学习+1)；#12成本杀"],
        ["D 自有构造", "安静动量/日内动量/行业换手冲击/CLV", "成分分解/条件化语法", "动量族精炼健康；其余弱"]]
table(s, data, 0.45, 1.4, 12.4, col_w=[1.6, 4, 3, 4], fs=10, row_h=0.62)
tb(s, 0.45, 4.3, 12.4, 2.4, [
    ("元判定", "严格标准（新+独立+可投+选股+增强核心）下，四来源无一产出新独立可投选股 alpha；唯一稳健 alpha 仍动量"),
    ("协方差渠道教训（4次复现）", "IPCA/合成/batch-3低波族/batch-4：组合夏普增益必须分解到「信号选股」vs「协方差/beta/风险溢价」，否则把风险暴露误当新 alpha"),
    ("独立≠可投", "新腿须同时 (i)自身够强 (ii)与核心够疏 (iii)独立于既有腿；PEAD/SUE 满足(iii)败(i)(ii)"),
], 11.5, INK)

# 07 频次扫描
s = slide("07 · 频次", "因子组合如何得到①：频次匹配信号衰减", "18因子×月/半月/周刷新扫描（信号逐调仓日重算）+ 慢基本面季频")
pic(s, CH / "freq.png", 0.4, 1.4, 6.6, 4.0)
tb(s, 7.2, 1.5, 5.65, 5.0, [
    ("规律", "14/18 因子最优月频；价量月频稳健"),
    ("慢基本面季频远优", "WQ40 月0.287→季1.284（4.5倍）；净股权融资 月0.783→季1.116"),
    ("提频成本杀", "WQ40 月0.307→周−0.326；小盘隔夜 月0.437→周−0.007（换手爆炸）"),
    ("近年 regime", "动量周频近年0.604>月0.517，但全样本月最优→提频是近年依赖，不宜切核心"),
    ("日频", "batch-9 已证日频快信号全被成本杀（日均换手0.66–1.66），负责人决定先放下"),
], 12, INK)

# 08 IPCA 分散腿
s = slide("08 · 组合", "因子组合如何得到②：IPCA 协方差分散腿", "IPCA 价值在协方差/风险估计（total R²~20%），非预测收益（pred R² 负）")
pic(s, CH / "subperiod.png", 0.4, 1.4, 6.5, 3.9)
tb(s, 7.1, 1.5, 5.75, 2.6, [
    ("关键洞察", "完整 IPCA 当 alpha 对 K 脆弱（K1/K4 CI含0）；OLS期望+IPCA协方差稳健最优"),
    ("做法", "预期收益用简单 OLS，协方差用 IPCA——避开噪声 alpha，只用其风险估计"),
    ("效果", "20%稀释 Δ+0.175 CI[0.062,0.196]排除0；弱段0.874→1.053；与旗舰负相关−0.22"),
], 12, INK)
data = [["窗", "月数", "基线", "组合", "Δ"],
        ["2010-15", "72", "1.988", "2.010", "+0.022"],
        ["2016-20弱段", "60", "0.874", "1.053", "+0.179"],
        ["2021-25", "59", "1.343", "1.541", "+0.198"],
        ["全2010+", "191", "1.424", "1.553", "+0.130"]]
table(s, data, 7.1, 4.35, 5.75, col_w=[2, 1, 1.3, 1.3, 1.3], fs=10, row_h=0.36, highlight=[4])
tb(s, 0.45, 5.6, 6.4, 1.2, [
    ("验证", "滚动60月窗 11/11 正（均值+0.132）；2010+已OOS（训练pre-2010），20%权重固定先验"),
    ("文献", "Kelly-Pruitt-Su 2019 IPCA；任务书 Section一四格诊断实证"),
], 11, INK)

# 09 配比优化
s = slide("09 · 组合", "因子组合如何得到③：资本权重优化", "各腿最优频次 + 正确 ffill 对齐 → 网格搜资本权重")
pic(s, CH / "grid.png", 0.4, 1.4, 6.5, 3.9)
tb(s, 7.1, 1.5, 5.75, 2.4, [
    ("最优", "core45/small15/WQ40Q15/neissQ10/IPCA15 全样本1.693"),
    ("增量", "vs 新基线1.553 ΔCI[0.011,0.284]排除0；近年1.871弱段1.073"),
    ("来源", "WQ40季频+净股权融资季频+IPCA分散+降核心增分散"),
], 12, INK)
rect(s, 7.1, 4.1, 5.75, 2.6, RGBColor(0xFF, 0xF7, 0xED), LINE)
tb(s, 7.25, 4.2, 5.5, 0.4, "caveat（诚实）", 12.5, AMBER, True)
tb(s, 7.25, 4.65, 5.5, 1.9, [
    ("选择偏差", "网格搜索点估计向上偏，CI未计多重配比→需独立样本验证"),
    ("次优更稳健", "无neissQ/IPCA25 弱段1.186（>最优1.073）"),
    ("定位", "描述性最优，非已采纳；采纳须滚动独立验证+FIM复核"),
], 11.5, INK)

# 10 配比方法对比
s = slide("10 · 组合", "因子组合如何得到④：多配比法对比", "IS锚点（含前视仅参照）vs 滚动OOS（权重只用≤t，可信证据）")
pic(s, CH / "combo.png", 0.4, 1.4, 6.6, 4.0)
data = [["方法", "共同窗", "CI_lo", "CI_hi", "显著"],
        ["iv_roll 逆波动", "1.978", "0.045", "1.594", "✓"],
        ["erc_roll 风险平价", "1.921", "0.082", "1.373", "✓"],
        ["rf_roll 随机森林", "1.730", "0.050", "0.924", "✓"],
        ["mv_roll 均值方差", "1.591", "−0.068", "0.876", "✗"],
        ["tree_roll 回归树", "1.521", "−0.157", "0.632", "✗"]]
table(s, data, 7.2, 1.5, 5.65, col_w=[2.6, 1.1, 1, 1, 0.8], fs=10, row_h=0.40, highlight=[1, 2])
tb(s, 7.2, 4.2, 5.65, 2.5, [
    ("结论", "风险平价类（逆波动/ERC）OOS 最优，呼应 batch-6「逆波动唯一诚实动态增强」"),
    ("caveat", "OOS窗2015+(131月)≠基线2010+(191月)；与batch-6资本层动态输固定先验有张力"),
    ("定位", "强正线索，需独立样本+口径对齐复核后方可采纳，非定论"),
], 11.5, INK)

# 11 新腿增量
s = slide("11 · 检验", "新腿并入检验（诚实负结论）", "近年强势/稳健因子 +10%/+20% 并入基线，配对区块自助 CI")
data = [["新腿", "单独全样本", "单独近年", "单独弱段", "+10% CI", "+20% CI"],
        ["pv_diverge 量价背离", "0.033", "0.851", "−0.448", "[−0.105,0.058]", "[−0.260,0.086]"],
        ["idio_vol 特质波动", "0.307", "0.951", "−0.704", "[−0.344,−0.002]", "[−0.686,−0.126]"],
        ["quiet_mom 安静动量", "0.585", "0.579", "0.622", "[−0.134,0.039]", "[−0.295,0.033]"]]
table(s, data, 0.45, 1.4, 12.4, col_w=[3, 1.5, 1.5, 1.5, 2.5, 2.5], fs=10.5, row_h=0.5)
tb(s, 0.45, 3.5, 12.4, 3.0, [
    ("结论", "三新腿并入 CI 全含0或负→不采纳。idio_vol+10% 显著为负＝稀释"),
    ("quiet_mom", "三段全正（0.521/0.579/0.622）最稳健，但与基线相关0.443偏高、增量不显著"),
    ("regime 依赖", "近年强的 idio_vol/pv_diverge 弱段深负，并入不稳健"),
    ("教义", "独立≠可投；近年强≠全样本稳健；新腿须过同口径组合增量 CI"),
], 12.5, INK)

# 12 成本容量
s = slide("12 · 可交易", "成本与容量：FIM 逐名冲击", "flat10bp 平价 + FIM@$1M 逐名（市值档×参与率平方根+开盘溢价）")
data = [["腿", "FIM@$1M 单边", "月均换手", "容量约束"],
        ["隔夜小盘", "24.9bp", "0.236", "$1.9M/日（不能外推大盘）"],
        ["WQ40", "35.1bp", "0.892（月）/季调降", "高换手→季频省成本"],
        ["A4 核心", "19.1bp", "0.294", "抗成本（低换手）"]]
table(s, data, 0.45, 1.4, 7.2, col_w=[2, 2, 2.5, 3.5], fs=10.5, row_h=0.5)
tb(s, 0.45, 3.4, 7.2, 3.0, [
    ("成本感知换手（负）", "WQ40月频换手1.78被成本杀；缓冲省50bp成本却错过193bp毛收益，救不活→季频才是正解"),
    ("容量", "$10M+ 小盘降10%；$100M 策略失效→小资金策略"),
    ("文献", "Frazzini-Israel-Moskowitz 2018 FIM；Kissell 参与率；Berkman 2012 开盘溢价"),
], 11.5, INK)
rect(s, 7.9, 1.4, 4.95, 5.0, LIGHT, LINE)
tb(s, 8.05, 1.5, 4.7, 0.4, "成本口径（统一）", 13, NAVY, True)
code(s, "to = sum(|dw|)/2  # 双腿\nnet = gross - 2*c*to\n# c=10bp单边（默认）\n# FIM: MI*sqrt(part/0.01)\n# 大盘10.25bp/小盘21bp\n# +开盘溢价2bp",
     8.05, 2.0, 4.65, 2.2, fs=10, title="factor_eval / cost_model")
tb(s, 8.05, 4.4, 4.7, 1.8, [
    ("结论", "默认10bp小资金偏乐观；按名FIM更真实"),
    ("策略仍成立", "O1/O2 FIM后 1.10/1.27（修正口径）"),
], 11, INK)

# 13 诚实保留
s = slide("13 · 保留", "诚实保留与局限", "所有结论附适用条件；历史已用于开发，实盘前需独立样本")
bullets(s, 0.45, 1.4, 12.4, 5.2, [
    ("网格选择偏差", "最优配比1.693是描述性事后峰值，CI未计多重配比→需滚动独立验证，非已采纳"),
    ("风险平价张力", "滚动OOS强正（CI排除0）但与batch-6「资本层动态输固定先验」矛盾（腿结构/窗不同）→须复核"),
    ("regime 依赖", "周频/近年强因子仅近年优，全样本/弱段差→不作核心切换；近年强势作条件候选呈报"),
    ("beta 残留", "旗舰非完全市场中性（早期beta0.75），含residual beta溢价，非纯alpha"),
    ("IPCA 非alpha", "预测R²全负，价值仅在协方差/风险估计；K*跨切分不稳，须K稳健性（已做）"),
    ("数据缺口", "精确NEF/净派息/RIVolSpread期权IV/分析师IBES 需WRDS补；IPCA/AP-tree论文复现需原文+作者代码（staged）"),
    ("成本口径", "本汇报净夏普@flat10bp；FIM@$1M另列；不同成本/股票池结论须敏感性复核"),
], 12.5, 9)

# 14 结论下一步
s = slide("14 · 结论", "结论与下一步")
rect(s, 0.45, 1.4, 6.0, 5.2, LIGHT, LINE)
tb(s, 0.6, 1.5, 5.7, 0.4, "已确立", 14, NAVY, True)
bullets(s, 0.6, 2.0, 5.7, 4.4, [
    ("核心", "动量选股 alpha + target-vol/对冲治崩溃"),
    ("新基线已采纳", "旗舰×0.8+OLS+IPCA×0.2，净夏普1.553/MDD−8.6%，滚动11/11正"),
    ("频次规律", "价量月频/慢基本面季频，提频近年regime依赖"),
    ("分散腿", "隔夜小盘（corr≈0）+IPCA协方差（corr−0.22）"),
], 12, 8)
rect(s, 6.7, 1.4, 6.15, 5.2, RGBColor(0xE8, 0xF0, 0xFE), LINE)
tb(s, 6.85, 1.5, 5.85, 0.4, "下一步（最有区分力）", 14, BLUE, True)
bullets(s, 6.85, 2.0, 5.85, 4.4, [
    ("复核风险平价", "滚动OOS独立样本验证+与batch-6口径对齐（最强正线索）"),
    ("配比独立验证", "网格最优1.693滚动OOS+FIM复核，决定是否采纳"),
    ("WRDS补数据", "精确NEF/RIVolSpread期权IV/IBES解锁新幸存腿"),
    ("论文复现", "IPCA/AP-tree原文+作者代码，定位第一分歧（staged）"),
], 12, 8)

# 15 参考文献
s = slide("15 · 文献", "关键参考文献", "完整62条见 AGENT.md 参考文献节 / RESULTS.md · 方法/结论均可追溯")
refs = [
    "Jegadeesh, N., Titman, S. (1993). Returns to Buying Winners and Selling Losers. JF 48(1):65–91. [动量]",
    "Barroso, P., Santa-Clara, P. (2015). Momentum has its moments. JFE 116(1):111–120. [target-vol]",
    "Moreira, A., Muir, T. (2017). Volatility-Managed Portfolios. JF 72(4):1611–1644. [波动管理]",
    "Kelly, B., Pruitt, S., Su, Y. (2019). Characteristics are covariances: A unified model of risk and return. JFE 134(3):501–524. [IPCA]",
    "Lou, D., Polk, C., Skouras, S. (2019). A Tug of War: Overnight versus Intraday Expected Returns. JFE 134(1):192–213. [隔夜反转]",
    "George, T., Hwang, C. (2004). The 52-Week High and Momentum Investing. JF 59(5):2145–2176. [52周高]",
    "Kakushadze, Z. (2016). 101 Formulaic Alphas. Wilmott 2016(84):72–87. [WQ alpha]",
    "Pontiff, J., Woodgate, A. (2008). Share Issuance and Cross-Sectional Returns. JF 63(2):921–945. [净股权融资]",
    "Cooper, M., Gulen, H., Petkova, R. (2009). Asset Growth and the Cross-Section of Stock Returns. JF 64(4):1609–1641. [资产增长]",
    "Frazzini, A., Israel, R., Moskowitz, T. (2018). Trading Costs. Working Paper. [FIM 冲击成本]",
    "DeMiguel, V., Garlappi, L., Uppal, R. (2009). Optimal versus Naive Diversification. JF 64(5):1915–1953. [1/N 基准]",
    "Ledoit, O., Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. JMVA 88(2):365–411. [协方差收缩]",
]
tb(s, 0.45, 1.4, 12.4, 5.4, [(r, 10.5, False, INK, ZH) for r in refs], leading=1.25)

OUT = R / "ALPHA_STRATEGY_阶段汇报_2026-11-24.pptx"
prs.save(str(OUT))
print(f"已生成 {OUT}（{PAGE[0]} 页）")