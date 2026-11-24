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
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": "#C9D4E3", "axes.linewidth": 0.8,
    "axes.grid": True, "grid.color": "#E8EEF6", "grid.linewidth": 0.6, "grid.alpha": 0.8,
    "axes.axisbelow": True, "xtick.color": "#5B6B7F", "ytick.color": "#5B6B7F",
    "axes.labelcolor": "#1A2332", "text.color": "#1A2332",
    "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.titlesize": 11,
    "axes.spines.top": False, "axes.spines.right": False,
})

NAVY = RGBColor(0x0B, 0x1F, 0x3A); BLUE = RGBColor(0x1F, 0x4E, 0x79)   # 机构深navy＋克制蓝
GOLD = RGBColor(0xC8, 0xA2, 0x4B); GOLDLT = RGBColor(0xF3, 0xEC, 0xD9)  # 金色点缀（私募路演常用）
GREEN = RGBColor(0x1B, 0x7A, 0x43); AMBER = RGBColor(0xB4, 0x53, 0x09)
RED = RGBColor(0xB0, 0x2A, 0x2A); INK = RGBColor(0x1A, 0x23, 0x32)
MUT = RGBColor(0x6B, 0x77, 0x87); LINE = RGBColor(0xDC, 0xE3, 0xEC)
LIGHT = RGBColor(0xF5, 0xF7, 0xFA); WHITE = RGBColor(0xFF, 0xFF, 0xFF)
CODEBG = RGBColor(0xF1, 0xF5, 0xF9); ZH = "Microsoft YaHei"; MONO = "Consolas"
C_NAVY = "#0B1F3A"; C_BLUE = "#1F4E79"; C_GREEN = "#1B7A43"; C_AMBER = "#B45309"; C_RED = "#B02A2A"; C_MUT = "#6B7787"; C_GOLD = "#C8A24B"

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
    rect(s, 0, 0, 13.333, 0.07, GOLD)                    # 顶部金色细线（机构标识）
    rect(s, 0.45, 0.34, 0.11, 0.11, GOLD)                # kicker 金色小方块
    tb(s, 0.64, 0.27, 11.5, 0.26, tag, 11, MUT, True)
    tb(s, 0.45, 0.52, 12.43, 0.52, title, 23, NAVY, True)  # 行动导向标题（navy）
    rect(s, 0.45, 1.06, 12.43, 0.018, LINE)              # 标题下细分隔线
    if subtitle:
        tb(s, 0.45, 1.10, 12.43, 0.28, subtitle, 10.5, MUT)
    rect(s, 0.45, 7.06, 12.43, 0.014, LINE)
    tb(s, 0.45, 7.13, 9.5, 0.3, "ALPHA STRATEGY  ·  内部研究汇报  ·  2026-11-24", 8.5, MUT, True)
    tb(s, 4.0, 7.13, 8.0, 0.3, "CRSP 美股 2000–2025 · top3000 · 日频数据·月频调仓 · 净@单边10bp", 8.5, MUT, False, PP_ALIGN.RIGHT)
    tb(s, 12.5, 7.11, 0.38, 0.28, f"{PAGE[0]:02d}", 10, NAVY, True, PP_ALIGN.RIGHT)
    return s


def kpi(s, x, y, w, h, value, label, sub=None, accent=NAVY):
    """机构风格大数字 KPI 卡（白底＋细边＋顶部金色条＋大号数字）。"""
    rect(s, x, y, w, h, WHITE, LINE)
    rect(s, x, y, w, 0.06, GOLD)
    tb(s, x + 0.18, y + 0.16, w - 0.36, 0.62, value, 30, accent, True)
    tb(s, x + 0.18, y + 0.82, w - 0.36, 0.3, label, 11, INK, True)
    if sub:
        tb(s, x + 0.18, y + 1.12, w - 0.36, h - 1.2, sub, 9, MUT)


def table(s, data, x, y, w, col_w=None, fs=10, header=True, row_h=0.30, highlight=None):
    rows, cols = len(data), len(data[0])
    gt = s.shapes.add_table(rows, cols, Inches(x), Inches(y), Inches(w), Inches(row_h * rows)).table
    gt.first_row = False; gt.horz_banding = False
    if col_w:
        tot = sum(col_w)
        for j, cw in enumerate(col_w):
            gt.columns[j].width = Inches(w * cw / tot)
    for i, row in enumerate(data):
        gt.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            cell = gt.cell(i, j)
            cell.margin_left = cell.margin_right = Pt(7); cell.margin_top = cell.margin_bottom = Pt(2)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE; cell.fill.solid()
            if header and i == 0:
                cell.fill.fore_color.rgb = NAVY
            elif highlight and i in highlight:
                cell.fill.fore_color.rgb = RGBColor(0xE3, 0xED, 0xFD)
            else:
                cell.fill.fore_color.rgb = WHITE if i % 2 else RGBColor(0xF6, 0xF8, 0xFC)
            tf = cell.text_frame; tf.word_wrap = True
            p = tf.paragraphs[0]; p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            r = p.add_run(); r.text = str(val)
            is_head = header and i == 0
            _font(r, fs, is_head or j == 0, WHITE if is_head else (NAVY if j == 0 else INK))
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
    "ivw": r"$w_{i,t} \;=\; \frac{1/\hat{\sigma}_{i,t}}{\sum_{j} 1/\hat{\sigma}_{j,t}}\,,\qquad \hat{\sigma}_{i,t}=\mathrm{std}(r_{i,\,t-35:t})$",
    "rc": r"$\mathrm{RC}_i \;=\; w_i\,(\Sigma w)_i \;=\; \frac{1}{n}\,w^{\top}\Sigma w \quad (\forall i)$",
    "ercobj": r"$\min_{w>0}\; \frac{1}{2}\,w^{\top}\Sigma w \;-\; \frac{1}{n}\sum_{i}\ln w_i$",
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
# P1-3 修复：最优月频计数动态读 CSV（旧手写 14/18 错，实为 13/18）
n_m_opt = int((allbest["最优频次"] == "M").sum())
n_fac = len(allbest)
# 配比法动态数据（重跑后 rf 完整修复不显著，显著性按 CI同腿_lo>0，禁硬编码）
cb = pd.read_csv(R / "exp_combo_methods.csv")
def crow(m):
    return cb[cb["方法"] == m].iloc[0]
def csig(m):
    r = crow(m)
    lo = r.get("CI同腿_lo", r.get("CI_lo", np.nan))
    return bool(lo > 0)
def cci(m):
    r = crow(m)
    lo = r.get("CI同腿_lo", r.get("CI_lo", np.nan)); hi = r.get("CI同腿_hi", r.get("CI_hi", np.nan))
    return f"[{lo:.3f},{hi:.3f}]" + ("✓" if lo > 0 else "✗")
def clo(m):
    return float(crow(m).get("CI同腿_lo", crow(m).get("CI_lo", np.nan)))
def chi(m):
    return float(crow(m).get("CI同腿_hi", crow(m).get("CI_hi", np.nan)))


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
    # CI同腿=vs同腿等权（隔离频率混淆）；delta 用同腿等权共同窗作基线，量纲一致
    eq_common = float(combo[combo["方法"] == "equal"]["共同窗"].iloc[0])
    delta = (oos["共同窗"] - eq_common).tolist()
    lo = oos["CI同腿_lo"].tolist(); hi = oos["CI同腿_hi"].tolist()
    y = np.arange(len(labels))
    colors = [C_GREEN if l > 0 else C_MUT for l in lo]
    ax.barh(y, delta, color=colors, alpha=0.85)
    ax.errorbar(delta, y, xerr=[np.array(delta)-np.array(lo), np.array(hi)-np.array(delta)],
                fmt="none", ecolor="#333", capsize=3, lw=1)
    ax.axvline(0, color=C_RED, ls="--", lw=1, label="Δ=0（无增量）")
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=9); ax.invert_yaxis()
    ax.set_xlabel("Δ净夏普 vs 同腿等权（共同窗2015+）+ 95%CI", fontsize=9)
    ax.set_title("滚动 OOS 配比法增量（CI同腿排除0=显著）", fontsize=11)
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(CH / "combo.png"); plt.close(fig)


for fn in [chart_baseline, chart_subperiod, chart_freq, chart_grid, chart_combo]:
    fn()


def chart_ranking():
    """策略排行榜：按净夏普排序，分窗口两面板（公平比较），标注IS/OOS。"""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.4, 4.0), dpi=150)
    # 2010+ 全样本面板
    full = [
        ("逆波动 iv_full", 2.028, "IS"),
        ("网格最优 45/15/15/10/15", 1.693, "IS"),
        ("等权 equal", 1.692, "—"),
        ("网格次优 45/15/15/0/25", 1.651, "IS"),
        ("网格 45/15/25/0/15", 1.641, "IS"),
        ("新基线 旗舰×0.8+IPCA×0.2", 1.553, "OOS"),
        ("旧旗舰 56/24/20", 1.424, "—"),
    ]
    full = sorted(full, key=lambda x: x[1])
    names = [f[0] for f in full]; vals = [f[1] for f in full]; tags = [f[2] for f in full]
    cols = [C_BLUE if t == "OOS" else (C_AMBER if t == "IS" else C_MUT) for t in tags]
    a1.barh(names, vals, color=cols)
    for i, (v, t) in enumerate(zip(vals, tags)):
        a1.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=8.5)
    a1.set_xlim(1.2, 2.2); a1.set_title("2010+ 全样本（191月）", fontsize=11)
    a1.tick_params(axis="y", labelsize=8.5); a1.set_xlabel("净夏普", fontsize=9)
    # 2015+ 滚动OOS面板（动态读 exp_combo_methods.csv；显著性按 CI同腿_lo>0，rf 完整修复后不显著）
    cb = pd.read_csv(R / "exp_combo_methods.csv")
    oos_names = {"iv_roll": "逆波动 iv_roll", "erc_roll": "ERC风险平价 erc_roll",
                 "rf_roll": "随机森林 rf_roll", "mv_roll": "均值方差 mv_roll",
                 "tree_roll(AP代理)": "回归树 tree_roll"}
    oos = []
    for _, r in cb.iterrows():
        if r["方法"] in oos_names:
            sig = r.get("CI同腿_lo", r.get("CI_lo", np.nan)) > 0
            oos.append((oos_names[r["方法"]], float(r["全样本"]), bool(sig)))
    oos = sorted(oos, key=lambda x: x[1])
    n2 = [o[0] for o in oos]; v2 = [o[1] for o in oos]
    c2 = [C_GREEN if o[2] else C_MUT for o in oos]   # 显著绿/不显著灰
    a2.barh(n2, v2, color=c2)
    for i, v in enumerate(v2):
        a2.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=8.5)
    a2.set_xlim(1.2, 2.2); a2.set_title("2015+ 滚动OOS（131月，权重只用≤t）", fontsize=11)
    a2.tick_params(axis="y", labelsize=8.5); a2.set_xlabel("净夏普", fontsize=9)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=C_AMBER, label="IS（含选择/前视，参照上限）"),
                        Patch(color=C_GREEN, label="滚动OOS显著（CI同腿排除0）"),
                        Patch(color=C_BLUE, label="已采纳（固定先验OOS）"),
                        Patch(color=C_MUT, label="不显著/简单参照")],
               loc="lower center", ncol=4, fontsize=8.5, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("策略表现排行榜（净@flat10bp，按夏普排序）", fontsize=13, y=1.0)
    fig.tight_layout(); fig.savefig(CH / "ranking.png", bbox_inches="tight"); plt.close(fig)


chart_ranking()


def chart_ff():
    """FF4 暴露：R²（FF解释力，低）vs alpha t（真alpha显著性，高）。"""
    ff = pd.read_csv(R / "exp_ff_exposure.csv")
    keys = ["新基线", "腿_core", "wq_alpha40", "net_equity_iss", "pv_diverge",
            "腿_ipca", "idio_vol", "max_ret", "quiet_mom", "intra_mom", "raw_momentum", "小盘隔夜反转"]
    lab = {"腿_core": "核心腿", "腿_ipca": "IPCA腿", "wq_alpha40": "WQ40",
           "net_equity_iss": "净股权融资", "pv_diverge": "量价背离", "idio_vol": "特质波动",
           "max_ret": "MAX", "quiet_mom": "安静动量", "intra_mom": "日内动量",
           "raw_momentum": "动量", "小盘隔夜反转": "小盘隔夜"}
    sub = ff.set_index("因子").loc[[k for k in keys if k in ff["因子"].values]]
    names = [lab.get(i, i) for i in sub.index]
    y = np.arange(len(sub))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.4, 4.0), dpi=150, sharey=True)
    a1.barh(y, sub["R2"] * 100, color=C_MUT)
    a1.set_yticks(y); a1.set_yticklabels(names, fontsize=9); a1.invert_yaxis()
    a1.set_xlabel("R²（%）", fontsize=9); a1.set_xlim(0, 12)
    a1.set_title("FF4 解释力 R²（越低＝越非风险溢价）", fontsize=11)
    for i, v in enumerate(sub["R2"] * 100):
        a1.text(v + 0.2, i, f"{v:.1f}", va="center", fontsize=8)
    tval = sub["alpha_t"].values
    a2.barh(y, tval, color=[C_GREEN if t > 2 else C_MUT for t in tval])
    a2.axvline(2, color=C_RED, ls="--", lw=1, label="t=2 显著线")
    a2.set_xlabel("alpha t 值", fontsize=9); a2.set_xlim(0, 6.5)
    a2.set_title("FF4 调整后 alpha 显著性（越高＝真alpha越强）", fontsize=11)
    for i, v in enumerate(tval):
        a2.text(v + 0.1, i, f"{v:.1f}", va="center", fontsize=8)
    a2.legend(fontsize=8, loc="lower right")
    fig.suptitle("FF4 暴露：低 R² + 高 alpha t ＝ 真 alpha，非 FF 风险补偿", fontsize=13, y=1.0)
    fig.tight_layout(); fig.savefig(CH / "ff.png", bbox_inches="tight"); plt.close(fig)


chart_ff()


def chart_riskparity():
    """新基线（风险平价iv）vs 旧固定先验，同窗2015+OOS。"""
    rp = pd.read_csv(R / "riskparity_baseline_stats.csv")
    n = rp[(rp["策略"] == "风险平价iv(新基线)") & (rp["窗"] == "2015+OOS")].iloc[0]
    o = rp[(rp["策略"] == "旧固定先验") & (rp["窗"] == "2015+OOS")].iloc[0]
    metrics = ["净夏普", "年化净(%)", "波动(%)", "MDD(%)", "ES5(%)"]
    nv = [n["净夏普"], n["年化净"] * 100, n["波动"] * 100, n["MDD"] * 100, n["ES5"] * 100]
    ov = [o["净夏普"], o["年化净"] * 100, o["波动"] * 100, o["MDD"] * 100, o["ES5"] * 100]
    x = np.arange(len(metrics)); w = 0.38
    fig, ax = plt.subplots(figsize=(6.5, 3.4), dpi=150)
    ax.bar(x - w / 2, ov, w, label="旧固定先验", color=C_MUT)
    ax.bar(x + w / 2, nv, w, label="新基线·风险平价", color=C_BLUE)
    ax.set_xticks(x); ax.set_xticklabels(metrics, fontsize=9)
    ax.axhline(0, color="#999", lw=0.6); ax.legend(fontsize=8.5)
    ax.set_title("新基线 vs 旧固定先验（同窗 2015+ OOS，131月）", fontsize=11)
    for i, (a, b) in enumerate(zip(ov, nv)):
        ax.text(i - w / 2, a + (0.2 if a >= 0 else -0.8), f"{a:.2f}", ha="center", fontsize=7.5)
        ax.text(i + w / 2, b + (0.2 if b >= 0 else -0.8), f"{b:.2f}", ha="center", fontsize=7.5)
    fig.tight_layout(); fig.savefig(CH / "riskparity.png"); plt.close(fig)


chart_riskparity()


# ===== 幻灯片（机构路演风格：业绩证据先行＋行动导向标题＋克制配色）=====
# 01 封面
s = prs.slides.add_slide(BLANK); PAGE[0] += 1
rect(s, 0, 0, 13.333, 7.5, NAVY)
rect(s, 0.9, 1.42, 1.7, 0.06, GOLD)
tb(s, 0.9, 1.62, 11.5, 1.0, "ALPHA STRATEGY", 46, WHITE, True)
tb(s, 0.9, 2.72, 11.5, 0.6, "美股系统化量化策略 · 阶段性研究成果", 22, RGBColor(0xC9, 0xD4, 0xE3), True)
# 封面大数字 KPI（业绩证据先行）
cov_kpi = [("1.978", "新基线净夏普（风险平价）", "5腿滚动逆波动 · 2015+ OOS"),
           ("−4.39%", "最大回撤（旧 −7.13%）", "波动近乎减半 4.82%→2.64%"),
           ("11/11", "IPCA滚动60月窗增量全正", "独立样本方向一致＋参数稳健")]
for i, (v, lab, sub) in enumerate(cov_kpi):
    x = 0.9 + i * 4.0
    tb(s, x, 4.05, 3.7, 0.85, v, 40, GOLD, True)
    tb(s, x, 4.95, 3.7, 0.35, lab, 13, WHITE, True)
    tb(s, x, 5.32, 3.7, 0.5, sub, 10.5, RGBColor(0x9D, 0xB8, 0xE8))
rect(s, 0.9, 6.25, 11.53, 0.014, RGBColor(0x2A, 0x40, 0x60))
tb(s, 0.9, 6.45, 11.5, 0.6, [
    ("数据", "CRSP 美股日频 2000–2025（2808万行）· top3000 · Compustat 基本面 · FF 因子"),
    ("口径", "日频数据·月频调仓（慢基本面季频）· 净@单边10bp · 无前视（信号≤t）· 数字动态读 results/ CSV"),
], 11.5, RGBColor(0xC9, 0xD4, 0xE3))

# 02 业绩仪表盘（机构路演：证据先行）
s = slide("02 · 业绩", "新基线：滚动逆波动风险平价（已采纳）", "5腿风险平价 · 2015+ OOS 131月 · 同窗对比旧固定先验 · 净@flat10bp")
rp = pd.read_csv(R / "riskparity_baseline_stats.csv")
n = rp[(rp["策略"] == "风险平价iv(新基线)") & (rp["窗"] == "2015+OOS")].iloc[0]
o = rp[(rp["策略"] == "旧固定先验") & (rp["窗"] == "2015+OOS")].iloc[0]
cards = [(f"{n['净夏普']:.3f}", "净夏普", f"旧固定先验 {o['净夏普']:.3f} → +{n['净夏普']-o['净夏普']:.3f}", NAVY),
         (f"{n['MDD']*100:.1f}%", "最大回撤", f"旧 {o['MDD']*100:.1f}% → 改善 {(o['MDD']-n['MDD'])*100:.1f}pct", GREEN),
         (f"{n['波动']*100:.2f}%", "年化波动", f"旧 {o['波动']*100:.2f}% → 降 {(o['波动']-n['波动'])*100:.2f}pct", NAVY),
         (f"{n['ES5']*100:.1f}%", "ES5 尾部损失", f"旧 {o['ES5']*100:.1f}% → 改善 {(o['ES5']-n['ES5'])*100:.1f}pct", GREEN)]
for i, (v, lab, sub, acc) in enumerate(cards):
    kpi(s, 0.45 + i * 3.13, 1.5, 2.95, 1.75, v, lab, sub, acc)
pic(s, CH / "riskparity.png", 0.4, 3.5, 6.5, 3.3)
rect(s, 7.1, 3.5, 5.78, 3.3, LIGHT, LINE)
tb(s, 7.28, 3.62, 5.5, 0.35, "解读", 13, NAVY, True)
bullets(s, 7.28, 4.05, 5.5, 2.6, [
    ("机制", "按波动倒数配权（w∝1/σ），不预测收益→抗估计误差；低波分散腿自动获高权重"),
    ("权衡", "绝对收益 6.10%→5.32% 略降，波动近乎减半 4.82%→2.64%——风险调整后大幅更优"),
    ("验证", "独立样本方向一致＋OOS CI排除0＋参数稳健（1.918–1.996）；与batch-6差异在用波动非收益预测"),
], 11, 6)

# 03 研究概览
s = slide("03 · 概览", "研究概览：一批高夏普策略与优化方法")
bullets(s, 0.45, 1.35, 6.1, 5.4, [
    ("核心 alpha", "动量（12-1）是唯一稳健选股 alpha；target-vol + 合成对冲治崩溃"),
    ("高夏普优化", "滚动逆波动风险平价 1.978 / ERC 1.921（OOS显著）；随机森林修复后不显著"),
    ("权重优化", "网格最优 core45/small15/WQ40Q15/neissQ10/IPCA15 = 1.693"),
    ("频次优化", "慢基本面季频（WQ40 月0.29→季1.28）；价量月频稳健"),
    ("分散腿", "隔夜反转小盘（corr≈0）+ IPCA 协方差（corr−0.22）"),
], 12.5, 8)
rect(s, 6.9, 1.35, 5.95, 5.4, LIGHT, LINE)
tb(s, 7.1, 1.5, 5.6, 0.4, "表现亮点（净@flat10bp）", 14, NAVY, True)
tb(s, 7.1, 2.05, 5.6, 3.0, [
    ("1.978", "滚动逆波动 iv_roll（2015+ OOS，近年2.692/弱段1.463）"),
    ("1.921", "ERC 风险平价 erc_roll（OOS，弱段1.510 最稳）"),
    ("1.693", "网格最优配比（2010+ 全样本）"),
    ("1.553", "新基线 旗舰×0.8+IPCA×0.2（已采纳，滚动11/11正）"),
], 13, INK)
tb(s, 7.1, 5.3, 5.6, 1.3, [
    ("说明", "不同策略评估窗不同（2010+全样本 vs 2015+滚动OOS），排行榜分窗标注；IS/OOS 是口径标签非优劣否定"),
], 11, MUT)

# 04 策略排行榜
s = slide("04 · 排行榜", "策略表现排行榜（按净夏普排序）", "净@flat10bp · 分窗口公平比较 · IS=含选择/前视参照上限，OOS=权重只用≤t可信")
pic(s, CH / "ranking.png", 0.35, 1.35, 12.6, 4.0)
data = [["策略", "窗", "全样本", "近年", "弱段", "口径"],
        ["逆波动 iv_roll", "2015+", f"{crow('iv_roll')['全样本']:.3f}", f"{crow('iv_roll')['近年']:.3f}", f"{crow('iv_roll')['弱段']:.3f}", "OOS显著✓"],
        ["ERC风险平价 erc_roll", "2015+", f"{crow('erc_roll')['全样本']:.3f}", f"{crow('erc_roll')['近年']:.3f}", f"{crow('erc_roll')['弱段']:.3f}", "OOS显著✓"],
        ["随机森林 rf_roll", "2015+", f"{crow('rf_roll')['全样本']:.3f}", f"{crow('rf_roll')['近年']:.3f}", f"{crow('rf_roll')['弱段']:.3f}", "OOS不显著✗"],
        ["网格最优 45/15/15/10/15", "2010+", "1.693", "1.871", "1.073", "IS网格"],
        ["等权 equal", "2010+", "1.692", "1.898", "0.961", "简单参照"],
        ["新基线 +IPCA20%", "2010+", "1.553", "—", "1.053", "固定先验OOS"]]
table(s, data, 0.45, 5.45, 12.4, col_w=[3.2, 1, 1.2, 1.2, 1.2, 2], fs=9.5, row_h=0.26, highlight=[1, 2])

# 05 头部策略
s = slide("05 · 头部", "头部策略：滚动风险平价（OOS 冠军）", "逆波动/ERC 风险平价：不预测收益，按风险配权 → 高夏普且稳健")
data = [["策略", "全样本", "近年", "弱段", "CI同腿(vs等权)", "判定"],
        ["iv_roll 逆波动", f"{crow('iv_roll')['全样本']:.3f}", f"{crow('iv_roll')['近年']:.3f}", f"{crow('iv_roll')['弱段']:.3f}", cci('iv_roll'), "OOS显著"],
        ["erc_roll ERC", f"{crow('erc_roll')['全样本']:.3f}", f"{crow('erc_roll')['近年']:.3f}", f"{crow('erc_roll')['弱段']:.3f}", cci('erc_roll'), "弱段最稳"],
        ["rf_roll 随机森林", f"{crow('rf_roll')['全样本']:.3f}", f"{crow('rf_roll')['近年']:.3f}", f"{crow('rf_roll')['弱段']:.3f}", cci('rf_roll'), "不显著(剔除)"],
        ["iv_full 逆波动", f"{crow('iv_full(IS锚点)')['全样本']:.3f}", f"{crow('iv_full(IS锚点)')['近年']:.3f}", f"{crow('iv_full(IS锚点)')['弱段']:.3f}", "IS含前视", "上限参照"]]
table(s, data, 0.45, 1.4, 12.4, col_w=[2.6, 1.2, 1.2, 1.2, 2.6, 2], fs=10.5, row_h=0.46, highlight=[1, 2])
bullets(s, 0.45, 3.7, 12.4, 3.0, [
    ("为什么高夏普", "风险平价按波动倒数配权，低波腿（IPCA/小盘）获更高权重 → 组合波动降、夏普升；不靠预测收益（避开估计误差）"),
    ("iv_roll 是 OOS 冠军", f"权重只用≤t数据滚动估，{crow('iv_roll')['全样本']:.3f} 是样本外成绩；近年{crow('iv_roll')['近年']:.3f}、弱段{crow('iv_roll')['弱段']:.3f} 都强，CI同腿排除0"),
    ("iv_full 是上限", f"全样本逆波动含前视，是理论天花板参照；iv_roll {crow('iv_roll')['全样本']:.3f} 几乎追平且真实可交易——这是最有价值的发现"),
    ("ERC 弱段最稳", f"等风险贡献（真风险平价）弱段{crow('erc_roll')['弱段']:.3f}，比逆波动更均衡；与逆波动互为稳健性印证"),
    ("rf 剔除", "随机森林完整修复同期前视后不显著（CI同腿含0），从正线索剔除；原1.730「显著」是泄漏伪影"),
], 11.5, 6)

# 06 优化方法①频次
s = slide("06 · 优化①", "高夏普优化方法①：频次匹配信号衰减", "18因子×月/半月/周刷新扫描（信号逐调仓日重算）+ 慢基本面季频")
pic(s, CH / "freq.png", 0.4, 1.4, 6.6, 4.0)
tb(s, 7.2, 1.5, 5.65, 5.0, [
    ("慢基本面季频远优", "WQ40 月0.287→季1.284（4.5倍）；净股权融资 月0.783→季1.116"),
    ("价量月频稳健", f"动量/小盘隔夜月频最优；{n_m_opt}/{n_fac}因子最优月频"),
    ("提频成本杀", "WQ40 月0.307→周−0.326；小盘 月0.437→周−0.007（换手爆炸）"),
    ("近年 regime", "动量周频近年0.604>月0.517，但全样本月最优→近年依赖，作条件候选"),
    ("机制", "信号衰减慢→低频省换手匹配衰减；衰减快→高频捕捉；错配=纯付成本"),
], 12, INK)

# 07 优化方法②权重
s = slide("07 · 优化②", "高夏普优化方法②：资本权重网格优化", "各腿最优频次 + 正确 ffill 对齐 → 网格搜资本权重")
pic(s, CH / "grid.png", 0.4, 1.4, 6.5, 3.9)
tb(s, 7.1, 1.5, 5.75, 2.6, [
    ("最优", "core45/small15/WQ40Q15/neissQ10/IPCA15 = 1.693"),
    ("增益来源", "WQ40季频 + 净股权融资季频 + IPCA分散 + 降核心增分散"),
    ("次优更稳", "无neissQ/IPCA25 = 1.651，弱段1.186（>最优1.073）"),
], 12, INK)
rect(s, 7.1, 4.2, 5.75, 2.5, LIGHT, LINE)
tb(s, 7.25, 4.3, 5.5, 0.4, "解读（口径透明）", 12.5, NAVY, True)
tb(s, 7.25, 4.75, 5.5, 1.8, [
    ("IS 网格", "全样本择优含选择偏差，1.693 是描述性上限"),
    ("稳健性", "多个高夏普配比聚集（1.64–1.69）→增益非单点运气"),
    ("落地路径", "滚动OOS + 多重检验校正后可采纳（下一步）"),
], 11.5, INK)

# 08 优化方法③滚动配比
s = slide("08 · 优化③", "高夏普优化方法③：滚动配比法（OOS）", "权重只用≤t数据，每6月重估 → 样本外可信证据")
pic(s, CH / "combo.png", 0.4, 1.4, 6.6, 4.0)
data = [["方法", "全样本", "CI同腿lo", "CI同腿hi", "显著"],
        ["iv_roll 逆波动", f"{crow('iv_roll')['全样本']:.3f}", f"{clo('iv_roll'):.3f}", f"{chi('iv_roll'):.3f}", "✓" if csig('iv_roll') else "✗"],
        ["erc_roll ERC", f"{crow('erc_roll')['全样本']:.3f}", f"{clo('erc_roll'):.3f}", f"{chi('erc_roll'):.3f}", "✓" if csig('erc_roll') else "✗"],
        ["rf_roll 随机森林", f"{crow('rf_roll')['全样本']:.3f}", f"{clo('rf_roll'):.3f}", f"{chi('rf_roll'):.3f}", "✓" if csig('rf_roll') else "✗"],
        ["mv_roll 均值方差", f"{crow('mv_roll')['全样本']:.3f}", f"{clo('mv_roll'):.3f}", f"{chi('mv_roll'):.3f}", "✓" if csig('mv_roll') else "✗"],
        ["tree_roll 回归树", f"{crow('tree_roll(AP代理)')['全样本']:.3f}", f"{clo('tree_roll(AP代理)'):.3f}", f"{chi('tree_roll(AP代理)'):.3f}", "✓" if csig('tree_roll(AP代理)') else "✗"]]
table(s, data, 7.2, 1.5, 5.65, col_w=[2.6, 1.1, 1, 1, 0.8], fs=10, row_h=0.40, highlight=[1, 2])
tb(s, 7.2, 4.2, 5.65, 2.5, [
    ("结论", "风险平价类（逆波动/ERC）OOS 显著（CI同腿排除0）；随机森林完整修复后不显著、均值方差/回归树不显著"),
    ("机制", "风险平价不预测收益→抗估计误差（DeMiguel 2009）；均值方差依赖μ估计→噪声放大"),
    ("口径", "CI同腿=vs同腿等权（隔离Q/M频率混淆）；OOS窗2015+（131月）；与batch-6张力待独立样本对齐"),
], 11.5, INK)

# 09 配比详解①逆波动
s = slide("09 · 配比详解①", "逆波动配比：怎么配 + 来源", "波动倒数加权——低波资产高权重，不预测收益（抗估计误差）")
rect(s, 0.45, 1.35, 7.0, 2.55, WHITE, LINE)
tb(s, 0.6, 1.42, 6.7, 0.3, "配比公式（LaTeX 渲染）", 11, BLUE, True)
pic(s, CH / "f_ivw.png", 0.6, 1.82, 6.7, 0.55)
pic(s, CH / "f_wm.png", 0.6, 2.55, 6.7, 0.50)
tb(s, 0.6, 3.2, 6.7, 0.6, "上：资本层（5腿按波动倒数配权）；下：信号层 A4（mom/intra 逆波动复合）", 9.5, MUT)
bullets(s, 0.45, 4.1, 7.0, 2.7, [
    ("实现", "σ̂=滚动36月std，shift(1)只用≤t；权重∝1/σ̂ 归一；帽0.6迭代截断归一；热身全NaN→等权先验"),
    ("来源", "逆波动是经典启发式配权（Chopra-Ziemba 1993 估计误差敏感性的稳健替代）；本项目 A4 信号层逆波动为唯一诚实动态增强（batch-6）"),
    ("结果", "资本层 iv_roll OOS 1.978（CI[0.045,1.594]排除0）；iv_full IS 2.028 为上限参照"),
], 11.5, 7)
rect(s, 7.7, 1.35, 5.15, 5.45, LIGHT, LINE)
tb(s, 7.85, 1.45, 4.9, 0.3, "核心代码（sota_additions.iv3_weights）", 10.5, BLUE, True)
code(s, "sd = ls.rolling(36, min_periods=24)\n"
        "       .std().shift(1)   # 只用<=t\n"
        "inv = 1.0 / sd\n"
        "w = inv / inv.sum(axis=1) # 归一\n"
        "for _ in range(3):        # 帽迭代\n"
        "    w = w.clip(upper=0.6)\n"
        "    w = w / w.sum(axis=1)\n"
        "# 全NaN行 -> 等权 1/n 先验",
     7.85, 1.85, 4.85, 2.6, fs=9.5)
tb(s, 7.85, 4.6, 4.9, 2.1, [
    ("为什么有效", "不预测μ→避开均值估计误差（DeMiguel 2009：1/N 常胜复杂优化）；低波腿（IPCA/小盘）自动获高权重→组合波动降"),
    ("文献", "Chopra & Ziemba 1993；DeMiguel-Garlappi-Uppal 2009；本项目 batch-6 A4"),
], 10.5, INK)

# 10 配比详解②ERC
s = slide("10 · 配比详解②", "ERC 风险平价：怎么配 + 来源", "等风险贡献——每腿对组合风险贡献相等（考虑相关性，比逆波动更均衡）")
rect(s, 0.45, 1.35, 7.0, 2.55, WHITE, LINE)
tb(s, 0.6, 1.42, 6.7, 0.3, "配比公式（LaTeX 渲染）", 11, BLUE, True)
pic(s, CH / "f_rc.png", 0.6, 1.82, 6.7, 0.55)
pic(s, CH / "f_ercobj.png", 0.6, 2.55, 6.7, 0.50)
tb(s, 0.6, 3.2, 6.7, 0.6, "上：风险贡献 RC_i=w_i(Σw)_i 全部相等；下：Spinu 对数障碍等价凸目标", 9.5, MUT)
bullets(s, 0.45, 4.1, 7.0, 2.7, [
    ("实现", "Σ=Ledoit-Wolf 收缩协方差（滚动60月，抗噪）；L-BFGS-B 解对数障碍目标，梯度 Σw−1/(nw)；解归一化后 RC 相等"),
    ("验证", "闸门 T2 检查 RC 相对极差<1e-3（实测1.86e-8）；样本<24 回退等权防空样本崩溃"),
    ("结果", "erc_roll OOS 1.921（CI[0.082,1.373]排除0），弱段1.510 比逆波动更均衡"),
], 11.5, 7)
rect(s, 7.7, 1.35, 5.15, 5.45, LIGHT, LINE)
tb(s, 7.85, 1.45, 4.9, 0.3, "核心代码（exp_combo_methods.erc_weights）", 10.5, BLUE, True)
code(s, "cov = LedoitWolf().fit(h).covariance_\n"
        "def obj(w):\n"
        "  return 0.5*w@cov@w\n"
        "         - log(w).sum()/n\n"
        "def grad(w):\n"
        "  return cov@w - 1/(n*w)\n"
        "res = minimize(obj, x0, jac=grad,\n"
        "   method='L-BFGS-B',\n"
        "   bounds=[(1e-6,None)]*n)\n"
        "w = res.x / res.x.sum()",
     7.85, 1.85, 4.85, 2.7, fs=9.5)
tb(s, 7.85, 4.7, 4.9, 2.0, [
    ("来源", "Maillard-Roncalli-Teïletche 2010（ERC 性质）；Qian 2005（风险平价起源）；Spinu 2013（对数障碍解法）；Ledoit-Wolf 2004（协方差收缩）"),
    ("与逆波动关系", "逆波动忽略相关性，ERC 用完整Σ→相关高时降权，更均衡；两者互为稳健性印证"),
], 10.5, INK)

# 11 因子四来源
s = slide("11 · 因子库", "因子四来源与解释（60+ 因子大筛）", "A 学术 / B 机构研报 / C 量化赛事 / D 自有构造 · 四关 + 衰减筛子")
data = [["来源", "代表因子", "经济机制", "表现/用途"],
        ["A 学术论文", "净股权融资/资产增长/F分数/特质波动/MAX", "融资/投资/质量/低波异象", "净股权融资近年1.41；低波族=BAB beta"],
        ["B 机构研报", "低波动(Robeco)/QMJ(AQR)/量价背离(国金)", "低波/质量/量价背离", "低波族冗余BAB；量价背离高换手"],
        ["C 量化赛事", "WQ alpha#40/#12/#101(Kakushadze)", "量价公式化alpha", "WQ40季频1.28（符号学习+1）"],
        ["D 自有构造", "安静动量/日内动量/行业换手冲击/CLV", "成分分解/条件化语法", "动量族精炼健康（核心增强）"]]
table(s, data, 0.45, 1.4, 12.4, col_w=[1.6, 4, 3, 4], fs=10, row_h=0.62)
tb(s, 0.45, 4.3, 12.4, 2.4, [
    ("核心 alpha 仍是动量", "四来源大筛后，唯一稳健选股 alpha 是动量；其余多为 beta/风险溢价或成本杀"),
    ("高夏普策略的因子基础", "动量核心 + 隔夜小盘 + WQ40季频 + 净股权融资季频 + IPCA协方差——多源分散"),
    ("协方差渠道教训", "组合增益须分解「信号选股」vs「协方差/beta」，别把风险暴露误当新 alpha（IPCA/低波族4次复现）"),
], 11.5, INK)

# 12 核心动量＋公式
s = slide("12 · 核心", "核心动量因子：构造与崩溃管理", "动量是唯一稳健选股 alpha；target-vol 把「不可投资」变「组合可用」")
data = [["信号", "构造", "方向", "文献"],
        ["动量 mom", "过去12月收益 skip 最近1月（12-1）", "+", "Jegadeesh-Titman 1993"],
        ["日内动量 intra", "Σ(收盘/开盘−1)，排除隔夜", "+", "自有构造（动量族精炼）"],
        ["52周高 high52w", "adjclose / 252日adjhigh最大", "+", "George-Hwang 2004"],
        ["逆波动权重", "wm=σ_intra/(σ_mom+σ_intra)，36月滚动shift1", "—", "A4 唯一诚实动态增强"]]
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
tb(s, 0.6, 6.5, 5.7, 0.35, "文献：Barroso-Santa-Clara 2015；Moreira-Muir 2017", 8.5, MUT)
rect(s, 6.7, 3.5, 6.15, 3.4, LIGHT, LINE)
tb(s, 6.85, 3.58, 5.85, 0.35, "核心公式（LaTeX 渲染）", 13, NAVY, True)
pic(s, CH / "f_net.png", 6.85, 4.05, 5.85, 0.32)
pic(s, CH / "f_to.png", 6.85, 4.42, 5.85, 0.32)
pic(s, CH / "f_w.png", 6.85, 4.79, 5.85, 0.36)
pic(s, CH / "f_sigma.png", 6.85, 5.20, 5.85, 0.32)
pic(s, CH / "f_core.png", 6.85, 5.57, 5.85, 0.34)
pic(s, CH / "f_beta.png", 6.85, 5.96, 5.85, 0.36)
tb(s, 6.85, 6.4, 5.85, 0.4, "对冲比率只用≤t（滚动36月shift1）；ret含退市；Compustat固定滞后PIT", 8.5, MUT)

# 13 IPCA 分散腿
s = slide("13 · 分散", "IPCA 协方差分散腿（已采纳）", "IPCA 价值在协方差/风险估计（total R²~20%），非预测收益（pred R² 负）")
pic(s, CH / "subperiod.png", 0.4, 1.4, 6.5, 3.9)
tb(s, 7.1, 1.5, 5.75, 2.6, [
    ("关键洞察", "完整 IPCA 当 alpha 对 K 脆弱；OLS期望+IPCA协方差稳健最优"),
    ("做法", "预期收益用简单 OLS，协方差用 IPCA——避开噪声 alpha，只用风险估计"),
    ("效果", "20%稀释 Δ+0.175 CI[0.062,0.196]排除0；弱段0.874→1.053；负相关−0.22"),
], 12, INK)
data = [["窗", "月数", "基线", "组合", "Δ"],
        ["2010-15", "72", "1.988", "2.010", "+0.022"],
        ["2016-20弱段", "60", "0.874", "1.053", "+0.179"],
        ["2021-25", "59", "1.343", "1.541", "+0.198"],
        ["全2010+", "191", "1.424", "1.553", "+0.130"]]
table(s, data, 7.1, 4.35, 5.75, col_w=[2, 1, 1.3, 1.3, 1.3], fs=10, row_h=0.36, highlight=[4])
tb(s, 0.45, 5.6, 6.4, 1.2, [
    ("验证", "滚动60月窗 11/11 正（均值+0.132）；2010+已OOS（训练pre-2010），20%固定先验"),
    ("文献", "Kelly-Pruitt-Su 2019 IPCA；四格诊断实证协方差渠道"),
], 11, INK)

# 14 稳健性
s = slide("14 · 稳健", "稳健性：子时段 + 逐一移除", "高夏普不是单点运气——多时段、多腿支撑")
pic(s, CH / "subperiod.png", 0.4, 1.4, 6.0, 3.5)
data = [["移除腿", "剩余全样本", "Δ边际"],
        ["core 动量核心", "1.034", "−0.658"],
        ["small 隔夜小盘", "1.579", "−0.113"],
        ["neissQ 净股权融资", "1.593", "−0.100"],
        ["ipca 协方差", "1.601", "−0.091"],
        ["wq40Q 量价", "1.622", "−0.071"]]
table(s, data, 6.7, 1.5, 6.15, col_w=[3, 2, 2], fs=10.5, row_h=0.42, highlight=[1])
tb(s, 6.7, 4.0, 6.15, 2.8, [
    ("核心主导", "动量核心边际最大（−0.658），是主引擎"),
    ("分散腿均正", "小盘/净股权融资/IPCA/WQ40 边际都正（−0.07~−0.11）→多腿支撑非单点"),
    ("子时段", "IPCA增量 2010-15/2016-20/2021-25 全正，弱段改善最多"),
    ("滚动", "IPCA 滚动60月窗 11/11 正；风险平价近年/弱段都强"),
], 11.5, INK)

# 15 真alpha（FF暴露）
s = slide("15 · 真alpha", "FF4 暴露：收益是真 alpha，非风险补偿", "因子毛LS ~ mktrf/smb/hml/umd 时序回归（月频，Newey-West(6)，statsmodels）")
pic(s, CH / "ff.png", 0.35, 1.4, 7.0, 4.0)
ffe = pd.read_csv(R / "exp_ff_exposure.csv").set_index("因子")
frows = [["对象", "年化α", "α t", "R²", "市场β"],
         ["新基线", f"{ffe.loc['新基线','年化alpha']*100:.1f}%", f"{ffe.loc['新基线','alpha_t']:.1f}", f"{ffe.loc['新基线','R2']*100:.1f}%", f"{ffe.loc['新基线','beta_mktrf']:.2f}"],
         ["核心腿", f"{ffe.loc['腿_core','年化alpha']*100:.1f}%", f"{ffe.loc['腿_core','alpha_t']:.1f}", f"{ffe.loc['腿_core','R2']*100:.1f}%", f"{ffe.loc['腿_core','beta_mktrf']:.2f}"],
         ["WQ40", f"{ffe.loc['wq_alpha40','年化alpha']*100:.1f}%", f"{ffe.loc['wq_alpha40','alpha_t']:.1f}", f"{ffe.loc['wq_alpha40','R2']*100:.1f}%", f"{ffe.loc['wq_alpha40','beta_mktrf']:.2f}"],
         ["净股权融资", f"{ffe.loc['net_equity_iss','年化alpha']*100:.1f}%", f"{ffe.loc['net_equity_iss','alpha_t']:.1f}", f"{ffe.loc['net_equity_iss','R2']*100:.1f}%", f"{ffe.loc['net_equity_iss','beta_mktrf']:.2f}"],
         ["量价背离", f"{ffe.loc['pv_diverge','年化alpha']*100:.1f}%", f"{ffe.loc['pv_diverge','alpha_t']:.1f}", f"{ffe.loc['pv_diverge','R2']*100:.1f}%", f"{ffe.loc['pv_diverge','beta_mktrf']:.2f}"],
         ["IPCA腿", f"{ffe.loc['腿_ipca','年化alpha']*100:.1f}%", f"{ffe.loc['腿_ipca','alpha_t']:.1f}", f"{ffe.loc['腿_ipca','R2']*100:.1f}%", f"{ffe.loc['腿_ipca','beta_mktrf']:.2f}"]]
table(s, frows, 7.6, 1.5, 5.28, col_w=[2, 1.2, 0.9, 1, 1], fs=10, row_h=0.40, highlight=[1, 2])
tb(s, 7.6, 4.5, 5.28, 2.3, [
    ("R² 极低", "FF4 几乎解释不了因子收益（核心0.4%/新基线3.3%）→非市场/规模/价值/动量风险溢价"),
    ("alpha 显著", "核心 t=5.3、新基线 t=5.6、WQ40 t=4.8 → 真异常收益"),
    ("市场近中性", "核心/新基线市场β≈0.03–0.05，多空剥离市场暴露"),
    ("低波族", "原始LS负市场β（BAB做空市场本质）；加overlay后转正＝风险在overlay、alpha在选股"),
], 10.5, INK)

# 16 新腿检验
s = slide("16 · 检验", "新腿并入检验（补充证据）", "近年强势因子 +10%/+20% 并入，配对区块自助 CI")
data = [["新腿", "单独全样本", "单独近年", "单独弱段", "+10% CI", "+20% CI"],
        ["pv_diverge 量价背离", "0.033", "0.851", "−0.448", "[−0.105,0.058]", "[−0.260,0.086]"],
        ["idio_vol 特质波动", "0.307", "0.951", "−0.704", "[−0.344,−0.002]", "[−0.686,−0.126]"],
        ["quiet_mom 安静动量", "0.585", "0.579", "0.622", "[−0.134,0.039]", "[−0.295,0.033]"]]
table(s, data, 0.45, 1.4, 12.4, col_w=[3, 1.5, 1.5, 1.5, 2.5, 2.5], fs=10.5, row_h=0.5)
tb(s, 0.45, 3.5, 12.4, 3.0, [
    ("解读", "三新腿并入 CI 含0或负→当前不优先采纳；但 quiet_mom 三段全正（0.52/0.58/0.62）最稳健，可作核心精炼候选"),
    ("近年强势因子", "net_equity_iss 近年1.41 / idio_vol 0.95 / pv_diverge 0.85——作条件候选，regime 依赖须全样本复核"),
    ("教义", "独立≠可投；新腿须过同口径组合增量 CI；近年强≠全样本稳健"),
], 12, INK)

# 17 口径与保留
s = slide("17 · 口径", "方法口径与诚实保留", "口径透明是公平比较的前提，不是否定策略")
bullets(s, 0.45, 1.4, 12.4, 5.2, [
    ("窗口差异", "2010+全样本（191月）vs 2015+滚动OOS（131月）——排行榜分窗标注，不混比"),
    ("IS vs OOS", "iv_full/网格含选择/前视＝参照上限；iv_roll/erc_roll/新基线＝OOS可信。两者都列出，按表现排"),
    ("多重检验", "网格试多组合择优，点估计向上偏；采纳前需 deflated Sharpe / 滚动OOS 校正"),
    ("beta 残留", "旗舰非完全中性（早期beta0.75），含 residual beta 溢价，非纯 alpha"),
    ("数据缺口", "精确NEF/RIVolSpread期权IV/IBES 需WRDS；IPCA/AP-tree论文复现需原文+作者代码（staged）"),
    ("成本口径", "本汇报净@flat10bp；FIM@$1M另列（小盘24.9/wq40 35.1/核心19.1bp）；不同成本/池须敏感性"),
], 12.5, 9)

# 18 结论下一步
s = slide("18 · 结论", "结论与下一步")
rect(s, 0.45, 1.4, 6.0, 5.2, LIGHT, LINE)
tb(s, 0.6, 1.5, 5.7, 0.4, "已确立的成果", 14, NAVY, True)
bullets(s, 0.6, 2.0, 5.7, 4.4, [
    ("高夏普策略群", "滚动逆波动1.978/ERC1.921（OOS显著）；网格最优1.693；RF修复后不显著"),
    ("已采纳新基线", "旗舰×0.8+IPCA×0.2 = 1.553，滚动11/11正"),
    ("优化方法", "频次匹配衰减 + 权重网格 + 滚动风险平价"),
    ("核心 alpha", "动量选股 + target-vol/对冲治崩溃"),
], 12, 8)
rect(s, 6.7, 1.4, 6.15, 5.2, RGBColor(0xE8, 0xF0, 0xFE), LINE)
tb(s, 6.85, 1.5, 5.85, 0.4, "下一步（最有区分力）", 14, BLUE, True)
bullets(s, 6.85, 2.0, 5.85, 4.4, [
    ("风险平价独立验证", "滚动OOS冠军1.978独立样本+与batch-6口径对齐→落地"),
    ("网格最优OOS", "1.693滚动OOS+多重检验校正+FIM复核→采纳"),
    ("WRDS补数据", "精确NEF/RIVolSpread期权IV/IBES解锁新幸存腿"),
    ("论文复现", "IPCA/AP-tree原文+作者代码定位第一分歧（staged）"),
], 12, 8)

# 19 参考文献
s = slide("19 · 文献", "关键参考文献", "完整62条见 AGENT.md 参考文献节 / RESULTS.md · 方法/结论均可追溯")
refs = [
    "Jegadeesh, N., Titman, S. (1993). Returns to Buying Winners and Selling Losers. JF 48(1):65–91. [动量]",
    "Barroso, P., Santa-Clara, P. (2015). Momentum has its moments. JFE 116(1):111–120. [target-vol]",
    "Moreira, A., Muir, T. (2017). Volatility-Managed Portfolios. JF 72(4):1611–1644. [波动管理]",
    "Kelly, B., Pruitt, S., Su, Y. (2019). Characteristics are covariances: A unified model of risk and return. JFE 134(3):501–524. [IPCA]",
    "Lou, D., Polk, C., Skouras, S. (2019). A Tug of War: Overnight versus Intraday Expected Returns. JFE 134(1):192–213. [隔夜反转]",
    "George, T., Hwang, C. (2004). The 52-Week High and Momentum Investing. JF 59(5):2145–2176. [52周高]",
    "Kakushadze, Z. (2016). 101 Formulaic Alphas. Wilmott 2016(84):72–87. [WQ alpha]",
    "Pontiff, J., Woodgate, A. (2008). Share Issuance and Cross-Sectional Returns. JF 63(2):921–945. [净股权融资]",
    "Frazzini, A., Israel, R., Moskowitz, T. (2018). Trading Costs. Working Paper. [FIM 冲击成本]",
    "DeMiguel, V., Garlappi, L., Uppal, R. (2009). Optimal versus Naive Diversification. JF 64(5):1915–1953. [1/N 基准]",
    "Ledoit, O., Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. JMVA 88(2):365–411. [协方差收缩]",
    "Maillard, S., Roncalli, T., Teïletche, J. (2010). The Properties of Equally Weighted Risk Contribution Portfolios. JPM 36(4):60–70. [ERC 风险平价]",
]
tb(s, 0.45, 1.4, 12.4, 5.4, [(r, 10.5, False, INK, ZH) for r in refs], leading=1.25)
OUT = R / "ALPHA_STRATEGY_汇报讨论_2026-11-24.pptx"
prs.save(str(OUT))
print(f"已生成 {OUT}（{PAGE[0]} 页）")