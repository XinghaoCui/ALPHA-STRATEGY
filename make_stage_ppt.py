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
from report_status import report_status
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
    ax.axhline(0, color="#999", lw=0.6); ax.legend(fontsize=8.5); ax.set_title("旧旗舰 vs 新基线（共同月份）", fontsize=11)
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
    ax.set_title("IPCA 分散腿分子时段增量", fontsize=11)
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
    im = ax.imshow(mat, cmap="RdYlGn", aspect="auto")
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
    fig.tight_layout(); fig.savefig(CH / "grid.png"); plt.close(fig)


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
    ax.hlines(y, lo, hi, color="#333", lw=1.5)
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
    full = [(str(row["方法"]), float(row["全样本"]), "IS" if "IS" in row["方法"] else "—")
            for _, row in combo.loc[combo["方法"].str.contains("IS|equal")].iterrows()]
    full = sorted(full, key=lambda x: x[1])
    names = [f[0] for f in full]; vals = [f[1] for f in full]; tags = [f[2] for f in full]
    cols = [C_BLUE if t == "OOS" else (C_AMBER if t == "IS" else C_MUT) for t in tags]
    a1.barh(names, vals, color=cols)
    for i, (v, t) in enumerate(zip(vals, tags)):
        a1.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=8.5)
    a1.set_title("2010+ 全样本", fontsize=11)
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
    a2.set_title("2015+ 滚动OOS", fontsize=11)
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
    a1.set_xlabel("R²（%）", fontsize=9)
    a1.set_title("FF4 解释力 R²", fontsize=11)
    for i, v in enumerate(sub["R2"] * 100):
        a1.text(v + 0.2, i, f"{v:.1f}", va="center", fontsize=8)
    tval = sub["alpha_t"].values
    a2.barh(y, tval, color=[C_GREEN if t > 2 else C_MUT for t in tval])
    a2.axvline(2, color=C_RED, ls="--", lw=1, label="t=2 显著线")
    a2.set_xlabel("alpha t 值", fontsize=9)
    a2.set_title("FF4 调整后 alpha 显著性", fontsize=11)
    for i, v in enumerate(tval):
        a2.text(v + 0.1, i, f"{v:.1f}", va="center", fontsize=8)
    a2.legend(fontsize=8, loc="lower right")
    fig.suptitle("FF4 暴露：拟合优度与截距 t 统计量", fontsize=13, y=1.0)
    fig.tight_layout(); fig.savefig(CH / "ff.png", bbox_inches="tight"); plt.close(fig)


chart_ff()


def chart_riskparity():
    """新基线（风险平价iv）vs 旧固定先验，同窗2015+OOS。"""
    n = rp_eval.loc[rp_eval["策略"].eq("风险平价iv(新基线)")].iloc[0]
    o = rp_eval.loc[rp_eval["策略"].eq(prior_name)].iloc[0]
    metrics = ["净夏普", "年化净(%)", "波动(%)", "MDD(%)", "ES5(%)"]
    nv = [n["净夏普"], n["年化净"] * 100, n["波动"] * 100, n["MDD"] * 100, n["ES5"] * 100]
    ov = [o["净夏普"], o["年化净"] * 100, o["波动"] * 100, o["MDD"] * 100, o["ES5"] * 100]
    x = np.arange(len(metrics)); w = 0.38
    fig, ax = plt.subplots(figsize=(6.5, 3.4), dpi=150)
    ax.bar(x - w / 2, ov, w, label=prior_name, color=C_MUT)
    ax.bar(x + w / 2, nv, w, label="新基线·风险平价", color=C_BLUE)
    ax.set_xticks(x); ax.set_xticklabels(metrics, fontsize=9)
    ax.axhline(0, color="#999", lw=0.6); ax.legend(fontsize=8.5)
    ax.set_title(f"风险平价与固定配权 · {risk_period}", fontsize=11)
    for i, (a, b) in enumerate(zip(ov, nv)):
        ax.text(i - w / 2, a + (0.2 if a >= 0 else -0.8), f"{a:.2f}", ha="center", fontsize=7.5)
        ax.text(i + w / 2, b + (0.2 if b >= 0 else -0.8), f"{b:.2f}", ha="center", fontsize=7.5)
    fig.tight_layout(); fig.savefig(CH / "riskparity.png"); plt.close(fig)


from report_status import risk_window
rp_eval, prior_name, risk_period = risk_window(R)
chart_riskparity()


# ===== 幻灯片（机构路演风格：业绩证据先行＋行动导向标题＋克制配色）=====
# 01 封面
s = prs.slides.add_slide(BLANK); PAGE[0] += 1
rect(s, 0, 0, 13.333, 7.5, NAVY)
rect(s, 0.9, 1.42, 1.7, 0.06, GOLD)
tb(s, 0.9, 1.62, 11.5, 1.0, "ALPHA STRATEGY", 46, WHITE, True)
tb(s, 0.9, 2.72, 11.5, 0.6, "美股系统化量化策略 · 阶段性研究成果", 22, RGBColor(0xC9, 0xD4, 0xE3), True)
# 封面大数字 KPI（业绩证据先行）
iv = rp_eval.loc[rp_eval["策略"].str.startswith("风险平价iv")].iloc[0]
cov_kpi = [(f3(iv["净夏普"]), "逆波动组合净夏普", risk_period),
           (pc(iv["MDD"]), "最大回撤", f"{int(iv['月数'])} 个月"),
           (pc(iv["波动"]), "年化波动", "同窗口比较")]
for i, (v, lab, sub) in enumerate(cov_kpi):
    x = 0.9 + i * 4.0
    tb(s, x, 4.05, 3.7, 0.85, v, 40, GOLD, True)
    tb(s, x, 4.95, 3.7, 0.35, lab, 13, WHITE, True)
    tb(s, x, 5.32, 3.7, 0.5, sub, 10.5, RGBColor(0x9D, 0xB8, 0xE8))
rect(s, 0.9, 6.25, 11.53, 0.014, RGBColor(0x2A, 0x40, 0x60))
tb(s, 0.9, 6.45, 11.5, 0.6, [
    ("数据", "CRSP 美股日频 2000–2025（2808万行）· top3000 · Compustat 基本面 · FF 因子"),
    ("口径", "日频数据·月频调仓（慢基本面季频）· 净@单边10bp · 按各输入表的形成与持有期定义· 数字动态读 results/ CSV"),
], 11.5, RGBColor(0xC9, 0xD4, 0xE3))

status = report_status(R, ["exp_combo_methods", "rerun_riskparity_baseline", "exp_ff_exposure", "exp_factor_freq", "merge_allfreq"],
                       ["exp_combo_methods.csv", "riskparity_baseline_stats.csv", "exp_ff_exposure.csv", "exp_factor_freq.csv", "exp_allfreq_best.csv"])
tb(s, 0.92, 7.00, 11.0, 0.30, status, 9, WHITE)


def evidence_slide(label, title, frame, columns, chart=None, description="", limit=12):
    selected = frame.loc[:, columns].head(limit)
    page = slide(label, title, description)
    values = [[("—" if pd.isna(v) else f"{v:.3f}") if isinstance(v, (float, np.floating)) else str(v)
               for v in row] for row in selected.itertuples(index=False, name=None)]
    x, width = (6.8, 6.0) if chart else (0.45, 12.4)
    table(page, [columns, *values], x, 1.45, width, fs=9.5, row_h=0.34)
    if chart:
        pic(page, CH / chart, 0.4, 1.5, 6.2, 4.8)
    tb(page, 0.45, 6.85, 12.2, 0.33, status, 9, MUT)


evidence_slide("02 · 业绩", "风险平价与固定先验", rp_eval, ["策略", "月数", "净夏普", "年化净", "波动", "MDD", "ES5"], "riskparity.png")
evidence_slide("03 · 概览", "组合与核心基线", nb, ["策略", "月数", "净夏普", "年化净", "波动", "MDD"], "baseline.png")
evidence_slide("04 · 排行榜", "配权方法的共同窗口比较", combo.sort_values("共同窗", ascending=False), ["方法", "共同窗", "近年", "弱段"], "ranking.png")
evidence_slide("05 · 滚动配置", "相同策略腿的配权增量", combo, ["方法", "共同窗", "CI同腿_lo", "CI同腿_hi"], "combo.png")
evidence_slide("06 · 调仓频率", "各因子的持有频率", allbest, ["因子", "最优频次", "全样本", "近年"], "freq.png", limit=14)
evidence_slide("07 · 静态配权", "全窗口网格选择结果", grid, ["core", "small", "wq40Q", "neissQ", "ipca", "全样本"], "grid.png", limit=5)
evidence_slide("08 · 配权比较", "不同市场时段的净夏普", combo, ["方法", "全样本", "近年", "弱段", "月数"])

# 09 配比详解①逆波动
s = slide("09 · 配比详解①", "逆波动配比：怎么配 + 来源", "波动倒数加权——低波资产高权重，不预测收益（抗估计误差）")
rect(s, 0.45, 1.35, 7.0, 2.55, WHITE, LINE)
tb(s, 0.6, 1.42, 6.7, 0.3, "配比公式（LaTeX 渲染）", 11, BLUE, True)
pic(s, CH / "f_ivw.png", 0.6, 1.82, 6.7, 0.55)
pic(s, CH / "f_wm.png", 0.6, 2.55, 6.7, 0.50)
tb(s, 0.6, 3.2, 6.7, 0.6, "上：资本层（5腿按波动倒数配权）；下：信号层 A4（mom/intra 逆波动复合）", 9.5, MUT)
bullets(s, 0.45, 4.1, 7.0, 2.7, [
    ("实现", "σ̂=滚动36月std，shift(1)只用≤t；权重∝1/σ̂ 归一；单腿帽0.6，可用资产不足时余额为现金；热身全NaN→等权先验"),
    ("来源", "逆波动是经典启发式配权（Chopra-Ziemba 1993 估计误差敏感性的稳健替代）；本项目 A4 信号层逆波动为唯一诚实动态增强（batch-6）"),
    ("结果", f"逆波动同腿增量区间 {cci('iv_roll')}"),
], 11.5, 7)
rect(s, 7.7, 1.35, 5.15, 5.45, LIGHT, LINE)
tb(s, 7.85, 1.45, 4.9, 0.3, "核心代码（sota_additions.iv3_weights）", 10.5, BLUE, True)
code(s, "sd = ls.rolling(36, min_periods=24)\n"
        "       .std().shift(1)   # 只用<=t\n"
        "w = capped_inverse_vol(sd, cap=0.6,\n"
        "                       warmup_equal=True)",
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
    ("验证", "闸门 T2 检查 RC 相对极差<1e-3；样本<24 回退等权防空样本崩溃"),
    ("结果", f"ERC 同腿增量区间 {cci('erc_roll')}"),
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
        ["A 学术论文", "净股权融资/资产增长/F分数/特质波动/MAX", "融资/投资/质量/低波异象", "净融资与波动暴露分别归因"],
        ["B 机构研报", "低波动(Robeco)/QMJ(AQR)/量价背离(国金)", "低波/质量/量价背离", "低波族冗余BAB；量价背离高换手"],
        ["C 量化赛事", "WQ alpha#40/#12/#101(Kakushadze)", "量价公式化alpha", "WQ40 信号方向按训练期估计"],
        ["D 自有构造", "安静动量/日内动量/行业换手冲击/CLV", "成分分解/条件化语法", "动量族精炼健康（核心增强）"]]
table(s, data, 0.45, 1.4, 12.4, col_w=[1.6, 4, 3, 4], fs=10, row_h=0.62)
tb(s, 0.45, 4.3, 12.4, 2.4, [
    ("选股检验", "比较四类来源的成本后收益与共同风险暴露"),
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
    ("机制", "使用历史波动估计下一持有期仓位，并限制杠杆。"),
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

evidence_slide("13 · IPCA", "IPCA 协方差腿的分时段增量", sub, ["窗", "月数", "基线夏普", "组合夏普", "Δ"], "subperiod.png")
loo = pd.read_csv(R / "exp_combo_loo.csv")
evidence_slide("14 · 稳健性", "移除单腿后的组合表现", loo, ["移除", "全样本", "Δvs含该腿"])
ff = pd.read_csv(R / "exp_ff_exposure.csv")
evidence_slide("15 · FF4", "同持有期因子归因", ff, ["因子", "年化alpha", "alpha_t", "R2", "beta_mktrf"], "ff.png")
evidence_slide("16 · 新腿", "新候选对组合的增量", addleg, ["新腿", "类型", "全样本2010", "弱段", "CI_lo", "CI_hi"])
evidence_slide("17 · 滚动窗口", "IPCA 分散腿的滚动检验", roll, ["止", "基线", "组合", "Δ"])
evidence_slide("18 · 研究结论", "共同窗口中的收益与不确定性", combo, ["方法", "共同窗", "CI同腿_lo", "CI同腿_hi", "月数"],
               description="区间为相对同腿等权组合的配对估计；全样本择优结果单列。")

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
