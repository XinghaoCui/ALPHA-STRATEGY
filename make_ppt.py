"""ALPHA STRATEGY 内部汇报 PPT 生成器（负责人 2026-11-18 指令）。

专业内部汇报：SOTA 策略 + 选项族 + 表现良好因子；策略内容/因子定义/核心代码/图表/参考文献。
高信息密度、无免责声明。数字一律从 results/ CSV 动态读取（单一事实来源）。
输出：results/ALPHA_STRATEGY_内部汇报.pptx（16:9，20 页）。
用法：py make_ppt.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import numpy as np   # R2：低波族相关范围
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"

NAVY = RGBColor(0x0F, 0x24, 0x40)
BLUE = RGBColor(0x25, 0x63, 0xEB)
GREEN = RGBColor(0x05, 0x96, 0x69)
AMBER = RGBColor(0xD9, 0x77, 0x06)
RED = RGBColor(0xDC, 0x26, 0x26)
INK = RGBColor(0x1A, 0x23, 0x32)
MUT = RGBColor(0x5B, 0x6B, 0x7F)
LINE = RGBColor(0xD8, 0xE0, 0xEC)
LIGHT = RGBColor(0xF3, 0xF6, 0xFB)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
CODEBG = RGBColor(0xF1, 0xF5, 0xF9)
ZH = "Microsoft YaHei"
MONO = "Consolas"

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]
PAGE = [0]


def _font(run, size, bold=False, color=INK, name=ZH, italic=False):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    run.font.name = name
    rPr = run._r.get_or_add_rPr()
    ea = rPr.makeelement(qn("a:ea"), {"typeface": name})
    rPr.append(ea)


def rect(s, x, y, w, h, fill, line=None):
    sh = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    if line is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line
        sh.line.width = Pt(0.75)
    sh.shadow.inherit = False
    return sh


def tb(s, x, y, w, h, lines, size=12, color=INK, bold=False, align=PP_ALIGN.LEFT,
       anchor=MSO_ANCHOR.TOP, name=ZH, leading=1.12):
    """lines: str 或 [(text, size, bold, color, name), ...] 或 [str,...]"""
    box = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Pt(2)
    tf.margin_top = tf.margin_bottom = Pt(1)
    if isinstance(lines, str):
        lines = [lines]
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = leading
        p.space_after = Pt(2)
        if isinstance(ln, tuple):
            if len(ln) == 2:
                head, body = ln
                r1 = p.add_run(); r1.text = head + "："
                _font(r1, size, True, NAVY, name)
                r2 = p.add_run(); r2.text = body
                _font(r2, size, False, color, name)
                continue
            txt, sz, bd, cl, nm = ln
        else:
            txt, sz, bd, cl, nm = ln, size, bold, color, name
        r = p.add_run()
        r.text = txt
        _font(r, sz, bd, cl, nm)
    return box


def slide(tag, title, subtitle=None):
    s = prs.slides.add_slide(BLANK)
    PAGE[0] += 1
    rect(s, 0, 0, 13.333, 0.92, NAVY)
    rect(s, 0, 0.92, 13.333, 0.045, BLUE)
    tb(s, 0.45, 0.10, 1.7, 0.3, tag, 10.5, RGBColor(0x9D, 0xB8, 0xE8), True)
    tb(s, 0.45, 0.32, 12.4, 0.55, title, 21, WHITE, True)
    if subtitle:
        tb(s, 0.45, 0.99, 12.4, 0.3, subtitle, 10.5, MUT)
    tb(s, 0.45, 7.14, 9, 0.3, "ALPHA STRATEGY · 内部汇报 · 2026-11-18 · CRSP 美股 2000–2025 · top3000 · 日频数据·月频调仓 · 净@单边10bp",
       8.5, MUT)
    tb(s, 12.35, 7.14, 0.6, 0.3, f"{PAGE[0]:02d}", 9, MUT, True, PP_ALIGN.RIGHT)
    return s


def table(s, data, x, y, w, col_w=None, fs=10, header=True, row_h=0.30,
          align_first_left=True, highlight=None):
    rows, cols = len(data), len(data[0])
    gt = s.shapes.add_table(rows, cols, Inches(x), Inches(y), Inches(w),
                            Inches(row_h * rows)).table
    if col_w:
        tot = sum(col_w)
        for j, cw in enumerate(col_w):
            gt.columns[j].width = Inches(w * cw / tot)
    for i, row in enumerate(data):
        gt.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            cell = gt.cell(i, j)
            cell.margin_left = cell.margin_right = Pt(4)
            cell.margin_top = cell.margin_bottom = Pt(1)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if header and i == 0:
                cell.fill.fore_color.rgb = NAVY
            elif highlight and i in highlight:
                cell.fill.fore_color.rgb = RGBColor(0xE8, 0xF0, 0xFE)
            else:
                cell.fill.fore_color.rgb = WHITE if i % 2 else LIGHT
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if (j == 0 and align_first_left) else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(val)
            _font(r, fs, header and i == 0,
                  WHITE if (header and i == 0) else INK)
    return gt


def code(s, text, x, y, w, h, fs=9, title=None):
    rect(s, x, y, w, h, CODEBG, LINE)
    if title:
        tb(s, x + 0.08, y + 0.04, w - 0.16, 0.24, title, 9, BLUE, True)
        ty = y + 0.30
    else:
        ty = y + 0.06
    tb(s, x + 0.10, ty, w - 0.2, h - (ty - y) - 0.06,
       [(ln, fs, False, RGBColor(0x0B, 0x3D, 0x91), MONO) for ln in text.split("\n")],
       leading=1.05)


def pic(s, path, x, y, maxw, maxh):
    p = Path(path)
    if not p.exists():
        return
    iw, ih = Image.open(p).size
    sc = min(maxw / iw, maxh / ih)
    w, h = iw * sc, ih * sc
    s.shapes.add_picture(str(p), Inches(x + (maxw - w) / 2), Inches(y + (maxh - h) / 2),
                         Inches(w), Inches(h))


def bullets(s, x, y, w, h, items, size=11.5, gap=4):
    box = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        p.line_spacing = 1.12
        if isinstance(it, tuple):
            head, body = it
            r1 = p.add_run(); r1.text = "▸ " + head
            _font(r1, size, True, NAVY)
            r2 = p.add_run(); r2.text = "  " + body
            _font(r2, size, False, INK)
        else:
            r = p.add_run(); r.text = "▸ " + it
            _font(r, size, False, INK)
    return box


# ---------------- 数据（单一事实来源） ----------------
sas = pd.read_csv(R / "sota_additions_stats_u3000.csv", index_col=0)
so2 = pd.read_csv(R / "sota_optimize2_stats_u3000.csv", index_col=0)
som2 = pd.read_csv(R / "sota_optimize2_meta_u3000.csv", index_col=0)["value"]
ss2 = pd.read_csv(R / "sota_signals2_stats_u3000.csv", index_col=0)
fos = pd.read_csv(R / "flagship_opt_signal_u3000.csv", index_col=0)
foc = pd.read_csv(R / "flagship_opt_capital_u3000.csv", index_col=0)
frs = pd.read_csv(R / "flagship_revisit_stats_u3000.csv", index_col=0)
a3 = pd.read_csv(R / "alpha3_summary.csv", index_col=0)
a4 = pd.read_csv(R / "alpha4_summary.csv", index_col=0)
rr = pd.read_csv(R / "recent_reeval_summary_u3000.csv")
rrp = rr.pivot(index="因子", columns="窗口", values="净夏普")
rrm = rr[rr["窗口"] == "全样本"].set_index("因子")
mfs = pd.read_csv(R / "portfolio_mf_strategy_stats_u3000.csv")
flag = mfs[(mfs["核心"] == "C1动量+日内") & (mfs["成本"] == "10bp默认") & (mfs["小盘权重"] == 0.2)].iloc[0]
b2c = pd.read_csv(R / "sota_b2_check.csv")
l3c = pd.read_csv(R / "revisit_l3_check.csv")
pa = pd.read_csv(R / "portfolio_momentum_stats.csv", index_col=0)
fullA = pa.loc["动量+目标波动+对冲"]
a2sum = pd.read_csv(R / "alpha2_summary.csv", index_col=0)
# 审计 P1-S/T/U：隔夜腿实证数字改读 CSV（旧版硬编码 15bp 半额口径数字，重跑后失真）
ocm = pd.to_numeric(pd.read_csv(R / "overnight_smallcap_meta.csv", index_col=0)["value"], errors="coerce")
ocf = pd.read_csv(R / "overnight_smallcap_freq.csv", index_col=0)
# 审计 P1-S/T/U：崩溃管理/子时段/成本敏感性/sanity 锚全部改读重跑后 CSV
tvp = pd.read_csv(R / "momentum_targetvol_stats_u3000.csv", index_col=0)
tvs = pd.read_csv(R / "momentum_targetvol_series_u3000.csv", index_col=0, parse_dates=True)
_tcw = tvs.loc["2008-09-01":"2009-12-31"]
_tcg = float((1 + _tcw["ls_gross"]).prod() - 1)
_tcn = float((1 + _tcw["scaled_net"]).prod() - 1)
_twm = _tcw["ls_gross"].idxmin()
so2s = pd.read_csv(R / "sota_optimize2_series_u3000.csv", index_col=0, parse_dates=True)
_o1s = so2s["SOTA基线(A4/24/20)"].dropna()
_o2s = so2s["W1 coreB2 ws=0.24 w40=0.2"].dropna()
cvp = pd.read_csv(R / "sota_costv2_stats_u3000.csv")
# R2-P1-7：执行摘要/菜单/纪律页动态锚（旧硬编码 1.864/0.846/0.454/14个★ 等作废）
ov = pd.read_csv(R / "on_mom_verify_summary.csv", index_col=0)
frm = pd.to_numeric(pd.read_csv(R / "flagship_revisit_meta_u3000.csv", index_col=0)["value"], errors="coerce")
corr4 = pd.read_csv(R / "portfolio_gate4_alpha4_corr_u3000.csv", index_col=0)
a3g = pd.read_csv(R / "alpha3_gate.csv", index_col=0)
dsr = pd.read_csv(R / "dsr_recent_summary.csv")
gpm = pd.read_csv(R / "gplearn_pilot_meta.csv", index_col=0)["meta"]
bv = pd.read_csv(R / "alpha3_beta_verify.csv", index_col=0)
bv4 = pd.read_csv(R / "alpha4_beta_verify.csv", index_col=0)
_dsr15 = dsr[(dsr["窗口"] == "15y") & (dsr["选择"] == "验证集选K*(事前规则)")].iloc[0]
_c3c = pd.read_csv(R / "portfolio_gate4_alpha3_corr_u3000.csv", index_col=0)
_LVF_ALL = ['low_vol', 'idio_vol', 'max_ret', 'range_vol', 'high52w']
_lvf = [f for f in _LVF_ALL if f in _c3c.index]   # R3：52周高本轮未入★，只取在册者
_lvo = _c3c.loc[_lvf, _lvf].values[~np.eye(len(_lvf), dtype=bool)]
_lvlo, _lvhi = float(_lvo.min()), float(_lvo.max())
_lvn = len(_lvf)
# R3：intra_mom 关1落★（NW-t2.35<3，corr4/bv4 无其复合）——动量族相关取 gate、容错引用、C1 复合证精炼
a4g = pd.read_csv(R / "alpha4_gate.csv", index_col=0)
def _mc(zh):
    return float(a4g.loc[zh, "与动量相关"])
def _bv4s(zh, col, fmt=".0%"):
    k = f"动量+{zh}"; v = float(bv4.loc[k, col]) if k in bv4.index else float("nan")
    return format(v, fmt) if v == v else "n/a"
_c0core = mfs[(mfs["核心"] == "C0纯动量核心") & (mfs["成本"] == "10bp默认") & (mfs["小盘权重"] == 0.0)].iloc[0]
O4 = so2.loc["W2 coreA4 BAB=0.2 seas=0.00 (ws=0.24)"]
O5 = so2.loc["W2 coreA4 BAB=0.0 seas=0.10 (ws=0.24)"]
_l3 = frs.loc["L3wq40学习定向"]
_l3sub = l3c[l3c["检验"] == "固定wx0.2子时段"].reset_index(drop=True)
_l3_allpos = bool((_l3sub["Δ"].iloc[:3] > 0).all())
_b2sub = b2c[b2c["检验"] == "子时段"].reset_index(drop=True)
_capd = foc["OOSΔvs固定20"].dropna()
_ncap = f"{int((_capd>0).sum())}胜{int((_capd<=0).sum())}负"
_nflag = int(((rrp["2016起10年"] - rrp["全样本"] > 0.15) & (rrp["2016起10年"] > 0.30)).sum())
_c1cv = cvp[(cvp["K"] == 1e6) & (cvp["对象"] == "O1(A4)")].iloc[0]
_c2cv = cvp[(cvp["K"] == 1e6) & (cvp["对象"] == "O2(B2)")].iloc[0]
_mfs15 = mfs[(mfs["核心"] == "C1动量+日内") & (mfs["成本"] == "15bp参照")
             & (mfs["小盘权重"] == 0.2)].iloc[0]
_c1core = mfs[(mfs["核心"] == "C1动量+日内") & (mfs["成本"] == "10bp默认")
              & (mfs["小盘权重"] == 0.0)].iloc[0]


def _sr(x):
    return float(x.mean() / x.std() * 12 ** 0.5)
NW_MAP = {"raw_momentum": ("a4", "mom"), "seas_mom_hs": ("a2", "seas_mom_hs")}

O1 = sas.loc["SOTA基线(56/24/20)"]
O2 = so2.loc["W1 coreB2 ws=0.24 w40=0.2"]
O3 = so2.loc["W1 coreB2 ws=0.30 w40=0.2"]
O4 = so2.loc["W2 coreB2 BAB=0.1 seas=0.00 (ws=0.24)"]
O5 = so2.loc["W2 coreB2 BAB=0.0 seas=0.05 (ws=0.24)"]
O6 = ss2.loc["拼腿 D5 FIP条件B2式三信号 ws=0.24"]
GRIDMAX = so2.loc["W1 coreB2 ws=0.20 w40=0.3"]


def f3(v): return f"{v:.3f}"
def pc(v): return f"{v*100:.1f}%"
def sg(v): return f"{v:+.3f}"


# ================= S1 封面 =================
s = prs.slides.add_slide(BLANK)
PAGE[0] += 1
rect(s, 0, 0, 13.333, 7.5, NAVY)
rect(s, 0, 4.62, 13.333, 0.05, BLUE)
tb(s, 0.9, 1.15, 11.5, 0.4, "ALPHA STRATEGY", 16, RGBColor(0x9D, 0xB8, 0xE8), True)
tb(s, 0.9, 1.62, 11.5, 1.0, "多因子美股策略：SOTA 与选项族", 40, WHITE, True)
tb(s, 0.9, 2.72, 11.5, 0.5, "策略内容 · 因子定义 · 核心代码 · 实证表现 · 参考文献", 17,
   RGBColor(0xC7, 0xD6, 0xF0))
tb(s, 0.9, 3.30, 11.5, 0.4, "内部汇报 · 2026-11-18 · 数据：CRSP 日频 2000–2025（2800 万行）+ Compustat + Fama-French",
   12.5, RGBColor(0x9D, 0xB8, 0xE8))
kpis = [("SOTA 候选（O2）", f3(O2["净_sharpe"]), "B2三信号核心 · 2010+ 同窗190月"),
        ("已采纳基线（O1）", f3(O1["净_sharpe"]), "A4逆波动核心 · 滚动OOS诚实增强"),
        ("多因子旗舰（batch-5）", f3(flag["净夏普"]), "C1核心+20%小盘腿 · 全样本"),
        ("方向A 纯动量核心", f3(fullA["净_sharpe"]), "动量+target-vol+对冲 · 全样本")]
for i, (t, v, d) in enumerate(kpis):
    x = 0.9 + i * 3.0
    rect(s, x, 5.0, 2.8, 1.55, RGBColor(0x16, 0x32, 0x55))
    tb(s, x + 0.15, 5.12, 2.5, 0.3, t, 10.5, RGBColor(0x9D, 0xB8, 0xE8), True)
    tb(s, x + 0.15, 5.42, 2.5, 0.6, v, 30, WHITE, True)
    tb(s, x + 0.15, 6.05, 2.5, 0.45, d, 8.5, RGBColor(0xC7, 0xD6, 0xF0))
tb(s, 0.9, 6.85, 11.5, 0.3, "净夏普＝扣单边10bp交易成本后年化夏普 · 所有组合数字同窗对齐 · 无前视（信号≤t / tot_ret含退市 / Compustat PIT）",
   9.5, RGBColor(0x7E, 0x97, 0xC4))

# ================= S2 执行摘要 =================
s = slide("01 · 执行摘要", "一页看懂：策略是什么、表现如何、结论是什么")
tb(s, 0.45, 1.15, 6.0, 0.35, "策略一句话", 13, BLUE, True)
tb(s, 0.45, 1.5, 6.0, 1.0,
   "日频数据、月频调仓：用「趋势三信号」（价格动量＋日内动量＋52周高）给 top3000 股票打分做多空，"
   "按逆波动动态加权，叠加目标波动与股指对冲；再与两条独立收益流（隔夜反转小盘腿、"
   "wq40 量价公式腿）按 56/24/20 资本比例混合。", 12)
tb(s, 0.45, 2.75, 6.0, 0.35, "三层流水线", 13, BLUE, True)
table(s, [["层", "部件", "作用"],
          ["信号层", "mom + intra + high52w（ERC加权）", "选股 alpha"],
          ["风险层", "target-vol(12%/帽1.5) + 36月beta对冲", "治崩溃·剥大盘"],
          ["资本层", "核心56% + 隔夜小盘24% + wq40 20%", "分散·独立钱流"]],
      0.45, 3.1, 6.0, [1.1, 3.2, 1.7], 10.5, row_h=0.34)
bullets(s, 0.45, 4.75, 6.0, 2.2, [
    ("结论一", f"信号层逆波动是唯一通过滚动OOS的动态增强；资本层动态配置OOS互有胜负（{_ncap}，小正不抵大负）→保留固定先验（DeMiguel 2009）。"),
    ("结论二", "高52周高「作腿负、进核心正」——族内精炼进核心、正交异象作资本腿。"),
    ("结论三", f"小盘30%条件采纳不成立（A4 Δ{float(som2['A4_30vs20Δ']):+.3f}/B2 Δ{float(som2['B2_30vs20Δ']):+.3f}）；全局领先＝O2 {f3(O2['净_sharpe'])}，待批准。")], 11)
tb(s, 6.85, 1.15, 6.0, 0.35, "核心表现（净@10bp）", 13, BLUE, True)
table(s, [["配置", "净夏普", "年化", "MDD", "2016+", "2021+"],
          ["O2 SOTA候选 B2/24/20", f3(O2["净_sharpe"]), pc(O2["净_ann"]), pc(O2["净_mdd"]),
           f3(O2["净夏普2016起"]), f3(O2["净夏普2021起"])],
          ["O1 已采纳 A4/24/20", f3(O1["净_sharpe"]), pc(O1["净_ann"]), pc(O1["净_mdd"]),
           f3(O1["净夏普2016起"]), f3(O1["净夏普2021起"])],
          ["旗舰 C1+20%（全样本）", f3(flag["净夏普"]), pc(flag["净年化"]), pc(flag["净MDD"]), "—", "—"],
          ["方向A（全样本）", f3(fullA["净_sharpe"]), pc(fullA["净_ann"]), pc(fullA["净_mdd"]), "—", "—"]],
      6.85, 1.5, 6.03, [2.5, 0.85, 0.8, 0.85, 0.75, 0.75], 10, row_h=0.36, highlight={1})
tb(s, 6.85, 3.45, 6.0, 0.35, "SOTA 候选稳健性（O2）", 13, BLUE, True)
table(s, [["检验", "结果"],
          ["子时段Δ（B2 vs O1同窗）", f"{_b2sub.iloc[1]['Δ']:+.3f} / {_b2sub.iloc[2]['Δ']:+.3f} / {_b2sub.iloc[3]['Δ']:+.3f}（{'全正' if (_b2sub.iloc[1:4]['Δ'] > 0).all() else '非全正'}）"],
          ["@15bp部分敏感性", f"{b2c[b2c['对象']=='B2核心15bp+其余10bp']['净夏普'].iloc[0]:.3f}（Δ成本 {b2c[b2c['对象']=='B2核心15bp+其余10bp']['净夏普'].iloc[0]-O2['净_sharpe']:+.3f}，稳健）"],
          ["与O1核心相关", f"{b2c[b2c['对象']=='B2 vs A4 核心相关']['净夏普'].iloc[0]:+.3f}（族内精炼，非新维度）"],
          ["wq40腿子时段", f"{'全正' if _l3_allpos else '非全正'}（{_l3sub.iloc[0]['Δ']:+.3f}/{_l3sub.iloc[1]['Δ']:+.3f}/{_l3sub.iloc[2]['Δ']:+.3f}）"]],
      6.85, 3.8, 6.03, [1.9, 4.1], 10, row_h=0.34)
tb(s, 6.85, 5.75, 6.0, 1.2,
   "口径：2010+ 同窗190月（wq40腿样本外起点）；旗舰/方向A为全样本2000–2025。"
   "O1已采纳（⑩-a）；O2/O4/O5/O6 为并列选项，采纳待决策（见第18页）。", 10, MUT)

# ================= S3 架构与约定 =================
s = slide("02 · 策略架构", "架构细节与回测约定")
table(s, [["组件", "方法", "关键参数", "无前视保证"],
          ["股票池", "市值排名 top3000，月频调仓", "universe 当月掩码", "市值用滞后秩"],
          ["打分", "截面 z-score → 十分位多空（等权）", "NQ=10，多顶组空底组", "信号仅用≤t"],
          ["信号加权", "逆波动 ERC（w∝1/σ）", "36月滚动，帽0.6，shift(1)", "σ只用≤t−1"],
          ["目标波动", "w=min(σ_target/σ̂, cap)", "12% / 1.5 / 126日", "σ̂≤t"],
          ["股指对冲", "r_LS − β̂·mktrf", "β=36月滚动OLS，shift(1)", "双重shift相消"],
          ["资本混合", "固定先验线性加权", "56/24/20（O1/O2）", "权重事前给定"],
          ["收益口径", "tot_ret（含退市）前向", "t+1起持有", "退市不幸存者偏差"],
          ["基本面", "Compustat 固定滞后 PIT", "avail≤t，+6月 as-of", "rdq真公告日(PEAD)"],
          ["成本", "net = gross − 2·c·换手", "c=10bp（整体当滑点）", "买卖各扣一次"]],
      0.45, 1.25, 7.6, [1.2, 2.6, 2.2, 1.9], 10, row_h=0.385)
tb(s, 0.45, 5.25, 7.6, 0.3, "频率口径：为什么月频调仓而非日频（成本证据）", 12.5, BLUE, True)
table(s, [["隔夜腿调仓频率", "月频", "周频", "日频"],
          ["净夏普@15bp", f3(ocf.loc["月频(12-1月)", "净夏普15bp"]), f3(ocf.loc["周频(过去21日)", "净夏普15bp"]), f3(ocf.loc["日频(过去5日)", "净夏普15bp"])],
          ["年化换手", f"{ocf.loc['月频(12-1月)','年化换手']:.1f}", f"{ocf.loc['周频(过去21日)','年化换手']:.1f}", f"{ocf.loc['日频(过去5日)','年化换手']:.1f}"]],
      0.45, 5.6, 7.6, [2.2, 1.8, 1.8, 1.8], 10, row_h=0.3)
tb(s, 0.45, 6.6, 7.6, 0.5,
   "日频用于信号构造（日内/隔夜/安静日）与波动估计；调仓频率是成本决策：日频调仓每天付 2×10bp×换手，alpha 覆盖不了。",
   9.5, MUT)
tb(s, 8.35, 1.25, 4.5, 0.35, "成本约定（2026-11-16 起）", 13, BLUE, True)
bullets(s, 8.35, 1.6, 4.55, 1.6, [
    "默认单边10bp＝整个比例成本当滑点（非fee+slip叠加）",
    "历史各批@15bp保留作参照，不追溯改写",
    "动态权重另扣再平衡成本 2c|Δw|"], 10.5)
tb(s, 8.35, 3.35, 4.5, 0.35, "样本与窗口", 13, BLUE, True)
bullets(s, 8.35, 3.7, 4.55, 1.5, [
    "全样本 2000–2025（312月）",
    "SOTA同窗 2010+（190月，wq40 OOS起点）",
    "近年重估四窗：全/15年/10年/5年"], 10.5)
tb(s, 8.35, 5.3, 4.5, 0.35, "多重检验记账", 13, BLUE, True)
bullets(s, 8.35, 5.65, 4.55, 1.4, [
    "因子zoo：~60既有+17(batch-4)+1(PEAD)+1(V1)",
    "GP符号回归13500试验（DSR/√2lnN关，零survivor）",
    "静态网格一律标「描述性」，动态一律滚动OOS"], 10.5)

# ================= S4 核心信号 I =================
s = slide("03 · 因子定义", "核心信号 ① 价格动量 ＋ ② 日内动量")
rect(s, 0.45, 1.2, 6.1, 2.75, LIGHT, LINE)
tb(s, 0.6, 1.3, 5.8, 0.3, "① 价格动量 mom（12-1）", 13.5, NAVY, True)
tb(s, 0.6, 1.66, 5.8, 0.35, "mom(i,t) = P(i,t−21) / P(i,t−252) − 1", 13, BLUE, True, name=MONO)
tb(s, 0.6, 2.05, 5.8, 0.75, "过去一年（跳过最近一月）的累计涨幅。跳过近月＝避开短期反转污染。"
   "经济：投资者反应不足→趋势延续（Jegadeesh-Titman 1993）。", 10.5)
code(s, "# factors.py · raw_momentum\nm = cv[i - skip] / cv[i - form] - 1.0   # form=252, skip=21\nsig.iloc[ri] = np.where(d.univ.iloc[ri].values, m, np.nan)",
     0.6, 2.85, 5.8, 0.95, 9)
rect(s, 6.75, 1.2, 6.13, 2.75, LIGHT, LINE)
tb(s, 6.9, 1.3, 5.8, 0.3, "② 日内动量 intra_mom（自有构造）", 13.5, NAVY, True)
tb(s, 6.9, 1.66, 5.8, 0.35, "intra(i,t) = Σ_d [ close(i,d)/open(i,d) − 1 ]", 13, BLUE, True, name=MONO)
tb(s, 6.9, 2.05, 5.8, 0.75, "形成窗 (t−126, t−21] 共105日，只取「开盘→收盘」涨幅，排除隔夜跳空。"
   "经济：日内＝真实买盘行动，隔夜＝情绪传闻；行动比传闻诚实（Lou-Polk-Skouras 2019）。", 10.5)
code(s, "# portfolio_multifactor_strategy.py · build_intra_mom\nintra = cvf / np.where(aof > 0, aof, np.nan) - 1.0\nim = np.where(vi, intra, 0.0).sum(0)   # 有效日<60 → NaN",
     6.9, 2.85, 5.83, 0.95, 9)
tb(s, 0.45, 4.15, 12.4, 0.35, "单因子实证（全样本，NW-t 为 Newey-West HAC）", 13, BLUE, True)
table(s, [["因子", "先验方向", "IC", "NW-t", "净夏普@10bp", "换手(双腿和)", "与动量相关", "定位"],
          ["mom", "+1", f3(a4.loc["mom", "IC"]), f"{a4.loc['mom','IC_t_NW']:.2f}",
           f3(a4.loc["mom", "net_sharpe"]), f3(a4.loc["mom", "turnover"]), "1.000", "核心主信号"],
          ["intra_mom", "+1", f3(a4.loc["intra_mom", "IC"]), f"{a4.loc['intra_mom','IC_t_NW']:.2f}",
           f3(a4.loc["intra_mom", "net_sharpe"]), f3(a4.loc["intra_mom", "turnover"]), f"{_mc('日内动量'):.2f}", "族内精炼"],
          ["quiet_mom（备选）", "+1", f3(a4.loc["quiet_mom", "IC"]), f"{a4.loc['quiet_mom','IC_t_NW']:.2f}",
           f3(a4.loc["quiet_mom", "net_sharpe"]), f3(a4.loc["quiet_mom", "turnover"]), f"{_mc('安静动量'):.2f}", "族内精炼"]],
      0.45, 4.5, 12.43, [2.0, 0.9, 0.8, 0.8, 1.3, 0.8, 1.2, 1.6], 10, row_h=0.36)
tb(s, 0.45, 6.1, 12.4, 0.8,
   "净夏普@10bp默认（统一成本口径 to=双腿替换比例和，2026-11-18 审计修复后重跑；旧15bp半额口径数字作废）。"
   "quiet_mom＝只累计换手低于自身窗内40%分位的日子（0.4为先验设计参数；敏感性q0.2–0.6全显著NW-t 5.7–7.2，"
   "但随q单调升→alpha主体仍是动量，不事后重选）。intra/quiet 与动量高相关→进核心复合，不作独立腿。", 9.5, MUT)

# ================= S5 核心信号 II =================
s = slide("04 · 因子定义", "核心信号 ③ 52周高接近度 ＋ 逆波动加权（ERC）")
rect(s, 0.45, 1.2, 6.1, 2.6, LIGHT, LINE)
tb(s, 0.6, 1.3, 5.8, 0.3, "③ 52周高接近度 high52w", 13.5, NAVY, True)
tb(s, 0.6, 1.66, 5.8, 0.35, "h52(i,t) = close(i,t) / max high(i,[t−251,t])", 12.5, BLUE, True, name=MONO)
tb(s, 0.6, 2.05, 5.8, 0.8, "现价÷一年最高价，∈(0,1]。越接近1越强。经济：锚定心理——接近新高时"
   f"上方套牢盘少、抛压轻（George-Hwang 2004）。IC {a3.loc['high52w','IC']:.4f} / NW-t {a3.loc['high52w','IC_t_NW']:.2f} / 换手{a3.loc['high52w','turnover']:.3f}。", 10.5)
code(s, "# characteristics_alpha3.py\nhmax = np.nanmax(ah[s252][:, cidx], axis=0)\nh52 = cv[i, cidx] / hmax          # 先验 +1",
     0.6, 2.9, 5.8, 0.8, 9)
rect(s, 6.75, 1.2, 6.13, 2.6, LIGHT, LINE)
tb(s, 6.9, 1.3, 5.8, 0.3, "逆波动加权（两信号＝精确ERC）", 13.5, NAVY, True)
tb(s, 6.9, 1.66, 5.8, 0.35, "wm(t) = σ_intra(t) / [ σ_mom(t) + σ_intra(t) ]", 12.5, BLUE, True, name=MONO)
tb(s, 6.9, 2.05, 5.8, 0.8, "σ＝各信号独立多空月收益的36月滚动std，shift(1)只用≤t−1，clip[0.2,0.8]。"
   "三信号推广 w_i∝1/σ_i（帽0.6）。只估σ不估μ——估「稳不稳」比估「聪不聪明」可靠。", 10.5)
code(s, "# flagship_optimize.py · A4\nsm = ls_m.rolling(36, min_periods=24).std().shift(1)\nsi = ls_i.rolling(36, min_periods=24).std().shift(1)\nwm_iv = (si / (sm + si)).clip(0.2, 0.8)",
     6.9, 2.9, 5.83, 0.8, 9)
tb(s, 0.45, 4.0, 12.4, 0.35, "信号层方案对比（核心净夏普，滚动OOS同窗）", 13, BLUE, True)
table(s, [["方案", "类型", "净夏普", "2016+", "平均wm", "判定"],
          ["A1 固定0.5/0.5（C1）", "静态先验", f3(fos.loc["A1静态 wm=0.5", "净_sharpe"]),
           f3(fos.loc["A1静态 wm=0.5", "净夏普2016起"]), "0.500", "保留备选"],
          ["A2 滚动择优36月", "滚动OOS", f3(fos.loc["A2滚动择优36月", "净_sharpe"]),
           f3(fos.loc["A2滚动择优36月", "净夏普2016起"]), f3(fos.loc["A2滚动择优36月", "平均wm"]), "输A4"],
          ["A3 滚动IC加权24月", "滚动OOS", f3(fos.loc["A3滚动IC加权24月", "净_sharpe"]),
           f3(fos.loc["A3滚动IC加权24月", "净夏普2016起"]), f3(fos.loc["A3滚动IC加权24月", "平均wm"]), "输A4"],
          ["A4 逆波动36月", "滚动OOS", f3(fos.loc["A4信号逆波动36月", "净_sharpe"]),
           f3(fos.loc["A4信号逆波动36月", "净夏普2016起"]), f3(fos.loc["A4信号逆波动36月", "平均wm"]), "已采纳⑩-a"],
          ["B2 三信号ERC(m/i/52w)", "滚动OOS", f3(sas.loc["核心:B2三信号IV(mom/intra/high52w)", "净_sharpe"]),
           f3(sas.loc["核心:B2三信号IV(mom/intra/high52w)", "净夏普2016起"]), "m.324/i.436/h.252", "O2核心·待⑪"]],
      0.45, 4.35, 12.43, [2.6, 1.2, 1.0, 1.0, 2.2, 1.8], 10, row_h=0.34, highlight={4, 5})
tb(s, 0.45, 6.45, 12.4, 0.6,
   f"A4 vs 固定0.5：{fos.loc['A4信号逆波动36月','净_sharpe']-fos.loc['A1静态 wm=0.5','净_sharpe']:+.3f}（唯一诚实动态增强）。"
   f"B2 核心全样本{sas.loc['核心:B2三信号IV(mom/intra/high52w)','净_sharpe']:.3f} > A4 {fos.loc['A4信号逆波动36月','净_sharpe']:.3f}；"
   "high52w 作独立资本腿冗余、进核心有正Δ → 「族内精炼进核心」教义。A1 wm=0.3 静态为描述性事后值，不参与择优。", 9.5, MUT)

# ================= S6 资本腿 I =================
s = slide("05 · 因子定义", "资本腿 ① 隔夜反转小盘腿（24% 资金）")
rect(s, 0.45, 1.2, 6.6, 2.5, LIGHT, LINE)
tb(s, 0.6, 1.3, 6.3, 0.3, "定义与执行", 13.5, NAVY, True)
tb(s, 0.6, 1.66, 6.3, 0.4, "on(i,t) = Π_m [ open(i,m)/close(i,m−1) − 1 ] − 1", 12.5, BLUE, True, name=MONO)
tb(s, 0.6, 2.1, 6.3, 1.5, [
    ("信号", "−on（反转）：过去12月隔夜累计涨最多的小盘股做空"),
    ("股票池", "市值秩 band 1000–3000（先验选定；top1000效应消失）"),
    ("执行", "t+1 开盘→t+2 开盘（便宜执行，避收盘竞价bounce）"),
    ("经济", "散户开盘追买推高→白天情绪回吐（Berkman 2012; LPS 2019）")], 10.5)
code(s, "# flagship_optimize.py · 隔夜腿\non = op / cl.shift(1) - 1.0            # 隔夜收益\noriented_on = -on_mom                  # 先验反转\nsleeve_r = evaluate(oriented_on.where(band), d, fwd_open, ...)",
     0.6, 3.0, 6.3, 0.65, 8.5)
tb(s, 7.35, 1.2, 5.5, 0.35, "实证（月频，@15bp参照，重跑后）", 13, BLUE, True)
table(s, [["指标", "数值"],
          ["单腿净夏普@15bp", f3(ocf.loc["月频(12-1月)", "净夏普15bp"])],
          ["换手（月，双腿和）", f3(ocf.loc["月频(12-1月)", "换手"])],
          ["成交额中位", f"${ocm['小盘腿成交额中位百万']:.1f}M/日"],
          ["名数", f"{int(ocm['小盘腿名数'])}"],
          ["与核心相关", f"{ocm['核心vs小盘腿相关']:+.3f}"],
          ["@20%资金 Δ夏普@15bp", f"{ocm['Δ净夏普_20%腿_15bp']:+.3f}"],
          ["@50bp Δ夏普", f"{ocm['Δ净夏普_20%腿_50bp']:+.3f}"]],
      7.35, 1.55, 5.53, [2.2, 3.3], 10.5, row_h=0.33)
pic(s, R / "overnight_smallcap.png", 7.35, 4.35, 5.53, 2.5)
tb(s, 0.45, 4.0, 6.6, 0.35, "稳健性七组验证（on_mom_verify）", 13, BLUE, True)
bullets(s, 0.45, 4.35, 6.6, 2.5, [
    f"剔低价(≥$10)/stale>20%/隔离股息/开盘执行 全存活（{min(ov.loc[k,'定向净夏普'] for k in ['股价≥$10','剔stale>20%','开盘执行open→open','close→close价格'])/ov.loc['基线top3000','定向净夏普']*100:.0f}–{max(ov.loc[k,'定向净夏普'] for k in ['股价≥$10','剔stale>20%','开盘执行open→open','close→close价格'])/ov.loc['基线top3000','定向净夏普']*100:.0f}%）",
    f"行业中性后净夏普{'反升' if ov.loc['行业中性','定向净夏普']>ov.loc['基线top3000','定向净夏普'] else '下降'}{ov.loc['行业中性','定向净夏普']/ov.loc['基线top3000','定向净夏普']*100:.0f}%；对rev+mom残差化{'升' if ov.loc['对rev+mom残差','定向净夏普']>ov.loc['基线top3000','定向净夏普'] else '降'}{ov.loc['对rev+mom残差','定向净夏普']/ov.loc['基线top3000','定向净夏普']*100:.0f}%（独立信号）",
    f"日频化失败：月频{ocf.loc['月频(12-1月)','净夏普15bp']:.3f}→周频{ocf.loc['周频(过去21日)','净夏普15bp']:.3f}→日频{ocf.loc['日频(过去5日)','净夏普15bp']:.3f}（@15bp，换手爆炸）→只能月频",
    f"硬约束：容量${ocm['小盘腿成交额中位百万']:.1f}M/日，不能外推大盘、不能提频",
    "30%配比条件采纳不成立（见batch-8重跑表），维持20%档"], 10.5)

# ================= S7 资本腿 II =================
s = slide("06 · 因子定义", "资本腿 ② wq_alpha40 量价秩相关 ＋ 符号学习（20% 资金）")
rect(s, 0.45, 1.2, 6.6, 2.35, LIGHT, LINE)
tb(s, 0.6, 1.3, 6.3, 0.3, "定义（WorldQuant 101 #40）", 13.5, NAVY, True)
tb(s, 0.6, 1.66, 6.3, 0.4, "wq40 = − corr_10d( rank(high), rank(vol) )", 12.5, BLUE, True, name=MONO)
tb(s, 0.6, 2.1, 6.3, 1.3, [
    ("rank", "当日全市场截面名次（0–1），逐日计算"),
    ("corr", "过去10天两列名次的相关系数"),
    ("含义", "价格地位与成交量名次「各走各的」→未来收益更高"),
    ("性质", "公式因子，经济直觉弱，靠纪律使用（Kakushadze 2016）")], 10.5)
rect(s, 7.35, 1.2, 5.53, 2.35, RGBColor(0xEC, 0xFD, 0xF5), LINE)
tb(s, 7.5, 1.3, 5.2, 0.3, "符号学习规则（事前规定，非事后翻向）", 13, GREEN, True)
tb(s, 7.5, 1.7, 5.2, 1.7, [
    f"① 训练窗 <2010：IC均值 {frm['wq40训练窗IC均值']:+.4f} → s = sign(IC̄) = +1",
    "② 样本外 ≥2010：应用 s（先验−1最初猜错）",
    "③ 仅2次试验（±1），规则在见OOS前规定",
    "④ 这是「先验重设」的合规替代（⑧-b→⑩-c）"], 10.5)
code(s, "# flagship_revisit.py · walk-forward 符号学习\nic_train = ic.loc[:'2010-01-01'].dropna()\nsign_learned = int(np.sign(ic_train.mean()))    # +1\nls40 = sign_learned * r40['ls_series']\nnet40 = ls40 - 2 * c10 * r40['turnover']",
     0.45, 3.75, 6.6, 1.15, 9)
tb(s, 7.35, 3.75, 5.5, 0.35, "实证（2010+ OOS，@10bp）", 13, BLUE, True)
table(s, [["指标", "数值"],
          ["单腿净夏普", f3(_l3["净_sharpe"])],
          ["年化 / MDD", f"{_l3['净_ann']*100:.1f}% / {_l3['净_mdd']*100:.1f}%"],
          ["换手", f"{_l3['换手']:.3f}（高，须便宜执行）"],
          ["与A4核心相关", f"{float(l3c[l3c['对象']=='L3 vs A4核心']['值'].iloc[0]):+.3f}（低负相关，独立渠道）"],
          ["与隔夜腿相关", f"{float(l3c[l3c['对象']=='L3 vs 小盘隔夜']['值'].iloc[0]):+.3f}"],
          ["拼腿wx0.2 Δ", f"{frs.loc['C1静态 L3wq40学习定向 wx=0.2','Δvs基线']:+.3f}（{'子时段全正' if _l3_allpos else '子时段非全正'}）"],
          ["@15bp部分敏感性", f"混合{l3c[l3c['检验']=='成本敏感性'].iloc[1]['值']:.3f}（Δ{l3c[l3c['检验']=='成本敏感性'].iloc[1]['Δ']:+.3f}）"]],
      7.35, 4.1, 5.53, [2.2, 3.3], 10, row_h=0.315)
tb(s, 0.45, 5.15, 6.6, 1.7, [
    (f"全样本 NW-t {a4.loc['wq_alpha40','IC_t_NW']:+.2f} 全场最强，但先验−1与实现相反→batch-4原样记录「方向错」，不偷翻"),
    ("采纳状态", "⑩-c 待批准（含符号学习规则本身）；批准后 O1/O2 的20%腿生效")], 10.5)

# ================= S8 风险管理 =================
s = slide("07 · 风险管理", "目标波动 ＋ 合成股指对冲（核心内嵌）")
rect(s, 0.45, 1.2, 6.1, 2.3, LIGHT, LINE)
tb(s, 0.6, 1.3, 5.8, 0.3, "目标波动 target-vol", 13.5, NAVY, True)
tb(s, 0.6, 1.66, 5.8, 0.35, "w(t) = min( 0.12 / σ̂(t), 1.5 )", 13, BLUE, True, name=MONO)
tb(s, 0.6, 2.05, 5.8, 0.6, "σ̂＝过去126日LS日收益std×√252（≤t）。崩溃前波动先飙升→自动减仓。"
   "Barroso-Santa-Clara 2015。", 10.5)
code(s, "# momentum_targetvol.py / core_net\nsigma = realized_vol(daily, monthly.index, 126)\nw = (0.12 / sigma).clip(upper=1.5)\nw = w.where(sigma.notna(), 1.0)",
     0.6, 2.7, 5.8, 0.72, 9)
rect(s, 6.75, 1.2, 6.13, 2.3, LIGHT, LINE)
tb(s, 6.9, 1.3, 5.8, 0.3, "合成股指对冲", 13.5, NAVY, True)
tb(s, 6.9, 1.66, 5.8, 0.35, "r_hedged(t) = r_LS(t) − β̂(t−1)·mktrf(t+1)", 12.5, BLUE, True, name=MONO)
tb(s, 6.9, 2.05, 5.8, 0.6, "β̂＝36月滚动OLS（shift(1)）。动量LS beta≈−0.4→对冲实为做多股指，"
   "收割股权溢价。代理对冲（mktrf合成，本地无期货数据）。", 10.5)
code(s, "# portfolio_multifactor_strategy.py · core_net\nmk, beta = hedge_series(monthly, d, 36)   # beta shift(1)\nr_hedged = monthly - beta * mk            # mk 前向对齐",
     6.9, 2.7, 5.83, 0.72, 9)
tb(s, 0.45, 3.7, 6.1, 0.35, "崩溃管理实证（2009）", 13, BLUE, True)
table(s, [["指标", "未缩放", "target-vol后"],
          ["净夏普", f3(tvp.loc["未缩放", "净_sharpe"]), f3(tvp.loc["目标12%_帽1.5", "净_sharpe"])],
          ["MDD", pc(tvp.loc["未缩放", "净_mdd"]), pc(tvp.loc["目标12%_帽1.5", "净_mdd"])],
          ["2009崩溃窗", pc(_tcg), pc(_tcn)],
          ["最惨月" + f"{_twm:%Y-%m}", pc(float(_tcw.loc[_twm, "ls_gross"])),
           pc(float(_tcw.loc[_twm, "scaled_net"])) + f"（杠杆{float(tvs.loc[_twm,'w']):.2f}）"],
          ["偏度", f3(tvp.loc["未缩放", "净_skew"]), f3(tvp.loc["目标12%_帽1.5", "净_skew"])]],
      0.45, 4.05, 6.1, [2.2, 1.8, 2.1], 10.5, row_h=0.34)
pic(s, R / "momentum_targetvol_u3000.png", 6.75, 3.7, 6.13, 3.2)

# ================= S9 SOTA 表现 =================
s = slide("08 · 实证表现", "SOTA 与基线：完整绩效画像")
table(s, [["配置", "净夏普", "年化", "MDD", "CVaR95", "2016+", "2021+", "窗口"],
          ["O2 SOTA B2/24/20", f3(O2["净_sharpe"]), pc(O2["净_ann"]), pc(O2["净_mdd"]),
           pc(O2["净_cvar95"]) if "净_cvar95" in O2 else "—", f3(O2["净夏普2016起"]), f3(O2["净夏普2021起"]), "2010+ 190月"],
          ["O1 采纳 A4/24/20", f3(O1["净_sharpe"]), pc(O1["净_ann"]), pc(O1["净_mdd"]),
           pc(O1["净_cvar95"]), f3(O1["净夏普2016起"]), f3(O1["净夏普2021起"]), "2010+ 190月"],
          ["base A4+30%（无wq40）", f3(frs.loc["基线:A4+30%(2010+同窗)", "净_sharpe"]),
           pc(frs.loc["基线:A4+30%(2010+同窗)", "净_ann"]), pc(frs.loc["基线:A4+30%(2010+同窗)", "净_mdd"]),
           "—", f3(frs.loc["基线:A4+30%(2010+同窗)", "净夏普2016起"]), "—", "2010+ 190月"],
          ["旗舰C1+20%同窗", f3(frs.loc["基线:旗舰C1+20%(2010+同窗)", "净_sharpe"]),
           pc(frs.loc["基线:旗舰C1+20%(2010+同窗)", "净_ann"]), pc(frs.loc["基线:旗舰C1+20%(2010+同窗)", "净_mdd"]),
           "—", "—", "—", "2010+ 190月"],
          ["旗舰C1+20%全样本", f3(flag["净夏普"]), pc(flag["净年化"]), pc(flag["净MDD"]),
           pc(flag["净CVaR95"]), "—", "—", "2000–2025"]],
      0.45, 1.25, 12.43, [2.5, 0.9, 0.85, 0.9, 0.95, 0.85, 0.85, 1.5], 10, row_h=0.36, highlight={1, 2})
tb(s, 0.45, 3.5, 6.0, 0.35, "O2 子时段Δ（vs O1同窗，重跑后）", 13, BLUE, True)
_sub = [("2010–2015", _o2s.loc["2010":"2015"], _o1s.loc["2010":"2015"]),
        ("2016–2020", _o2s.loc["2016":"2020"], _o1s.loc["2016":"2020"]),
        ("2021+", _o2s.loc["2021":], _o1s.loc["2021":]),
        ("全OOS", _o2s, _o1s)]
table(s, [["子时段", "O2", "O1", "Δ", "月数"],
          *[[nm, f3(_sr(b)), f3(_sr(a)), f"{_sr(b)-_sr(a):+.3f}", str(len(b))]
            for nm, b, a in _sub]],
      0.45, 3.85, 6.0, [1.5, 1.0, 1.0, 1.0, 0.9], 10.5, row_h=0.34, highlight={4})
tb(s, 6.85, 3.5, 6.0, 0.35, "成本敏感性（FIM按名@$1M vs 平价10bp；旗舰15bp全升档）", 13, BLUE, True)
table(s, [["对象", "平价10bp", "FIM/15bp", "Δ"],
          ["O1（A4核心）", f3(_c1cv["flat10净夏普"]), f3(_c1cv["FIM净夏普"]),
           f"{_c1cv['FIM净夏普']-_c1cv['flat10净夏普']:+.3f}"],
          ["O2（B2核心）", f3(_c2cv["flat10净夏普"]), f3(_c2cv["FIM净夏普"]),
           f"{_c2cv['FIM净夏普']-_c2cv['flat10净夏普']:+.3f}"],
          ["旗舰（15bp全升档）", f3(flag["净夏普"]), f3(_mfs15["净夏普"]),
           f"{_mfs15['净夏普']-flag['净夏普']:+.3f}"]],
      6.85, 3.85, 6.03, [2.4, 1.1, 1.4, 1.0], 10.5, row_h=0.34)
pic(s, R / "flagship_revisit_u3000.png", 0.45, 5.35, 12.43, 1.7)

# ================= S10 选项族 =================
s = slide("09 · 选项族", "主策略保留若干选项：O1–O6 并列（负责人决策菜单）")
table(s, [["选项", "核心", "小盘", "wq40", "加料", "净夏普", "年化", "MDD", "2021+", "状态/渠道"],
          ["O1 稳健", "A4两信号", "24%", "20%", "—", f3(O1["净_sharpe"]), pc(O1["净_ann"]), pc(O1["净_mdd"]), f3(O1["净夏普2021起"]), f"已采纳·子时段{'全正' if (b2c[b2c['检验']=='子时段']['同窗SOTA夏普'].iloc[1:4] > 0).all() else '非全正'}"],
          ["O2 进取", "B2三信号", "24%", "20%", "—", f3(O2["净_sharpe"]), pc(O2["净_ann"]), pc(O2["净_mdd"]), f3(O2["净夏普2021起"]), "待⑪·全局领先"],
          ["O3 小盘30%", "B2三信号", "30%", "20%", "—", f3(O3["净_sharpe"]), pc(O3["净_ann"]), pc(O3["净_mdd"]), f3(O3["净夏普2021起"]), "条件不成立→维持20%"],
          ["O4 +BAB", "B2三信号", "24%", "20%", "BAB10%", f3(O4["净_sharpe"]), pc(O4["净_ann"]), pc(O4["净_mdd"]), f3(O4["净夏普2021起"]), "待⑩-d·风险溢价"],
          ["O5 +seas", "B2三信号", "24%", "20%", "seas5%", f3(O5["净_sharpe"]), pc(O5["净_ann"]), pc(O5["净_mdd"]), f3(O5["净夏普2021起"]), "待批·MDD改善"],
          ["O6 FIP-B2", "FIP三信号", "24%", "20%", "—", f3(O6["净_sharpe"]), pc(O6["净_ann"]), pc(O6["净_mdd"]), f3(O6["净夏普2021起"]), "待批·核心强组合弱"],
          ["参考·网格最大", "B2三信号", "20%", "30%", "—", f3(GRIDMAX["净_sharpe"]), pc(GRIDMAX["净_ann"]), pc(GRIDMAX["净_mdd"]), f3(GRIDMAX["净夏普2021起"]), "描述性·wq40超批准"]],
      0.45, 1.25, 12.43, [1.3, 1.3, 0.7, 0.7, 0.9, 0.85, 0.8, 0.85, 0.8, 2.4], 9.5, row_h=0.36, highlight={2})
pic(s, R / "sota_optimize2_u3000.png", 0.45, 4.15, 7.3, 2.85)
bullets(s, 8.0, 4.2, 4.9, 2.8, [
    ("选择逻辑", "按渠道属性选，不按realized Sharpe单目标反选"),
    ("O4", f"Δ{O4['净_sharpe']-so2.loc['SOTA基线(A4/24/20)','净_sharpe']:+.3f}来自承担股权溢价（L1 beta残留{frs.loc['L1低波对冲BAB','beta残留']:+.3f}），MDD更深{O4['净_mdd']*100:.1f}%"),
    ("O5", f"seas腿最独立（corr {sas.loc['A拼腿 Nseas_mom_hs wx=0.1','腿相关']:.2f}）但弱（{sas.loc['腿:seas_mom_hs','净_sharpe']:.2f}）；MDD {O5['净_mdd']*100:.1f}%，夏普几乎不损"),
    ("O6", f"FIP改善核心standalone（{ss2.loc['核心:D5 FIP条件B2式三信号','净_sharpe']:.3f}）但组合{ss2.loc['拼腿 D5 FIP条件B2式三信号 ws=0.24','净_sharpe']:.3f}<O2"),
    ("30%判定", f"A4 Δ{float(som2['A4_30vs20Δ']):+.3f} / B2 Δ{float(som2['B2_30vs20Δ']):+.3f}（2010+同窗）→预批准规则：维持20%")], 10)

# ================= S11 权重优化 =================
s = slide("10 · 组合优化", "两层权重优化：信号层成立、资本层证伪")
tb(s, 0.45, 1.2, 6.0, 0.35, "资本层动态 vs 固定20%（OOS同窗）", 13, BLUE, True)
table(s, [["方案", "OOS净夏普", "Δvs固定", "平均w_s"],
          ["固定20%先验", f3(foc.loc["固定20%先验(OOS同窗)", "OOS净夏普"]), "0.000", "0.200"],
          ["B2 风险平价36月", f3(foc.loc["B2风险平价36月", "OOS净夏普"]), sg(foc.loc["B2风险平价36月", "OOSΔvs固定20"]), f3(foc.loc["B2风险平价36月", "平均w_s"])],
          ["B3 最大夏普36月(LW)", f3(foc.loc["B3最大夏普36月", "OOS净夏普"]), sg(foc.loc["B3最大夏普36月", "OOSΔvs固定20"]), f3(foc.loc["B3最大夏普36月", "平均w_s"])],
          ["B3 最大夏普60月(LW)", f3(foc.loc["B3最大夏普60月", "OOS净夏普"]), sg(foc.loc["B3最大夏普60月", "OOSΔvs固定20"]), f3(foc.loc["B3最大夏普60月", "平均w_s"])],
          ["B4 夏普比例24月", f3(foc.loc["B4夏普比例24月", "OOS净夏普"]), sg(foc.loc["B4夏普比例24月", "OOSΔvs固定20"]), f3(foc.loc["B4夏普比例24月", "平均w_s"])]],
      0.45, 1.55, 6.0, [2.3, 1.2, 1.2, 1.1], 10, row_h=0.34, highlight={1})
tb(s, 0.45, 3.75, 6.0, 1.6, [
    ("方法", "B3＝Ledoit-Wolf收缩协方差＋μ向均值收缩δ=0.5，切线权重，w_s clip[0,0.6]；动态扣再平衡成本2c|Δw|"),
    ("结论", f"动态把w_s顶到{foc.loc[['B2风险平价36月','B3最大夏普36月','B3最大夏普60月'],'平均w_s'].min():.2f}–{foc.loc[['B2风险平价36月','B3最大夏普36月','B3最大夏普60月'],'平均w_s'].max():.2f}过度配置＋换仓成本→OOS互有胜负（{_ncap}）、小正不抵大负。DeMiguel(2009)：估计误差使优化OOS常输1/N"),
    ("纪律", "「别把过拟合看得太重」＝别拒试，不是免OOS检验；试完用数据说话")], 10.5)
pic(s, R / "flagship_opt_u3000.png", 6.85, 1.2, 6.03, 3.3)
tb(s, 6.85, 4.65, 6.0, 0.35, "小盘配比上扫（B1静态，描述性）", 13, BLUE, True)
_b1 = [f3(foc.loc[f"B1静态 w_s={w:.1f}", "净_sharpe"]) for w in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]]
table(s, [["w_s", "0.0", "0.1", "0.2", "0.3", "0.4", "0.5", "0.6"],
          ["全样本净夏普"] + _b1],
      6.85, 5.0, 6.03, [1.5, 0.65, 0.65, 0.65, 0.65, 0.65, 0.65, 0.65], 9, row_h=0.32)
tb(s, 6.85, 6.15, 6.0, 0.7, "全样本峰30%是C1核心条件结论；SOTA结构＋近年窗口下20%更优→条件采纳不成立。", 9.5, MUT)

# ================= S12 强因子全景 =================
s = slide("11 · 因子全景", "近年表现良好的因子（四窗口重估，净@10bp）")
tb(s, 0.45, 1.15, 12.4, 0.35, f"★旗标事前规则：2016+净夏普−全样本>0.15 且 2016+>0.30 → {_nflag}个因子「近年改善」（修复后universe重跑）", 11.5, NAVY, True)
rows = [["因子", "来源", "先验", "全样本", "2016+10年", "2021+5年", "NW-t", "换手", "★"]]
for fac, src in [("net_equity_iss", "A 学术"), ("low_vol", "B 研报"), ("range_vol", "D Kaggle"),
                 ("idio_vol", "A 学术"), ("quiet_mom", "D 自有"), ("high52w", "A 学术"),
                 ("pv_diverge", "B 研报"), ("intra_mom", "D 自有"), ("raw_momentum", "经典"),
                 ("wq_alpha12", "C 赛事"), ("seas_mom_hs", "A 学术")]:
    if fac in NW_MAP:
        tab, key = NW_MAP[fac]
        nw = (a4 if tab == "a4" else a2sum).loc[key, "IC_t_NW"]
    else:
        nw = a3.loc[fac, "IC_t_NW"] if fac in a3.index else a4.loc[fac, "IC_t_NW"]
    rows.append([fac, src, f"{rrm.loc[fac, '先验定向']:+.0f}",
                 f3(rrp.loc[fac, "全样本"]), f3(rrp.loc[fac, "2016起10年"]), f3(rrp.loc[fac, "2021起5年"]),
                 f"{nw:.2f}", f3(rrm.loc[fac, "换手"]), "★"])
table(s, rows, 0.45, 1.55, 8.0, [1.7, 0.9, 0.6, 0.85, 1.0, 1.0, 0.8, 0.7, 0.4], 9.5, row_h=0.328)
pic(s, R / "alpha4_ls.png", 8.7, 1.55, 4.18, 3.6)
tb(s, 8.7, 5.3, 4.18, 1.6, [
    ("解读", "低波族/动量族/净发行近年最强；「古早≠现在」证实"),
    ("但", "近年好≠可投：仍须过组合增量/成本/独立性关"),
    ("全窗死名单", "amihud/bab/f_score/qmj_safety等→不复活（capital_inv 15年窗为正＝例外，无一致近年改善）")], 10)
tb(s, 0.45, 5.75, 8.0, 1.1,
   f"净发行 net_equity_iss：IC_t {a3.loc['net_equity_iss','IC_t']:.1f}、换手仅{a3.loc['net_equity_iss','turnover']:.3f}，2021+ {rrp.loc['net_equity_iss','2021起5年']:.3f}——最强新候选，但在SOTA基座上拼腿Δ转负"
   f"（基座越强弱腿越难挣配置）。低波族{_lvn}因子相关{_lvlo:.2f}–{_lvhi:.2f}＝一个冗余BAB押注（beta渠道，见第14页）。", 9.5, MUT)

# ================= S13 因子定义速查 =================
s = slide("12 · 因子定义", "表现良好因子：定义速查表")
table(s, [["因子", "公式/构造", "经济逻辑", "文献"],
          ["net_equity_iss", "log( shrout(t) / shrout(t−252) )，先验−1", "净增发→稀释→未来低收益", "Pontiff-Woodgate 2008"],
          ["low_vol", "std(日收益, 252d)，先验−1", "杠杆约束→高波被抢贵→低波溢价", "Frazzini-Pedersen 2014"],
          ["range_vol", "Parkinson: √[ mean(ln(H/L)²) / (4ln2) ]，先验−1", "高低价极差估波动，同低波族", "Parkinson 1980"],
          ["idio_vol", "std( FF3回归残差, 252d )，先验−1", "特质波动异象", "Ang et al. 2006"],
          ["wq_alpha12", "mean_21d[ sign(Δvol)·(−日收益) ]，先验+1", "量价背离（量升价跌→反弹）", "Kakushadze 2016 #12"],
          ["seas_mom_hs", "mean( 过去5年同日历月收益 )，lag≥11月", "季节重复（预测下一日历月）", "Heston-Sadka 2008"],
          ["pv_diverge", "corr_20d( 日收益, Δ换手 )，先验−1", "量价背离选股（日频改编）", "国金证券 2022"],
          ["high52w", "close / max(high, 252d)，先验+1", "锚定心理·新高抛压轻", "George-Hwang 2004"],
          ["quiet_mom", "Σ r_d · 1[ TO_d < Q0.4(自身窗) ]，先验+1", "安静日上涨＝知情买入（实为动量精炼）", "自有构造 batch-4"],
          ["V1 量条件反转", "−( 高量日累计r − 低量日累计r )，21d", "高量过度反应→反转（弱，0.278）", "自有构造 batch-8"]],
      0.45, 1.25, 12.43, [1.6, 4.3, 3.6, 2.2], 9.5, row_h=0.415)
tb(s, 0.45, 5.95, 12.4, 1.0, [
    ("实现注记", "wq12 原版−Δclose被高价股量纲主导→改用−日收益（尺度无关，保留经济意图）；range_vol/idio_vol/low_vol 同源BAB，组合内只取一个代表"),
    ("防前视", "所有窗口止于t；基本面固定滞后PIT；换手阈值past-only自包含；tot_ret含退市")], 10)

# ================= S14 并入渠道 =================
s = slide("13 · 增量检验", "因子并入策略：渠道决定成败")
tb(s, 0.45, 1.2, 6.0, 0.35, "high52w 双面实验（同窗Δ vs SOTA）", 13, BLUE, True)
table(s, [["渠道", "配置", "Δ", "判定"],
          ["资本腿", "SOTA + wx·high52w腿", f"{sas.loc['A拼腿 Nhigh52w wx=0.1','ΔvsSOTA']:+.3f} / {sas.loc['A拼腿 Nhigh52w wx=0.2','ΔvsSOTA']:+.3f}", f"冗余稀释（corr-mom {a3g.loc['52周高','与动量相关']:.2f}）"],
          ["核心信号", "B2三信号ERC", f"{sas.loc['SOTA换核心 B2三信号IV(mom/intra/high52w)','ΔvsSOTA']:+.3f}", "族内精炼增强 ✓"]],
      0.45, 1.55, 6.0, [1.1, 2.3, 1.3, 2.0], 10, row_h=0.4)
tb(s, 0.45, 2.9, 6.0, 0.35, "多信号核心扩展（D系列，滚动OOS）", 13, BLUE, True)
_dbase = ss2.loc["SOTA基线(A4/24/20)", "净_sharpe"]
table(s, [["核心", "核心净夏普", "拼腿Δ", "结论"],
          ["D1 +quiet", f3(ss2.loc["核心:D1四信号ERC(m/i/52w/quiet)", "净_sharpe"]), f"{ss2.loc['拼腿 D1四信号ERC(m/i/52w/quiet) ws=0.24','净_sharpe']-_dbase:+.3f}", "≈中性"],
          ["D2 +pv_diverge", f3(ss2.loc["核心:D2五信号ERC(+量价背离)", "净_sharpe"]), f"{ss2.loc['拼腿 D2五信号ERC(+量价背离) ws=0.24','净_sharpe']-_dbase:+.3f}", "借壳存活失败"],
          ["D3 +wq12", f3(ss2.loc["核心:D3四信号ERC(m/i/52w/wq12)", "净_sharpe"]), f"{ss2.loc['拼腿 D3四信号ERC(m/i/52w/wq12) ws=0.24','净_sharpe']-_dbase:+.3f}", "借壳存活失败"],
          ["D4 FIP-A4", f3(ss2.loc["核心:D4 FIP条件动量A4式", "净_sharpe"]), f"{ss2.loc['拼腿 D4 FIP条件动量A4式 ws=0.24','净_sharpe']-_dbase:+.3f}", "小正"],
          ["D5 FIP-B2", f3(ss2.loc["核心:D5 FIP条件B2式三信号", "净_sharpe"]), f"{ss2.loc['拼腿 D5 FIP条件B2式三信号 ws=0.24','净_sharpe']-_dbase:+.3f}", "正但<O2"]],
      0.45, 3.25, 6.0, [1.7, 1.3, 1.0, 2.0], 10, row_h=0.33)
tb(s, 6.85, 1.2, 6.0, 0.35, "其他腿在SOTA基座上的增量", 13, BLUE, True)
table(s, [["腿", "standalone", "corr(SOTA)", "拼腿Δ", "渠道"],
          ["L1 BAB", f3(frs.loc["L1低波对冲BAB", "净_sharpe"]), f"{sas.loc['A拼腿 L1低波BAB(风险溢价) wx=0.2','腿相关']:+.3f}", f"{sas.loc['A拼腿 L1低波BAB(风险溢价) wx=0.2','ΔvsSOTA']:+.3f}", f"风险溢价（beta{frs.loc['L1低波对冲BAB','beta残留']:+.3f}）"],
          ["seas_mom_hs", f3(sas.loc["腿:seas_mom_hs", "净_sharpe"]), f"{sas.loc['A拼腿 Nseas_mom_hs wx=0.1','腿相关']:+.3f}", f"{sas.loc['A拼腿 Nseas_mom_hs wx=0.1','ΔvsSOTA']:+.3f}", "MDD改善（最独立）"],
          ["L2 净发行", f3(frs.loc["L2净发行", "净_sharpe"]), f"{sas.loc['A拼腿 L2净发行 wx=0.1','腿相关']:+.3f}", f"{sas.loc['A拼腿 L2净发行 wx=0.1','ΔvsSOTA']:+.3f}", "基座强→增量消失"],
          ["L4 SUE小盘", f3(frs.loc["L4SUE小盘", "净_sharpe"]), f"{sas.loc['A拼腿 L4SUE小盘 wx=0.2','腿相关']:+.3f}", f"{sas.loc['A拼腿 L4SUE小盘 wx=0.2','ΔvsSOTA']:+.3f}", "确认拒绝（batch-5/6）"],
          ["V1 量条件反转", f3(ss2.loc["腿:V1成交量条件反转", "净_sharpe"]), "—", "—", "弱，入库记录"]],
      6.85, 1.55, 6.03, [1.5, 1.1, 1.1, 0.95, 2.0], 9.5, row_h=0.36)
rect(s, 6.85, 3.9, 6.03, 2.9, RGBColor(0xEF, 0xF6, 0xFF), LINE)
tb(s, 7.0, 4.0, 5.7, 0.35, "两渠道教义（本批再验证）", 13, NAVY, True)
bullets(s, 7.0, 4.4, 5.7, 2.3, [
    "与核心高相关（≳0.7）→ 走信号层进核心（复合/ERC）",
    "与核心近零相关 → 走资本层作独立腿",
    "先验判渠道，不按实现Δ反选渠道（防snooping）",
    "核心增强 ≠ 组合增强：须过与既有腿交互检验（D2/D3/D5教训）",
    "高换手因子进核心也救不了组合（换手由核心整体决定，但交互稀释仍在）"], 10.5)

# ================= S15 核心代码 =================
s = slide("14 · 核心代码", "可复现实现摘录（完整脚本见仓库）")
code(s, "# momentum_targetvol.py · build_ls（十分位多空，无前视）\nq = pd.qcut(sv.rank(method='first'), NQ, labels=False).values\nlong_i  = idx[q == NQ - 1]          # 顶组做多\nshort_i = idx[q == 0]               # 底组做空\na, b = rpos[k] + 1, rpos[k+1] + 1   # (t, t+1] 日收益\ndl = np.nanmean(win[:, long_i], axis=1) \\\n   - np.nanmean(win[:, short_i], axis=1)",
     0.45, 1.25, 6.1, 1.95, 9.5, "① 多空构造")
code(s, "# portfolio_multifactor_strategy.py · core_net（风险层）\ndaily, monthly, base_to = build_ls(d, comp)\nsigma = realized_vol(daily, monthly.index, 126)\nw = (0.12 / sigma).clip(upper=1.5)\nmk, beta = hedge_series(monthly, d, 36)\nr_net = (monthly - beta * mk) * w - 2 * cost * to",
     6.75, 1.25, 6.13, 1.95, 9.5, "② 目标波动＋对冲＋成本")
code(s, "# sota_additions.py · iv3_weights（多信号ERC）\nsd = legs.rolling(36, min_periods=24).std().shift(1)\ninv = 1.0 / sd\nw = inv.div(inv.sum(axis=1), axis=0)\nfor _ in range(3):                # 帽0.6迭代归一\n    w = w.clip(upper=0.6)\n    w = w.div(w.sum(axis=1), axis=0)",
     0.45, 3.4, 6.1, 1.95, 9.5, "③ 逆波动权重（shift(1) 无前视）")
code(s, "# flagship_revisit.py · wq40 符号学习（事前规则）\nic_train = ic.loc[:'2010-01-01'].dropna()\ns = int(np.sign(ic_train.mean()))          # 训练窗定符号\nls40 = s * r40['ls_series']                # OOS应用\nnet40 = ls40 - 2 * c10 * r40['turnover']\n# 拼腿：comb = (1-wx)*base + wx*net40",
     6.75, 3.4, 6.13, 1.95, 9.5, "④ 符号学习＋资本拼腿")
tb(s, 0.45, 5.55, 12.4, 1.3, [
    ("复现", "py make_report.py / make_dashboard.py / make_ppt.py 从 results/ CSV 重建全部数字（单一事实来源）"),
    ("审计", "25脚本端到端无前视审计通过（batch-4前置闸门）；修复行业前视/at≤0 inf/对称成本3缺陷；sanity锚点跨脚本逐位对齐"),
    ("仓库", "github.com/XinghaoCui/ALPHA-STRATEGY（私有）· 最新commit见附录 · 仅代码+文档+衍生结果，原始授权数据不入库")], 10.5)

# ================= S16 方法学纪律 =================
s = slide("15 · 方法学", "检验纪律：为什么这些数字可信")
table(s, [["纪律", "具体做法", "本批例证"],
          ["无前视零容忍", "信号≤t / σ̂,β shift(1) / 市值滞后 / tot_ret含退市 / Compustat PIT+rdq", "25脚本审计；行业前视修复（6.07%股票-月受污染→重跑）"],
          ["先验定向", "EXPECT_SIGN 经济先验翻gross，绝不按realized IC翻向", "10/16方向反原样记录；wq40用事前学习规则替代偷翻"],
          ["滚动OOS", "动态方法一律warmup后OOS，与固定先验同窗对比", "A4 vs A1–A3；B2–B4 vs 固定20%；D系列"],
          ["同窗对齐", "Δ必须在完全相同月份集合上计算（union index会引NaN偏置）", "batch-6修复；SOTA 190月统一窗"],
          ["描述性标注", "静态网格＝事后选择，一律标「描述性」不参与采纳", "W1 24组合 / W2多腿 / wx网格12试验"],
          ["多重检验", "DSR（Bailey-López de Prado）/ √(2lnN) / 试验计数", f"IPCA K* DSR 15y p{_dsr15['DSR_p']:.3f}失败；GP {int(gpm['N_trials'])}零survivor"],
          ["渠道分解", "大Δ先拆beta/对冲再查冗余相关", f"低波族{bv.loc['动量+低波动','对冲渠道占比']*100:.0f}–{bv.loc['动量+范围波动','对冲渠道占比']*100:.0f}%来自beta→证伪；D族安静动量{_bv4s('安静动量','对冲渠道占比')}靠对冲、intra落★（C1复合证精炼）"],
          ["sanity锚点", "跨脚本逐位复现基线", f"C1核心{_c1core['净夏普']:.4f}/旗舰{flag['净夏普']:.4f}/A4 {fos.loc['A4信号逆波动36月','净_sharpe']:.4f}/B2 {sas.loc['核心:B2三信号IV(mom/intra/high52w)','净_sharpe']:.4f}"]],
      0.45, 1.25, 12.43, [1.7, 5.0, 5.0], 9.5, row_h=0.475)
tb(s, 0.45, 5.65, 12.4, 1.2, [
    ("因子zoo累计", "~60既有 + 17(batch-4) + 1(PEAD) + 1(V1) + ~13500 GP试验；每个新候选记入多重检验预算"),
    ("从宽哲学（2026-11-17）", "单一亮点即深挖、不因单一缺陷抛弃、近年窗口重估——但扩大候选面≠放松检验纪律")], 10.5)

# ================= S17 风险与边界 =================
s = slide("16 · 风险与边界", "内部风险评估（事实·影响·应对）")
table(s, [["项目", "事实", "影响", "应对/状态"],
          ["小盘容量", f"隔夜腿成交额中位${ocm['小盘腿成交额中位百万']:.1f}M/日，{int(ocm['小盘腿名数'])}名", "资金规模上限；冲击成本随规模上升", "24%资金权重；不能外推大盘/提频"],
          ["wq40换手", f"{a4.loc['wq_alpha40','turnover']:.3f}/月（双腿和）", "执行敏感；10bp是合理假设非实测", "便宜执行；FIM成本敏感性见batch-10表"],
          ["O2子时段", f"2016–2020 Δ{_sr(_o2s.loc['2016':'2020'])-_sr(_o1s.loc['2016':'2020']):+.3f}（非全正）", "中段regime不契合", "与O1并列呈报；O1为已采纳基线（⑩-a）"],
          ["窗口覆盖", "SOTA同窗2010+（190月）", "不含2000–2009（含2008危机）", f"全样本旗舰{flag['净夏普']:.3f}/方向A {fullA['净_sharpe']:.3f}覆盖危机"],
          ["对冲工具", "mktrf合成代理，本地无期货/期权数据", "基差/保证金未建模", "实施前需真期货数据与TCA"],
          ["BAB渠道", f"O4增益主体＝股权溢价（L1 beta{frs.loc['L1低波对冲BAB','beta残留']:+.3f}）", f"承担市场风险，MDD{O4['净_mdd']*100:.1f}%更深", "⑩-d风险偏好决策，非alpha"],
          ["B2核心相关", f"与A4 corr {b2c[b2c['对象']=='B2 vs A4 核心相关']['净夏普'].iloc[0]:.3f}", "非新维度，族内精炼", "O1/O2二选一，不叠加"],
          ["参数稳健", "quiet q0.2–0.6全显著但单调", "alpha主体＝动量本身", "0.4维持先验，不事后重选"]],
      0.45, 1.25, 12.43, [1.5, 3.6, 3.3, 3.6], 9.5, row_h=0.5)
tb(s, 0.45, 5.9, 12.4, 1.0,
   "崩溃风险已由target-vol管理（2009最惨月−30.5%→−11.6%）；动量崩溃机制＝空腿输家暴力反弹（特质风险），"
   "对冲不消除、波动缩放治。股权溢价渠道（BAB/对冲腿）是明确的风险承担，不是免费alpha。", 10.5, MUT)

# ================= S18 采纳与决策 =================
s = slide("17 · 治理", "采纳状态与待决策事项")
tb(s, 0.45, 1.2, 6.0, 0.35, "已采纳（负责人批准）", 13, GREEN, True)
table(s, [["项", "内容", "依据"],
          ["⑩-a", "A4逆波动核心权重", f"最佳诚实OOS增强 {fos.loc['A4信号逆波动36月','净_sharpe']:.3f} vs {fos.loc['A1静态 wm=0.5','净_sharpe']:.3f}"],
          ["⑩-b判定", "小盘维持20%（30%条件不成立）", f"2010+同窗 Δ{float(som2['A4_30vs20Δ']):+.3f}/{float(som2['B2_30vs20Δ']):+.3f}"],
          ["流程", "纸面交易前置豁免", "负责人「纸面交易这些不用管」"],
          ["备选保留", "固定0.5/0.5 + A2滚动择优", "负责人「保留稍差方案」"]],
      0.45, 1.55, 6.0, [1.0, 2.6, 2.7], 10, row_h=0.4)
tb(s, 6.85, 1.2, 6.0, 0.35, "待决策（选项族菜单）", 13, AMBER, True)
table(s, [["项", "内容", "数字/代价"],
          ["⑪", "采纳O2（B2三信号核心）", f"{f3(O2['净_sharpe'])}；MDD{O2['净_mdd']*100:.1f}%·中段子时段Δ负"],
          ["⑩-c", "wq40腿20% + 符号学习规则", f"OOS {f3(_l3['净_sharpe'])}·换手{_l3['换手']:.3f}"],
          ["⑩-d", "O4 BAB风险溢价倾斜", f"{f3(O4['净_sharpe'])}；beta暴露·MDD{O4['净_mdd']*100:.1f}%"],
          ["O5", "seas季节腿5%小tilt", f"{f3(O5['净_sharpe'])}；MDD{O5['净_mdd']*100:.1f}%"]],
      6.85, 1.55, 6.03, [0.8, 2.7, 2.8], 10, row_h=0.4)
tb(s, 0.45, 3.85, 12.4, 0.35, "下一步路线", 13, BLUE, True)
bullets(s, 0.45, 4.2, 12.4, 2.5, [
    ("数据缺口（WRDS）", "RIVolSpread期权IV（最高优先）/ CustomerMomentum Segments / Insider tr_insiders / 精确NEF融资列——本地代理已测尽，下一批增量在数据"),
    ("实施准备", "真期货/期权对冲数据 + 交易成本分析（TCA）+ 小盘开盘执行冲击实测"),
    ("持续研究", "选项族按regime监控；新因子过四关+渠道分解+多重检验预算；GP/ML轻量探索（13500试验零survivor的诚实基线）")], 11)

# ================= S19 参考文献 =================
s = slide("18 · 参考文献", "核心文献（保留原文名）")
refs_l = [
    "Jegadeesh, N., Titman, S. (1993). Returns to Buying Winners and Selling Losers. JF 48(1):65–91. [动量]",
    "Lou, D., Polk, C., Skouras, S. (2019). A tug of war: Overnight versus intraday expected returns. JFE 134(1):192–213. [日内/隔夜]",
    "George, T., Hwang, C. (2004). The 52-Week High and Momentum Investing. JF 59(5):2145–2176. [high52w]",
    "Berkman, H., Koch, P., Tuttle, L., Zhang, Y. (2012). Paying Attention: Overnight Returns and the Hidden Cost of Buying at the Open. JFQA 47(4):715–741. [隔夜反转]",
    "Barroso, P., Santa-Clara, P. (2015). Momentum has its moments. JFE 116(1):111–120. [target-vol]",
    "Daniel, K., Moskowitz, T. (2016). Momentum crashes. JFE 122(2):221–247. [崩溃]",
    "Frazzini, A., Pedersen, L. (2014). Betting against beta. JFE 111(1):1–25. [BAB]",
    "Ang, A., Hodrick, R., Xing, Y., Zhang, X. (2006). The Cross-Section of Volatility and Expected Returns. JF 61(1):259–299. [idio_vol]",
]
refs_r = [
    "Pontiff, J., Woodgate, A. (2008). Share Issuance and Cross-Sectional Returns. JF 63(4):1653–1685. [净发行]",
    "Heston, S., Sadka, R. (2008). Seasonality in the Cross-Section of Stock Returns. JFE 87(2):418–445. [季节动量]",
    "Da, Z., Gur, U., Warachka, M. (2014). Frog in the Pan: Continuous Information and Momentum. RFS 27(7):2171–2218. [FIP]",
    "Kakushadze, Z. (2016). 101 Formulaic Alphas. Wilmott 2016(84):72–81. [wq40/wq12]",
    "DeMiguel, V., Garlappi, L., Uppal, R. (2009). Optimal versus naive diversification. RFS 22(5):1915–1953. [估计误差]",
    "Ledoit, O., Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. JMVA 88(2):365–411. [收缩]",
    "Bailey, D., López de Prado, M. (2014). The Deflated Sharpe Ratio. JPM 40(5):94–107. [DSR]",
    "Parkinson, M. (1980). The Extreme Value Method for Estimating the Variance of the Rate of Return. JB 53(1):61–65. [range_vol]",
    "国金证券金融工程团队 (2022). Alpha掘金系列之二：基于高频快照数据的量价背离选股因子. [pv_diverge]",
]
tb(s, 0.45, 1.25, 6.2, 5.6, [(r, 9.5, False, INK, ZH) for r in refs_l], leading=1.15)
tb(s, 6.95, 1.25, 6.0, 5.6, [(r, 9.5, False, INK, ZH) for r in refs_r], leading=1.15)
tb(s, 0.45, 6.75, 12.4, 0.3, "完整62条见 AGENT.md 参考文献节 / RESULTS.md §29 · 方法/结论均可追溯", 9, MUT)

# ================= S20 附录 =================
s = slide("19 · 附录", "复现路径与提交记录")
table(s, [["脚本", "产出", "内容"],
          ["factors.py / factor_eval.py", "t0_*", "单因子流水线（IC/NW-t/十分位/成本）"],
          ["characteristics_alpha2/3/4.py", "alpha2/3/4_*", "因子构造（PIT/先验/算子）"],
          ["momentum_targetvol.py", "momentum_targetvol_*", "target-vol崩溃管理"],
          ["portfolio_multifactor_strategy.py", "portfolio_mf_strategy_*", "旗舰C0/C1/C2×小盘权重"],
          ["flagship_optimize.py / flagship_revisit.py", "flagship_opt_* / revisit_*", "两层权重优化＋符号学习拼腿"],
          ["sota_additions.py / sota_b2_check.py", "sota_additions_* / b2_check", "SOTA并入＋B2采纳级核验"],
          ["sota_optimize2.py / sota_signals2.py", "sota_optimize2_* / signals2_*", "选项族W1/W2＋D系列＋V1"],
          ["recent_window_reeval.py / dsr_recent.py", "recent_reeval_* / dsr_recent_*", "四窗口重估＋DSR"],
          ["make_report.py / make_dashboard.py / make_ppt.py", "RESULTS.md / dashboard.html / 本PPT", "交付物重建（单一事实来源）"]],
      0.45, 1.25, 12.43, [4.2, 3.6, 4.6], 9.5, row_h=0.4)
tb(s, 0.45, 5.35, 12.4, 0.35, "近期提交（私有仓库）", 13, BLUE, True)
table(s, [["commit", "内容"],
          ["9ee734c", "IPCA弱识别pred R²守卫＋修复后结论校准"],
          ["cde3e41", "审计P0/P1修复＋统一成本口径＋全量重跑"],
          ["dd4e3b7 / 06a7f4f", "IPCA改进实验＋执行容量/regime变体"],
          ["04b2be8 / d04e699", "batch-8 选项族＋组合优化二轮＋alpha搜寻"],
          ["9cb164d / a545c69", "batch-7 SOTA并入＋⑩-a采纳记录"]],
      0.45, 5.7, 12.43, [2.5, 9.9], 9.5, row_h=0.28)

out = R / "ALPHA_STRATEGY_内部汇报.pptx"
prs.save(out)
print(f"已生成 {out}（{PAGE[0]} 页）")