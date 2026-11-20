"""生成单文件自包含 HTML 回测结果仪表盘（中文）。

负责人 2026-11-14：可视化与报告一律中文，仅参考文献保留原文名。
读取 results/ 下的衍生汇总 CSV + PNG，输出 results/dashboard.html：
内联 CSS、base64 嵌图（离线可看）、公式用本地 MathJax 渲染（CDN 回退）。
覆盖：核心结论(十五层：IPCA/AP-tree 预测判据 + L=18 决策判据部分翻案 + 方向A 可交易 + 合成关4 + 新 alpha 筛选/隔夜反转小盘腿 + batch-3 四来源 beta 证伪 + batch-4 四来源自有构造/gplearn + batch-5 多因子旗舰落地/PEAD + batch-6 优化专题 + batch-7 SOTA 并入/采纳记录 + batch-8 选项族 + batch-9 日频实验 + batch-10 FIM + 方案二/三 + IPCA改进实验) /
方向A 动量+target-vol+对冲组合 / 方向B 扩展基本面 L=18+行业中性 / 方向C 完整 IPCA L=18 K 全扫描 /
多因子合成关4 / 新 alpha 筛选(Chen-Welch 幸存者 10 候选) / 正式关4(真实组合重测，推翻 naive) /
隔夜反转专项验证(7 组稳健性) / batch-2(季频字段+季节性动量期限修正+SUE 季末调仓) / 小盘分散腿(隔夜反转容量约束落地) /
batch-3 四来源(15 因子大筛+正式关4+beta 渠道证伪) / batch-4 四来源+自有构造(17 因子+正式关4+beta 核验+B4/FIP+轻量 gplearn 符号回归试点) /
batch-5(多因子旗舰策略落地：核心复合+target-vol+对冲+20%隔夜小盘腿 + PEAD/SUE 新腿四关检验 + 滑点敏感性；2026-11-16 起新默认单边10bp，历史各批@15bp 保留参照) /
batch-6(优化专题·负责人四项指令：近年窗口重估 + IPCA/AP-tree 近10/15年 + DSR + 两层权重优化(信号层/资本层) + 小盘配比上扫 + 回访拼腿 wq40 walk-forward 符号学习) /
IPCA 组合优化 OOS(L=8) / IPCA 因子数 K(L=8) / AP-tree OOS /
基本面常规检验(L=8) / T0 单因子 / IPCA 风险模型 / 想法1 多空对冲 / 动量 target-vol / 想法2 行为隔夜反转；好坏都展示。

用法：py make_dashboard.py
"""
from __future__ import annotations

import base64
from pathlib import Path

import pandas as pd
import numpy as np   # R2-G-4：ipca_improve_card 用 np.nan，旧版缺 import

from labels_zh import zh
from factor_eval import COST as DEFAULT_COST   # 成本标签单一来源（R2-P1-10）


# R2 散文防呆：方向词/范围由 CSV 数值生成（与 make_report 同口径）
def _dirword(ratio, up="反升", down="下降"):
    return up if ratio > 1.0 else down


def _rng(vals, fmt="+.3f"):
    v = [float(x) for x in vals if x == x]
    return f"{format(min(v), fmt)}~{format(max(v), fmt)}" if v else "n/a"

RESULTS = Path(__file__).resolve().parent / "results"
SPLITS = ["2015-01-01", "2010-01-01"]

CSS = """
body{font-family:-apple-system,'Segoe UI','Microsoft YaHei',Roboto,Helvetica,Arial,sans-serif;margin:0;
     background:#f5f6f8;color:#1c1e21;line-height:1.55}
.wrap{max-width:1080px;margin:0 auto;padding:28px 20px 60px}
h1{font-size:26px;margin:0 0 4px} h2{font-size:20px;margin:0 0 8px} h3{font-size:15px;margin:14px 0 4px}
.sub{color:#5f6368;font-size:13px;margin-bottom:22px}
.card{background:#fff;border:1px solid #e3e5e8;border-radius:10px;padding:20px 22px;margin:0 0 22px;
      box-shadow:0 1px 2px rgba(0,0,0,.04);overflow-x:auto}
.tag{display:inline-block;font-size:11px;font-weight:600;padding:2px 9px;border-radius:20px;margin-bottom:8px}
.good{background:#e6f4ea;color:#137333}.bad{background:#fce8e6;color:#c5221f}
.mix{background:#fef7e0;color:#b06000}.info{background:#e8f0fe;color:#1967d2}
table{border-collapse:collapse;width:100%;font-size:12.5px;margin:10px 0}
th,td{border:1px solid #e3e5e8;padding:5px 8px;text-align:right;white-space:nowrap}
th{background:#f1f3f4;font-weight:600} td:first-child,th:first-child{text-align:left}
img{max-width:100%;border:1px solid #e3e5e8;border-radius:6px;margin:8px 0}
.note{font-size:13.5px;color:#3c4043} .note b{color:#1c1e21}
.intuition{background:#f0f7ff;border-left:4px solid #1967d2;padding:10px 14px;margin:10px 0;
           font-size:13.5px;border-radius:0 6px 6px 0}
.verdict{background:#fff8f0;border-left:4px solid #b06000;padding:10px 14px;margin:10px 0;
         font-size:14px;border-radius:0 6px 6px 0}
.refs{font-size:12px;color:#5f6368} .refs li{margin:2px 0}
mjx-container{overflow-x:auto;overflow-y:hidden;max-width:100%}
"""

# MathJax（tex-svg，渲染为 SVG，清晰）。本地 vendor 优先；加载失败 onerror 回退 CDN。
# 审计 P1-V 修复：旧版用 if(!window.MathJax) 判断回退——配置脚本已先把 window.MathJax
# 设为对象，条件恒假 → 回退是死代码，本地文件缺失时公式永不渲染。改用 onerror 触发。
HEAD_MATHJAX = (
    "<script>window.MathJax={tex:{inlineMath:[['\\\\(','\\\\)']],"
    "displayMath:[['\\\\[','\\\\]']]},svg:{fontCache:'global'}};</script>"
    "<script src='vendor/mathjax/tex-svg.js' async "
    "onerror=\"var mj=document.createElement('script');"
    "mj.src='https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js';"
    "mj.async=true;document.head.appendChild(mj);\"></script>"
)

# 公式（普通字符串，避免 f-string 把 LaTeX 花括号当占位符）。
# 注意：MathJax3 tex-svg 用自带 TeX 字体渲染数学，**不含 CJK 字形**——\text{} 里写中文
# 会显示成豆腐块（□）。故公式内标签一律用拉丁/英文（国际数学惯例），中文解释放在公式
# 周围的 intuition() HTML prose 里（浏览器字体渲染，CJK 正常）。E10 修复。
F_IPCA = r"\[ r_{i,t+1}=z_{i,t}'\Gamma\, f_{t+1}+\varepsilon_{i,t+1},\qquad \beta_{i,t}=\Gamma' z_{i,t} \]"
F_MU = r"\[ \mu_{i,t}^{\text{IPCA}}=\beta_{i,t}'\lambda=(\Gamma' z_{i,t})'\lambda=z_{i,t}'\underbrace{(\Gamma\lambda)}_{b}=z_{i,t}'\,b \]"
F_TANGENCY = r"\[ w\ \propto\ \Sigma^{-1}\mu,\qquad \Sigma=B\,\mathrm{cov}(f)\,B'+D \quad(\text{low-rank}+\text{diagonal; Woodbury inverse}) \]"
F_SR2 = r"\[ \mathrm{SR}^2=\mu'\Sigma^{-1}\mu,\qquad \text{gain}=\mathrm{SR}^2(\text{base}\cup\text{child})-\mathrm{SR}^2(\text{base}) \]"
F_PRUNE = r"\[ \min_{w}\; w'(\Sigma+\lambda_2 I)w-2\tilde\mu'w+\lambda_1\lVert w\rVert_1,\qquad \tilde\mu=(1-\delta)\mu+\delta\,\bar\mu \]"
F_TVOL = r"\[ w_t=\min\!\left(\frac{\sigma_{\text{target}}}{\hat\sigma_t},\ \text{cap}\right),\qquad \hat\sigma_t=\mathrm{std}\big(r^{\text{LS}}_{t-126:t}\big)\cdot\sqrt{252}\ \ (\text{past-only: } \le t) \]"
F_SCALED = r"\[ r^{\text{scaled}}_{t\to t+1}=w_t\cdot r^{\text{LS}}_{t\to t+1}\qquad(\text{LS = zero-investment excess return; scaling = leverage}) \]"
F_KRANK = r"\[ b=\Gamma\lambda\in\mathbb{R}^{L},\quad \mathrm{rank}(b)\le\min(K,L);\qquad K=L\Rightarrow \Gamma\ \text{square}\Rightarrow b\ \text{unconstrained (OLS)} \]"
F_OOSR2 = r"\[ \hat f_{t}^{\text{OOS}}=(\Gamma'Z_t'Z_t\Gamma)^{-1}\Gamma'Z_t'y_t,\qquad \hat y_{i,t}=z_{i,t}'\Gamma\,\hat f_t^{\text{OOS}},\qquad R^2_{\text{OOS}}=1-\frac{\sum(y-\hat y)^2}{\sum(y-\bar y)^2} \]"
F_INDNEU = r"\[ \tilde z_{i,t}=z_{i,t}-\frac{1}{|I(i,t)|}\sum_{j\in I(i,t)} z_{j,t}\qquad(I(i,t)=\text{2-digit SIC peers of } i \text{ in month } t) \]"
F_COMPOSITE = r"\[ z^{\text{comp}}_{i,t}=w_{\text{mom}}\,z^{\text{mom}}_{i,t}+w_{\text{ep}}\,z^{\text{ep}}_{i,t}+w_{\text{cfo}}\,z^{\text{cfo}}_{i,t},\qquad \Delta\text{Sharpe}_{\text{net}}=\text{SR}_{\text{net}}(\text{comp})-\text{SR}_{\text{net}}(\text{mom}) \]"
F_FLIP = r"\[ r^{\text{oriented,net}}_{t}=s\cdot r^{\text{gross}}_{t}-c_t,\qquad c_t=r^{\text{gross}}_t-r^{\text{net}}_t\ge 0,\quad s=\pm1\ (\text{economic sign}) \]"
F_GATE4 = r"\[ z^{\text{comp}}_{i,t}=\sum_k w_k\,z^{k}_{i,t}\ \overset{\text{decile LS}}{\longrightarrow}\ r^{\text{LS}}\ \overset{\text{target-vol+hedge}}{\longrightarrow}\ r^{\text{net}},\qquad \Delta\text{Sharpe}_{\text{net}}=\text{SR}_{\text{net}}(\text{comp})-\text{SR}_{\text{net}}(\text{mom, same overlay}) \]"
F_RESID = r"\[ z^{\text{on,resid}}_{i,t}=z^{\text{on}}_{i,t}-\hat\beta_{\text{rev},t}\,z^{\text{rev}}_{i,t}-\hat\beta_{\text{mom},t}\,z^{\text{mom}}_{i,t}\qquad(\text{monthly cross-sectional residual; strips std rev/mom}) \]"
F_SEAS = r"\[ \text{seas}^{\text{hs}}_{j}=\frac15\sum_{k=0}^{4} mv_{\,j-11-12k}\ \Rightarrow\ \text{predicts month } j{+}1\ (\text{same calendar month; lag}\ge 11\text{mo, no look-ahead}) \]"
F_LEG = r"\[ r^{\text{comb}}_{t}=(1-w_s)\,r^{\text{core,net}}_{t}+w_s\,r^{\text{sleeve,net}}_{t},\qquad \Delta\text{Sharpe}_{\text{net}}=\text{SR}_{\text{net}}(\text{comb})-\text{SR}_{\text{net}}(\text{core, aligned window}) \]"
F_BETA = r"\[ r^{\text{hedged}}_{t}=r^{\text{LS}}_{t}-\hat\beta_{t-1}\,mk_{t},\qquad \hat\beta_{\text{low-vol}}\approx-0.9\ \Rightarrow\ r^{\text{hedged}}_{t}=r^{\text{LS}}_{t}+0.9\,mk_{t}\quad(\text{hedge leg = long market; harvests equity premium}) \]"
F_BSHARE = r"\[ \underbrace{\Delta_{\text{+hedge}}}_{\text{gate-4 apparent gain}}=\underbrace{\Delta_{\text{+vol only}}}_{\text{signal itself (small)}}+\underbrace{\big(\Delta_{\text{+hedge}}-\Delta_{\text{+vol only}}\big)}_{\text{hedge interaction = beta channel (71-90\%)}} \]"
F_INTRA = r"\[ m^{\text{intra}}_{i,t}=\sum_{d\in(t-126,\,t-21]}\Big(C_{i,d}/O_{i,d}-1\Big)\qquad(\text{intraday returns only; overnight gap excluded; }L=126,\ \text{skip}=21\text{ aligned with momentum}) \]"
F_QUIET = r"\[ m^{\text{quiet}}_{i,t}=\sum_{d\in(t-126,\,t-21]} r_{i,d}\,\mathbf{1}\{TO_{i,d}\lt q_{0.4}\}\qquad(q_{0.4}=\text{40th pct of }TO\text{ within the same past window; past-only}) \]"
F_MM = r"\[ w_t=\min\!\Big(\frac{c_t}{\hat\sigma_t^{2}},\ \text{cap}\Big),\qquad c_t=\text{expanding mean of }\hat\sigma_s^{2}\ (s\le t)\quad(\text{past-only }c_t\text{; deviates from MM full-sample constant to avoid look-ahead}) \]"
F_GPFIT = r"\[ \text{fitness}=\overline{\mathrm{IC}}_{\text{Spearman, monthly}}-0.05\cdot\max_j\big|\mathrm{corr}_{\text{rank}}(\hat y, f_j)\big|\qquad(f_j\in\{\text{mom}+16\text{ batch-4 signals}\};\ \text{redundancy penalty}) \]"
F_GPHURDLE = r"\[ |t_{\text{NW}}|\ \ge\ \max\!\big(3,\ \sqrt{2\ln N_{\text{trials}}}\big)\quad\text{and}\quad \mathrm{DSR}\ge 0.95\qquad(\text{every GP program evaluation counts as one trial}) \]"
F_SUE = r"\[ \text{SUE}_{i,q}=\frac{ibq_{i,q}-ibq_{i,q-4}}{\mathrm{std}\big(\{\,ibq_{i,q-k}-ibq_{i,q-k-4}\,\}_{k=1}^{8}\big)}\qquad(\text{seasonal random walk; scaling std excludes quarter } q) \]"
# batch-6 公式（同样拉丁-only \text{}，无 raw <）
F_DSR = r"\[ \mathrm{DSR}=\Phi\!\left(\frac{(\widehat{SR}-SR_0)\sqrt{T-1}}{\sqrt{1-\hat\gamma_3\,\widehat{SR}+\frac{\hat\gamma_4-1}{4}\widehat{SR}^2}}\right),\qquad SR_0=\text{expected max SR of }N\text{ null trials} \]"
F_IV = r"\[ w^{m}_{t}=\frac{\hat\sigma^{\text{intra}}_{t}}{\hat\sigma^{\text{mom}}_{t}+\hat\sigma^{\text{intra}}_{t}},\qquad \hat\sigma_{t}=\mathrm{std}\big(r^{\text{LS}}_{t-36:t-1}\big)\quad(\text{past-only; two-asset inverse-vol = exact ERC}) \]"
F_MVT = r"\[ w_t\ \propto\ \hat\Sigma_{\text{LW}}^{-1}\,\tilde\mu_t,\qquad \tilde\mu_t=(1-\delta)\hat\mu_t+\delta\,\bar\mu_t\ \ (\delta=0.5),\qquad \textstyle\sum w=1,\ \ w_s\ \text{clipped to}\ [0,0.6] \]"
F_REBAL = r"\[ r^{\text{comb}}_{t}=(1-w_t)\,r^{\text{core}}_{t}+w_t\,r^{\text{sleeve}}_{t}-2c\,|\Delta w_t|\qquad(\text{dynamic-weight rebalancing cost}) \]"
F_SIGN = r"\[ s=\mathrm{sign}\Big(\overline{\mathrm{IC}}_{\text{train}}\Big),\qquad r^{\text{leg}}_{t}=s\cdot r^{\text{raw}}_{t}-2c\cdot\mathrm{to}_{t}\qquad(\text{train}\lt 2010,\ \text{OOS}\ge 2010;\ N_{\text{trials}}=2) \]"
F_IV3 = r"\[ w^{(i)}_{t}=\frac{1/\hat\sigma^{(i)}_{t}}{\sum_{j}1/\hat\sigma^{(j)}_{t}},\qquad \hat\sigma^{(i)}_{t}=\mathrm{std}\big(r^{\text{LS},i}_{t-36:t-1}\big)\quad(\text{shift(1); cap }0.6\text{; 3-asset ERC}) \]"


# 百分比列：精确匹配基名（去掉「净_」前缀），而非子串匹配——与 make_report.py 同一套
# 已验证逻辑，保证 dashboard 与 RESULTS.md 数字/单位逐位一致。子串匹配会误伤两类列：
# ①相关矩阵因子名 idio_vol/low_vol/range_vol（含 "vol"，但本质是相关系数，对角线 1.0
# 被错显成 100.0%）；②比率列 sum4_over_annual/q4_over_annual（含 "ann"，但本质是比值≈1，
# prose 明确写「四季和/年报≈1.000」，错显成 100.0% 会与正文矛盾）。
_PCT_COLS = {
    "ann", "LS_ann", "net_ann", "ann_return", "test_ann", "未缩放LS_ann", "对冲贡献_ann",
    "mdd", "test_mdd", "vol", "ann_vol",
    "turnover", "换手", "val_to", "test_to", "cvar95", "对冲渠道占比",
}


def _fmt(col, v):
    if isinstance(v, float):
        if pd.isna(v):
            return ""
        base = col[2:] if col.startswith("净_") else col
        if base in _PCT_COLS:
            return f"{v*100:.1f}%"
        if col.endswith("_bp"):
            return f"{v:.2f}"
        return f"{v:.3f}"
    return str(v)


def _render(fmt: pd.DataFrame) -> str:
    fmt = zh(fmt)
    head = "".join(f"<th>{c}</th>" for c in fmt.columns)
    rows = []
    for idx, r in fmt.iterrows():
        cells = "".join(f"<td>{r[c]}</td>" for c in fmt.columns)
        rows.append(f"<tr><td>{idx}</td>{cells}</tr>")
    return f"<table><tr><th></th>{head}</tr>{''.join(rows)}</table>"


def table(csv: Path, index_col=0) -> str:
    if not csv.exists():
        return f"<p class='note'>（缺文件 {csv.name}）</p>"
    df = pd.read_csv(csv, index_col=index_col)
    fmt = pd.DataFrame({c: df[c].map(lambda v, c=c: _fmt(c, v)) for c in df.columns},
                       index=df.index)
    return _render(fmt)


def table_df(df: pd.DataFrame) -> str:
    """直接渲染一个 DataFrame（用于挑选列/重命名后的聚焦视图）。"""
    fmt = pd.DataFrame({c: df[c].map(lambda v, c=c: _fmt(c, v)) for c in df.columns},
                       index=df.index)
    return _render(fmt)


def img(png: Path) -> str:
    if not png.exists():
        return f"<p class='note'>（缺图 {png.name}）</p>"
    b64 = base64.b64encode(png.read_bytes()).decode()
    return f'<img src="data:image/png;base64,{b64}" alt="{png.name}">'


def card(tag, tagcls, title, body):
    return (f'<div class="card"><span class="tag {tagcls}">{tag}</span>'
            f"<h2>{title}</h2>{body}</div>")


def intuition(body):
    return f'<div class="intuition">{body}</div>'


def verdict_card():
    g15 = pd.read_csv(RESULTS / "ipca_portfolio_stats_20150101.csv", index_col=0)
    g10 = pd.read_csv(RESULTS / "ipca_portfolio_stats_20100101.csv", index_col=0)
    a15 = pd.read_csv(RESULTS / "aptree_stats_20150101.csv", index_col=0)
    a10 = pd.read_csv(RESULTS / "aptree_stats_20100101.csv", index_col=0)
    pa = pd.read_csv(RESULTS / "portfolio_momentum_stats.csv", index_col=0)
    a4 = pd.read_csv(RESULTS / "alpha4_summary.csv", index_col=0)
    icd = pd.read_csv(RESULTS / "factor_ic_daily.csv", index_col=0)      # R2：日频 NW-t 动态锚
    foc6 = pd.read_csv(RESULTS / "flagship_opt_capital_u3000.csv", index_col=0)   # R2-P1-4
    mfc6 = pd.read_csv(RESULTS / "portfolio_mf_strategy_corr_u3000.csv").set_index(["核心", "成本"])["核心vs小盘腿相关"]
    corr4 = pd.read_csv(RESULTS / "portfolio_gate4_alpha4_corr_u3000.csv", index_col=0)
    _c3corr = pd.read_csv(RESULTS / "portfolio_gate4_alpha3_corr_u3000.csv", index_col=0)
    _LVF_ALL = ['low_vol', 'idio_vol', 'max_ret', 'range_vol', 'high52w']
    _lvfam = [f for f in _LVF_ALL if f in _c3corr.index]   # R3：52周高本轮未入★，只取在册者
    _lvoff = _c3corr.loc[_lvfam, _lvfam].values[~np.eye(len(_lvfam), dtype=bool)]
    _lvlo, _lvhi = float(_lvoff.min()), float(_lvoff.max())
    _lvn = len(_lvfam)
    _lvzh = {2: '两', 3: '三', 4: '四', 5: '五'}.get(_lvn, str(_lvn))
    _LV_MAP = [('low_vol', '低波动', '低波动'), ('range_vol', '范围波动', '范围波动'),
               ('high52w', '52周高', '52周高'), ('max_ret', 'MAX效应', 'MAX'), ('idio_vol', '特质波动', '特质波动')]
    _lv_names_str = "/".join(dp for f, cz, dp in _LV_MAP if f in _lvfam)
    _srcA_lv_str = "/".join(dp for f, cz, dp in _LV_MAP if dp in ('MAX', '52周高', '特质波动') and f in _lvfam)
    frm6 = pd.to_numeric(pd.read_csv(RESULTS / "flagship_revisit_meta_u3000.csv", index_col=0)["value"],
                         errors="coerce")
    pc15 = pd.read_csv(RESULTS / "ipca_full_choice_20150101.csv", index_col=0)
    pc10 = pd.read_csv(RESULTS / "ipca_full_choice_20100101.csv", index_col=0)
    pm15 = pd.read_csv(RESULTS / "ipca_full_meta_20150101.csv", index_col=0)["choice"]
    pm10 = pd.read_csv(RESULTS / "ipca_full_meta_20100101.csv", index_col=0)["choice"]
    # 审计修复后动态数字（旧版硬编码 pred R² 范围/effN/崩溃窗，重跑后失真）
    _g15 = pd.read_csv(RESULTS / "ipca_full_grid_20150101.csv", index_col=0)
    _g10 = pd.read_csv(RESULTS / "ipca_full_grid_20100101.csv", index_col=0)
    _plo = min(float(_g15["test_pred_r2"].min()), float(_g10["test_pred_r2"].min()))
    _phi = max(float(_g15["test_pred_r2"].max()), float(_g10["test_pred_r2"].max()))
    _tvs = pd.read_csv(RESULTS / "momentum_targetvol_series_u3000.csv", index_col=0, parse_dates=True)
    _tcw = _tvs.loc["2008-09-01":"2009-12-31"]
    _tcg = float((1 + _tcw["ls_gross"]).prod() - 1)
    _tcn = float((1 + _tcw["scaled_net"]).prod() - 1)
    syn = pd.read_csv(RESULTS / "portfolio_multifactor_stats.csv", index_col=0)
    synf = syn[(syn["overlay"] == "+目标波动+对冲") & (syn.index != "动量")]
    g4 = pd.read_csv(RESULTS / "portfolio_gate4_stats_u3000.csv", index_col=0)
    g4f = g4[g4["overlay"] == "+目标波动+对冲"]
    ov = pd.read_csv(RESULTS / "on_mom_verify_summary.csv", index_col=0)
    a2 = pd.read_csv(RESULTS / "alpha2_summary.csv", index_col=0)
    g4a3 = pd.read_csv(RESULTS / "portfolio_gate4_alpha3_stats_u3000.csv")
    g4a3f = g4a3[g4a3["overlay"] == "+目标波动+对冲"].set_index("复合")
    bv = pd.read_csv(RESULTS / "alpha3_beta_verify.csv", index_col=0)
    scl = pd.read_csv(RESULTS / "overnight_smallcap_leg.csv").set_index(["成本bp", "小盘权重"])
    scm = pd.to_numeric(pd.read_csv(RESULTS / "overnight_smallcap_meta.csv", index_col=0)["value"],
                        errors="coerce")
    g4a4 = pd.read_csv(RESULTS / "portfolio_gate4_alpha4_stats_u3000.csv")
    g4a4f = g4a4[g4a4["overlay"] == "+目标波动+对冲"].set_index("复合")
    bv4 = pd.read_csv(RESULTS / "alpha4_beta_verify.csv", index_col=0)
    gpm = pd.read_csv(RESULTS / "gplearn_pilot_meta.csv", index_col=0)["meta"]
    mfs = pd.read_csv(RESULTS / "portfolio_mf_strategy_stats_u3000.csv")
    mff = mfs[(mfs["核心"] == "C1动量+日内") & (mfs["成本"] == "10bp默认")
              & (mfs["小盘权重"] == 0.2)].iloc[0]
    # R3：★ 集合随重跑变化（intra_mom 关1落★ NW-t2.35<3；52周高/已实现偏度未入★）——容错引用 +
    #     动量族「与动量相关」取 gate（corr4 无 intra）+ intra 族内精炼证据改用预登记 C1 复合（mf C0→C1）。
    a4g = pd.read_csv(RESULTS / "alpha4_gate.csv", index_col=0)
    def _mc(zh):
        return float(a4g.loc[zh, "与动量相关"])
    def _g3(zh, col, fmt="+.2f"):
        k = f"动量+{zh}"; v = float(g4a3f.loc[k, col]) if k in g4a3f.index else float("nan")
        return format(v, fmt) if v == v else "n/a（未入★）"
    def _g4(zh, col, fmt="+.2f"):
        k = f"动量+{zh}"; v = float(g4a4f.loc[k, col]) if k in g4a4f.index else float("nan")
        return format(v, fmt) if v == v else "n/a（落★）"
    def _bv4g(zh, col, fmt=".0%"):
        k = f"动量+{zh}"; v = float(bv4.loc[k, col]) if k in bv4.index else float("nan")
        return format(v, fmt) if v == v else "n/a"
    _c0_sr = float(mfs[(mfs["核心"] == "C0纯动量核心") & (mfs["成本"] == "10bp默认") & (mfs["小盘权重"] == 0.0)].iloc[0]["净夏普"])
    _c1_sr = float(mfs[(mfs["核心"] == "C1动量+日内") & (mfs["成本"] == "10bp默认") & (mfs["小盘权重"] == 0.0)].iloc[0]["净夏普"])
    _c1_d = _c1_sr - _c0_sr
    pgate = pd.read_csv(RESULTS / "pead_gate_u3000.csv", index_col=0)
    # batch-6 核心结论层所需
    rrm6 = pd.read_csv(RESULTS / "recent_reeval_meta_u3000.csv", index_col=0)["value"]
    frs6 = pd.read_csv(RESULTS / "flagship_revisit_stats_u3000.csv", index_col=0)
    fos6 = pd.read_csv(RESULTS / "flagship_opt_signal_u3000.csv", index_col=0)
    dsr6 = pd.read_csv(RESULTS / "dsr_recent_summary.csv")
    d15h = dsr6[(dsr6["窗口"] == "15y") & (dsr6["选择"] == "验证集选K*(事前规则)")].iloc[0]
    mix6 = frs6.loc["C1静态 L3wq40学习定向 wx=0.2"]
    bsw6 = frs6.loc["基线:A4+30%(2010+同窗)"]
    fsw6 = frs6.loc["基线:旗舰C1+20%(2010+同窗)"]
    nflag6 = len(rrm6["近年改善候选"].split(","))
    sas7 = pd.read_csv(RESULTS / "sota_additions_stats_u3000.csv", index_col=0)
    sam7s = pd.read_csv(RESULTS / "sota_additions_meta_u3000.csv", index_col=0)["value"]
    sam7 = pd.to_numeric(sam7s, errors="coerce")
    som8s = pd.read_csv(RESULTS / "sota_optimize2_meta_u3000.csv", index_col=0)["value"]
    som8 = pd.to_numeric(som8s, errors="coerce")
    ssm8s = pd.read_csv(RESULTS / "sota_signals2_meta_u3000.csv", index_col=0)["value"]
    ssm8 = pd.to_numeric(ssm8s, errors="coerce")
    drs9 = pd.read_csv(RESULTS / "daily_rebalance_stats_u3000.csv", index_col=0)
    _d9 = [i for i in drs9.index if drs9.loc[i, "类型"] == "日频调仓"]
    _db9 = drs9.loc[_d9, "净夏普2016+"].idxmax()
    cv10 = pd.read_csv(RESULTS / "sota_costv2_stats_u3000.csv")
    cv10k1 = cv10[cv10["K"] == 1e6]
    _o1cv = cv10k1[cv10k1["对象"] == "O1(A4)"].iloc[0]
    _o2cv = cv10k1[cv10k1["对象"] == "O2(B2)"].iloc[0]
    _legcv = cv10k1[cv10k1["窗口"] == "全样本"].set_index("对象")
    _wsg10 = pd.read_csv(RESULTS / "sota_costv2_ws_grid_u3000.csv")
    _wsbest1 = _wsg10[_wsg10["K"] == 1e6].sort_values("净夏普", ascending=False).iloc[0]
    _ec14 = pd.read_csv(RESULTS / "execution_capacity_stats_u3000.csv", index_col=0)
    _ec14s = _ec14[_ec14["成本口径"] == "单腿$1M近似"]
    _ecbest14 = _ec14s["FIM净夏普"].idxmax()
    _ipca15 = ""
    _ipca_paths = [RESULTS / f"ipca_improve_selected_{x}.csv" for x in ["long2015", "recent15y", "recent10y"]]
    if any(p.exists() for p in _ipca_paths):
        _si = pd.concat([pd.read_csv(p) for p in _ipca_paths if p.exists()], ignore_index=True)
        _so = _si[_si["stage"] == "overall"]
        _ipca15 = ("<br><b>⑮ IPCA P0–P3 改进实验</b>（见「IPCA 改进实验」卡）：" +
                   "；".join(f"{r.split}={r.variant}（pred {r.test_pred_r2:.2%}）" for r in _so.itertuples()) +
                   "。联合目标/稳定K/有限非线性均只在验证集选择，DSR与FIM净组合并列，不将total R²误当预测能力。")
    k15, k10 = int(pm15["Kstar_valsharpe"]), int(pm10["Kstar_valsharpe"])
    full = pa.loc["动量+目标波动+对冲"]
    pure = pa.loc["动量多空"]
    mkt = pa.loc["市场基准"]
    body = f"""
<div class="verdict"><b>结论（本次更新，诚实分十五层）：</b><br>
<b>【审计修复后校准】</b>动量月频 NW-t {a4.loc['mom','IC_t_NW']:.2f}（&lt;3，universe 消除前视后下修；日频 Pearson IC NW-t {icd.loc['mom','IC_t_NW']:.2f} / RankIC NW-t {icd.loc['mom','RankIC_t_NW']:.2f} 仍过、{'子时段全正' if (a4.loc['mom',['IC_00_07','IC_08_15','IC_16_25']].astype(float)>0).all() else '子时段非全正'}）——可投选股信号仅动量族一家（mom/quiet/intra 冗余一个押注；quiet 月频统计最强 NW-t {a4.loc['quiet_mom','IC_t_NW']:.2f} 但复合边际近零），独立分散腿仍仅隔夜反转；cash_op_q 正式 Δ≈0（稀释→近零+降尾部）；AP-tree 近年候选撤销；IPCA K≥14 pred 弱识别置 NaN。<br>
<b>① 预测判据不变</b>：IPCA 的 μ 在<b>所有 K、所有切分</b>的样本外预测 R² <b>仍全为负</b>（{_plo:.2f}~{_phi:.2f}），
AP-tree 仍无稳健 OOS 优越性 → <b>IPCA 不是阿尔法引擎</b>这一判定没被推翻。<br>
<b>② 决策判据部分翻案</b>：特征面板 L=8→<b>L=18</b> + <b>只在验证集选 K</b>（K=1..13 全扫描）后，IPCA 切线组合
OOS 净夏普<b>首次稳定跑赢基线</b>——2015 K*={k15} 净 <b>{pc15.loc[f'IPCA_K{k15}','净_sharpe']:.2f}</b>
（vs 市值权 {pc15.loc['市值权','净_sharpe']:.2f} / 动量多空 {pc15.loc['动量多空','净_sharpe']:.2f}）、
2010 K*={k10} 净 <b>{pc10.loc[f'IPCA_K{k10}','净_sharpe']:.2f}</b>。
但这来自<b>极低波动（2~3%）+ 极端分散（有效持仓~{_g15.loc[k15,'test_effN']:.0f}）的协方差渠道</b>，不是阿尔法预测，净年化仅 {pc15.loc[f'IPCA_K{k15}','净_ann']*100:.1f}%/{pc10.loc[f'IPCA_K{k10}','净_ann']*100:.1f}%（三条保留见方向C 卡）。<br>
<b>③ 唯一干净的可交易正面结果＝方向A</b>：动量+目标波动+合成股指对冲，净夏普 <b>{full['净_sharpe']:.2f}</b>、
MDD <b>{full['净_mdd']*100:.1f}%</b>、2009 崩溃窗 {_tcg*100:.1f}%→{_tcn*100:.1f}%，全面优于市场基准（净夏普 {mkt['净_sharpe']:.2f}）。<br>
<b>④ 多因子合成关4失败</b>：把基本面（EP/CFO）掺进动量，<b>所有复合 Δ净夏普为负</b>
（全组合 {synf['Δ净夏普'].min():.2f}~{synf['Δ净夏普'].max():.2f}）——弱阿尔法稀释强阿尔法。<br>
<b>⑤ 新 alpha 筛选：唯一真增强＝隔夜反转（容量受限）；盈利因子（含季度版）正式关4 仍稀释</b>：
以 Chen-Welch(2026) 幸存者为筛子测 10+9 个本地候选。<b>正式关4（真实组合权重+target-vol+对冲）推翻 naive 粗筛</b>——
年报 cash_op naive Δ+0.02 → 正式 <b>{g4f.loc['动量+cash_op','Δ净夏普']:.2f}</b>；batch-2 唯一 ★ 季度 cash_op_q
（单因子 NW-t {a2.loc['cash_op_q','IC_t_NW']:.2f}、净夏普 {a2.loc['cash_op_q','net_sharpe']:.2f}）naive Δ+0.05 → 正式 <b>{g4f.loc['动量+cash_op_q','Δ净夏普']:.2f}</b>，
仍稀释（但降尾部风险：MDD {g4f.loc['动量+cash_op_q','净_mdd']*100:.1f}% 优于纯动量 {g4f.loc['动量','净_mdd']*100:.1f}%）。
<b>唯一正增强＝隔夜反转</b>：正式 Δ净夏普 <b>+{g4f.loc['动量+隔夜反转','Δ净夏普']:.2f}</b>（全组合净夏普 {g4f.loc['动量+隔夜反转','净_sharpe']:.2f}）。
专项验证证实它<b>真且稳健</b>（残差化后定向净夏普 {ov.loc['对rev+mom残差','定向净夏普']:.2f}、开盘执行保留 {ov.loc['开盘执行open→open','定向净夏普']/ov.loc['基线top3000','定向净夏普']*100:.0f}%、行业中性{_dirword(ov.loc['行业中性','定向净夏普']/ov.loc['基线top3000','定向净夏普'])}（{ov.loc['行业中性','定向净夏普']/ov.loc['基线top3000','定向净夏普']*100:.0f}%）），
<b>但容量受限小盘</b>——top1000 净夏普 {ov.loc['top1000','定向净夏普']:.2f}、top500 {ov.loc['top500','定向净夏普']:.2f}（消失）。
<b>核心可交易腿仍是方向A；隔夜反转可作小盘分散腿（须容量约束），盈利因子只作降尾部风险 tilt。</b>
<b>小盘分散腿已落地（见「小盘分散腿」卡）</b>：月频+开盘执行+1000–3000 带、20% 资本权重混入核心 Δ净夏普 <b>{scl.loc[(15,0.2),'Δ净夏普']:+.2f}(15bp)/{scl.loc[(50,0.2),'Δ净夏普']:+.2f}(50bp)</b>、
核心vs腿相关 {scm['核心vs小盘腿相关']:.2f}（中等负相关＝分散真实）、MDD {scl.loc[(15,0.0),'净MDD']*100:.1f}%→{scl.loc[(15,0.2),'净MDD']*100:.1f}%；但<b>日频/周频被换手杀掉、不能外推大盘</b>，现实增量远小于信号级关4 的 {g4f.loc['动量+隔夜反转','Δ净夏普']:+.2f}。<br>
<b>⑥ batch-3 四来源大筛（15 因子）：粗筛四来源都「能」，但正式关4 + beta 核验戳破幻觉——没有一个来源产出新的、独立的可投资选股 alpha</b>（见「batch-3 四来源」卡）：
按 A 学术/B 研报/C 赛事/D Kaggle 测 15 因子，粗筛 8 ★、四来源各≥1。<b>正式关4 翻转排名</b>：唯一低换手真分散者净股权融资（A，CW26 幸存者）粗筛 Δ+0.21→正式 <b>{g4a3f.loc['动量+净股权融资','Δ净夏普']:.2f}</b>（稀释）；高换手者被成本杀（已实现偏度 {_g3('已实现偏度','Δ净夏普')}、WQ alpha12 {_g3('WQ公式alpha12','Δ净夏普')}）。
<b>表面最大赢家＝低波动族</b>（B 低波动 Δ{g4a3f.loc['动量+低波动','Δ净夏普']:+.2f}、D 范围波动 {g4a3f.loc['动量+范围波动','Δ净夏普']:+.2f}、A {_srcA_lv_str}），<b>但 beta 核验证明是协方差/beta 渠道假象</b>：未缩放净 LS 市场 beta {bv.loc['动量+低波动','未缩放LS_beta']:.2f}~{bv.loc['动量+特质波动','未缩放LS_beta']:.2f}（结构性做空市场），对冲=做多市场收割溢价，<b>Δ 的 {bv.loc['动量+特质波动','对冲渠道占比']*100:.0f}~{bv.loc['动量+范围波动','对冲渠道占比']*100:.0f}% 来自对冲交互</b>，{_lvzh}者彼此相关 {_lvlo:.2f}–{_lvhi:.2f}＝同一个 BAB 押注。
<b>meta 判定：A 能挖统计异象不能挖可投资增量；B/D「大胜」＝同一低波动 beta 押注；C 无一可投资。唯一稳健 alpha 仍是动量，唯一真独立分散腿仍是隔夜反转小盘。batch-3 不改变核心推荐。</b>
低波动 tilt 可把对冲核心净夏普 {g4a3f.loc['动量','净_sharpe']:.2f}→{g4a3f.loc['动量+低波动','净_sharpe']:.2f}，但须标注为风险溢价/beta 押注（非新 alpha）、容量受限，<b>是否采纳须先做稳健性检验再由负责人拍板</b>。<br>
<b>⑦ batch-4 四来源 + 自有构造（17 因子）+ 轻量 gplearn：D 动量族精炼在预登记 C1 复合层面有效（日内动量关1落★），属核心增强非新独立 alpha；GP 零 survivor</b>（见「batch-4 四来源+自有」卡）：
按 A 学术/B 研报/C 赛事/<b>D 自有构造</b>测 17 因子（11 复用 + 6 自有），粗筛 4 ★。<b>正式关4</b>：B 研报反转对（量价背离/换手拆分反转）统计强显著但被成本+冗余杀（Δ{g4a4f.loc['动量+量价背离','Δ净夏普']:+.2f}/{g4a4f.loc['动量+换手拆分反转','Δ净夏普']:+.2f}）；C 赛事 3 个先验方向全错；A 学术弱。
<b>D 自有构造（修复后分化）</b>：安静动量正式 Δ{_g4('安静动量','Δ净夏普')}（→{_g4('安静动量','净_sharpe','.2f')}，近零、靠对冲、MDD 更浅 {g4a4f.loc['动量+安静动量','净_mdd']*100:.1f}%）；日内动量单因子关1 下修（NW-t<3 <b>落★</b>），本轮 gate4 未含其复合，但<b>预登记 C1 复合（mom+intra）核心净夏普 {_c0_sr:.2f}→{_c1_sr:.2f}（Δ{_c1_d:+.2f}）＝族内精炼在复合层面有效</b>。
<b>beta 核验</b>：安静动量对冲渠道占比 {_bv4g('安静动量','对冲渠道占比')}（>100%＝近零增益全靠对冲腿交互、信号本身无稳健增量；batch-3 低波族 {bv.loc['动量+低波动','对冲渠道占比']*100:.0f}–{bv.loc['动量+范围波动','对冲渠道占比']*100:.0f}%）；日内动量落★无 gate4 分解（C1 复合未单独归因，不沿用旧「健康」宣称）。与动量相关 {_mc('安静动量'):.2f}/{_mc('日内动量'):.2f}＝<b>族内精炼非独立分散腿</b>。
<b>轻量 gplearn 符号回归</b>：{int(gpm['N_trials'])} 次试验、√(2lnN) 关 {float(gpm['hurdle']):.2f} + DSR，宽松筛 {int(gpm['n_fold_survivors'])} 个（实为同一低波族复合的重复副本）→ <b>严格关 {int(gpm['n_strict_survivors'])} 个</b>（符合 GKX2020 OOS R² 天花板，诚实记录非失败）。
<b>核心仍是方向A；是否采纳 intra_mom/quiet_mom 动量增强属方向性决策，须负责人拍板。</b><br>
<b>⑧ batch-5 多因子旗舰策略落地 + PEAD/SUE 新腿检验（滑点新默认单边10bp）</b>（见「多因子旗舰策略」「PEAD/SUE 新腿」卡）：
旗舰＝C1动量+日内 核心（信号级复合→target-vol→对冲）+ <b>20% 隔夜小盘腿</b>（资本级混合），@10bp 净夏普 <b>{mff['净夏普']:.3f}</b>、
Δvs方向A <b>{mff['Δvs纯动量核心']:+.3f}</b>（核心vs腿相关 {mfc6.loc[('C1动量+日内','10bp默认')]:+.2f}＝负相关分散），@15bp 参照仍稳健＝<b>batch-5 最佳交付</b>（batch-6 新领先候选见⑨；容量受限，采纳须负责人拍板）。
<b>滑点新默认</b>：2026-11-16 起单边 10bp（整体当滑点），历史各批@15bp 保留参照，敏感性并列 0/10/15bp。
PEAD/SUE 为<b>真实异象</b>（NW-t {pgate.loc['盈余惊喜SUE','NW-t']:.2f}、小盘带更强、方向正确），但正式关4 稀释核心、独立小盘 SUE 腿资本混合无增益 → <b>不产出新独立可投腿</b>（独立≠可投）。<br>
<b>⑨ batch-6 优化专题（负责人四项指令：近年窗口重估 / 两层权重优化 / 小盘配比 / 回访被拒因子）</b>（见「batch-6 近年窗口重估」「batch-6 权重优化」「batch-6 回访拼腿」三卡）：
近年窗口重估 <b>{nflag6} 个因子「近年改善」★</b>（低波族/动量族/净发行近年最强），但 <b>IPCA 诚实 K* 的 DSR 15y 失败</b>（p {d15h['DSR_p']:.3f}）、测试 R² 仍全负 → 不是阿尔法引擎；AP-tree 近年 SDF 修复后低于简单基线，候选撤销（毛、短窗）。
两层权重优化：信号层 <b>A4 逆波动是唯一诚实动态增强</b>（{fos6.loc['A4信号逆波动36月','净_sharpe']:.3f} vs 固定0.5 {fos6.loc['A1静态 wm=0.5','净_sharpe']:.3f}）；资本层动态 OOS vs 固定 20% <b>互有胜负（{int((foc6['OOSΔvs固定20'].dropna()>0).sum())}胜{int((foc6['OOSΔvs固定20'].dropna()<=0).sum())}负，Δ{_rng(foc6['OOSΔvs固定20'].dropna(), '+.2f')}；B2/B3 小正不抵 B4 大负）</b>→ 保留固定先验（DeMiguel 2009 估计误差文献佐证）；小盘 30% 全样本略高（描述性）。
回访头条＝<b>wq_alpha40 walk-forward 符号学习</b>（训练窗 IC {frm6['wq40训练窗IC均值']:+.4f} → 学到 +1，先验 −1 错；仅 2 试验、事前规定规则）→ 2010+ 同窗 wx=0.2 拼腿净夏普 <b>{mix6['净_sharpe']:.3f}</b>
（Δvs同窗base {mix6['Δvs基线']:+.3f} / Δvs旗舰同窗 {mix6['净_sharpe']-fsw6['净_sharpe']:+.3f}，MDD {mix6['净_mdd']*100:.1f}%）＝<b>新领先候选</b>（有效资本 A4核心56% + 隔夜小盘24% + wq40学习定向20%；wx 网格描述性，采纳须负责人⑩拍板 + 纸面交易）。<br>
<b>⑩ batch-7 SOTA 并入检验 + 负责人 2026-11-18 晨决策</b>（见「batch-7 SOTA 并入」卡）：
<b>⑩-a 采纳 A4 逆波动核心</b>（负责人「确实最好就采用」——条件式预批准，已验证最佳诚实改进）；保留稍差备选（固定0.5/0.5、A2滚动择优36月）；<b>纸面交易豁免</b>（「纸面交易这些不用管」）。
近年强因子并入 SOTA（{int(sam7['SOTA月数'])} 月同窗基线 {sam7['sanity_SOTA']:.3f}）：资本层最佳 <b>{sam7s['资本层最佳Δ方案']}</b>（Δ{sam7['资本层最佳Δ']:+.3f}）；信号层最佳 <b>{sam7s['信号层最佳Δ方案']}</b>（Δ{sam7['信号层最佳Δ']:+.3f}）——新并入候选须负责人确认，⑩-b/c/d 仍待拍板。<br>
<b>⑪ batch-8 组合优化二轮 + 策略选项族（负责人「主策略保留若干选项 + 小盘30%有增强就用 + 多因子并入 + 找alpha」）</b>（见「batch-8 选项族」卡）：
小盘 30% 条件采纳：A4 Δ{som8['A4_30vs20Δ']:+.3f}→<b>{'采纳30%' if som8s['A4_30pct采纳']=='是' else '维持'}</b>、B2 Δ{som8['B2_30vs20Δ']:+.3f}→<b>{'采纳30%' if som8s['B2_30pct采纳']=='是' else '维持'}</b>（预批准自动落地）；
多因子核心 D1–D5 + FIP 条件动量 + V1 新构造，信号层最佳 <b>{ssm8s['最佳方案']}</b>（Δ{ssm8['最佳Δ']:+.3f}）；<b>选项族 O1–O6 并列交付</b>，O1 稳健已采纳，其余待拍板。<br>
<b>⑫ batch-9 日频调仓实验（近10/15年，含IPCA/AP-tree同窗对比）</b>（见「batch-9 日频实验」卡）：
日频最佳 <b>{_db9}</b>（2016+ {drs9.loc[_db9, '净夏普2016+']:.3f}）vs 月频O2 {drs9.loc['月频O2(B2/24/20)', '净夏普2016+']:.3f}；
快信号被逐日换手成本杀、慢信号同源增量有限、drift回锚无免费午餐 → <b>月频仍成本最优</b>；数值自审T1–T8全过才跑（子智能体credit限额替代记录）。<br>
<b>⑬ batch-10 滑点假设检验（FIM 冲击×参与率模型 vs 平价10bp）</b>（见「batch-10 成本模型」卡）：
Frazzini-Israel-Moskowitz(2018) 大盘冲击10.25bp/小盘21bp × Kissell参与率平方根 + 开盘溢价2bp。
$1M 单腿 FIM 有效成本：小盘 {_legcv.loc['小盘腿','FIM有效单边成本bp']:.1f}bp / wq40 {_legcv.loc['wq40腿','FIM有效单边成本bp']:.1f}bp /
A4核心 {_o1cv['FIM有效单边成本bp']:.1f}bp（默认10bp 偏乐观；低流动性名字主导凸成本）。
O1 {_o1cv['FIM净夏普']:.3f} / O2 {_o2cv['FIM净夏普']:.3f} 仍成立；小盘 $1M 网格最优 {_wsbest1['小盘权重']:.0%}，$10M+ 降 10%。
成本已按真实收益月索引重新对齐，本卡数字覆盖旧版。<br>
<b>⑭ 方案二/三（执行容量工程 + regime 条件化，FIM 口径）</b>（见「方案二 执行容量」「方案三 regime」卡）：
单腿口径执行变体最优＝{_ecbest14}（{_ec14s.loc[_ecbest14,'FIM净夏普']:.3f}）；
R1/R2 regime 切换不采纳，条件 beta 仅保留备选；方案一 WRDS 数据清单见 results/wrds_data_plan.md。{_ipca15}</div>
<p class="note"><b>IPCA 组合优化（L=8 旧口径）</b>：低秩条件协方差仅 2015 略胜 PCA/FF3（毛夏普 {g15.loc['IPCA_mu+IPCA_cov','sharpe']:.2f} vs
{g15.loc['IPCA_mu+PCA_cov','sharpe']:.2f} / {g15.loc['IPCA_mu+FF3_cov','sharpe']:.2f}），2010 翻车（{g10.loc['IPCA_mu+IPCA_cov','sharpe']:.2f}）→ <b>不稳健</b>。
μ=β'λ 换手高、成本后被吞噬；无约束 OLS 期望反而更稳。<b>在 L=8/K=4 旧口径下所有优化组合都跑不赢市值权</b>
（{g15.loc['市值权','sharpe']:.2f} / {g10.loc['市值权','sharpe']:.2f}）<b>和动量多空</b>（{g15.loc['动量多空','sharpe']:.2f} / {g10.loc['动量多空','sharpe']:.2f}）——
<b>此判定在 L=18+验证选 K 后被部分翻案（见②与方向C 卡）</b>，旧口径「无优越性」是 L=8/K=4 的条件结论，不是普适结论。
优化唯一确定好处是<b>压回撤</b>（−6~−18% vs 基线 −24~−37%），但这是均值-方差优化的共性，<b>不是 IPCA 独有</b>。</p>
<p class="note"><b>AP-tree（判定不变）</b>：2015 夏普 {a15.loc['AP-tree_SDF','sharpe']:.2f} 被单排序切线
（{a15.loc['单排序切线','sharpe']:.2f}）和等权单排序（{a15.loc['等权(单排序)','sharpe']:.2f}）全面压制；
2010 夏普 {a10.loc['AP-tree_SDF','sharpe']:.2f} 与单排序切线（{a10.loc['单排序切线','sharpe']:.2f}）打平、仍输等权单排序（{a10.loc['等权(单排序)','sharpe']:.2f}）。
唯一亮点是低回撤（−6%），但等权单排序用更高夏普达到同样低回撤。2010 val 夏普为负——分裂过拟合 + 多重检验（须 deflated Sharpe）。</p>
<p class="note"><b>方向B 扩展基本面 + 行业中性（照妖镜）</b>：L=8→18 新增 10 个 Compustat 特征。行业中性后
ep/cfo_at/gp/lev/ato/mom 的 NW-t <b>上升</b>（真个股阿尔法），而 roe/roa/issuance/pm <b>塌缩</b>（原来是行业押注，Moskowitz-Grinblatt 1999）；
rd_at/accr_bs 不过关（rd_at 零填缺失 R&D 有偏，Koh-Reeb 2015）。详见方向B 卡。</p>
<p class="note"><b>对策略的启示</b>：与其堆复杂模型，不如（a）守住唯一稳健阿尔法＝动量，（b）用波动缩放/崩溃管理治其
−74% 回撤，（c）用均值-方差优化压回撤但别指望跑赢市值权/动量多空，（d）成本与换手是第一约束，
（e）<b>别用弱基本面稀释动量</b>（关4）。纯动量净夏普 {pure['净_sharpe']:.2f}（MDD {pure['净_mdd']*100:.1f}%）经 target-vol+对冲升到 {full['净_sharpe']:.2f}，
这是四道关里唯一干净通关的可交易策略。</p>
<p class="note"><b>本次新增 alpha 筛选见下方各卡</b>：新 alpha 筛选（10 候选单因子粗筛）→ 正式关4（真实组合重测，推翻 naive）→
隔夜反转专项验证（7 组稳健性）→ batch-2（季频字段 + 季节性动量期限修正 + SUE 季末调仓）→ 小盘分散腿（隔夜反转容量约束落地）→
batch-3 四来源（15 因子大筛 + 正式关4 + beta 渠道核验：哪个来源真能挖 alpha）→
<b>batch-4 四来源 + 自有构造（17 因子 + 正式关4 + beta 核验 + B4/FIP + 轻量 gplearn 符号回归试点：学习构造因子的方法）</b>→
<b>batch-5 多因子旗舰策略落地（核心复合+target-vol+对冲+20%隔夜小盘腿，新默认10bp）+ PEAD/SUE 新腿四关检验 + 滑点敏感性</b>→
<b>batch-6 优化专题（近年窗口重估 + IPCA/AP-tree 近10/15年 + DSR + 两层权重优化 + 小盘配比上扫 + 回访拼腿 wq40 符号学习：新领先候选）</b>→
<b>batch-7 SOTA 并入检验（负责人晨决策：⑩-a 采纳 A4 逆波动核心 + 保留备选 + 纸面交易豁免；近年强因子资本层拼腿 + 信号层三信号逆波动扩核心）</b>→
<b>batch-8 组合优化二轮（策略选项族 O1–O6 + 小盘30%条件采纳 + 多因子 ERC 核心 + FIP 条件动量 + V1 新构造 alpha 搜寻）</b>。</p>
"""
    return card("核心结论", "mix", "IPCA / AP-tree 是否优越？+ 可交易组合（十五层结论）", body)


def ipca_oos_card():
    body = f"""
<p class="note">把 8 个有价值特征（规模/动量/反转/账面市值/毛利率/资产增长/应计/杠杆）喂给 IPCA，
训练窗拟合 Γ、因子风险价格 λ、协方差；测试窗逐月做切线优化（gross=1），与「常规」无约束 OLS 期望 +
PCA/FF3 协方差对比。<b>判优越性看 OOS 夏普/回撤/净收益，不看样本内 R²。</b></p>
{intuition("<b>几何直觉（IPCA 到底强在哪）</b>：IPCA 假设每只股票的贝塔由特征线性生成 "
           + F_IPCA +
           "于是期望收益 " + F_MU +
           "关键：μ 对特征 z <b>线性</b>，系数 b=Γλ 被限制在 Γ 的 K 维列空间里（<b>秩受限</b>）。"
           "小实例：8 个特征、K=4 因子 → 常规 OLS 每月自由估 8 个系数；IPCA 把它们绑到 4 个因子风险价格上，"
           "b 只有 4 个自由度——好比把一支乱箭<b>投影</b>到一个 4 维子空间：结构若真则更稳、更少过拟合，"
           "结构若假则有偏。所以 IPCA 的卖点是<b>低秩条件风险载荷</b>，不是更准的期望收益。"
           "协方差 Σ=B·cov(f)·B'+D（几个共同冲击 + 特质对角），比噪声满样本协方差更好求逆：")}
{F_TANGENCY}
<p class="note"><b>但 CESifo(2020) 批评</b>：IPCA 因子由特征本身构造，「零 alpha=风险」部分是循环论证，
不能干净区分风险 vs 错误定价（Fama 联合假设的现代表述）。故只能以 OOS 论英雄。</p>
"""
    for sp in SPLITS:
        tag = sp.replace("-", "")
        body += f"<h3>split={sp} · 毛收益</h3>" + table(RESULTS / f"ipca_portfolio_stats_{tag}.csv")
        body += f"<h3>split={sp} · 含成本（净=毛−2·10bp·换手，统一口径to=双腿和）</h3>" + table(RESULTS / f"ipca_portfolio_netstats_{tag}.csv")
        body += img(RESULTS / f"ipca_portfolio_oos_{tag}.png")
    body += ('<p class="note">读图：优化组合（IPCA/OLS 期望 × IPCA/PCA/FF3 协方差）回撤明显小于等权/市值权/动量多空，'
             '但累计净值跑不赢市值权与动量多空。IPCA 期望+IPCA 协方差在 2015 尚可、2010 净为负 → 协方差渠道优势不稳健。'
             'Γ 载荷：F1≈动量/反转、F2≈反转/动量、F3≈杠杆/账面市值/规模、F4≈规模（符号/旋转不识别）。</p>')
    return card("IPCA 组合优化", "info", "IPCA vs 常规（OOS，top3000，两切分）", body)


def aptree_card():
    body = f"""
<p class="note">Bryzgalova-Pelger-Zhu(2025 JF)。不再单特征排序，而是生长<b>条件排序树</b>：
每次分裂选「使节点组合切线夏普² 增益最大」的特征+中位数切点，递归到 depth=3；再用<b>弹性网均值-方差剪枝</b>
给全部节点（中间+叶）配权，均值收缩 + 深度归一 + 权重去均值。树仅在 train_fit 生长，test 应用相对秩规则（无前视）。</p>
{intuition("<b>几何直觉（AP-tree 在搜什么）</b>：单排序把股票按一个特征切两半；AP-tree 做<b>条件</b>切分"
           "（如「高毛利率 且 低杠杆 且 …」），在特征空间里递归 partition，寻找一组节点组合，使其张成的切线组合夏普最高。"
           "分裂目标就是切线夏普²：" + F_SR2 +
           "剪枝解一个带 L1/L2 的均值-方差：" + F_PRUNE +
           "<b>陷阱</b>：贪心搜了很多 (特征,切点) 组合＝多重检验，样本内夏普必然虚高；2010 切分 val 夏普为负正是过拟合信号。"
           "须用 deflated Sharpe / PBO（Bailey-López de Prado 2014）折扣，且只能以 OOS 论英雄。")}
"""
    for sp in SPLITS:
        tag = sp.replace("-", "")
        body += f"<h3>split={sp}</h3>" + table(RESULTS / f"aptree_stats_{tag}.csv")
        body += img(RESULTS / f"aptree_oos_{tag}.png")
    body += ('<p class="note">读图：AP-tree SDF 回撤最低（−6%），但累计净值被简单单排序切线/等权单排序压制。'
             '条件排序增加了复杂度却没换来 OOS 收益——简单等权单排序用更高夏普达到同样低回撤。'
             '简化偏离论文：binary median 切点（非全分位网格）、depth=3、等权节点。</p>')
    return card("AP-tree", "info", "AP-tree vs 常规排序（OOS，top3000，两切分）", body)


def fundamentals_card():
    return card("基本面基线", "mix", "基本面/规模因子 常规单因子检验（未用 IPCA）",
        table(RESULTS / "fundamentals_summary.csv") + img(RESULTS / "fundamentals_ls.png") +
        '<p class="note"><b>只有规模与动量过 |NW-t|≥3</b>（Harvey-Liu-Zhu 2016）。但规模市值中性 IC≈0.001 → '
        '纯大盘倾斜，不是阿尔法；动量中性 IC 仍 0.026（真阿尔法）。毛利率/杠杆 NW-t≈2.7–2.9（边缘）；'
        '账面市值比 2008 后 IC 塌缩（价值后 2007 失效，Hou-Xue-Zhang 2020）；资产增长/应计≈0；'
        '短期反转 NW-t−2.06 但换手 0.86 → 净负。这 8 个特征即 §IPCA/AP-tree 的输入。</p>')


def kselect_card():
    m15 = pd.read_csv(RESULTS / "ipca_kselect_meta_20150101.csv", index_col=0)["choice"]
    m10 = pd.read_csv(RESULTS / "ipca_kselect_meta_20100101.csv", index_col=0)["choice"]
    body = f"""
<p class="note">早先 IPCA 硬编码 <b>K=4</b> 从未调过。本卡用<b>训练/验证/测试</b>三分，在 K=1..8 网格上
（K=8 因 Γ 方阵奇异失败，有效 1..7）<b>只在验证集选 K</b>（净夏普 + 样本外预测 R²），再在预留测试集诚实评估选中的 K*——在测试集上选 K＝数据窥探。
网格搜索本身是多重检验，须 deflated Sharpe（Bailey-López de Prado 2014）。</p>
{intuition("<b>为什么 K 不能随便定（秩受限的几何）</b>：IPCA 期望 μ=z'b，b=Γλ 被限制在 Γ 的 K 维列空间："
           + F_KRANK +
           "K 越小→b 自由度越少→结构若真则更稳、若假则有偏；K=L=8→Γ 方阵→b 无约束→退化成 OLS。"
           "所以 K 是<b>偏差-方差权衡</b>的旋钮，不是理论定值（KPS 2019 发表版用 5 因子、工作论文版用 4）。"
           "样本外【预测】R² 用 ŷ=ZΓ·λ_train（训练期风险价格，真 OOS）；另列 total R²"
           "（测试月实现因子重估的横截面拟合度，KPS total 口径，非预测力）。两者身份分报，"
           "K*_R² 只用 pred（审计 P0-5 修复；交叉校验用独立 lstsq，包 predictOOS 对所有 K 有 np.diag bug）："
           + F_OOSR2)}
<p class="note"><b>切分</b>：2015 切分 train {int(m15['train_months'])} 月 / val {int(m15['val_months'])} / test {int(m15['test_months'])}；
2010 切分 train {int(m10['train_months'])} / val {int(m10['val_months'])} / test {int(m10['test_months'])}。
验证集选出的 K*：2015 净夏普→<b>K={int(m15['Kstar_valsharpe'])}</b>、R²→K={int(m15['Kstar_valr2'])}；
2010 两者均→<b>K={int(m10['Kstar_valsharpe'])}</b>。<b>K* 跨切分不稳定（{int(m15['Kstar_valsharpe'])} vs {int(m10['Kstar_valsharpe'])}），K=4 并非最优。</b></p>
"""
    grids = {}
    for sp in SPLITS:
        tag = sp.replace("-", "")
        body += f"<h3>split={sp} · K 网格（验证选 K，测试诚实评估）</h3>"
        grid = pd.read_csv(RESULTS / f"ipca_kselect_grid_{tag}.csv", index_col=0)
        grids[sp] = grid
        body += table_df(grid[["val_netsharpe", "val_pred_r2", "val_total_r2",
                               "test_netsharpe", "test_pred_r2"]])
        body += f"<h3>split={sp} · 选中 K* vs 基线（测试窗，含成本）</h3>"
        body += table(RESULTS / f"ipca_kselect_choice_{tag}.csv")
        body += img(RESULTS / f"ipca_kselect_{tag}.png")
    _kplo = min(float(g["test_pred_r2"].min()) for g in grids.values())
    _kphi = max(float(g["test_pred_r2"].max()) for g in grids.values())
    _gk10 = grids["2010-01-01"]
    _ck15 = pd.read_csv(RESULTS / "ipca_kselect_choice_20150101.csv", index_col=0)
    _ck10 = pd.read_csv(RESULTS / "ipca_kselect_choice_20100101.csv", index_col=0)
    body += (f'<div class="verdict"><b>诚实结论：K 选择确认（而非推翻）IPCA 无优越性。</b>'
             f'① 所有 K 的<b>样本外预测 R² 均为负</b>（{_kplo:.2f}~{_kphi:.2f}）→ IPCA 的 μ 不能样本外预测收益；'
             f'② <b>验证/测试纪律是关键</b>：2010 切分 K=1 测试净夏普最高（{_gk10.loc[1,"test_netsharpe"]:.2f}）但验证最差（{_gk10.loc[1,"val_netsharpe"]:.2f}）'
             f'＝典型测试陷阱，按验证选 K 正好避开它；③ 即便最优 K* 也<b>跑不赢市值权/动量多空</b>基线；'
             f'④ IPCA 家族里 <b>OLS期望+IPCA协方差</b>最好（2015 净 {_ck15.loc["OLS期望+IPCA协方差","净_sharpe"]:.2f} / 2010 净 {_ck10.loc["OLS期望+IPCA协方差","净_sharpe"]:.2f}）→ '
             f'<b>IPCA 协方差有用、秩受限的 μ 没用</b>。K=8 数值失败（Γ 方阵奇异），OLS μ 代表无约束端点。</div>')
    return card("IPCA 因子数 K", "info", "IPCA 因子数 K 选择（训练/验证/测试，两切分）", body)


def targetvol_card():
    stats = pd.read_csv(RESULTS / "momentum_targetvol_stats_u3000.csv", index_col=0)
    meta = pd.read_csv(RESULTS / "momentum_targetvol_meta_u3000.csv", index_col=0)["meta"]
    uns = stats.loc["未缩放"]
    best = stats.loc["目标12%_帽1.5"]
    body = f"""
<p class="note">动量多空是唯一稳健阿尔法，但承受 <b>−74% 崩溃</b>（2009）。本卡用 Barroso-Santa-Clara(2015)
<b>目标波动缩放</b>治崩溃：按过去 {int(meta['window'])} 个交易日已实现波动动态调杠杆，波动飙升→自动减仓。
严格只用 ≤t 的过去日收益（无前视）。日频等权再平衡复利，{int(meta['n_monthly'])} 月（2001-01..2025-11）。</p>
{intuition("<b>几何直觉（为什么波动缩放能治崩溃）</b>：动量崩溃生于「恐慌态」——市场大跌后的高波动期"
           "（Daniel-Moskowitz 2016）。崩溃<b>前</b>已实现波动往往先飙升，于是缩放公式在崩溃前就把杠杆降下来："
           + F_TVOL +
           "缩放后的多空收益流：" + F_SCALED +
           "好比开车遇暴雨（高波动）自动减速——不是预测暴雨，而是<b>对已发生的波动做反应</b>，故可实时实现、无前视。")}
<h3>未缩放 vs 目标波动（含成本，净=毛−2·10bp·to，to=双腿和）</h3>
{table_df(stats[["平均杠杆", "换手", "净_ann", "净_sharpe", "净_mdd", "净_calmar", "净_skew", "净_cvar95"]])}
{img(RESULTS / "momentum_targetvol_u3000.png")}
<div class="verdict"><b>关键正面结果：target-vol 把动量从「不可投」变「可上组合」。</b>
未缩放净夏普 <b>{uns['净_sharpe']:.3f}</b> / MDD <b>{uns['净_mdd']*100:.1f}%</b> / 偏度 {uns['净_skew']:.2f}
→ 目标12%帽1.5 净夏普 <b>{best['净_sharpe']:.3f}</b> / MDD <b>{best['净_mdd']*100:.1f}%</b> / 偏度 <b>+{best['净_skew']:.2f}</b>。
2009 崩溃窗（2008-09..2009-12）累计 −64.1%→−30.6%；最差月 2009-03 −30.5%→−11.6%（当月杠杆 0.38）。
机制：最差月前已实现波动 31.7% vs 全样本中位 16.2%（波动飙升→自动减仓）。
方向/幅度复刻 BSC（文献夏普 0.53→0.97、MDD −88.41%→−49.37%）；本数据幅度较小因池/样本/成本/频率不同。
15%帽2.0 净夏普略高（0.79）但 MDD 更深（−46.7%）→ 12%帽1.5 是更平衡的选择。Moreira-Muir(2017) 一般化佐证。</div>
<p class="note">交叉校验：本脚本日频等权再平衡复利 vs factor_eval.ls_series 月内买入持有，相关 0.9804、
平均|差| 0.78bp（口径差异非 bug）；未缩放夏普 {stats.loc['未缩放','sharpe']:.3f}/MDD {stats.loc['未缩放','mdd']*100:.1f}%（修复后口径；旧锚 0.56/−74% 作废）。</p>
"""
    return card("动量崩溃管理", "good", f"动量多空 + 目标波动缩放（治 {stats.loc['未缩放','净_mdd']*100:.0f}% 崩溃）", body)


def momentum_portfolio_card():
    stats = pd.read_csv(RESULTS / "portfolio_momentum_stats.csv", index_col=0)
    pure = stats.loc["动量多空"]
    tv = stats.loc["动量+目标波动"]
    hd = stats.loc["动量+对冲"]
    full = stats.loc["动量+目标波动+对冲"]
    mkt = stats.loc["市场基准"]
    body = f"""
<p class="note">把 §8 验证过的 <b>target-vol</b>（σ_target=12%、cap=1.5）与 §7 的<b>合成股指对冲</b>叠加到动量多空上，
对比 5 个策略（含市场基准）。日频等权再平衡复利，含成本（净=毛−2·10bp·换手，统一口径to=双腿和），无前视
（对冲 beta 滚动仅用过去月、target-vol 仅用 ≤t 过去日收益）。这是 AGENT.md §9 四道关里<b>唯一干净通关</b>的可交易策略。</p>
{intuition("<b>分解直觉（三层叠加各治什么）</b>：动量是唯一稳健阿尔法，但裸多空有 −74% 崩溃。"
           "<b>第一层 target-vol</b>（Barroso-Santa-Clara 2015）按已实现波动动态调杠杆，波动飙升→自动减仓，治崩溃："
           + F_TVOL +
           "<b>第二层合成股指对冲</b>剥离市场 beta：hedged_t = LS_t − beta_&#123;t−1&#125;·mktrf_t，beta 滚动仅用过去月。"
           "动量空腿是高贝塔输家→组合市场 beta≈−0.41，故「贝塔中性化」实为<b>做多股指期货</b>（代理，非真实衍生品）。"
           "两层正交：一个治<b>特质</b>崩溃（波动缩放），一个剥<b>系统</b>风险（对冲），叠加不冲突。")}
<h3>5 策略对比（含成本，净=毛−2·10bp·to，to=双腿和）</h3>
{table_df(stats[["turnover", "平均杠杆", "sharpe", "mdd", "净_ann", "净_sharpe", "净_mdd", "净_calmar", "净_skew"]])}
{img(RESULTS / "portfolio_momentum.png")}
<div class="verdict"><b>关键正面结果：全组合（动量+目标波动+对冲）净夏普 {full['净_sharpe']:.2f}、
MDD {full['净_mdd']*100:.1f}%、卡玛 {full['净_calmar']:.2f}</b>，全面优于市场基准（净夏普 {mkt['净_sharpe']:.2f}、MDD {mkt['净_mdd']*100:.1f}%）。
分解贡献：纯动量净 {pure['净_sharpe']:.2f}（MDD {pure['净_mdd']*100:.1f}%）→ +目标波动 {tv['净_sharpe']:.2f}（治崩溃，MDD {tv['净_mdd']*100:.1f}%）
→ +对冲 {hd['净_sharpe']:.2f}（剥离 beta≈−0.41）→ 全组合 {full['净_sharpe']:.2f}。2009 崩溃窗累计约 −64%→−26%。
<b>交叉验证</b>：本表纯动量净夏普 {pure['净_sharpe']:.3f} 与多因子合成卡独立实现的纯动量基线<b>逐位相等</b>（相关 1.000、最大差 0.0）＝口径正确。</div>
"""
    return card("方向A · 可交易组合", "good", "动量 + 目标波动缩放 + 合成股指对冲（关键正面结果）", body)


def fundamentals_ext_card():
    summ = pd.read_csv(RESULTS / "fundamentals_ext_summary.csv", index_col=0)
    ind = pd.read_csv(RESULTS / "fundamentals_ext_indneutral.csv", index_col=0)
    cmp = pd.DataFrame({"IC_t_NW": summ["IC_t_NW"], "IC_indneu_NW": ind["IC_indneu_NW"],
                        "net_sharpe": summ["net_sharpe"]})
    body = f"""
<p class="note">特征面板 L=8→<b>18</b>，新增 10 个 Compustat 特征：ep=ib/ME（Basu 1977；Fama-French 1992）、
roe/roa（Novy-Marx 2013；Asness-Frazzini-Pedersen 2019 QMJ）、cfo_at=oancf/at（Sloan 1996；Richardson 2005）、
ato/pm/capx_at（Hou-Xue-Zhang 2015）、issuance（Pontiff-Woodgate 2008）、accr_bs（Sloan 1996）、rd_at（Koh-Reeb 2015）。
行业=crsp_secinfo siccd//100（2 位 SIC，76 行业），逐月截面去均值（无前视）。</p>
{intuition("<b>几何直觉（行业中性为什么是照妖镜）</b>：一个因子原始显著，可能只是<b>行业押注</b>"
           "（如某几年集中做多科技/做空能源），不是选股能力。行业中性把每个特征减去<b>同行业同月</b>的均值："
           + F_INDNEU +
           "剥离行业后若 NW-t <b>上升</b>→真个股阿尔法；若<b>塌缩</b>→原来只是行业暴露（Moskowitz-Grinblatt 1999 "
           "发现行业动量解释个股动量，同理用于基本面）。这是区分「选股」与「择行业」的诚实检验。")}
<h3>18 因子单因子检验（含成本，NW-t=Newey-West(6)）</h3>
{table_df(summ[["IC", "IC_t_NW", "IC_neu", "LS_sharpe", "net_sharpe", "turnover", "coverage"]])}
<h3>行业中性前后 NW-t 对比（照妖镜：上升=真阿尔法，塌缩=行业押注）</h3>
{table_df(cmp)}
{img(RESULTS / "fundamentals_ext_ls.png")}
<div class="verdict"><b>行业中性是诚实照妖镜：</b>
<b>真个股阿尔法（中性后 NW-t 上升）</b>：ep {ind.loc['ep','IC_t_NW']:.2f}→<b>{ind.loc['ep','IC_indneu_NW']:.2f}</b>、cfo_at {ind.loc['cfo_at','IC_t_NW']:.2f}→<b>{ind.loc['cfo_at','IC_indneu_NW']:.2f}</b>、gp {ind.loc['gp','IC_t_NW']:.2f}→<b>{ind.loc['gp','IC_indneu_NW']:.2f}</b>、
lev {ind.loc['lev','IC_t_NW']:.2f}→<b>{ind.loc['lev','IC_indneu_NW']:.2f}</b>、ato {ind.loc['ato','IC_t_NW']:.2f}→<b>{ind.loc['ato','IC_indneu_NW']:.2f}</b>、mom {ind.loc['mom','IC_t_NW']:.2f}→<b>{ind.loc['mom','IC_indneu_NW']:.2f}</b>——剥离行业后更强。
<b>行业押注（中性后塌缩）</b>：roe {ind.loc['roe','IC_t_NW']:.2f}→<b>{ind.loc['roe','IC_indneu_NW']:.2f}</b>、roa {ind.loc['roa','IC_t_NW']:.2f}→<b>{ind.loc['roa','IC_indneu_NW']:.2f}</b>、issuance {ind.loc['issuance','IC_t_NW']:.2f}→<b>{ind.loc['issuance','IC_indneu_NW']:.2f}</b>、pm {ind.loc['pm','IC_t_NW']:.2f}→<b>{ind.loc['pm','IC_indneu_NW']:.2f}</b>——原来 largely 是行业暴露。
<b>不过关</b>：rd_at（零填缺失 R&D 系统性低估研发密集度，Koh-Reeb 2015 建议市值分母+不零填）、accr_bs、capx_at。
<b>净夏普排序</b>：gp {summ.loc['gp','net_sharpe']:.2f} ≈ ato {summ.loc['ato','net_sharpe']:.2f} > cfo_at {summ.loc['cfo_at','net_sharpe']:.2f} > lev {summ.loc['lev','net_sharpe']:.2f} > ep {summ.loc['ep','net_sharpe']:.2f}；roe/roa 净≈0（显著≠可投资，再次印证）。
ep/cfo_at 即多因子合成卡的候选成分。</div>
"""
    return card("方向B · 扩展基本面", "mix", "扩展基本面因子库（L=8→18）+ 行业中性（照妖镜）", body)


def ipca_full_card():
    pm15 = pd.read_csv(RESULTS / "ipca_full_meta_20150101.csv", index_col=0)["choice"]
    pm10 = pd.read_csv(RESULTS / "ipca_full_meta_20100101.csv", index_col=0)["choice"]
    pc15 = pd.read_csv(RESULTS / "ipca_full_choice_20150101.csv", index_col=0)
    pc10 = pd.read_csv(RESULTS / "ipca_full_choice_20100101.csv", index_col=0)
    _g15c = pd.read_csv(RESULTS / "ipca_full_grid_20150101.csv", index_col=0)
    _g10c = pd.read_csv(RESULTS / "ipca_full_grid_20100101.csv", index_col=0)
    _cplo = min(float(_g15c["test_pred_r2"].min()), float(_g10c["test_pred_r2"].min()))
    _cphi = max(float(_g15c["test_pred_r2"].max()), float(_g10c["test_pred_r2"].max()))
    k15, k10 = int(pm15["Kstar_valsharpe"]), int(pm10["Kstar_valsharpe"])
    body = f"""
<p class="note">把 §5 的 K 选择从 L=8 扩到 <b>L=18</b>（方向B 的 18 特征），<b>K=1..18 全扫描</b>
（K=14..18 因 Γ 方阵奇异拟合失败，有效 1..13）。三分切分 [train_fit | val 36月 | test]，<b>只在验证集选 K*</b>
（净夏普 + OOS 预测 R²），测试集诚实评估。R² 分报 total/pred，K*_R² 只用 pred（审计 P0-5；交叉校验用独立 lstsq，避开包 predictOOS 的 np.diag bug）。切线优化 w∝Σ⁻¹μ，
Σ=B·cov(f)·B'+D（Woodbury 低秩+对角逆），gross=1。</p>
{intuition("<b>为什么这次可能翻案（秩受限的偏差-方差）</b>：L=8/K=4 时 b=Γλ 只有 4 个自由度，结构若假则偏。"
           "扩到 L=18 给了 Γ 更多列空间去拟合真结构，K 扫描让验证集自己选最优自由度：" + F_KRANK +
           "<b>关键纪律</b>：在测试集上选 K＝数据窥探；必须只在验证集选、测试集诚实评估。"
           "13 K × 2 切分 = 26 次试验，网格搜索是多重检验，须 deflated Sharpe（Bailey-López de Prado 2014）折扣。")}
<p class="note"><b>验证选 K*</b>：2015 净夏普→<b>K={k15}</b>、2010→<b>K={k10}</b>（R² 判据→K={int(pm15['Kstar_valr2'])}/{int(pm10['Kstar_valr2'])}）。
<b>K* 跨切分不稳定（{k15} vs {k10}）</b>，旧硬编码 K=4 在新面板也翻车（净 {pc15.loc['IPCA_K4','净_sharpe']:.2f}/{pc10.loc['IPCA_K4','净_sharpe']:.2f}）→ 是 L 扩展+K 调优解锁了它。</p>
"""
    for sp in SPLITS:
        tag = sp.replace("-", "")
        meta = pd.read_csv(RESULTS / f"ipca_full_meta_{tag}.csv", index_col=0)["choice"]
        ks = int(meta["Kstar_valsharpe"])
        body += (f"<h3>split={sp} · train {int(meta['train_months'])}月 / val {int(meta['val_months'])} / "
                 f"test {int(meta['test_months'])} · L=18 · 验证选 K*={ks}</h3>")
        grid = pd.read_csv(RESULTS / f"ipca_full_grid_{tag}.csv", index_col=0)
        body += table_df(grid[["val_netsharpe", "val_pred_r2", "val_total_r2",
                               "test_netsharpe", "test_pred_r2",
                               "test_ann", "test_mdd", "test_effN"]])
        body += f"<h3>split={sp} · 选中 K* vs 基线（测试窗，含成本）</h3>"
        body += table(RESULTS / f"ipca_full_choice_{tag}.csv")
        body += img(RESULTS / f"ipca_full_{tag}.png")
    body += f"""
<div class="verdict"><b>诚实结论：决策判据部分翻案，预测判据不变（三条保留）。</b><br>
<b>翻案</b>：L=18+验证选 K 后，K* 切线组合 OOS 净夏普 2015 <b>{pc15.loc[f'IPCA_K{k15}','净_sharpe']:.2f}</b> /
2010 <b>{pc10.loc[f'IPCA_K{k10}','净_sharpe']:.2f}</b>，<b>稳定跑赢市值权（{pc15.loc['市值权','净_sharpe']:.2f}/{pc10.loc['市值权','净_sharpe']:.2f}）与动量多空（{pc15.loc['动量多空','净_sharpe']:.2f}/{pc10.loc['动量多空','净_sharpe']:.2f}）</b>。<br>
<b>保留①（不是阿尔法）</b>：所有 K 的 <b>OOS 预测 R² 仍全为负</b>（{_cplo:.2f}~{_cphi:.2f}）。高夏普来自<b>极低波动（2~3%）+ 极端分散</b>
（有效持仓 effN~{_g15c.loc[k15,'test_effN']:.0f}、最大权重仅 {_g15c.loc[k15,'test_maxw']*100:.2f}%），净年化只有 {pc15.loc[f'IPCA_K{k15}','净_ann']*100:.1f}%/{pc10.loc[f'IPCA_K{k10}','净_ann']*100:.1f}%——这是<b>协方差/分散渠道</b>的胜利，不是 μ 预测收益的胜利。<br>
<b>保留②（不稳健）</b>：K* 跨切分不稳定（{k15} vs {k10}）；<b>最优 μ 渠道翻转</b>——2015 秩受限 IPCA μ 胜
（{pc15.loc[f'IPCA_K{k15}','净_sharpe']:.2f} > OLS期望+IPCA协方差 {pc15.loc['OLS期望+IPCA协方差','净_sharpe']:.2f}），
2010 无约束 OLS μ 胜（{pc10.loc['OLS期望+IPCA协方差','净_sharpe']:.2f} > IPCA μ {pc10.loc[f'IPCA_K{k10}','净_sharpe']:.2f}）。<br>
<b>保留③（多重检验）</b>：26 次试验须 deflated Sharpe 折扣；CESifo(2020) alpha/beta-eating 警示 + McLean-Pontiff(2016) 发表后衰减都适用。
<b>不能把这个高夏普当成可投阿尔法。</b><br>
<b>sanity 锚</b>：等权/市值权/动量多空基线净夏普与旧 L=8 <b>逐位相等</b>（差 0.00e+00）＝基线不依赖 L，验证通过。</div>
"""
    return card("方向C · 完整 IPCA", "info", "完整 IPCA（L=18）+ K 从小到大全扫描（决策判据部分翻案）", body)


def multifactor_card():
    corr = pd.read_csv(RESULTS / "portfolio_multifactor_corr.csv", index_col=0)
    stats = pd.read_csv(RESULTS / "portfolio_multifactor_stats.csv", index_col=0)
    pa = pd.read_csv(RESULTS / "portfolio_momentum_stats.csv", index_col=0)
    synf = stats[stats["overlay"] == "+目标波动+对冲"]
    body = f"""
<p class="note">AGENT.md §9 <b>关4</b>：新成分必须对组合净夏普有<b>正边际贡献</b>（Δ净夏普>0），否则只是稀释。
把方向B 选出的 ep/cfo_at（真个股阿尔法）按 z 得分掺进动量，5 个复合 × 3 overlay（未缩放/+目标波动/+目标波动+对冲），含成本。
<b>关键 bug 修复</b>：复合信号保留动量 NaN（缺失→无头寸，与方向A 同口径），只对 ep/cfo 缺失填 0；
早期对动量也填 0 会把 ~11% 中性股塞进中间十分位、稀释基线（bug 版纯动量≠A），修复后逐位对齐 A。</p>
{intuition("<b>为什么低相关却仍可能稀释（关4 的几何）</b>：分散降方差，但若掺入的成分<b>独立夏普太弱</b>，"
           "它拉低组合均值的幅度会超过降方差的好处。复合信号是 z 得分加权：" + F_COMPOSITE +
           f"mom-EP 相关仅 {corr.loc['mom','ep']:.3f}、mom-CFO {corr.loc['mom','cfo_at']:.3f}（真分散），但 EP/CFO 独立十分位净夏普远低于动量 → "
           "等权掺入把均值拉低、方差降幅不足以补偿→净夏普下降。<b>关4 以夏普为准，不以相关为准。</b>")}
<h3>成分多空相关（分散度证据）</h3>
{table_df(corr)}
<h3>5 复合 × 3 overlay（含成本，Δ净夏普=复合−纯动量基线）</h3>
{table_df(stats[["overlay", "净_sharpe", "净_mdd", "净_calmar", "Δ净夏普"]])}
{img(RESULTS / "portfolio_multifactor.png")}
<div class="verdict"><b>关4失败：所有复合 Δ净夏普为负（弱阿尔法稀释强阿尔法）。</b>
全组合（+目标波动+对冲）Δ净夏普：动量+EP {synf[synf.index=='动量+EP']['Δ净夏普'].iloc[0]:.2f}、
动量+CFO {synf[synf.index=='动量+CFO']['Δ净夏普'].iloc[0]:.2f}、动量+EP+CFO {synf[synf.index=='动量+EP+CFO']['Δ净夏普'].iloc[0]:.2f}、
动量倾斜 {synf[synf.index=='动量倾斜']['Δ净夏普'].iloc[0]:.2f}——<b>全为负</b>。
<b>诚实的细节（风险渠道仍有价值）</b>：动量+CFO 全组合 MDD {synf[synf.index=='动量+CFO']['净_mdd'].iloc[0]*100:.1f}%
（优于纯动量 −35.2%）、2009 崩溃窗 −17.9%（优于纯动量 −26.4%）→ CFO 倾斜<b>降尾部风险</b>，但代价是净夏普。
<b>关4 以夏普为准→不采纳基本面掺入。</b>
<b>交叉验证</b>：本脚本纯动量未缩放净夏普 {pa.loc['动量多空','净_sharpe']:.3f} 与方向A 独立实现逐位相等（相关 1.000、最大差 0.0）。
结论印证核心结论：<b>动量是唯一稳健阿尔法，别用弱基本面稀释它</b>；基本面的价值在风险渠道（降回撤）不在夏普。</div>
"""
    return card("多因子合成 · 关4", "bad", "动量 + 最优基本面 + target-vol（关4 ΔSharpe 检验）", body)


def alpha_batch_card():
    summ = pd.read_csv(RESULTS / "alpha_factors_summary.csv", index_col=0)
    ind = pd.read_csv(RESULTS / "alpha_factors_indneutral.csv", index_col=0)
    gate = pd.read_csv(RESULTS / "alpha_factors_gate.csv", index_col=0)
    cmp = pd.DataFrame({"IC_t_NW": summ["IC_t_NW"], "IC_indneu_NW": ind["IC_indneu_NW"],
                        "net_sharpe": summ["net_sharpe"]})
    body = f"""
<p class="note">不撒网。以 <b>Chen & Welch(2026)《What Useful Alphas?》</b>为筛子——约 200 个已发表多空异象
2005 后、top-90% 市值池内中位月收益从 48bp 塌到 7bp（~85% 消失），扣成本+选择偏差后最佳原始 66bp→6bp，<b>仅 7 个幸存者</b>
（现金经营盈利、R&D 调整经营盈利、毛利、净外部/股权融资、已实现-隐含波动差、off-season 动量、长周期季节动量）。
据此 + 正交性 + 本地数据可行性选 <b>10 个零 WRDS 下载候选</b>：6 年报（op/cash_op/rd_op/debt_iss/dgp/droa）+ 1 季报（sue）+ 3 价量（seas_mom/on_mom/oi_tug）。
复用 PIT（年+6mo/季rdq真PIT，审计P0-2修复）、NW-t(6)、行业中性（2 位 SIC 76 行业逐月去均值）、三段子时段、含成本 10bp默认。经济方向按<b>先验</b>定向（不用实现 IC 挑向）。</p>
{intuition("<b>方法学坑（翻转信号必须翻 gross 照扣成本）</b>：on_mom 先验为负（隔夜反转），定向时翻信号 s=−1。"
           "正确做法是翻<b>毛收益</b>再照扣成本：" + F_FLIP +
           "若错误地翻<b>净收益</b>序列（s·r_net），成本项 c_t 也被翻成补贴 → 虚增夏普。已修。"
           "另一坑：<b>简易关4（等权 50/50 两个净收益序列相加）只是粗筛</b>，正式采纳须信号级复合 + 真实组合权重（见正式关4 卡）。")}
<h3>10 候选 + 2 基准 单因子检验（含成本，NW-t=Newey-West(6)）</h3>
{table_df(summ[["IC", "IC_t_NW", "IC_neu", "LS_sharpe", "net_sharpe", "turnover", "coverage"]])}
<h3>行业中性前后 NW-t 对比（照妖镜：上升=真个股阿尔法，塌缩=行业押注）</h3>
{table_df(cmp)}
<h3>关1 + 经济方向 + 与动量分散度 + 简易关4（等权 50/50 粗筛）</h3>
{table_df(gate)}
{img(RESULTS / "alpha_factors_ls.png")}
<div class="verdict"><b>正面：cash_op/rd_op 为真个股阿尔法</b>——行业中性后 NW-t <b>上升</b>（{ind.loc['cash_op','IC_t_NW']:.2f}→{ind.loc['cash_op','IC_indneu_NW']:.2f} / {ind.loc['rd_op','IC_t_NW']:.2f}→{ind.loc['rd_op','IC_indneu_NW']:.2f}），
低换手（~5%）、净夏普 0.39/0.40、与动量低相关、3/3 子时段同号、简易关4 Δ+0.02/+0.04（首批对动量有正边际的基本面，区别于方向B 的 ep/cfo 全稀释）。
Ball et al.(2020)：经营盈利分解为现金 OP + 应计，现金 OP 预测更强。<br>
<b>意外：on_mom 实为隔夜反转</b>（IC {ind.loc['on_mom','IC']:.3f}、NW-t {ind.loc['on_mom','IC_t_NW']:.2f}、3/3 同号），独立复刻想法2；按反转定向后净夏普 0.57、与动量相关 0.06、简易关4 Δ+0.20＝最强分散候选，
但行业中性削弱（{ind.loc['on_mom','IC_t_NW']:.2f}→{ind.loc['on_mom','IC_indneu_NW']:.2f}）+ 隔夜微观结构噪声 → <b>须专项验证（见隔夜反转验证卡）</b>。<br>
<b>负面/诚实</b>：sue 统计真（NW-t {ind.loc['sue','IC_t_NW']:.2f}）但换手 22.7% 成本后净夏普仅 0.09、与动量相关 0.47 → 不采纳；debt_iss/dgp/droa/seas_mom/oi_tug 无稳健阿尔法。
盈利因子累计收益集中 2000–2012、2012 后走平（发表后衰减，McLean-Pontiff 2016）。<b>本批为单因子粗筛，正式采纳须真实组合（正式关4 卡）。</b></div>
"""
    return card("新 alpha 筛选", "mix", "新一批 alpha 候选筛选 + 单因子回测（Chen-Welch 幸存者为筛子）", body)


def gate4_card():
    corr = pd.read_csv(RESULTS / "portfolio_gate4_corr_u3000.csv", index_col=0)
    stats = pd.read_csv(RESULTS / "portfolio_gate4_stats_u3000.csv", index_col=0)
    g4f = stats[stats["overlay"] == "+目标波动+对冲"]
    body = f"""
<p class="note">回答：单因子粗筛的「简易关4」正边际（等权 50/50 两个净收益序列相加）在<b>真实组合权重 + 含成本 + 控风险</b>下是否扛得住。
复用方向A / 多因子合成已验证机器：逐月截面 z 得分复合（动量保留 NaN＝缺失无头寸，与方向A 同口径；其余缺失填 0＝中性 tilt）→ 十分位等权多空 →
target-vol(σ12%/帽1.5) → 合成股指对冲。<b>严格无前视</b>：σ̂ 仅 ≤t 过去 126 日、beta=rolling.shift(1)、前向收益 t→t+1。
<b>隔夜反转定向翻原始信号(−on_mom)再 z-score，绝不翻净收益序列</b>。8 复合 × 3 overlay。</p>
{intuition("<b>naive 关4 vs 正式关4（为什么粗筛会骗人）</b>：naive 把两个<b>净收益序列</b>等权相加 ½(r_mom+r_cand)，"
           "忽略了两信号在<b>个股层面</b>的相互作用与真实组合权重。正式关4 在<b>信号层</b>复合：" + F_GATE4 +
           "弱阿尔法（独立净夏普 0.39）掺进强阿尔法（动量 0.53），即便低相关，拉低均值的幅度仍超过降方差的好处 → Δ净夏普为负。"
           "<b>关4 以夏普为准，不以相关为准。</b>")}
<h3>成分多空相关（分散度证据）</h3>
{table_df(corr)}
<h3>8 复合 × 3 overlay（含成本，Δ净夏普=复合−纯动量同 overlay）</h3>
{table_df(stats[["overlay", "净_sharpe", "净_mdd", "净_calmar", "Δ净夏普"]])}
{img(RESULTS / "portfolio_gate4_u3000.png")}
<div class="verdict"><b>正式关4 推翻 naive 粗筛（盈利因子）：</b>
全组合（+目标波动+对冲）Δ净夏普——动量+cash_op（年报）<b>{g4f.loc['动量+cash_op','Δ净夏普']:.2f}</b>（naive +0.02）、
动量+rd_op <b>{g4f.loc['动量+rd_op','Δ净夏普']:.2f}</b>（naive +0.04）、
动量+cash_op+rd_op <b>{g4f.loc['动量+cash_op+rd_op','Δ净夏普']:.2f}</b>（两者相关 0.819 冗余，叠加最差）、
动量+cash_op_q（季度，batch-2 唯一 ★）<b>{g4f.loc['动量+cash_op_q','Δ净夏普']:.2f}</b>（naive +0.05；与年报相关 0.859 近乎冗余）。
弱阿尔法稀释强阿尔法，低相关也救不了——与多因子合成卡的 ep/cfo 同结论。<br>
<b>唯一正增强＝动量+隔夜反转</b>：Δ净夏普 <b>+{g4f.loc['动量+隔夜反转','Δ净夏普']:.2f}</b>、净夏普 <b>{g4f.loc['动量+隔夜反转','净_sharpe']:.2f}</b>、
净年化 {g4f.loc['动量+隔夜反转','净_ann']*100:.1f}%（与动量相关仅 0.100，真分散）。动量+三候选 Δ+{g4f.loc['动量+三候选','Δ净夏普']:.2f}、动量倾斜0.6 Δ+{g4f.loc['动量倾斜0.6','Δ净夏普']:.2f} 的小正边际<b>主要由隔夜反转贡献</b>。<br>
<b>诚实细节（风险渠道仍有价值）</b>：盈利因子虽稀释夏普，却<b>降尾部风险</b>——动量+cash_op_q 净 MDD {g4f.loc['动量+cash_op_q','净_mdd']*100:.1f}%（优于纯动量 −35.2%）、
2009 崩溃窗 −16.4%（优于纯动量 −26.4%）；动量+cash_op+rd_op 崩溃窗仅 −2.9%。<b>关4 以夏普为准 → 盈利因子不作夏普增强采纳，只可作降尾部风险 tilt。</b><br>
<b>sanity</b>：纯动量各 overlay 净夏普 {stats[stats.index=='动量'].set_index('overlay')['净_sharpe'].loc['未缩放']:.3f}/{stats[stats.index=='动量'].set_index('overlay')['净_sharpe'].loc['+目标波动']:.3f}/{stats[stats.index=='动量'].set_index('overlay')['净_sharpe'].loc['+目标波动+对冲']:.3f} 与方向A 逐位相等（相关 1.000）。</div>
"""
    return card("正式关4", "mix", "正式关4 · 候选进方向A 式真实组合（信号级复合 + target-vol + 对冲）", body)


def on_mom_verify_card():
    ov = pd.read_csv(RESULTS / "on_mom_verify_summary.csv", index_col=0)
    ovd = pd.read_csv(RESULTS / "on_mom_verify_diag.csv", index_col=0)
    body = f"""
<p class="note">新 alpha 筛选发现 on_mom 实为隔夜反转、正式关4 显示它是唯一正增强候选，但行业中性削弱 + 隔夜微观结构噪声
（stale open / 买卖价差 bounce）须排除。本卡做 <b>7 组稳健性检验</b>（全样本 298 月，定向净夏普=按反转翻 gross 照扣成本）：
① 容量（top1000/top500）② 剔低价股（≥$10）③ 剔疑似无交易（stale>20%）④ 行业中性 ⑤ 对标准反转+动量残差化
⑥ 现实开盘执行（t+1 开盘建仓 open→open）⑦ 隔离股息（close→close 价格收益）。</p>
{intuition("<b>为什么隔夜反转可能是假象（微观结构陷阱）</b>：隔夜收益=开盘价/昨收−1，极易被<b>买卖价差 bounce</b>"
           "（昨收在买价、今开在卖价→虚假正隔夜收益，随后反转）与<b>stale open</b>（无交易→开盘价=昨收→隔夜收益恰为 0）污染。"
           "排除法：剔低价股（价差大）、剔 stale、改用<b>现实开盘执行</b>（open→open，避开昨收 bounce）、隔离股息。"
           "若信号仍存活→不是微观结构假象。再<b>残差化</b>剥离标准反转/动量，确认是独立信号：" + F_RESID)}
<h3>7 组稳健性检验（定向净夏普=按反转翻 gross 照扣成本）</h3>
{table_df(ov[["IC", "NW_t", "市值中性IC", "定向净夏普", "换手", "月数", "备注"]])}
<h3>微观结构诊断</h3>
{table_df(ovd)}
{img(RESULTS / "on_mom_verify.png")}
<div class="verdict"><b>判定：隔夜反转真且稳健，不是微观结构假象——但容量受限小盘。</b><br>
<b>稳健</b>：基线定向净夏普 <b>{ov.loc['基线top3000','定向净夏普']:.3f}</b>（NW-t {ov.loc['基线top3000','NW_t']:.2f}）；
剔低价股≥$10 保留 {ov.loc['股价≥$10','定向净夏普']/ov.loc['基线top3000','定向净夏普']*100:.0f}%（{ov.loc['股价≥$10','定向净夏普']:.3f}）、剔 stale 保留 {ov.loc['剔stale>20%','定向净夏普']/ov.loc['基线top3000','定向净夏普']*100:.0f}%（{ov.loc['剔stale>20%','定向净夏普']:.3f}）、
现实开盘执行保留 {ov.loc['开盘执行open→open','定向净夏普']/ov.loc['基线top3000','定向净夏普']*100:.0f}%（{ov.loc['开盘执行open→open','定向净夏普']:.3f}）、隔离股息保留 {ov.loc['close→close价格','定向净夏普']/ov.loc['基线top3000','定向净夏普']*100:.0f}%（{ov.loc['close→close价格','定向净夏普']:.3f}）
→ <b>不是低价股/无交易/开盘价差/股息假象</b>。<br>
<b>提纯</b>：行业中性后净夏普<b>升</b>至 {ov.loc['行业中性','定向净夏普']:.3f}（{ov.loc['行业中性','定向净夏普']/ov.loc['基线top3000','定向净夏普']*100:.0f}%）；对标准 1 月反转+动量残差化后<b>升至 {ov.loc['对rev+mom残差','定向净夏普']:.3f}</b>（{ov.loc['对rev+mom残差','定向净夏普']/ov.loc['基线top3000','定向净夏普']*100:.0f}%，NW-t {ov.loc['对rev+mom残差','NW_t']:.2f}）
→ 是<b>独立于标准反转/动量/行业</b>的真个股信号（与 1 月反转截面相关仅 {ovd.loc['on_mom与1月反转截面相关','value']:.3f}）。3/3 子时段同号。<br>
<b>硬保留（容量）</b>：top1000 净夏普 <b>{ov.loc['top1000','定向净夏普']:.3f}</b>、top500 <b>{ov.loc['top500','定向净夏普']:.3f}</b>（IC 翻到 ~−0.004、NW-t 不显著）→ <b>大盘股里消失</b>。
微观结构诊断：universe 内中点价比例 {ovd.loc['universe内中点价比例中位(逐月)','value']:.4f}（top3000 已流动）、stale 中位 {ovd.loc['universe内stale比例中位(逐月)','value']*100:.2f}%、隔夜收益恰为 0 占 {ovd.loc['全样本隔夜收益=0占比','value']*100:.1f}%。<br>
<b>结论：隔夜反转可作小盘分散腿（与动量近零相关、正式关4 Δ+0.49），但须容量约束（top3000 而非 top500/1000）+ 便宜开盘执行；不能外推到大盘。</b>
日频化 / 更小池 / 执行成本敏感性是后续方向。</div>
"""
    return card("隔夜反转验证", "mix", "隔夜反转专项验证（on_mom：真阿尔法还是微观结构假象？）", body)


def batch2_card():
    qa = pd.read_csv(RESULTS / "q_field_semantics.csv", index_col=0)
    summ = pd.read_csv(RESULTS / "alpha2_summary.csv", index_col=0)
    ind = pd.read_csv(RESULTS / "alpha2_indneutral.csv", index_col=0)
    gate = pd.read_csv(RESULTS / "alpha2_gate.csv", index_col=0)
    cmp = pd.DataFrame({"IC_t_NW": summ["IC_t_NW"], "IC_indneu_NW": ind["IC_indneu_NW"],
                        "net_sharpe": summ["net_sharpe"]})
    body = f"""
<p class="note">解锁剩余 Compustat 字段：6 季频（roe_q/roa_q/op_q/cash_op_q/rd_q/accr_bs_q，固定滞后 +4mo PIT）
+ 1 年报精修账面市值比 bm_p（优先股按赎回 pstkrv>清算 pstkl>账面 pstk 扣，Davis-Fama-French 2000）
+ 季节性动量期限修正 seas_mom_hs + SUE 季末调仓 sue_q。<b>季报字段语义先经 verify_q_fields.py 实测</b>
（四季和/年报≈1.000 判为季度流量、Q4/年报≈1 判为 YTD 累计）：xrdq/dpq/oibdpq 等歧义字段全部确认为<b>季度流量</b>（无需去累计）。</p>
{intuition("<b>季节性动量期限修正（Heston-Sadka 2008 的几何）</b>：季节动量应预测<b>同日历月明年</b>收益"
           "（如去年 3 月涨→今年 3 月也涨）。原版 seas_mom 用「当前日历月 j」的历史预测 j+1 月（<b>不同</b>日历月）＝期限错配。"
           "修正版用「下一日历月 j+1」的历史（滞后 j−11/−23/−35/−47/−59，均≥11mo 无前视）：" + F_SEAS +
           "<b>YTD 陷阱</b>：Compustat 季报部分字段是年初累计（YTD）而非单季流量，直接当单季用会错。"
           "实测判据：四季和/年报≈1→流量；Q4/年报≈1→YTD。xrdq/dpq/oibdpq 全部确认为流量，无需去累计。")}
<h3>季报字段语义实测（QA 证据：流量 vs YTD）</h3>
{table_df(qa)}
<h3>batch-2 单因子检验（含成本，NW-t=Newey-West(6)）</h3>
{table_df(summ[["IC", "IC_t_NW", "IC_neu", "LS_sharpe", "net_sharpe", "turnover", "coverage"]])}
<h3>行业中性前后 NW-t 对比（照妖镜）</h3>
{table_df(cmp)}
<h3>关1 + 方向 + 分散度 + 简易关4</h3>
{table_df(gate)}
{img(RESULTS / "alpha2_ls.png")}
<div class="verdict"><b>唯一 ★ 候选＝季度现金经营盈利 cash_op_q</b>：NW-t <b>{summ.loc['cash_op_q','IC_t_NW']:.2f}</b>、行业中性 <b>{ind.loc['cash_op_q','IC_indneu_NW']:.2f}（提纯）</b>、
净夏普 {summ.loc['cash_op_q','net_sharpe']:.2f}、与动量相关 0.22、3/3 子时段同号、naive Δ+0.05。<b>比年报版更强</b>（NW-t 6.01>4.34、净夏普 0.46>0.39）——季频更及时（Novy-Marx 2013 / Ball 2020）。
<b>但正式关4 Δ净夏普 −0.12 仍稀释</b> → 不作夏普增强采纳，只作降尾部风险 tilt（MDD/2009 崩溃均改善，见正式关4 卡）。<br>
<b>方法学修正对照（诚实）：</b>
① <b>季节性动量期限修正有效</b>：修正版 seas_mom_hs NW-t <b>{summ.loc['seas_mom_hs','IC_t_NW']:.2f}（过关1）</b> > 原版 {summ.loc['seas_mom','IC_t_NW']:.2f}（不过），
净夏普 {summ.loc['seas_mom_hs','net_sharpe']:.2f} > 原版 {summ.loc['seas_mom','net_sharpe']:.2f}——<b>修正在全样本验证有效</b>，但换手 {summ.loc['seas_mom_hs','turnover']*100:.0f}% 太高 → 成本后净收益仍弱。
② <b>SUE 季末调仓不救成本</b>：sue_q 换手仅比 sue 降 4.1%（{summ.loc['sue','turnover']:.3f}→{summ.loc['sue_q','turnover']:.3f}），净夏普反而略差（{summ.loc['sue_q','net_sharpe']:.2f} vs {summ.loc['sue','net_sharpe']:.2f}）——SUE 本就是慢信号，季内持有 stale 损失 PEAD 时机。
③ <b>不过关</b>：rd_q（IC 方向错、NW-t {summ.loc['rd_q','IC_t_NW']:.2f}、65.1% 零值＝缺失 R&D 零填有偏，Koh-Reeb 2015）、accr_bs_q（NW-t {summ.loc['accr_bs_q','IC_t_NW']:.2f}、覆盖仅 {summ.loc['accr_bs_q','coverage']:.3f}）、bm_p（NW-t {summ.loc['bm_p','IC_t_NW']:.2f} 不显著，精修优先股救不了 2008 后塌缩的价值）。<br>
<b>sanity</b>：mom IC {summ.loc['mom','IC']:+.4f} 与同批基线逐位对齐（修复后 universe；旧 +0.0292 作废）。<b>batch-2 无新增可投夏普增强阿尔法。</b></div>
"""
    return card("batch-2 季频", "mix", "batch-2 · 季频新字段 + 季节性动量期限修正 + SUE 季末调仓", body)


def smallcap_leg_card():
    scp = pd.read_csv(RESULTS / "overnight_smallcap_pool.csv").set_index(["池", "前向"])
    scc = pd.read_csv(RESULTS / "overnight_smallcap_cost.csv").set_index(["池", "单边bp"])
    scf = pd.read_csv(RESULTS / "overnight_smallcap_freq.csv").set_index("频率")
    scl = pd.read_csv(RESULTS / "overnight_smallcap_leg.csv").set_index(["成本bp", "小盘权重"])
    scm = pd.to_numeric(pd.read_csv(RESULTS / "overnight_smallcap_meta.csv", index_col=0)["value"],
                        errors="coerce")
    po = scp.xs("开盘open→open", level="前向")
    pool_tbl = pd.DataFrame({
        "IC": po["IC"].map(lambda v: f"{v:.4f}"), "NW-t": po["NW_t"].map(lambda v: f"{v:.2f}"),
        "净夏普": po["净夏普"].map(lambda v: f"{v:.3f}"), "换手": po["换手"].map(lambda v: f"{v*100:.1f}%"),
        "成交额中位($M/日)": po["成交额中位百万"].map(lambda v: f"{v:.1f}"),
        "名数": po["名数"].map(lambda v: f"{v:.0f}")})
    cost_tbl = scc["净夏普"].unstack("单边bp").map(lambda v: f"{v:.3f}")
    cost_tbl.columns = [f"{int(c)}bp" for c in cost_tbl.columns]
    freq_tbl = pd.DataFrame({
        "期数": scf["期数"].map(lambda v: f"{int(v)}"), "毛夏普": scf["毛夏普"].map(lambda v: f"{v:.3f}"),
        "净@15bp": scf["净夏普15bp"].map(lambda v: f"{v:.3f}"), "净@50bp": scf["净夏普50bp"].map(lambda v: f"{v:.3f}"),
        "年化换手": scf["年化换手"].map(lambda v: f"{v:.1f}")})
    leg_tbls = ""
    for cb in (15, 50):
        L = scl.xs(cb, level="成本bp")
        lt = pd.DataFrame({
            "腿资本权重": [f"{w*100:.0f}%" for w in L.index],
            "净夏普": L["净夏普"].map(lambda v: f"{v:.3f}"), "净MDD": L["净MDD"].map(lambda v: f"{v*100:.1f}%"),
            "净CVaR95": L["净CVaR95"].map(lambda v: f"{v*100:.2f}%"),
            "Δ净夏普(vs核心)": L["Δ净夏普"].map(lambda v: f"{v:+.3f}")}).set_index("腿资本权重")
        leg_tbls += f"<h3>成本 {cb}bp/边</h3>" + table_df(lt)
    body = f"""
<p class="note">§16 判定隔夜反转真且稳健但<b>容量受限小盘</b>（top1000/500 消失）。本卡把负责人「作小盘分散腿试试」落地，四轴：
① 更小盘池（市值秩分带）② 执行成本敏感性（真实开盘 open→open）③ 日频化（月→周→日）④ 与方向A核心的<b>资本权重混合腿</b>。
全样本 2000–2025（297–298 月）、含成本、严格无前视（信号 ≤t、t+1 开盘执行、市值=mvel1 滞后、σ̂≤t、beta shift(1)、tot_ret 含退市）。
<b>主带先验选定 1000–3000</b>（由 §16 top1000 消失 motivate，避免事后选带偏差）。
sanity：band(0,3000)==univ True；核心净夏普 {scm['核心净夏普']:.3f} 逐位对齐方向A；top3000 收盘定向 {scm['top3000收盘定向净夏普_sanity']:.3f}/开盘 {scm['top3000开盘定向净夏普_sanity']:.3f} ≈ §16 同批值（on_mom_verify_summary）。</p>
{intuition("<b>资本权重混合腿的几何（为什么 ≠ 信号级关4）</b>：核心与腿都是<b>零投资多空超额收益流</b>，"
           "按资本权重线性叠加（不是把两个信号 z 得分掺在一起再排序）：" + F_LEG +
           f"小实例：核心净夏普 {scm['核心净夏普']:.2f}、腿 standalone {po.loc['小盘1000-3000','净夏普']:.2f}、两者月收益相关 {scm['核心vs小盘腿相关']:.2f} → 20% 腿把组合夏普抬到 {scl.loc[(15,0.2),'净夏普']:.2f}（分散收益），"
           f"但腿只拿 20% 资本（容量约束），故增量远小于 50/50 信号复合。"
           "<b>负相关是分散的来源</b>：动量赚「趋势延续」、隔夜反转赚「开盘情绪回吐」，两者经济机制正交。")}
<h3>① 更小盘池：隔夜反转 standalone（定向，月频，开盘执行，含成本{DEFAULT_COST*1e4:.0f}bp）</h3>
{table_df(pool_tbl)}
<p class="note">IC/NW-t 随市值下沉<b>单调升</b>（阿尔法住小盘段）。<b>净夏普峰值在 {po['净夏普'].idxmax()}（{po['净夏普'].max():.3f}）</b>，先验主带 1000–3000 为 {po.loc['小盘1000-3000','净夏普']:.3f}（差 {po['净夏普'].max()-po.loc['小盘1000-3000','净夏普']:+.3f}，描述性）——主带选定基于 §16 容量证据的先验，<b>非事后净夏普寻优</b>（R2-P1-12：旧"1000-3000见顶"与表反向，已动态化）。
三子时段 IC {'同号且逐段上升' if (po.loc['小盘1000-3000',['IC_00_07','IC_08_15','IC_16_25']].astype(float)>0).all() and po.loc['小盘1000-3000','IC_00_07']<po.loc['小盘1000-3000','IC_08_15']<po.loc['小盘1000-3000','IC_16_25'] else '同号（非单调）'}。开盘 vs 收盘仅小幅折价→非昨收 bounce 假象。</p>
<h3>② 执行成本敏感性（开盘执行，定向净夏普 vs 单边bp）</h3>
{table_df(cost_tbl)}
<p class="note">主带毛夏普 {po.loc['小盘1000-3000','毛夏普']:.3f}、<b>盈亏平衡≈{15 + scc.loc[('小盘1000-3000',15),'净夏普']*(50-15)/(scc.loc[('小盘1000-3000',15),'净夏普']-scc.loc[('小盘1000-3000',50),'净夏普']):.0f}bp</b>；净@50bp {scc.loc[('小盘1000-3000',50),'净夏普']:.3f}、@75bp {scc.loc[('小盘1000-3000',75),'净夏普']:.3f} 仍正→<b>月频下成本不是杀手</b>。</p>
<h3>③ 日频化：月→周→日（小盘1000–3000，开盘执行；关键负面）</h3>
{table_df(freq_tbl)}
<p class="note">月频净@50bp <b>{scf.loc['月频(12-1月)','净夏普50bp']:+.3f}</b>（年化换手 {scf.loc['月频(12-1月)','年化换手']:.1f}）→ 周频 <b>{scf.loc['周频(过去21日)','净夏普50bp']:+.3f}</b>（{scf.loc['周频(过去21日)','年化换手']:.1f}）→ 日频 <b>{scf.loc['日频(过去5日)','净夏普50bp']:+.3f}</b>（{scf.loc['日频(过去5日)','年化换手']:.1f}）。
<b>高频被换手/成本杀掉，月频是唯一可行频率。</b></p>
<h3>④ 方向A核心 + 小盘隔夜腿（资本权重混合）</h3>
<p class="note">核心=动量+target-vol+对冲（净夏普 {scm['核心净夏普']:.3f}/MDD {scm['核心净MDD']*100:.1f}%）；腿=小盘1000–3000 开盘定向月频净收益（<b>腿本身无 overlay</b>）。
核心 vs 腿月净收益相关 <b>{scm['核心vs小盘腿相关']:.3f}</b>（近零略负=真分散）。Δ 基线=核心在同对齐窗口（w=0→Δ=0）。</p>
{leg_tbls}
{img(RESULTS / "overnight_smallcap.png")}
<div class="verdict"><b>判定：隔夜反转可作容量约束的小盘分散腿。</b>月频+开盘执行+1000–3000 带+10–30% 资本权重，
对方向A核心 Δ净夏普 <b>{scl.loc[(15,0.2),'Δ净夏普']:+.3f}(15bp)/{scl.loc[(50,0.2),'Δ净夏普']:+.3f}(50bp)</b>（@20%），净夏普 {scl.loc[(15,0.0),'净夏普']:.3f}→{scl.loc[(15,0.2),'净夏普']:.3f}/{scl.loc[(50,0.2),'净夏普']:.3f}，
MDD {scl.loc[(15,0.0),'净MDD']*100:.1f}%→{scl.loc[(15,0.2),'净MDD']*100:.1f}%、CVaR95 {scl.loc[(15,0.0),'净CVaR95']*100:.2f}%→{scl.loc[(15,0.2),'净CVaR95']*100:.2f}%。<br>
<b>诚实对照</b>：正式关4 的 50/50 <b>信号级</b>复合 Δ+0.49 带全 overlay；本腿是<b>容量约束下仅 20% 资本+真实开盘+腿无 overlay</b>→现实增量 +0.11~+0.14，远小于 +0.49 但<b>为正且稳健</b>。<br>
<b>硬保留</b>：腿容量受限（成交额中位 ${scm['小盘腿成交额中位百万']:.1f}M/日、{scm['小盘腿名数']:.0f} 名），真实冲击成本可能高于 15bp（故同时报 50bp）；<b>不能外推大盘</b>（§16 top1000/500 消失）；<b>不能提频</b>（③净负）。
<b>不改变核心定位：方向A 仍是主腿，本腿是分散增强而非新主引擎。</b></div>
"""
    return card("小盘分散腿", "good", "隔夜反转小盘分散腿 · 与方向A核心组合（容量约束落地）", body)


def batch3_card():
    a3 = pd.read_csv(RESULTS / "alpha3_summary.csv", index_col=0)
    a3g = pd.read_csv(RESULTS / "alpha3_gate.csv", index_col=0)
    a3s = pd.read_csv(RESULTS / "alpha3_by_source.csv", index_col=0)
    a3_ind = pd.read_csv(RESULTS / "alpha3_indneutral.csv", index_col=0)   # R2：方向词动态
    _c3c = pd.read_csv(RESULTS / "portfolio_gate4_alpha3_corr_u3000.csv", index_col=0)
    _LVF_ALL3 = ['low_vol', 'idio_vol', 'max_ret', 'range_vol', 'high52w']
    _lvf = [f for f in _LVF_ALL3 if f in _c3c.index]   # R3：52周高未入★，只取在册者
    _lvo = _c3c.loc[_lvf, _lvf].values[~np.eye(len(_lvf), dtype=bool)]
    _lvlo3, _lvhi3 = float(_lvo.min()), float(_lvo.max())
    _lvn3 = len(_lvf)
    _lvzh3 = {2: '两', 3: '三', 4: '四', 5: '五'}.get(_lvn3, str(_lvn3))
    _LV_MAP3 = [('low_vol', '低波动', '低波动'), ('range_vol', '范围波动', '范围波动'),
                ('high52w', '52周高', '52周高'), ('max_ret', 'MAX效应', 'MAX'), ('idio_vol', '特质波动', '特质波动')]
    _lv_names3 = "/".join(dp for f, cz, dp in _LV_MAP3 if f in _lvf)
    _lvt = a3.loc[['idio_vol', 'max_ret', 'range_vol', 'low_vol'], 'IC_t_NW']
    _lvup = int((a3_ind.loc[['idio_vol', 'max_ret', 'range_vol', 'low_vol'], 'IC_indneu_NW'].abs()
                 > _lvt.abs()).sum())
    g = pd.read_csv(RESULTS / "portfolio_gate4_alpha3_stats_u3000.csv")
    gf = g[g["overlay"] == "+目标波动+对冲"].set_index("复合")
    bv = pd.read_csv(RESULTS / "alpha3_beta_verify.csv", index_col=0)
    def _gf3(zh, col, fmt="+.2f"):
        k = f"动量+{zh}"; v = float(gf.loc[k, col]) if k in gf.index else float("nan")
        return format(v, fmt) if v == v else "n/a（未入★）"
    _lv_beta3 = " / ".join(f"{bv.loc['动量+' + cz, '未缩放LS_beta']:.2f}（{dp}）"
                           for f, cz, dp in _LV_MAP3 if '动量+' + cz in bv.index)
    _lv_keys3 = ['动量+' + cz for f, cz, dp in _LV_MAP3 if '动量+' + cz in bv.index]
    _lv_ann3lo = min(float(bv.loc[k, '对冲贡献_ann']) * 100 for k in _lv_keys3)
    _lv_ann3hi = max(float(bv.loc[k, '对冲贡献_ann']) * 100 for k in _lv_keys3)
    _lv_corr3lo = min(float(bv.loc[k, '对冲贡献_corr_mk']) for k in _lv_keys3)
    _lv_corr3hi = max(float(bv.loc[k, '对冲贡献_corr_mk']) for k in _lv_keys3)
    _lv_dtv3lo = min(float(bv.loc[k, 'Δ_仅目标波动']) for k in _lv_keys3)
    _lv_dtv3hi = max(float(bv.loc[k, 'Δ_仅目标波动']) for k in _lv_keys3)
    gate_tbl = pd.DataFrame({
        "来源": a3g["来源"], "NW-t": a3g["NW-t"].map(lambda v: f"{v:.2f}"),
        "关1": a3g["关1(|NW-t|≥3)"], "方向正确": a3g["方向正确"],
        "与动量相关": a3g["与动量相关"].map(lambda v: f"{v:.2f}"),
        "定向净夏普": a3g["定向净夏普"].map(lambda v: f"{v:.2f}"),
        "粗筛Δ": a3g["Δ净夏普"].map(lambda v: f"{v:+.2f}"), "候选": a3g["候选"]})
    g_tbl = pd.DataFrame({
        "净夏普": gf["净_sharpe"].map(lambda v: f"{v:.3f}"),
        "Δ净夏普(vs纯动量)": gf["Δ净夏普"].map(lambda v: f"{v:+.3f}"),
        "净MDD": gf["净_mdd"].map(lambda v: f"{v*100:.1f}%"),
        "换手": gf["换手"].map(lambda v: f"{v*100:.1f}%")})
    bv_tbl = pd.DataFrame({
        "未缩放LS市场beta": bv["未缩放LS_beta"].map(lambda v: f"{v:.2f}"),
        "对冲贡献年化": bv["对冲贡献_ann"].map(lambda v: f"{v*100:.1f}%"),
        "对冲vs市场相关": bv["对冲贡献_corr_mk"].map(lambda v: f"{v:.2f}"),
        "Δ仅目标波动": bv["Δ_仅目标波动"].map(lambda v: f"{v:+.3f}"),
        "Δ加对冲": bv["Δ_加对冲"].map(lambda v: f"{v:+.3f}"),
        "对冲渠道占比": bv["对冲渠道占比"].map(lambda v: "" if pd.isna(v) else f"{v*100:.0f}%")})
    body = f"""
<p class="note"><b>负责人提问</b>：把能本地测的单因子都测一遍，按<b>四个来源</b>（A 学术论文 / B 机构研报 / C 量化赛事 / D Kaggle+因子库）
的因子质量，判断哪个方向能<b>真正挖出 alpha</b>。按四来源构造 <b>15 个新因子</b>（A 10 / B 2 / C 2 / D 1），走已验证单因子流水线
（月频 top3000、含成本 10bp默认、行业中性、关1 稳健性、定向净夏普、粗筛关4）→ 8 个 ★ 候选送<b>正式关4</b>（真实组合权重+target-vol+对冲）→ <b>beta 渠道核验</b>。
严格无前视（信号 ≤t、执行 t→t+1、Compustat 固定滞后 PIT、定向翻原始信号非净收益）。
sanity：mom IC {a3.loc['mom','IC']:+.4f}（修复后同批基线；旧 +0.0292 为修复前值，作废）、纯动量正式关4 净夏普 {gf.loc['动量','净_sharpe']:.3f} 与方向A 逐位相等。</p>
{intuition("<b>为什么「低波动族大 Δ」是 beta 渠道假象，不是选股 alpha（本卡核心）</b>：低波动组合 long 低 beta 股 / short 高 beta 股 → "
           "结构性<b>做空市场</b>（未缩放净 LS beta≈−0.97）。对冲=减去 beta×mk，对负 beta 组合等于<b>做多市场</b>：" + F_BETA +
           "2000–2025 市场上涨，这条做多腿每年白捡 ~7% 股权溢价（与市场相关 0.74）。把 Δ 拆开看：" + F_BSHARE +
           f"<b>小实例</b>：低波动 Δ加对冲 <b>{bv.loc['动量+低波动','Δ_加对冲']:+.2f}</b>，但 Δ仅目标波动只有 <b>{bv.loc['动量+低波动','Δ_仅目标波动']:+.2f}</b> → <b>{bv.loc['动量+低波动','对冲渠道占比']*100:.0f}% 来自对冲交互</b>，信号本身只值 {bv.loc['动量+低波动','Δ_仅目标波动']:+.2f}。"
           f"范围波动更极端（{bv.loc['动量+范围波动','对冲渠道占比']*100:.0f}% 靠对冲）。且{_lvzh3}个低波动因子彼此相关 <b>{_lvlo3:.2f}–{_lvhi3:.2f}＝同一个 BAB 押注</b>（Frazzini-Pedersen 2014），不是 {_lvn3} 个独立 alpha。"
           "<b>几何直觉</b>：这不是「选出了好股票」，而是「组合天然空市场、对冲被迫多市场」——增益住在 beta 渠道，与 IPCA 协方差渠道（核心结论②）同剧本。")}
<h3>① 单因子 + 关1 稳健性 + 经济方向 + 粗筛关4（8 个 ★）</h3>
{table_df(gate_tbl)}
<p class="note"><b>亮点</b>：净股权融资（A）＝Chen-Welch(2026) 幸存者干净复制（NW-t {a3.loc['net_equity_iss','IC_t_NW']:.2f}、换手仅 {a3.loc['net_equity_iss','turnover']:.3f}、与动量相关 {a3g.loc['净股权融资','与动量相关']:.2f}、粗筛 Δ{a3g.loc['净股权融资','Δ净夏普']:+.2f} 全场最高）＝唯一低换手真分散者。
低波动族（特质波动/MAX/范围波动/低波动）NW-t {_lvt.min():.1f}~{_lvt.max():.1f}、行业中性后 |NW-t| {_lvup}/4 上升（提纯）。<b>诚实不复制</b>：资产增长 NW-t {a3.loc['asset_growth','IC_t_NW']:.2f}≈0（CW26 亦列幸存者却死）；
Amihud <b>方向反了</b>（预期流动性溢价 +，实测 IC {a3.loc['amihud','IC']:+.4f}）；资本投资/BAB/QMJ安全/WQ alpha101 不过关1；皮氏F分数过关1 但粗筛 Δ{a3g.loc['皮氏F分数','Δ净夏普']:+.2f} 无增量。52周高与动量相关 {a3g.loc['52周高','与动量相关']:.2f}（表亲非分散）。</p>
<h3>② 按四来源聚合（粗筛视角：四个来源都「能」）</h3>
{table_df(a3s)}
<p class="note">A/B/C/D 各有 ≥1 个 ★，初判全「能」。<b>但这是 naive 视角</b>——粗筛只是等权 50/50 两个净收益序列相加，不含真实组合权重与 target-vol/对冲交互。正式关4 将彻底翻转此排名。</p>
<h3>③ 正式关4（真实组合权重 + target-vol + 对冲）：排名整个翻转</h3>
{table_df(g_tbl)}
<p class="note"><b>唯一低换手真分散者反而稀释</b>：动量+净股权融资 Δ<b>{gf.loc['动量+净股权融资','Δ净夏普']:.2f}</b>（粗筛 +0.21）——弱阿尔法稀释强阿尔法（同 §13/§15）。
<b>高换手者被成本杀</b>：已实现偏度 Δ{_gf3('已实现偏度','Δ净夏普')}（本轮未入★）、WQ alpha12（C）Δ{_gf3('WQ公式alpha12','Δ净夏普')}（换手 0.86）。
<b>表面最大赢家＝低波动族</b>：低波动（B）Δ{_gf3('低波动','Δ净夏普')}、范围波动（D）{_gf3('范围波动','Δ净夏普')}、MAX（A）{_gf3('MAX效应','Δ净夏普')}、特质波动 {_gf3('特质波动','Δ净夏普')}（52周高本轮未入★）。
<b>只看这张表会误判「B/D/A 都能挖大 alpha」——但这是假象，见④。</b></p>
<h3>④ beta 渠道核验（只读 FF 回归；决定性诚实步骤）</h3>
{table_df(bv_tbl)}
<p class="note"><b>核验证实</b>：低波动族 未缩放净 LS 市场 beta <b>{_lv_beta3}</b>（结构性做空近 1 单位市场；纯动量 {bv.loc['动量','未缩放LS_beta']:.2f}）。
对冲贡献年化 +{_lv_ann3lo:.1f}~{_lv_ann3hi:.1f}%、与市场相关 {_lv_corr3lo:.2f}~{_lv_corr3hi:.2f}＝<b>做多市场收割溢价，非选股</b>。<b>Δ 的 {bv.loc['动量+特质波动','对冲渠道占比']*100:.0f}~{bv.loc['动量+范围波动','对冲渠道占比']*100:.0f}% 来自对冲交互</b>（去掉对冲信号增量仅 {_lv_dtv3lo:+.2f}~{_lv_dtv3hi:+.2f}）。
「动量+全部候选」Δ{gf.loc['动量+全部候选','Δ净夏普']:+.2f} 反而<b>低于</b>单低波动 {gf.loc['动量+低波动','Δ净夏普']:+.2f}——冗余叠加只稀释，坐实「一个押注」。<b>这是 IPCA 协方差渠道（②）、多因子合成（④）之后同一教训第三次出现：表面夏普增益 ≠ 新阿尔法。</b></p>
{img(RESULTS / "portfolio_gate4_alpha3_u3000.png")}
{img(RESULTS / "alpha3_ls.png")}
<div class="verdict"><b>按来源 meta 判定（回答负责人）：严格判据下——新的、独立的、可投资的选股 alpha——四个来源没有一个达标。</b><br>
<b>A 学术论文</b>：统计异象最富（7/10 过关1），产出唯一低换手真分散者净股权融资，<b>但</b>它正式关4 稀释核心（Δ{gf.loc['动量+净股权融资','Δ净夏普']:.2f}），A 的「大 Δ」因子全属低波动 beta 押注 → <b>能挖统计异象，不能挖超越动量的可投资增量</b>。<br>
<b>B 机构研报</b>：低波动给全场最大 Δ（{gf.loc['动量+低波动','Δ净夏普']:+.2f}），<b>但是最纯的 beta 渠道押注</b>（beta {bv.loc['动量+低波动','未缩放LS_beta']:.2f}、{bv.loc['动量+低波动','对冲渠道占比']*100:.0f}% 靠对冲）；QMJ安全不过关1 → <b>「大胜」＝低波动风险溢价，非新 alpha</b>。<br>
<b>C 量化赛事</b>：WQ alpha12 被换手杀（Δ{gf.loc['动量+WQ公式alpha12','Δ净夏普']:.2f}）、alpha101 不过关1 → <b>无一是可投资增量</b>。<br>
<b>D Kaggle+因子库</b>：范围波动 Δ{gf.loc['动量+范围波动','Δ净夏普']:+.2f} 但与低波动相关 0.979、{bv.loc['动量+范围波动','对冲渠道占比']*100:.0f}% 靠对冲 → <b>与 B 同一冗余押注，无独立贡献</b>。<br>
<b>总结论</b>：粗筛「四来源都能」是 naive 混合 + 对冲交互制造的幻觉。<b>唯一稳健 alpha 仍是动量（方向A 核心，净夏普 {gf.loc['动量','净_sharpe']:.2f}）；唯一真独立分散腿仍是隔夜反转小盘（与核心相关 −0.036）。batch-3 不改变核心推荐。</b><br>
<b>平衡实践注记（非虚无）</b>：若纯为抬高组合夏普，低波动 tilt（B/D≈同一）确能把对冲核心净夏普 {gf.loc['动量','净_sharpe']:.2f}→{gf.loc['动量+低波动','净_sharpe']:.2f}、MDD {gf.loc['动量','净_mdd']*100:.1f}%→{gf.loc['动量+低波动','净_mdd']*100:.1f}%，是真实可交易改善。
<b>但须诚实标注</b>：一个冗余低波动/BAB 风险溢价押注（非新 alpha）、{bv.loc['动量+低波动','对冲渠道占比']*100:.0f}% 增益来自对冲做多市场、容量受限、regime 依赖、已被大量套利。<b>是否采纳为 tilt 属重大方向决策，须先做容量/regime 稳健性检验再由负责人拍板（本批不擅自采纳）。</b></div>
"""
    return card("batch-3 四来源", "mix", "batch-3 · 四来源 15 因子大筛 + 正式关4 + beta 渠道核验（哪个来源真能挖 alpha？）", body)


def batch4_card():
    a4 = pd.read_csv(RESULTS / "alpha4_summary.csv", index_col=0)
    a4g = pd.read_csv(RESULTS / "alpha4_gate.csv", index_col=0)
    a4s = pd.read_csv(RESULTS / "alpha4_by_source.csv", index_col=0)
    a4_ind = pd.read_csv(RESULTS / "alpha4_indneutral.csv", index_col=0)   # R2：方向词动态
    corr4 = pd.read_csv(RESULTS / "portfolio_gate4_alpha4_corr_u3000.csv", index_col=0)
    bv3 = pd.read_csv(RESULTS / "alpha3_beta_verify.csv", index_col=0)     # batch-3 低波族对冲占比参照
    scm4 = pd.to_numeric(pd.read_csv(RESULTS / "overnight_smallcap_meta.csv", index_col=0)["value"],
                         errors="coerce")
    _intra_up = abs(float(a4_ind.loc['intra_mom', 'IC_indneu_NW'])) > abs(float(a4.loc['intra_mom', 'IC_t_NW']))
    _intra_word = "反升（提纯＝真个股 alpha）" if _intra_up else "略降（中性前后基本不变，仍属真个股信号）"
    g = pd.read_csv(RESULTS / "portfolio_gate4_alpha4_stats_u3000.csv")
    gf = g[g["overlay"] == "+目标波动+对冲"].set_index("复合")
    bv = pd.read_csv(RESULTS / "alpha4_beta_verify.csv", index_col=0)
    # R3：intra 关1落★（gate4 无其复合）、quiet 近零靠对冲——容错引用 + 动量族相关取 gate + C1 复合证据
    def _mc(zh):
        return float(a4g.loc[zh, "与动量相关"])
    def _gf4(zh, col, fmt="+.3f"):
        k = f"动量+{zh}"; v = float(gf.loc[k, col]) if k in gf.index else float("nan")
        return format(v, fmt) if v == v else "n/a（落★）"
    def _bv4(zh, col, fmt=".3f"):
        k = f"动量+{zh}"; v = float(bv.loc[k, col]) if k in bv.index else float("nan")
        return format(v, fmt) if v == v else "n/a"
    _mfs4 = pd.read_csv(RESULTS / "portfolio_mf_strategy_stats_u3000.csv")
    _c0_sr = float(_mfs4[(_mfs4["核心"] == "C0纯动量核心") & (_mfs4["成本"] == "10bp默认") & (_mfs4["小盘权重"] == 0.0)].iloc[0]["净夏普"])
    _c1_sr = float(_mfs4[(_mfs4["核心"] == "C1动量+日内") & (_mfs4["成本"] == "10bp默认") & (_mfs4["小盘权重"] == 0.0)].iloc[0]["净夏普"])
    _c1_d = _c1_sr - _c0_sr
    b4 = pd.read_csv(RESULTS / "alpha4_b4_volmanaged.csv", index_col=0)
    fip = pd.read_csv(RESULTS / "alpha4_fip_condition.csv", index_col=0)
    gate_tbl = pd.DataFrame({
        "来源": a4g["来源"], "NW-t": a4g["NW-t"].map(lambda v: f"{v:.2f}"),
        "关1": a4g["关1(|NW-t|≥3)"], "方向正确": a4g["方向正确"],
        "与动量相关": a4g["与动量相关"].map(lambda v: f"{v:.2f}"),
        "定向净夏普": a4g["定向净夏普"].map(lambda v: f"{v:.2f}"),
        "粗筛Δ": a4g["Δ净夏普"].map(lambda v: f"{v:+.2f}"), "候选": a4g["候选"]})
    g_tbl = pd.DataFrame({
        "净夏普": gf["净_sharpe"].map(lambda v: f"{v:.3f}"),
        "Δ净夏普(vs纯动量)": gf["Δ净夏普"].map(lambda v: f"{v:+.3f}"),
        "净MDD": gf["净_mdd"].map(lambda v: f"{v*100:.1f}%"),
        "换手": gf["换手"].map(lambda v: f"{v*100:.1f}%")})
    bv_tbl = pd.DataFrame({
        "未缩放LS市场beta": bv["未缩放LS_beta"].map(lambda v: f"{v:.2f}"),
        "对冲贡献年化": bv["对冲贡献_ann"].map(lambda v: f"{v*100:.1f}%"),
        "对冲vs市场相关": bv["对冲贡献_corr_mk"].map(lambda v: f"{v:.2f}"),
        "Δ仅目标波动": bv["Δ_仅目标波动"].map(lambda v: f"{v:+.3f}"),
        "Δ加对冲": bv["Δ_加对冲"].map(lambda v: f"{v:+.3f}"),
        "对冲渠道占比": bv["对冲渠道占比"].map(lambda v: "" if pd.isna(v) else f"{v*100:.0f}%")})
    b4_tbl = b4[["平均杠杆", "换手", "净_ann", "净_sharpe", "净_mdd"]]
    fip_tbl = fip[["n_months", "动量LS_ann", "动量LS_sharpe", "NW_t"]].rename(
        columns={"动量LS_ann": "LS_ann", "动量LS_sharpe": "LS_sharpe", "NW_t": "NW-t"})
    # gplearn 试点（轻量符号回归）：meta + 试验表 + 严格关表（若有 survivor）
    gp_meta_p = RESULTS / "gplearn_pilot_meta.csv"
    if gp_meta_p.exists():
        gm = pd.read_csv(gp_meta_p, index_col=0)["meta"]
        n_trials, hurdle = int(gm["N_trials"]), float(gm["hurdle"])
        n_fold, n_strict = int(gm["n_fold_survivors"]), int(gm["n_strict_survivors"])
        gp_trials = pd.read_csv(RESULTS / "gplearn_pilot_trials.csv")
        gp_view = pd.DataFrame({
            "折": gp_trials["fold"], "表达式": gp_trials["program"].map(
                lambda s: s if len(s) <= 46 else s[:46] + "…"),
            "训练IC": gp_trials["train_IC"].map(lambda v: f"{v:+.4f}"),
            "OOS_IC": gp_trials["OOS_IC"].map(lambda v: f"{v:+.4f}"),
            "OOS NW-t": gp_trials["OOS_NW_t"].map(lambda v: f"{v:+.2f}"),
            "宽松筛": gp_trials["宽松筛"]}).set_index("折")
        gp_gate_p = RESULTS / "gplearn_gate.csv"
        gp_gate_html = ""
        if gp_gate_p.exists():
            gpg = pd.read_csv(gp_gate_p)
            gp_gate_html = "<h3>⑥b GP survivor 严格关（同一 evaluate + 行业中性 + 多重检验关 + DSR + 粗筛关4）</h3>" + table_df(
                pd.DataFrame({
                    "表达式": gpg["表达式"].map(lambda s: s if len(s) <= 46 else s[:46] + "…"),
                    "NW-t": gpg["NW-t"].map(lambda v: f"{v:+.2f}"),
                    "行业中性NW-t": gpg["行业中性NW-t"].map(lambda v: f"{v:+.2f}"),
                    "Δ净夏普": gpg["Δ净夏普"].map(lambda v: f"{v:+.2f}"),
                    "DSR": gpg["DSR"].map(lambda v: f"{v:.3f}"),
                    "严格关": gpg["严格关"]}).set_index(gpg["因子"]))
        gp_verdict = (f"<b>零 survivor（记录在案的诚实结果，非失败）</b>：{n_trials} 次试验后 √(2lnN) 关 = {hurdle:.2f}，"
                      f"宽松筛 {n_fold} 个 → 严格关 0 个。与 GKX2020 的 OOS R² 天花板（月频 ~0.2–0.4%）一致："
                      f"ML 符号回归在本数据/特征/预算下未挖出过严格四关的新独立 alpha。"
                      if n_strict == 0 else
                      f"<b>有 {n_strict} 个 survivor</b> → 须 portfolio_gate4_alpha4 --gp 正式关4 + beta 证伪后方可讨论采纳。")
        gp_html = f"""
<h3>⑥ 轻量 gplearn 符号回归试点（ML 纳入但不大规模；每个表达式评估计一次试验）</h3>
<p class="note">25 个预计算特征（17 batch-4 信号 + 8 辅助）× 299 月 × 150 随机股/月 ≈ 44850 行；
3 折 purged walk-forward（train≤2012/2017/2021 → OOS 2013–17/2018–21/2022–25，purge 末训练月 + 1 月 embargo）；
pop500 × gen8 × 3 折，fitness = 月均 Spearman IC − 0.05·最大秩相关（对 mom+16 信号冗余惩罚）：</p>
{F_GPFIT}
<p class="note">最终关（HLZ 多重检验计全部试验 + Bailey-López de Prado DSR）：</p>
{F_GPHURDLE}
<p class="note"><b>总试验 N_trials = {n_trials}，√(2lnN) 关 = {hurdle:.2f}</b>；宽松筛（|OOS NW-t|≥2 且 train/OOS 同号）{n_fold} 个 → 严格关 {n_strict} 个。
每折 top5（末代种群复评）如下：</p>
{table_df(gp_view)}
{gp_gate_html}
<p class="note">{gp_verdict}</p>
"""
    else:
        gp_html = "<p class='note'>（gplearn 试点结果缺文件 gplearn_pilot_meta.csv）</p>"
    body = f"""
<p class="note"><b>负责人提问</b>：继续寻找因子——一方面直接复用论文/研报/量化竞赛里的因子，另一方面<b>学习构造因子的方法、找到属于自己的因子</b>；
ML 纳入考量但不大规模。本批按四来源构造 <b>17 个新单因子</b>（A 学术 4 / B 研报 3 / C 赛事 3 / <b>D 自有构造 6</b>），
新建共享算子语法 <code>alpha_ops.py</code>（ts_rank/ts_zscore/ts_corr/ts_decay_linear/cs_rank/group_demean 等，含<b>无前视自测</b>：窗口追加任意未来行输出不变）。
走已验证单因子流水线（月频 top3000、含成本 10bp默认、行业中性照妖镜、关1 稳健性、定向净夏普、粗筛关4）→ 4 个 ★ 送<b>正式关4</b>（真实组合权重+target-vol+对冲）→ <b>beta 渠道核验</b>。
另含 B4 波动管理动量（Moreira-Muir 1/σ² 因子级缩放器）、A4 FIP 条件器侧检验、轻量 gplearn 符号回归试点（⑥）。
严格无前视（信号 ≤t、执行 t→t+1、Compustat 固定滞后 PIT、as-of 行业、定向翻<b>原始信号</b>非净收益、<b>绝不对 realized IC 事后翻先验</b>）。
sanity：mom IC {a4.loc['mom','IC']:+.4f}（修复后同批基线；旧 +0.0292 作废）、NW-t {a4.loc['mom','IC_t_NW']:.2f}、纯动量正式关4 净夏普 {gf.loc['动量','净_sharpe']:.3f} 与方向A 逐位相等。</p>
{intuition("<b>本卡核心教学：为什么最佳结果是「动量族内精炼」而不是「新独立 alpha」？</b>"
           f"自有构造的安静动量/日内动量与动量相关 <b>{_mc('安静动量'):.2f}/{_mc('日内动量'):.2f}</b>——几何上，两个信号向量几乎共线，复合只是把动量方向<b>轻微旋转</b>，"
           f"没有增加新的正交维度（对比：小盘隔夜腿与核心相关 {scm4['核心vs小盘腿相关']:.2f}＝真正的新维度）。构造方法＝<b>条件化语法</b>：按成交量/收益来源拆分日、取条件矩——"
           "安静动量只累计低换手日（TO&lt;窗内40分位）的收益：" + F_QUIET +
           "日内动量只累计日内收益（剔除隔夜跳空，L=126 skip21 与动量对齐）：" + F_INTRA +
           f"<b>但修复后 beta 渠道分解不再「健康」</b>：安静动量对冲渠道占比 <b>{_bv4('安静动量','对冲渠道占比','.0%')}</b>（>100%＝近零增益全靠对冲腿交互、信号本身 Δ仅目标波动 {_bv4('安静动量','Δ_仅目标波动')}≈0；batch-3 低波族 {bv3.loc['动量+低波动','对冲渠道占比']*100:.0f}–{bv3.loc['动量+范围波动','对冲渠道占比']*100:.0f}%）；"
           f"日内动量关1 落★、gate4 无其复合（无 beta 分解），其族内精炼证据来自预登记 C1 复合（mom+intra）核心 {_c0_sr:.3f}→{_c1_sr:.3f}（Δ{_c1_d:+.3f}），C1 未单独做信号/对冲归因。"
           "<b>先验纪律</b>：本批 8 个因子实测方向与文献先验相反（C 赛事 3 个全错）——大盘月频口径下小盘/日频异象先验失效是常态，"
           "我们<b>绝不按 realized IC 事后翻先验</b>（那是数据窥探），方向错就是不过关。")}
<h3>① 单因子 + 关1 稳健性 + 经济方向 + 粗筛关4（4 个 ★）</h3>
{table_df(gate_tbl)}
<p class="note"><b>自有构造 D（修复后分化）</b>：安静动量入★（IC {a4.loc['quiet_mom','IC']:+.4f}、NW-t {a4.loc['quiet_mom','IC_t_NW']:.2f}、换手 {a4.loc['quiet_mom','turnover']:.3f}）；
日内动量（IC {a4.loc['intra_mom','IC']:+.4f}、NW-t {a4.loc['intra_mom','IC_t_NW']:.2f}<3 <b>落★</b>、换手 <b>{a4.loc['intra_mom','turnover']:.3f}</b>）——经济方向正确（正）、行业中性后 NW-t <b>{_intra_word}</b>，但单因子稳健性下修。
<b>B 研报反转对</b>统计强显著（量价背离 NW-t {a4.loc['pv_diverge','IC_t_NW']:.2f}、换手拆分反转 {a4.loc['to_split_rev','IC_t_NW']:.2f}）但换手 0.88/0.83 极高。
<b>C 赛事 3 个全部方向错</b>（wq_alpha40 NW-t {a4.loc['wq_alpha40','IC_t_NW']:.2f} 全场最强但先验 −1 实测 +IC；clv_mom/to_zscore 同）——竞赛公式在大盘月频口径下先验失效。
<b>诚实不过关</b>：经营杠杆（NW-t {a4.loc['op_lev','IC_t_NW']:.2f}、覆盖 {a4.loc['op_lev','coverage']:.3f} 全场最低、行业中性后塌缩＝行业押注）、FIP（NW-t {a4.loc['fip_id','IC_t_NW']:.2f}，但作条件器显著见⑤）、跳跃度（NW-t {a4.loc['jumpiness','IC_t_NW']:.2f}）。
显著性 raw 仅供透明，<b>关决策用正交 MAX 版</b>（salience_orth NW-t {a4.loc['salience_orth','IC_t_NW']:.2f} 但方向反）。低波族强制 beta 证伪名单（salience/salience_orth/jumpiness）本批均未过粗筛★。</p>
<h3>② 按四来源聚合（粗筛视角）</h3>
{table_df(a4s)}
<p class="note">B 2 个 ★、D 1 个 ★（安静动量；日内动量关1下修落★）初判「能」；A/C 统计显著但<b>方向错或无增量</b>判「弱」。但正式关4 将再次检验：D 安静动量边际近零且靠对冲、日内动量落★（见③④）。</p>
<h3>③ 正式关4（真实组合权重 + target-vol + 对冲）：B 反转对失败，D 安静动量近零边际、intra 落★</h3>
{table_df(g_tbl)}
<p class="note"><b>B 研报反转对失败</b>：动量+量价背离 Δ<b>{gf.loc['动量+量价背离','Δ净夏普']:+.3f}</b>、动量+换手拆分反转 Δ<b>{gf.loc['动量+换手拆分反转','Δ净夏普']:+.3f}</b>（粗筛 +0.12/+0.06）——
换手 {gf.loc['动量+量价背离','换手']*100:.0f}%/{gf.loc['动量+换手拆分反转','换手']*100:.0f}% 被成本杀 + 彼此相关 {corr4.loc['pv_diverge','to_split_rev']:.3f} 冗余 + 稀释核心 beta（{bv.loc['动量+量价背离','未缩放LS_beta']:.3f}/{bv.loc['动量+换手拆分反转','未缩放LS_beta']:.3f} vs 纯动量 {bv.loc['动量','未缩放LS_beta']:.3f}）。
<b>D 自有动量族（修复后分化）</b>：动量+安静动量 Δ<b>{gf.loc['动量+安静动量','Δ净夏普']:+.3f}</b>（净夏普 {gf.loc['动量','净_sharpe']:.3f}→{gf.loc['动量+安静动量','净_sharpe']:.3f}、MDD {gf.loc['动量','净_mdd']*100:.1f}%→{gf.loc['动量+安静动量','净_mdd']*100:.1f}%，近零、靠对冲）；
日内动量关1 落★、gate4 未含其复合，但<b>预登记 C1 复合（mom+intra）核心 {_c0_sr:.3f}→{_c1_sr:.3f}（Δ{_c1_d:+.3f}）＝族内精炼在复合层面有效</b>。
「全部候选」Δ{gf.loc['动量+全部候选','Δ净夏普']:+.3f} 反<b>低于</b>单安静动量——冗余稀释坐实「一个动量族押注」。</p>
<h3>④ beta 渠道核验（只读 FF 回归）：安静动量近零增益全靠对冲，intra 落★无分解</h3>
{table_df(bv_tbl)}
<p class="note"><b>与 batch-3 低波族的异同</b>：安静动量复合未缩放 LS 市场 beta <b>{bv.loc['动量+安静动量','未缩放LS_beta']:.2f}</b>≈纯动量 {bv.loc['动量','未缩放LS_beta']:.2f}（不是结构性做空市场的 BAB 押注），
但其对冲渠道占比 <b>{_bv4('安静动量','对冲渠道占比','.0%')}</b>（>100%＝近零增益全靠对冲腿交互、信号本身 Δ仅目标波动 {_bv4('安静动量','Δ_仅目标波动')}≈0；batch-3 低波族 {bv3.loc['动量+低波动','对冲渠道占比']*100:.0f}–{bv3.loc['动量+范围波动','对冲渠道占比']*100:.0f}%）。日内动量落★无 gate4 分解。
这是协方差渠道教训第 4 次出现（IPCA/合成/batch-3/batch-4）：<b>粗筛正边际 + 复合改善都不等于单因子选股 alpha</b>（旧批「健康真选股」宣称作废）。
成分相关：quiet_mom/intra_mom 与动量 {_mc('安静动量'):.2f}/{_mc('日内动量'):.2f}＝<b>动量族内精炼，非独立分散腿</b>。</p>
<h3>⑤ B4 波动管理动量（因子级缩放器）+ A4 FIP 条件器</h3>
{table_df(b4_tbl)}
<p class="note">Moreira-Muir 1/σ²（c_t=σ̂² 的 expanding 过去均值，无前视）净夏普 <b>{b4.loc['MoreiraMuir_1overσ2','净_sharpe']:.3f}</b> ≈ 方向A 1/σ <b>{b4.loc['方向A_1overσ','净_sharpe']:.3f}</b>——无夏普优势，
靠更高杠杆（{b4.loc['MoreiraMuir_1overσ2','平均杠杆']:.2f} vs {b4.loc['方向A_1overσ','平均杠杆']:.2f}）与更深回撤（{b4.loc['MoreiraMuir_1overσ2','净_mdd']*100:.1f}% vs {b4.loc['方向A_1overσ','净_mdd']*100:.1f}%）换更高年化。
择时回归 α(月) NW-t +3.31 显著但无夏普边际 → <b>overlay 变体非新腿，保留方向A 1/σ</b>。</p>
{F_MM}
{table_df(fip_tbl)}
<p class="note"><b>FIP 确认</b>（frog-in-the-pan, Da-Gur-Warachka 2014）：低 ID（连续信息）动量 LS 年化 {fip.loc['低ID','动量LS_ann']*100:.1f}%（NW-t {fip.loc['低ID','NW_t']:.2f}）、
高 ID（离散/跳跃信息）{fip.loc['高ID','动量LS_ann']*100:.1f}%（NW-t {fip.loc['高ID','NW_t']:.2f}）；高−低 spread NW-t <b>{fip.loc['高−低spread','NW_t']:.2f}</b> 显著为负＝信息离散度越高动量越弱。
fip_id 作独立信号弱（不过关1）但作<b>动量条件器</b>显著——与 quiet_mom/intra_mom 同属动量族精炼（条件化倾斜），不造第 18 因子。</p>
{gp_html}
{img(RESULTS / "portfolio_gate4_alpha4_u3000.png")}
{img(RESULTS / "alpha4_ls.png")}
<div class="verdict"><b>按来源 meta 判定（回答负责人）：本批 D 自有动量族的族内精炼在预登记 C1 复合层面有效（日内动量关1落★、安静动量近零靠对冲），属核心增强而非新独立 alpha。</b><br>
<b>A 学术论文</b>：4 因子 2 过关1 但 0 候选（价格延迟/显著性正交方向反；经营杠杆行业押注；FIP 转条件器）→ 弱。<br>
<b>B 机构研报</b>：反转对统计强显著但正式关4 双双失败（成本+冗余+稀释 beta）→ 粗筛「能」被正式关4 推翻。<br>
<b>C 量化赛事</b>：3 个全部方向错（先验在大盘月频口径失效）→ 弱。<br>
<b>D 自有构造</b>：安静动量正式 Δ{_gf4('安静动量','Δ净夏普')}（近零、靠对冲）、日内动量关1 落★（预登记 C1 复合 Δ{_c1_d:+.3f} 证族内精炼）→ <b>复合层面族内精炼有效，与动量相关 {_mc('安静动量'):.2f}/{_mc('日内动量'):.2f}＝非独立腿</b>。<br>
<b>gplearn 轻量试点</b>：见⑥（试验计数 + DSR 严格关，诚实记录）。<br>
<b>核心可交易腿仍是方向A（净夏普 {gf.loc['动量','净_sharpe']:.2f}）；唯一真独立分散腿仍是隔夜反转小盘（§18）。是否采纳 intra_mom/quiet_mom 动量增强属重大方向决策，须负责人拍板（本批不擅自采纳）。</b></div>
"""
    return card("batch-4 四来源+自有", "mix", "batch-4 · 17 因子（11 复用 + 6 自有构造）+ 正式关4 + beta 核验 + B4/FIP + 轻量 gplearn 试点", body)


def multifactor_flagship_card():
    # batch-5 旗舰：stats 为 flat 表（核心×成本×小盘权重），meta 为 index+value（含字符串须 to_numeric）
    st = pd.read_csv(RESULTS / "portfolio_mf_strategy_stats_u3000.csv")
    cr = pd.read_csv(RESULTS / "portfolio_mf_strategy_corr_u3000.csv")
    meta = pd.to_numeric(pd.read_csv(RESULTS / "portfolio_mf_strategy_meta_u3000.csv",
                                     index_col=0)["value"], errors="coerce")
    sl = pd.read_csv(RESULTS / "slippage_sensitivity_single_u3000.csv", index_col=0)
    grid_tbls = ""
    for cost in ("10bp默认", "15bp参照"):
        g = st[st["成本"] == cost].pivot(index="核心", columns="小盘权重", values="净夏普")
        g.columns = [f"小盘腿{w*100:.0f}%" for w in g.columns]
        grid_tbls += (f"<h3>净夏普网格 · {cost}（行=核心，列=小盘腿资本权重）</h3>"
                      + table_df(g.map(lambda v: f"{v:.3f}")))
    fl = st[(st["核心"] == "C1动量+日内") & (st["成本"] == "10bp默认") & (st["小盘权重"] == 0.2)].iloc[0]
    fl15 = st[(st["核心"] == "C1动量+日内") & (st["成本"] == "15bp参照") & (st["小盘权重"] == 0.2)].iloc[0]
    w30 = st[(st["核心"] == "C1动量+日内") & (st["成本"] == "10bp默认") & (st["小盘权重"] == 0.3)].iloc[0]
    c2 = st[(st["核心"] == "C2动量+日内+盈利tilt") & (st["成本"] == "10bp默认") & (st["小盘权重"] == 0.2)].iloc[0]
    c0w0 = st[(st["核心"] == "C0纯动量核心") & (st["成本"] == "15bp参照") & (st["小盘权重"] == 0.0)].iloc[0]
    cp = cr.pivot(index="核心", columns="成本", values="核心vs小盘腿相关").map(lambda v: f"{v:+.3f}")
    body = f"""
<p class="note"><b>负责人「把已验证的部件组装成旗舰策略」落地（batch-5）。</b>架构两条线：
<b>核心＝信号级复合</b>（C0=纯动量；C1=动量0.5+日内动量0.5；C2=动量0.5+日内0.4+现金经营盈利tilt0.1）→ 十分位等权多空 →
target-vol（σ12%/帽1.5/过去126日）→ 合成股指对冲（36月滚动beta）→ 核心净收益；
<b>腿＝独立隔夜反转小盘腿</b>（1000–3000 带、月频、t+1 开盘执行、腿本身无 overlay）→ 与核心做<b>资本级混合</b>。
严格无前视同前各卡（信号 ≤t、σ̂≤t、beta shift(1)、市值滞后、tot_ret 含退市）。
<b>成本约定（2026-11-16 起）</b>：负责人拍板<b>新默认单边 10bp（整体当滑点）</b>，历史各批@15bp 保留作参照；
本卡两档并列，另附 0/10/15bp 滑点敏感性（⑤）。净=毛−2·c·换手。</p>
{intuition("<b>为什么是资本级混合而不是信号级复合（本卡与关4 的本质区别）</b>：核心与腿都是<b>零投资多空超额收益流</b>，"
           "按资本权重线性叠加（不是把信号 z 得分掺在一起再排序）：" + F_LEG +
           "隔夜反转腿与核心经济机制正交（趋势延续 vs 开盘情绪回吐），月净收益相关≈0（见③）＝<b>真正的新维度</b>，"
           "20% 资本权重即可抬升组合夏普；而 batch-4 的日内动量与动量相关 0.80＝族内精炼，只能走信号级复合进核心。"
           "<b>两种增强渠道各司其职：族内精炼进核心（C1），正交异象作资本腿。</b>")}
<h3>① 核心 × 小盘腿资本权重 净夏普网格（两档成本）</h3>
{grid_tbls}
<p class="note">三个核心、所有权重下，混入小盘腿都<b>单调抬升净夏普</b>（分散收益真实存在）；C1（动量+日内）全程最优。
Δ 基线说明：Δvs纯动量核心＝对全样本方向A（{fl['净夏普']-fl['Δvs纯动量核心']:.3f}@10bp）；Δvs同核心无腿＝对同窗口 w=0（w=0 时恰为 0）。</p>
<h3>② 旗舰配置：C1动量+日内 + 20% 小盘腿 @10bp（当前最佳交付）</h3>
<div class="verdict"><b>旗舰净夏普 {fl['净夏普']:.3f}</b>、净年化 <b>{fl['净年化']*100:.1f}%</b>、净MDD <b>{fl['净MDD']*100:.1f}%</b>、
净CVaR95 <b>{fl['净CVaR95']*100:.2f}%</b>、Δvs纯动量核心（方向A）<b>{fl['Δvs纯动量核心']:+.3f}</b>、Δvs同核心无腿 {fl['Δvs同核心无腿']:+.3f}。
<b>@15bp 参照仍稳健：净夏普 {fl15['净夏普']:.3f}</b>（Δ{fl15['Δvs纯动量核心']:+.3f}）→ 结论不依赖成本档选择。</div>
<h3>③ 核心 vs 小盘腿相关（≈0＝真分散）+ 腿容量</h3>
{table_df(cp)}
<p class="note">C1 核心与腿相关仅 {cr[(cr['核心']=='C1动量+日内') & (cr['成本']=='10bp默认')]['核心vs小盘腿相关'].iloc[0]:+.3f}（C0 略负、C2 略正，均≈0）。
腿 standalone：换手 {meta['小盘腿换手']:.3f}（月频）、成交额中位 <b>${meta['小盘腿成交额中位百万']:.1f}M/日</b>、名数 {meta['小盘腿名数']:.0f}。</p>
<h3>④ 诚实保留（采纳前必读）</h3>
<p class="note"><b>容量受限</b>：腿住在小盘带（${meta['小盘腿成交额中位百万']:.1f}M/日），<b>不能外推大盘、不能提频</b>（§16/§18 已证大盘消失、日频被换手杀）。
<b>20% 是容量审慎而非事后挑最优</b>：30% 权重净夏普略高（{w30['净夏普']:.3f}）但超出小盘容量审慎上限，故旗舰定 20%。
<b>C2 盈利tilt 降夏普、改善回撤</b>：C2+20%@10bp 净夏普 {c2['净夏普']:.3f}（低于 C1）但 MDD {c2['净MDD']*100:.1f}%（更浅）＝风险渠道价值，与关4 结论一致。
<b>采纳须负责人拍板</b>：本卡为研究交付，非擅自上线。</p>
<h3>⑤ 滑点敏感性（单因子净夏普 0/10/15bp；新默认10bp 的依据）</h3>
{table_df(sl)}
{img(RESULTS / "slippage_sensitivity_u3000.png")}
<p class="note">低换手因子对滑点不敏感（动量 {sl.loc['动量(12-1)','无滑点0bp']:.3f}/{sl.loc['动量(12-1)','滑点10bp']:.3f}/{sl.loc['动量(12-1)','参照15bp']:.3f}），
高换手者成本敏感（量价背离 {sl.loc['量价背离','无滑点0bp']:.3f}→{sl.loc['量价背离','参照15bp']:.3f}）→ 10bp 新默认下结论排序不变，旗舰稳健。
<b>sanity</b>：meta 全样本 C0核心@15bp {meta['C0核心净夏普15bp_sanity']:.3f} 与方向A 逐位对齐；网格 w=0 在<b>腿对齐窗口</b>重算
（C0@15bp w0={c0w0['净夏普']:.3f}，与全样本差为窗口差非 bug，故 w=0 的 Δvs纯动量核心≈+0.004 而非恰 0）。</p>
{img(RESULTS / "portfolio_mf_strategy_u3000.png")}
<div class="verdict"><b>判定：多因子旗舰策略＝当前最佳交付。</b>C1动量+日内 核心 + 20% 隔夜小盘腿 @10bp 净夏普 <b>{fl['净夏普']:.3f}</b>
（Δvs方向A <b>{fl['Δvs纯动量核心']:+.3f}</b>，真分散、@15bp 稳健 {fl15['净夏普']:.3f}），MDD/CVaR 同步改善。
核心仍是方向A 族（动量±日内精炼）；小盘腿是容量约束下的分散增强。<b>是否采纳为实盘配置属重大方向决策，须负责人拍板。</b></div>
"""
    return card("多因子旗舰策略", "good", "batch-5 · 多因子旗舰策略（核心复合 + target-vol + 对冲 + 20% 隔夜小盘腿）", body)


def pead_card():
    summ = pd.read_csv(RESULTS / "pead_summary_u3000.csv", index_col=0)
    gate = pd.read_csv(RESULTS / "pead_gate_u3000.csv", index_col=0)
    g4 = pd.read_csv(RESULTS / "pead_gate4_stats_u3000.csv")
    g4f = g4[g4["overlay"] == "+目标波动+对冲"]
    p10 = g4f[g4f["成本"] == "10bp默认"].set_index("复合")
    p15 = g4f[g4f["成本"] == "15bp参照"].set_index("复合")
    bv = pd.read_csv(RESULTS / "pead_beta_verify_u3000.csv", index_col=0)
    band = pd.read_csv(RESULTS / "pead_band_u3000.csv", index_col=0)
    sa = pd.read_csv(RESULTS / "pead_smallcap_sleeve_standalone_u3000.csv", index_col=0)
    sc = pd.read_csv(RESULTS / "pead_smallcap_sleeve_corr_u3000.csv", index_col=0)
    # blend 保存时 index=False → 不带 index_col 读；ΔvsC0/Δvs旗舰 各有 NaN（不适用行）
    bl = pd.read_csv(RESULTS / "pead_smallcap_sleeve_blend_u3000.csv")
    sm = pd.read_csv(RESULTS / "pead_smallcap_sleeve_meta_u3000.csv", index_col=0)["value"]
    smn = pd.to_numeric(sm, errors="coerce")
    gate_tbl = pd.DataFrame({
        "NW-t": gate["NW-t"].map(lambda v: f"{v:.2f}"),
        "子时段同号": gate["子时段同号"], "关1": gate["关1(|NW-t|≥3)"],
        "预期方向": gate["预期方向"], "方向正确": gate["方向正确"],
        "与动量相关": gate["与动量相关"].map(lambda v: f"{v:.3f}"),
        "定向净夏普@10bp": gate["定向净夏普@10bp"].map(lambda v: f"{v:.3f}"),
        "简易关4Δ": gate["简易关4Δ"].map(lambda v: f"{v:+.3f}"), "候选": gate["候选★"]})
    g_tbl = pd.DataFrame({
        "净夏普@10bp": p10["净_sharpe"].map(lambda v: f"{v:.3f}"),
        "Δ净夏普@10bp": p10["Δ净夏普"].map(lambda v: f"{v:+.3f}"),
        "净夏普@15bp": p15["净_sharpe"].map(lambda v: f"{v:.3f}"),
        "Δ净夏普@15bp": p15["Δ净夏普"].map(lambda v: f"{v:+.3f}"),
        "换手": p10["换手"].map(lambda v: f"{v*100:.1f}%")})
    bv_tbl = pd.DataFrame({
        "未缩放LS市场beta": bv["未缩放LS_beta"].map(lambda v: f"{v:.2f}"),
        "未缩放LS市场R²": bv["未缩放LS_R2"].map(lambda v: f"{v:.3f}"),
        "对冲贡献年化": bv["对冲贡献_ann"].map(lambda v: f"{v*100:.1f}%"),
        "Δ仅目标波动": bv["Δ_仅目标波动"].map(lambda v: f"{v:+.3f}"),
        "Δ加对冲": bv["Δ_加对冲"].map(lambda v: f"{v:+.3f}"),
        "对冲渠道占比": bv["对冲渠道占比"].map(lambda v: "" if pd.isna(v) else f"{v*100:.0f}%")})
    band_tbl = pd.DataFrame({
        "IC": band["IC"].map(lambda v: f"{v:+.4f}"), "NW-t": band["NW_t"].map(lambda v: f"{v:.2f}"),
        "净夏普@10bp": band["净夏普@10bp"].map(lambda v: f"{v:.3f}"),
        "换手": band["换手"].map(lambda v: f"{v*100:.1f}%"),
        "月数": band["月数"].map(lambda v: f"{int(v)}")})
    sa_tbl = pd.DataFrame({
        "IC": sa["IC"].map(lambda v: f"{v:+.4f}"), "NW-t": sa["NW_t"].map(lambda v: f"{v:.2f}"),
        "净夏普@10bp": sa["净夏普@10bp"].map(lambda v: f"{v:.3f}"),
        "净夏普@15bp": sa["净夏普@15bp"].map(lambda v: f"{v:.3f}"),
        "换手": sa["换手"].map(lambda v: f"{v*100:.1f}%"),
        "成交额中位($M/日)": sa["成交额中位百万"].map(lambda v: f"{v:.1f}"),
        "名数": sa["名数"].map(lambda v: f"{v:.0f}")})
    blend_tbls = ""
    for cost in ("10bp默认", "15bp参照"):
        B = bl[bl["成本"] == cost]
        bt = pd.DataFrame({
            "净夏普": B["净夏普"].map(lambda v: f"{v:.3f}"),
            "净MDD": B["净MDD"].map(lambda v: f"{v*100:.1f}%"),
            "净CVaR95": B["净CVaR95"].map(lambda v: f"{v*100:.2f}%"),
            "ΔvsC0": B["ΔvsC0"].map(lambda v: "" if pd.isna(v) else f"{v:+.3f}"),
            "Δvs旗舰": B["Δvs旗舰"].map(lambda v: "" if pd.isna(v) else f"{v:+.3f}")},
            index=B["结构"] + " · SUE " + B["SUE权重"].map(lambda v: f"{v*100:.0f}%"))
        blend_tbls += f"<h3>资本混合 · {cost}（空白=该 Δ 不适用该结构）</h3>" + table_df(bt)
    body = f"""
<p class="note"><b>batch-5 新腿检验：PEAD（盈余公告后漂移）/SUE。</b>Foster-Olsen-Shevlin(1984) 季节性随机游走惊喜：
总 ibq（免拆股歧义）季度差分，除以过去 8 季惊喜的标准差（排除当季）；<b>rdq 真 PIT</b>（实际公告日，缺失回退 datadate+固定滞后），
覆盖 {summ.loc['sue','coverage']:.3f}、{int(summ.loc['sue','months'])} 月。走已验证流水线：单因子四关 → 正式关4（真实组合+target-vol+对冲）→
beta 核验 → 市值分带 → 独立小盘 SUE 腿资本混合。新默认单边 10bp，15bp 参照并列。</p>
{intuition("<b>SUE 的构造（为什么是「季节性」随机游走）</b>：盈余有强季节性，故惊喜＝对<b>去年同季</b>的差分而非上季环比："
           + F_SUE +
           "<b>PEAD 机制</b>：市场对盈余信息反应不足，正惊喜后价格继续漂移（Bernard-Thomas 1989）。"
           "但 Chan-Jegadeesh-Lakonishok(1996) 发现动量部分吸收 PEAD——本卡实测 SUE 与动量相关 "
           f"{gate.loc['盈余惊喜SUE','与动量相关']:.3f}（偏高），预示信号级复合难有独立增量；"
           "真正的希望在<b>小盘带</b>（Martineau 2021：PEAD 在大盘消失、小盘存活）与<b>独立信息渠道</b>（资本级腿）。")}
<h3>① SUE 单因子四关（关1 过★，但 corr-mom 偏高）</h3>
{table_df(summ[["IC", "IC_t_NW", "IC_indneu_NW", "net_sharpe", "turnover", "coverage", "IC_00_07", "IC_08_15", "IC_16_25"]])}
{table_df(gate_tbl)}
<p class="note">IC {summ.loc['sue','IC']:+.4f}、NW-t <b>{summ.loc['sue','IC_t_NW']:.2f}</b>、行业中性 NW-t <b>{summ.loc['sue','IC_indneu_NW']:.2f}</b>（不塌缩＝非行业押注）、
3/3 子时段同号、先验方向（+1）正确、定向净夏普@10bp {gate.loc['盈余惊喜SUE','定向净夏普@10bp']:.3f}、简易关4 Δ{gate.loc['盈余惊喜SUE','简易关4Δ']:+.3f} → <b>关1 过★</b>。
<b>但与动量相关 {gate.loc['盈余惊喜SUE','与动量相关']:.3f} 偏高</b>（CJL 1996 部分吸收）。mom sanity：IC {summ.loc['mom','IC']:+.4f}、净夏普 {summ.loc['mom','net_sharpe']:.3f} 对齐基线。</p>
<h3>② 正式关4（信号级复合 + target-vol + 对冲）：全负 → 稀释核心</h3>
{table_df(g_tbl)}
<p class="note">动量+SUE Δ<b>{p10.loc['动量+SUE','Δ净夏普']:+.3f}</b>（@15bp {p15.loc['动量+SUE','Δ净夏普']:+.3f}）、
动量倾斜0.7+SUE Δ<b>{p10.loc['动量倾斜0.7+SUE','Δ净夏普']:+.3f}</b>（@15bp {p15.loc['动量倾斜0.7+SUE','Δ净夏普']:+.3f}）——<b>两档成本全负</b>。
简易关4 的 +0.026 再次被正式关4 推翻（同 batch-2/3 剧本）：弱阿尔法（净 {summ.loc['sue','net_sharpe']:.3f}）稀释强阿尔法，高相关雪上加霜。</p>
<h3>③ beta 核验：这次不是对冲伪影，是真稀释</h3>
{table_df(bv_tbl)}
<p class="note">动量+SUE 未缩放 LS beta {bv.loc['动量+SUE','未缩放LS_beta']:.2f}≈纯动量 {bv.loc['动量','未缩放LS_beta']:.2f}（非 BAB 押注）、
Δ仅目标波动 {bv.loc['动量+SUE','Δ_仅目标波动']:+.3f} 已为负 → 稀释发生在<b>信号本身</b>；对冲渠道占比 NaN（Δ&lt;0 无增益可归因）＝<b>非伪影是真稀释</b>。</p>
<h3>④ 市值分带：大盘消失、小盘存活（Martineau 2021 确认）</h3>
{table_df(band_tbl)}
<p class="note">大盘0–1000 NW-t 仅 {band.loc['大盘0-1000','NW_t']:.2f}（不显著）、净夏普 {band.loc['大盘0-1000','净夏普@10bp']:.3f}；
小盘1000–3000 NW-t <b>{band.loc['小盘1000-3000','NW_t']:.2f}</b>、净夏普 <b>{band.loc['小盘1000-3000','净夏普@10bp']:.3f}</b> → PEAD 住在小盘段，
与 Martineau(2021 JFE) 「大盘 PEAD 消失、小盘存活」一致。motivate 独立小盘 SUE 腿（⑤）。</p>
<h3>⑤ 独立小盘 SUE 腿：standalone + 4×4 相关 + 资本混合</h3>
{table_df(sa_tbl)}
{table_df(sc.map(lambda v: f"{v:+.3f}"))}
<p class="note"><b>独立信息渠道确认</b>：SUE腿 vs 隔夜腿相关仅 <b>{smn['SUE腿vs隔夜腿相关']:+.3f}</b>（两条腿赚不同的钱）、
vs 核心C1 {smn['SUE腿vs核心C1相关']:+.3f}、隔夜腿 vs 核心C1 {sc.loc['隔夜小盘腿','核心C1']:+.3f}。meta 判定：独立={sm['独立']}、有增益={sm['有增益']}。</p>
{blend_tbls}
<p class="note"><b>但资本级无增益</b>：3-way 旗舰+SUE 的 Δvs旗舰 <b>全≤0</b>（最大 {smn['3way最大Δ净夏普@10bp']:+.3f}，20%SUE {smn['3wayΔ净夏普_20%SUE@10bp']:+.3f}@10bp）——
旗舰已含隔夜腿，SUE 腿虽独立却<b>不够强</b>（standalone 净 {sa['净夏普@10bp'].iloc[0]:.3f}），拉低均值超过降方差好处；
2-way C0+SUE 仅微弱正（最大 Δ{bl[bl['结构']=='2-way C0+SUE']['ΔvsC0'].max():+.3f}）且不如直接混隔夜腿（见旗舰卡 C0 网格同权重档）。
容量与隔夜腿<b>共享小盘预算</b>（${smn['SUE腿成交额中位百万']:.1f}M/日、{smn['SUE腿名数']:.0f} 名）。
<b>sanity</b>：反推隔夜腿换手 {smn['反推隔夜腿换手']:.4f} 与旗舰卡 meta 一致；C0核心@15bp {smn['C0核心@15bp_sanity']:.3f}、隔夜腿@15bp {smn['隔夜腿@15bp_sanity']:.3f} 复现。</p>
{img(RESULTS / "pead_ls_u3000.png")}
<div class="verdict"><b>判定：PEAD 是真实异象，但不产出新的独立可投腿 → 不采纳。</b>
单因子关1 过★（NW-t {summ.loc['sue','IC_t_NW']:.2f}、方向正确、行业中性不塌缩、小盘带更强＝Martineau 2021 确认）；
但<b>信号级</b>正式关4 全负（稀释核心，beta 核验证实非伪影）、<b>资本级</b>独立小盘 SUE 腿虽与隔夜腿近零相关（{smn['SUE腿vs隔夜腿相关']:+.3f}＝独立信息渠道）
却 3-way Δ≤0（无增益）。<b>教训【独立≠可投】</b>：新腿须同时满足——够强（standalone 夏普）、与核心够疏、与既有腿独立、<b>且资本混合后真有增益</b>；
SUE 腿只满足「独立」一条。核心仍是方向A 族 + 隔夜小盘腿（见旗舰卡）；PEAD 记录在案为真实异象与教学案例。</div>
"""
    return card("PEAD/SUE 新腿", "mix", "batch-5 · PEAD/SUE 新腿检验（真实异象，独立≠可投）", body)


def recent_reeval_card():
    """batch-6 指令①④：被拒/边缘因子近年窗口重估 + IPCA/AP-tree 近10/15年 + DSR。"""
    rre = pd.read_csv(RESULTS / "recent_reeval_summary_u3000.csv")
    rrm = pd.read_csv(RESULTS / "recent_reeval_meta_u3000.csv", index_col=0)["value"]
    ips = pd.read_csv(RESULTS / "ipca_recent_summary.csv")
    dsr = pd.read_csv(RESULTS / "dsr_recent_summary.csv")
    rre_p = rre.pivot(index="因子", columns="窗口", values="净夏普")[
        ["全样本", "2011起15年", "2016起10年", "2021起5年"]]
    _full = rre[rre["窗口"] == "全样本"].set_index("因子")
    rre_p.insert(0, "来源", _full["来源"])
    rre_p.insert(1, "换手", _full["换手"])
    _flags = set(rrm["近年改善候选"].split(","))
    rre_p["近年改善"] = ["★" if f in _flags else "" for f in rre_p.index]
    rre_fmt = rre_p.copy()
    for c in ["换手", "全样本", "2011起15年", "2016起10年", "2021起5年"]:
        rre_fmt[c] = rre_fmt[c].map(lambda v: f"{v:.3f}")
    ips_fmt = ips.copy()
    for c in ips_fmt.columns:
        if c == "K星":
            ips_fmt[c] = ips_fmt[c].map(lambda v: f"{int(v)}")
        elif ips_fmt[c].dtype.kind == "f":
            ips_fmt[c] = ips_fmt[c].map(lambda v: f"{v:.3f}")
    dsr_v = dsr[["窗口", "选择", "K", "年化夏普", "T月", "DSR_p"]].copy()
    for c in ("K", "T月"):
        dsr_v[c] = dsr_v[c].map(lambda v: f"{int(v)}")
    for c in ("年化夏普", "DSR_p"):
        dsr_v[c] = dsr_v[c].map(lambda v: f"{v:.3f}")
    d15 = dsr[(dsr["窗口"] == "15y") & (dsr["选择"] == "验证集选K*(事前规则)")].iloc[0]
    d10 = dsr[(dsr["窗口"] == "10y") & (dsr["选择"] == "验证集选K*(事前规则)")].iloc[0]
    d15p = dsr[(dsr["窗口"] == "15y") & (dsr["选择"].str.startswith("事后最优"))].iloc[0]
    d15o = dsr[(dsr["窗口"] == "15y") & (dsr["选择"].str.startswith("OLS"))].iloc[0]
    d15m = dsr[(dsr["窗口"] == "15y") & (dsr["选择"].str.startswith("基线"))].iloc[0]
    ap15 = pd.read_csv(RESULTS / "aptree_stats_20220101_s2011.csv", index_col=0)
    ap10 = pd.read_csv(RESULTS / "aptree_stats_20230101_s2016.csv", index_col=0)
    _ap15s = pd.read_csv(RESULTS / "aptree_series_20220101_s2011.csv",
                         index_col=0, parse_dates=True)["AP-tree_SDF"].dropna()
    _apt_to = float(pd.to_numeric(pd.read_csv(RESULTS / "flagship_revisit_meta_u3000.csv",
                                              index_col=0)["value"], errors="coerce")["APtree假设换手"])
    _apn15 = _ap15s - 2 * 0.0010 * _apt_to      # 假设换手（统一双腿口径，R2-N8-B1）
    _apnsr15 = float(_apn15.mean() / _apn15.std() * 12 ** 0.5)
    body = f"""
<p class="note"><b>负责人指令①④（2026-11-17）</b>：「古早的市场和现在的市场肯定差别很大」——把窗口缩到近 10/15 年重测 IPCA/AP-tree 及其他因子；
「不能因为某些因子在某一方面有大的缺陷就直接抛弃」——回访被拒/边缘因子，找原因、换合理维度重估。
<b>哲学</b>：不必对每个关卡太苛刻，因子确实在一方面表现好就有可取之处；很多因子只是在少数年份不契合市场。
<b>纪律不变</b>：定向用经济先验（绝不按实现 IC 挑向）；近年改善≠可采纳，仍须过组合增量关；短窗 DSR 检验力低须标注。
脚本：recent_window_reeval.py / ipca_recent.py / aptree.py --start / dsr_recent.py。成本默认单边 10bp。</p>
<h3>① 全因子四窗口净夏普总览（★＝近年改善：2016+ 净夏普−全样本&gt;0.15 且 2016+&gt;0.30，共 {len(_flags)} 个）</h3>
{table_df(rre_fmt)}
<p class="note"><b>近年真变强</b>（全样本已正 + 近年放大）：低波族 low_vol（{rre_p.loc['low_vol','全样本']:.3f}→{rre_p.loc['low_vol','2021起5年']:.3f}）、
idio_vol（{rre_p.loc['idio_vol','全样本']:.3f}→{rre_p.loc['idio_vol','2021起5年']:.3f}）、range_vol（{rre_p.loc['range_vol','全样本']:.3f}→{rre_p.loc['range_vol','2021起5年']:.3f}）；
动量族 quiet_mom（{rre_p.loc['quiet_mom','全样本']:.3f}→{rre_p.loc['quiet_mom','2021起5年']:.3f}）、intra_mom、raw_momentum（{rre_p.loc['raw_momentum','全样本']:.3f}→{rre_p.loc['raw_momentum','2021起5年']:.3f}）；
<b>net_equity_iss</b>（{rre_p.loc['net_equity_iss','全样本']:.3f}→{rre_p.loc['net_equity_iss','2021起5年']:.3f}，全样本 IC_t {_full.loc['net_equity_iss','IC_t']:.1f}、换手仅 {_full.loc['net_equity_iss','换手']:.3f}）；
high52w、wq_alpha12、pv_diverge、fip_id、rd_q、seas_mom(_hs)。
<b>全窗口死</b>（任何窗口都救不活）：amihud、price_delay、salience_orth、abnormal_to、wq_alpha101、clv_mom、to_zscore、ind_turn_shock、rank_div、bab、qmj_safety、f_score。<b>例外 capital_inv</b>：15年窗 {rre_p.loc['capital_inv','2011起15年']:+.3f} 为正（10年/5年仍负）→ 非全窗死，但无一致近年改善，不翻案（R2-G-3）。
<b>wq_alpha40 反向描述性</b>：全样本 {rre_p.loc['wq_alpha40反向','全样本']:.3f}（先验 −1 版 {rre_p.loc['wq_alpha40','全样本']:.3f}）、2021+ {rre_p.loc['wq_alpha40反向','2021起5年']:.3f}——先验可能错了，
但事后翻向违反纪律 → 「batch-6 回访拼腿」卡用 <b>walk-forward 符号学习</b>裁决。</p>
<h3>② IPCA 近 10/15 年（L=18，验证集选 K；「IPCA最佳净夏普」列＝事后最优 K，描述性、双重选择）</h3>
{table_df(ips_fmt)}
<h3>③ DSR 多重检验折扣（Bailey-López de Prado 2014；N试验=10 个 K 网格）</h3>
{intuition("<b>DSR 在防什么</b>：扫了 N 个 K 再挑最好的，样本内夏普必然虚高。DSR 把「N 次纯噪声试验的期望最大夏普」SR₀ 当零假设，"
           "再按偏度/峰度修正夏普估计的抽样误差：" + F_DSR +
           "<b>诚实口径＝事前规则（验证集选 K*）</b>；「事后最优 K」是双重选择（先挑 K 再算 DSR），只能作描述性参照，不能当通过证据。")}
{table_df(dsr_v)}
<p class="note"><b>15y 诚实 K*={int(d15['K'])}：年化夏普 {d15['年化夏普']:.3f}、DSR_p {d15['DSR_p']:.3f} → {'通过' if d15['DSR_p'] >= 0.95 else '失败'}</b>（阈值 p≥0.95）；
事后最优 K={int(d15p['K'])} 的 {d15p['年化夏普']:.3f}/p {d15p['DSR_p']:.3f} → {'通过' if d15p['DSR_p'] >= 0.95 else '失败'}{'，**K*==事后最优（验证集选的就是它），不存在「双重选择」区分**' if int(d15p['K']) == int(d15['K']) else '（双重选择、描述性）'}。
<b>OLS期望+IPCA(K*)协方差 {d15o['年化夏普']:.3f}/p {d15o['DSR_p']:.3f} → {'通过' if d15o['DSR_p'] >= 0.95 else '失败'}</b>（协方差渠道同样过不了 DSR；低秩 Σ 更好求逆→极低波动分散是风险模型价值不是阿尔法预测）。
10y 诚实 K*={int(d10['K'])} p {d10['DSR_p']:.3f} → {'通过' if d10['DSR_p'] >= 0.95 else '失败'}，T={int(d10['T月'])} 月太短、检验力有限。
<b>动量基线（无选择）15y p 也只有 {d15m['DSR_p']:.3f}</b>——短窗下连动量都过不了 DSR，说明 47 月的 DSR 本身检验力低，不能过度解读。
<b>测试 R² 两窗口仍全负</b>（15y {ips.loc[0,'测试R2最小']:.3f}~{ips.loc[0,'测试R2最大']:.3f}；10y {ips.loc[1,'测试R2最小']:.3f}~{ips.loc[1,'测试R2最大']:.3f}）→ <b>IPCA 不是阿尔法引擎</b>判定在近年窗下不变。</p>
<h3>④ AP-tree 近 10/15 年（毛收益；train/val/test 三分，depth=3；15y test 2022–2025 共 47 月、10y test 2023–2025 共 35 月）</h3>
<table><tr><th>15y（2011 起）</th><th>10y（2016 起）</th></tr>
<tr><td>{table(RESULTS / "aptree_stats_20220101_s2011.csv")}</td><td>{table(RESULTS / "aptree_stats_20230101_s2016.csv")}</td></tr></table>
<p class="note">近年窗下 AP-tree SDF 毛夏普 {ap15.loc['AP-tree_SDF','sharpe']:.3f}（15y）/{ap10.loc['AP-tree_SDF','sharpe']:.3f}（10y），
MDD 仅 {ap15.loc['AP-tree_SDF','mdd']*100:.1f}%/{ap10.loc['AP-tree_SDF','mdd']*100:.1f}%，{'仍低于' if ap15.loc['AP-tree_SDF','sharpe'] < ap15.loc['等权(单排序)','sharpe'] else '高于'}等权单排序（{ap15.loc['等权(单排序)','sharpe']:.3f}）——
修复后（拟合/部署归一一致）近年 SDF <b>低于等权单排序/市值权基线，「低波分散层候选」撤销</b>（旧 1.48/2.18 是归一不一致产物）。净年化仅 {ap15.loc['AP-tree_SDF','ann']*100:.1f}%/{ap10.loc['AP-tree_SDF','ann']*100:.1f}%（毛）、窗口短、
假设换手 {_apt_to:.2f} 计成本后净夏普 {_apnsr15:.3f}（见回访拼腿卡 L5）→ 定位是<b>分散层而非阿尔法引擎</b>。</p>
<div class="verdict"><b>判定（指令①④）</b>：近年窗口确实让 {len(_flags)} 个因子变好看（低波族/动量族/净发行最强）——「古早市场≠现在市场」部分成立；
但 <b>IPCA 诚实 K* DSR 15y 失败、R² 仍全负 → 不是阿尔法引擎</b>（协方差渠道真实但属风险模型价值）；AP-tree 近年 SDF 修复后低于简单基线，候选撤销（短窗、毛）。
近年改善的因子进入「回访拼腿」卡做组合增量裁决：<b>wq40 符号学习胜出（新领先候选）</b>，净发行边际、SUE 确认拒绝、BAB 是风险溢价倾斜。</div>
"""
    return card("batch-6 近年窗口重估", "mix", "batch-6 · 近年窗口重估 + IPCA/AP-tree 近10/15年 + DSR（指令①④）", body)


def flagship_opt_card():
    """batch-6 指令②③：两层权重优化（信号层 mom/intra + 资本层 核心/小盘腿）。"""
    fos = pd.read_csv(RESULTS / "flagship_opt_signal_u3000.csv", index_col=0)
    foc = pd.read_csv(RESULTS / "flagship_opt_capital_u3000.csv", index_col=0)
    fom_s = pd.read_csv(RESULTS / "flagship_opt_meta_u3000.csv", index_col=0)["value"]
    fom = pd.to_numeric(fom_s, errors="coerce")
    sig_v = fos[["净_sharpe", "净_ann", "净_mdd", "净夏普2016起", "类型", "平均wm"]]
    cap_v = foc[["净_sharpe", "净_ann", "净_mdd", "类型", "OOS净夏普", "OOSΔvs固定20", "平均w_s"]].copy()
    cap_v["OOSΔvs固定20"] = cap_v["OOSΔvs固定20"].map(
        lambda v: "" if pd.isna(v) else f"{v:+.3f}")
    a4 = fos.loc["A4信号逆波动36月"]
    b31 = foc.loc["B1静态 w_s=0.3"]
    b31_15 = foc.loc["B1静态15bp w_s=0.3"]
    b20 = foc.loc["B1静态 w_s=0.2"]
    b20_15 = foc.loc["B1静态15bp w_s=0.2"]
    fix = foc.loc["固定20%先验(OOS同窗)"]
    body = f"""
<p class="note"><b>负责人指令②③（2026-11-17）</b>：「0.5/0.5 信号权重 + 20% 资本权重能否更好？别把过拟合看得太重，
风险平价/均值-方差/动态载荷都试试，用滚动样本外保可信」；「资金体量小、10bp 滑点合理，大胆提高小盘配比」。
<b>两层 × 两类方法（诚实区分）</b>：A 信号层（核心内部 mom/intra 复合权重 wm）——A1 静态网格（描述性）、A2 滚动择优、A3 滚动 IC 加权、A4 信号逆波动；
B 资本层（核心 net + 小盘腿 net 混合权重 w_s）——B1 静态上扫 0~60%（描述性、容量从宽）、B2 风险平价、B3 滚动最大夏普（Ledoit-Wolf 收缩）、B4 滚动夏普比例。
<b>判据</b>：动态方法一律报 OOS 窗（热身期满后，{fom_s['OOS起点']} 起）与固定 20% 先验<b>同窗</b>对比 Δ；静态网格只作描述性（全样本挑权重＝事后选择）。
所有滚动估计 shift(1) 只用 ≤t−1；动态换仓成本 2c|Δw|。脚本：flagship_optimize.py。</p>
{intuition("<b>逆波动＝两资产风险平价的精确解</b>：两个收益流按「波动倒数」配权，使两边风险贡献相等（ERC）。"
           "信号层 A4 把 wm 交给数据：" + F_IV +
           "intra 腿波动较低 → 获更高权重（平均 wm " + f"{a4['平均wm']:.3f}" + "，经济直觉自洽）。"
           "资本层 B3 是经典均值-方差切线，但 μ̂ 估计误差大，故 Ledoit-Wolf 收缩协方差 + μ 向均值收缩：" + F_MVT +
           "<b>为什么动态资本配比可能反而更差</b>：DeMiguel-Garlappi-Uppal(2009) 证明 1/N 固定权重 OOS 常胜均值-方差——"
           "除非估计窗极长，μ̂/Σ̂ 的估计误差吃掉优化收益；两资产近零相关时固定先验已近最优，动态追近期表现＝高买低卖 + 换仓成本：" + F_REBAL)}
<h3>① 信号层（核心内部 mom/intra；全样本 + 2016+ 子时段）</h3>
{table_df(sig_v)}
<p class="note"><b>A4 逆波动是唯一诚实动态增强</b>：全样本 {a4['净_sharpe']:.4f}（vs 固定 0.5 同表口径 {fos.loc['A1静态 wm=0.5','净_sharpe']:.4f}、
2016+ {a4['净夏普2016起']:.4f}），平均 wm {a4['平均wm']:.3f}，按 OOS 窗择优胜出（meta 信号层OOS最优＝{fom_s['信号层OOS最优']}）。
A2 滚动择优 {fos.loc['A2滚动择优36月','净_sharpe']:.4f}/{fos.loc['A2滚动择优60月','净_sharpe']:.4f} 略逊；A3 IC 加权 {fos.loc['A3滚动IC加权24月','净_sharpe']:.4f} 更差（IC 噪声大）。
A1 静态 wm=0.3 全样本 {fos.loc['A1静态 wm=0.3','净_sharpe']:.4f} 最高但<b>描述性</b>（事后挑权重）。
sanity：C1 核心 {fom['sanity_C1核心10bp']:.4f} / 旗舰 20% {fom['sanity_旗舰20pct10bp']:.4f} 对齐旗舰卡。</p>
<h3>② 资本层（核心/小盘腿；动态报 OOS 同窗 Δvs固定20%）</h3>
{table_df(cap_v)}
<p class="note"><b>动态资本配比 OOS vs 固定 20% 互有胜负（{int((foc['OOSΔvs固定20'].dropna()>0).sum())}胜{int((foc['OOSΔvs固定20'].dropna()<=0).sum())}负；R2-P1-4 动态判定，旧"全输"作废）</b>（同窗 {fix['OOS净夏普']:.4f}）：
B2 风险平价 Δ{foc.loc['B2风险平价36月','OOSΔvs固定20']:+.4f}、B3-36 Δ{foc.loc['B3最大夏普36月','OOSΔvs固定20']:+.4f}、
B3-60 Δ{foc.loc['B3最大夏普60月','OOSΔvs固定20']:+.4f}、B4 Δ{foc.loc['B4夏普比例24月','OOSΔvs固定20']:+.4f}——
B2/B3 小正（≈+0.06~0.07）不抵 B4 大负；逆波动/最大夏普把 w_s 顶到 {foc.loc[['B2风险平价36月','B3最大夏普36月','B3最大夏普60月'],'平均w_s'].min():.2f}~{foc.loc[['B2风险平价36月','B3最大夏普36月','B3最大夏普60月'],'平均w_s'].max():.2f}（平均），过度配置小盘腿 + 换仓成本，与 DeMiguel(2009) 估计误差文献一致。
<b>指令③答案（容量从宽上扫）</b>：B1 静态峰值 w_s=0.3 全样本 {b31['净_sharpe']:.4f}（vs 0.2 的 {b20['净_sharpe']:.4f}），@15bp 仍成立（{b31_15['净_sharpe']:.4f} vs {b20_15['净_sharpe']:.4f}）；
但 0.4+ 回落（0.6 仅 {foc.loc['B1静态 w_s=0.6','净_sharpe']:.4f}）→ <b>30% 是描述性峰值而非「越大越好」</b>，且静态网格＝事后选择。
回访拼腿卡以 A4+30% 为 base 正是采纳「容量从宽」后的先验上移（仍须负责人拍板）。
「候选旗舰2」（{fom_s['信号层OOS最优']}×{fom_s['资本层OOS最优']}）全样本 {fom['候选旗舰2全样本净夏普']:.4f}（Δvs旗舰 {fom['候选旗舰2Δvs旗舰']:+.4f}）≈中性——资本层动态部分无贡献。</p>
{img(RESULTS / "flagship_opt_u3000.png")}
<div class="verdict"><b>判定（指令②③）</b>：信号层采纳 <b>A4 逆波动</b>（唯一诚实动态增强，{a4['净_sharpe']:.3f}，平均 wm {a4['平均wm']:.3f}）；
资本层<b>保留固定先验</b>（动态 OOS 互有胜负、小正不抵大负，文献佐证），小盘配比 20%→30% 属描述性上移、容量从宽下可考虑（负责人⑩-b）。
静态网格一律描述性、不当 OOS 证据。<b>「组合优化肯定能更好」的直觉在信号层成立、在资本层未被 OOS 支持</b>——诚实记录两者。</div>
"""
    return card("batch-6 权重优化", "mix", "batch-6 · 两层权重优化：信号层逆波动胜出 / 资本层动态互有胜负、保留固定先验（指令②③）", body)


def flagship_revisit_card():
    """batch-6 指令④：回访被拒高夏普因子 → 拼腿；头条 wq40 walk-forward 符号学习。"""
    frs = pd.read_csv(RESULTS / "flagship_revisit_stats_u3000.csv", index_col=0)
    frm_s = pd.read_csv(RESULTS / "flagship_revisit_meta_u3000.csv", index_col=0)["value"]
    frm = pd.to_numeric(frm_s, errors="coerce")
    l3c = pd.read_csv(RESULTS / "revisit_l3_check.csv")
    leg_rows = ["L1低波对冲BAB", "L2净发行", "L3wq40学习定向", "L4SUE小盘", "L5APtree_SDF",
                "基线:旗舰C1+20%", "基线:A4+20%", "基线:A4+30%"]
    blend_rows = [f"C1静态 {lg} wx={wx}" for lg in
                  ["L1低波对冲BAB", "L2净发行", "L3wq40学习定向", "L4SUE小盘"]
                  for wx in (0.1, 0.2, 0.3)] + \
                 ["基线:旗舰C1+20%(2010+同窗)", "基线:A4+30%(2010+同窗)"]
    c3_rows = ["C2多资产逆波动36月", "C2b四腿逆波动36月", "C3基线:A4+30%(2022+同窗)"] + \
              [f"C3 APtree{kind} wx={wx}(2022+)" for wx in (0.1, 0.2, 0.3)
               for kind in ("毛", "假设成本")]
    leg_v = frs.loc[leg_rows, ["净_sharpe", "净_ann", "净_mdd", "净夏普2016起", "换手", "beta残留", "毛夏普"]]
    blend_v = frs.loc[blend_rows, ["净_sharpe", "净_ann", "净_mdd", "净夏普2016起",
                                   "同窗base夏普", "Δvs基线", "腿相关"]].copy()
    blend_v["Δvs基线"] = blend_v["Δvs基线"].map(lambda v: "" if pd.isna(v) else f"{v:+.3f}")
    c3_v = frs.loc[c3_rows, ["净_sharpe", "净_ann", "净_mdd", "OOS净夏普", "OOSΔvs基线"]].copy()
    c3_v["OOSΔvs基线"] = c3_v["OOSΔvs基线"].map(lambda v: "" if pd.isna(v) else f"{v:+.3f}")
    l3sub = l3c[l3c["检验"] == "固定wx0.2子时段"][
        ["对象", "值", "净年化", "净MDD", "同窗base夏普", "Δ", "n月"]].rename(
        columns={"对象": "子时段", "值": "净夏普"})
    l3sub_f = l3sub.copy()
    for c in ("净夏普", "同窗base夏普"):
        l3sub_f[c] = l3sub_f[c].map(lambda v: f"{v:.3f}")
    for c in ("净年化", "净MDD"):
        l3sub_f[c] = l3sub_f[c].map(lambda v: f"{v*100:.1f}%")
    l3sub_f["Δ"] = l3sub_f["Δ"].map(lambda v: f"{v:+.3f}")
    l3sub_f["n月"] = l3sub_f["n月"].map(lambda v: f"{int(v)}")
    l3iv = l3c[l3c["检验"].str.contains("逆波动")][
        ["检验", "值", "同窗固定夏普", "Δ", "平均w", "n月"]].rename(columns={"值": "OOS净夏普"})
    l3iv_f = l3iv.copy()
    for c in ("OOS净夏普", "同窗固定夏普", "平均w"):
        l3iv_f[c] = l3iv_f[c].map(lambda v: f"{v:.3f}")
    l3iv_f["Δ"] = l3iv_f["Δ"].map(lambda v: f"{v:+.3f}")
    l3iv_f["n月"] = l3iv_f["n月"].map(lambda v: f"{int(v)}")
    l3cost = l3c[l3c["检验"] == "成本敏感性"][["对象", "值", "净年化", "净MDD", "Δ"]].rename(
        columns={"值": "净夏普"})
    l3cost_f = l3cost.copy()
    l3cost_f["净夏普"] = l3cost_f["净夏普"].map(lambda v: f"{v:.3f}")
    for c in ("净年化", "净MDD"):
        l3cost_f[c] = l3cost_f[c].map(lambda v: f"{v*100:.1f}%")
    l3cost_f["Δ"] = l3cost_f["Δ"].map(lambda v: "" if pd.isna(v) else f"{v:+.3f}")
    mix2 = frs.loc["C1静态 L3wq40学习定向 wx=0.2"]
    mix3 = frs.loc["C1静态 L3wq40学习定向 wx=0.3"]
    bsw = frs.loc["基线:A4+30%(2010+同窗)"]
    fsw = frs.loc["基线:旗舰C1+20%(2010+同窗)"]
    l3 = frs.loc["L3wq40学习定向"]
    corr_core = float(l3c[l3c["对象"] == "L3 vs A4核心"]["值"].iloc[0])
    corr_sl = float(l3c[l3c["对象"] == "L3 vs 小盘隔夜"]["值"].iloc[0])
    corr_base = float(l3c[l3c["对象"] == "L3 vs base(A4+30%)"]["值"].iloc[0])
    n_oos = int(l3sub[l3sub["子时段"] == "全OOS(2010+)"]["n月"].iloc[0])
    body = f"""
<p class="note"><b>负责人指令④（2026-11-17）</b>：「有一些夏普高的策略/因子，再看看有没有值得参考的方向……不能因为某些因子在某一方面有大的缺陷就直接抛弃」。
回访五条被拒/边缘腿：L1 低波对冲 BAB（batch-3 beta 渠道证伪）、L2 净发行（关4 稀释）、L3 wq_alpha40（先验方向错）、L4 SUE 小盘（batch-5 无增益）、L5 AP-tree SDF（修复后低于基线，候选撤销）。
base＝A4 逆波动核心 + 30% 隔夜小盘腿（容量从宽后的先验上移，见权重优化卡）；拼腿 wx∈{{0.1,0.2,0.3}} 静态网格＝<b>描述性</b>。
<b>纪律</b>：L3 用事前规定的 <b>walk-forward 符号学习</b>（训练窗 IC 定符号、OOS 应用），不是事后翻先验。脚本：flagship_revisit.py / revisit_l3_check.py。</p>
{intuition("<b>符号学习 ≠ 事后翻向</b>：batch-4 纪律「绝不对 realized IC 事后翻先验」防的是用全样本结果挑方向（数百次隐含试验）。"
           "walk-forward 规则事前规定：只用训练窗（&lt;2010）IC 均值定符号，OOS（2010+）完全 untouched：" + F_SIGN +
           f"试验次数只有 2（±1），且训练窗 IC {frm['wq40训练窗IC均值']:+.4f} 明确为正 → 学到 +1（WQ 原公式先验 −1 错）。"
           "这是<b>学习规则</b>而非<b>事后选择</b>，多重检验记账诚实（2 试验）。")}
<h3>① 五条回访腿 standalone + 基线（全样本口径；L3 为 2010+ OOS）</h3>
{table_df(leg_v)}
<p class="note">L1 BAB standalone {frs.loc['L1低波对冲BAB','净_sharpe']:.3f} 但 beta 残留 +{frm['L1beta残留']:.3f}（样本内诊断）＝<b>风险溢价倾斜非纯 alpha</b>（负责人⑩-d）；
L2 净发行 {frs.loc['L2净发行','净_sharpe']:.3f}（近年强但全样本弱）；L4 SUE {frs.loc['L4SUE小盘','净_sharpe']:.3f}（确认 batch-5 拒绝）；
L5 APtree 假设换手 {frm['APtree假设换手']:.2f} 计成本后净 {frs.loc['L5APtree_SDF','净_sharpe']:.3f}（毛 {frs.loc['L5APtree_SDF','毛夏普']:.3f}）＝低波分散层。
<b>L3 wq40 学习定向：训练窗 IC {frm['wq40训练窗IC均值']:+.4f} → 学到 +{int(frm['wq40学到符号'])}，2010+ OOS standalone {l3['净_sharpe']:.3f}</b>（年化 {l3['净_ann']*100:.1f}%、MDD {l3['净_mdd']*100:.1f}%、换手 {l3['换手']:.3f}）。</p>
<h3>② 静态拼腿网格（描述性；Δ 对同窗 base，2010+ 同窗 {n_oos} 月）</h3>
{table_df(blend_v)}
<p class="note"><b>头条＝L3 wx=0.2：净夏普 {mix2['净_sharpe']:.3f}</b>（年化 {mix2['净_ann']*100:.1f}%、MDD {mix2['净_mdd']*100:.1f}%、2016+ {mix2['净夏普2016起']:.3f}）：
Δvs同窗 base（A4+30% {bsw['净_sharpe']:.3f}）<b>{mix2['Δvs基线']:+.3f}</b>；Δvs旗舰同窗（{fsw['净_sharpe']:.3f}）<b>{mix2['净_sharpe']-fsw['净_sharpe']:+.3f}</b>。
wx=0.3 → {mix3['净_sharpe']:.3f}（MDD 再降至 {mix3['净_mdd']*100:.1f}%，描述性）。
L3 与 A4 核心相关 <b>{corr_core:+.3f}</b>（低负相关＝独立渠道但非近零）、与小盘腿 {corr_sl:+.3f}、与 base {corr_base:+.3f}。
L1 BAB wx=0.2 全样本 Δ{frs.loc['C1静态 L1低波对冲BAB wx=0.2','Δvs基线']:+.3f} 但属 beta 倾斜（⑩-d）；L2 净发行 wx=0.1 Δ{frs.loc['C1静态 L2净发行 wx=0.1','Δvs基线']:+.3f} 边际；L4 SUE Δ 全负（确认拒绝）。</p>
<h3>③ L3 稳健性补检（revisit_l3_check.py：子时段 / 两资产逆波动 OOS / 成本敏感性）</h3>
{table_df(l3sub_f)}
<p class="note"><b>{'子时段 Δ 全正' if (l3sub['Δ'].iloc[:3] > 0).all() else '子时段 Δ 非全正（2010–15 为负，稳健性论据弱化）'}</b>（2010–2015 {l3sub.iloc[0]['Δ']:+.3f} / 2016–2020 {l3sub.iloc[1]['Δ']:+.3f} / 2021+ {l3sub.iloc[2]['Δ']:+.3f}）→ {'非单一窗口驱动' if (l3sub['Δ'].iloc[:3] > 0).all() else '边际近零、描述性，采纳须负责人拍板'}；2021+ 混合净夏普 {l3sub.iloc[2]['净夏普']:.3f}。</p>
{table_df(l3iv_f)}
<p class="note"><b>动态配比再次输给固定先验</b>：两资产逆波动 36/60 月 OOS（2013+）{l3iv.iloc[0]['OOS净夏普']:.3f}/{l3iv.iloc[1]['OOS净夏普']:.3f} vs 固定 0.2 同窗 {l3iv.iloc[0]['同窗固定夏普']:.3f}（Δ{l3iv.iloc[0]['Δ']:+.3f}）——
逆波动把 w_L3 顶到帽 0.5（平均 {l3iv.iloc[0]['平均w']:.3f}），过度配置（与权重优化卡资本层一致）→ <b>采纳固定 wx 而非动态</b>。</p>
{table_df(l3cost_f)}
<p class="note"><b>成本敏感性</b>：L3 腿单独 @15bp standalone {l3cost.iloc[0]['净夏普']:.3f}、wx0.2 混合 {l3cost.iloc[1]['净夏普']:.3f}（Δ{l3cost.iloc[1]['Δ']:+.3f}，base 仍 10bp＝部分敏感性）→ 成本稳健，但换手 {l3['换手']:.3f} 须便宜执行。</p>
<h3>④ 多资产动态配置（C2/C2b）与 AP-tree 近年拼腿（C3）</h3>
{table_df(c3_v)}
<p class="note">C2 六资产逆波动 OOS {frm['C2_OOS净夏普']:.3f}（Δ{frs.loc['C2多资产逆波动36月','OOSΔvs基线']:+.3f}）、C2b 四腿 {frm['C2b_OOS净夏普']:.3f}（Δ{frs.loc['C2b四腿逆波动36月','OOSΔvs基线']:+.3f}）<b>均失败</b>——多资产动态再次输固定先验。
C3（2022+ 短窗）：base {frs.loc['C3基线:A4+30%(2022+同窗)','净_sharpe']:.3f} → APtree 假设成本 wx=0.3 {frs.loc['C3 APtree假设成本 wx=0.3(2022+)','净_sharpe']:.3f}（MDD {frs.loc['C3基线:A4+30%(2022+同窗)','净_mdd']*100:.1f}%→{frs.loc['C3 APtree假设成本 wx=0.3(2022+)','净_mdd']*100:.1f}%）——增益微小、窗口仅 47 月，不足以采纳。</p>
{img(RESULTS / "flagship_revisit_u3000.png")}
<div class="verdict"><b>判定（指令④）＝新领先候选</b>：<b>A4 逆波动核心 56% + 隔夜小盘 24% + wq40 学习定向 20%</b>（有效资本权重），
2010+ 同窗（{n_oos} 月）净夏普 <b>{mix2['净_sharpe']:.3f}</b>、年化 {mix2['净_ann']*100:.1f}%、MDD {mix2['净_mdd']*100:.1f}%、2016+ {mix2['净夏普2016起']:.3f}、2021+ {l3sub.iloc[2]['净夏普']:.3f}；
Δvs同窗 base {mix2['Δvs基线']:+.3f} / Δvs旗舰同窗 {mix2['净_sharpe']-fsw['净_sharpe']:+.3f}；L3 腿 @15bp 部分敏感性 {l3cost.iloc[1]['净夏普']:.3f}。
<b>诚实保留</b>：wx 网格 3值×4腿＝12 次描述性试验（事后挑权重）；符号学习仅 2 试验但事前规定；逆波动窗 2 试验；换手 {l3['换手']:.3f} 须便宜执行；
L1 BAB 是风险溢价倾斜（⑩-d）非纯 alpha。<b>采纳须负责人⑩拍板（⑩-a A4核心 / ⑩-b 小盘30% / ⑩-c wq40腿20%+先验重述 / ⑩-d BAB倾斜）+ 纸面交易先行。</b></div>
"""
    return card("batch-6 回访拼腿", "good", "batch-6 · 回访被拒高夏普因子 → wq40 符号学习拼腿（新领先候选，指令④）", body)


def sota_additions_card():
    sas = pd.read_csv(RESULTS / "sota_additions_stats_u3000.csv", index_col=0)
    sams = pd.read_csv(RESULTS / "sota_additions_meta_u3000.csv", index_col=0)["value"]
    sam = pd.to_numeric(sams, errors="coerce")
    b2c = pd.read_csv(RESULTS / "sota_b2_check.csv")

    def _t(rows, cols, signed=(), pct=()):
        sub = sas.loc[rows, [c for c in cols if c in sas.columns]]
        out = pd.DataFrame(index=sub.index)
        for c in sub.columns:
            if c in signed:
                out[c] = sub[c].map(lambda v: "" if pd.isna(v) else f"{v:+.3f}")
            elif c in pct:
                out[c] = sub[c].map(lambda v: "" if pd.isna(v) else f"{v*100:.1f}%")
            else:
                out[c] = sub[c].map(lambda v: "" if pd.isna(v) else f"{v:.3f}")
        return table_df(zh(out))

    legs7 = ["腿:high52w", "腿:wq_alpha12", "腿:quiet_mom", "腿:pv_diverge", "腿:seas_mom_hs"]
    blend7 = [f"A拼腿 {lg} wx={wx:.1f}" for lg in
              ["L1低波BAB(风险溢价)", "L2净发行", "L4SUE小盘", "Nhigh52w", "Nwq_alpha12",
               "Nquiet_mom", "Npv_diverge", "Nseas_mom_hs"] for wx in (0.1, 0.2)]
    cores7 = ["核心:B1三信号IV(mom/intra/quiet)", "核心:B2三信号IV(mom/intra/high52w)",
              "核心:B3 A4+0.1安静tilt"]
    swap7 = [f"SOTA换核心 {nm}" for nm in
             ["B1三信号IV(mom/intra/quiet)", "B2三信号IV(mom/intra/high52w)",
              "B3 A4+0.1安静tilt", "C1保留:固定0.5/0.5", "C2保留:A2滚动择优36月"]]
    b2sub = b2c[b2c["检验"] == "子时段"][["对象", "净夏普", "同窗SOTA夏普", "Δ", "净MDD", "n月"]].copy()
    b2sub["Δ"] = b2sub["Δ"].map(lambda v: f"{v:+.3f}")
    b2sub["净MDD"] = b2sub["净MDD"].map(lambda v: f"{v*100:.1f}%")
    b2sub["n月"] = b2sub["n月"].map(lambda v: f"{v:.0f}")
    for c in ["净夏普", "同窗SOTA夏普"]:
        b2sub[c] = b2sub[c].map(lambda v: f"{v:.3f}")
    b2cost = b2c[b2c["检验"] == "成本敏感性"][["对象", "净夏普", "Δ", "净年化", "净MDD"]].copy()
    b2cost["Δ"] = b2cost["Δ"].map(lambda v: f"{v:+.3f}")
    b2cost["净年化"] = b2cost["净年化"].map(lambda v: f"{v*100:.1f}%")
    b2cost["净MDD"] = b2cost["净MDD"].map(lambda v: f"{v*100:.1f}%")
    b2cost["净夏普"] = b2cost["净夏普"].map(lambda v: f"{v:.3f}")
    _corr = float(b2c[b2c["对象"] == "B2 vs A4 核心相关"]["净夏普"].iloc[0])
    _b2same = float(b2c[b2c["对象"] == "B2核心同窗standalone"]["净夏普"].iloc[0])
    _b2 = sas.loc["SOTA换核心 B2三信号IV(mom/intra/high52w)"]
    _b2core = sas.loc["核心:B2三信号IV(mom/intra/high52w)"]
    _l1 = sas.loc["A拼腿 L1低波BAB(风险溢价) wx=0.2"]
    _seas = sas.loc["A拼腿 Nseas_mom_hs wx=0.1"]
    _h52leg = sas.loc["A拼腿 Nhigh52w wx=0.1"]
    body = f"""
<p class="note"><b>batch-7 · 负责人 2026-11-18 晨决策落地。</b>⑩-a <b>采纳 A4 逆波动核心</b>（「如果确实对策略表现的改善是最好的就采用」——条件式预批准，已验证最佳诚实改进）；
<b>保留稍差备选</b>（固定0.5/0.5、A2滚动择优36月）；<b>纸面交易豁免</b>（「纸面交易这些不用管」）；
<b>近年强因子并入 SOTA 检验</b>（「毕竟我们做的是日频策略，时间窗口五年或十年也已经不小了」——日频 5 年≈1260 交易日对信号估计足够；
此前「短窗」保留专指月度 LS 夏普推断的独立观测数＝统计功效问题非数据量）。
<b>SOTA 基线</b>＝A4核心56% + 隔夜小盘24% + wq40学习定向20%（2010+ 同窗 <b>{int(sam['SOTA月数'])} 月</b>，净夏普 <b>{sam['sanity_SOTA']:.4f}</b>，sanity 逐位对齐 batch-6）。
全部同窗对齐、净@10bp、先验定向、无前视。</p>
{intuition("<b>三信号逆波动＝两资产 ERC 的推广（B 层方法）</b>：" + F_IV3 +
           "几何直觉：每个信号对组合波动的贡献相等（风险贡献均分），谁最近更安静就多听谁的。"
           "小例子：σ_mom=20%、σ_intra=10%、σ_52w=15% → 权重 ∝ (1/20,1/10,1/15) 归一 ≈ (0.23,0.46,0.31)。"
           "<b>为什么仍只估 σ 不估 μ</b>：滚动择优/IC加权要预测哪个信号下月更好（μ 极噪，batch-6 A2/A3 已输），"
           "逆波动只响应已实现风险（σ 稳定）——DeMiguel(2009) 估计误差教训的另一面。"
           "<b>两渠道教义再验证</b>：high52w 与动量相关 0.806＝族内精炼 → 作独立资本腿 Δ 负（冗余稀释），"
           "进核心作第三信号 Δ 正（精炼增强）——<b>族内精炼进核心（信号层），正交异象作资本腿</b>（batch-4/5 教义）。")}
<h3>① 近年★新腿 standalone（先验定向；低波族 idio_vol/range_vol 与 L1 同源不重复建腿）</h3>
{_t(legs7, ["净_sharpe", "换手", "净_mdd", "净夏普2016起", "净夏普2021起"], pct=("净_mdd",))}
<h3>② A 资本层拼腿：SOTA + wx·腿（静态描述性，同窗 Δ）</h3>
{_t(blend7, ["净_sharpe", "ΔvsSOTA", "腿相关", "净_mdd", "净夏普2016起", "净夏普2021起", "mix15bp部分"], signed=("ΔvsSOTA", "腿相关"), pct=("净_mdd",))}
<p class="note"><b>L1 BAB 拼腿 Δ 最大（wx0.2 {_l1['ΔvsSOTA']:+.3f}→{_l1['净_sharpe']:.3f}）但与 SOTA 相关 {_l1['腿相关']:+.3f} 偏高 + beta 残留＝风险溢价倾斜非选股 alpha</b>（⑩-d 风险偏好决策，不擅自采纳）。
<b>seas_mom_hs 最独立</b>（相关 {_seas['腿相关']:+.3f}）：wx0.1 Δ{_seas['ΔvsSOTA']:+.3f} 且 <b>MDD {_seas['净_mdd']*100:.1f}% 显著改善</b>（基线 −24.4%）——但 standalone 仅 {sas.loc['腿:seas_mom_hs','净_sharpe']:.3f}、换手 {sas.loc['腿:seas_mom_hs','换手']:.3f} 高、2021+ 稀释（{sas.loc['腿:seas_mom_hs','净夏普2021起']:.3f}）＝风险渠道价值非夏普增强（同 C2 盈利 tilt 故事）。
high52w 作资本腿 Δ{_h52leg['ΔvsSOTA']:+.3f} 负（冗余）；L2 净发行/L4 SUE 在 SOTA 基座上再确认负；wq12/quiet/pv_diverge 边际≈0。</p>
<h3>③ B 信号层扩核心（三信号 ERC，滚动 OOS）→ SOTA 同结构拼腿</h3>
{_t(cores7, ["净_sharpe", "净夏普2016起", "平均w_m", "平均w_i", "平均w_q", "平均w_h"])}
{_t(swap7, ["净_sharpe", "ΔvsSOTA", "核心同窗夏普", "净_mdd", "净夏普2016起", "净夏普2021起"], signed=("ΔvsSOTA",), pct=("净_mdd",))}
<p class="note"><b>B2（mom/intra/high52w）是唯一诚实 OOS 正增强</b>：核心全样本 {_b2core['净_sharpe']:.3f}（A4 {sam['sanity_A4核心']:.3f}），
SOTA 换核心 <b>{_b2['净_sharpe']:.4f}（Δ{_b2['ΔvsSOTA']:+.4f}）</b>，平均权重 mom {_b2core['平均w_m']:.3f}/intra {_b2core['平均w_i']:.3f}/52w {_b2core['平均w_h']:.3f}。
B1（quiet 第三信号）核心虽升（{sas.loc['核心:B1三信号IV(mom/intra/quiet)','净_sharpe']:.3f}）但拼腿 Δ{sas.loc['SOTA换核心 B1三信号IV(mom/intra/quiet)','ΔvsSOTA']:+.3f} 负＝与既有腿交互稀释；B3 tilt ≈中性负。
<b>C 保留备选</b>（负责人要求，非择优）：固定0.5/0.5 → {sas.loc['SOTA换核心 C1保留:固定0.5/0.5','净_sharpe']:.3f}（Δ{sas.loc['SOTA换核心 C1保留:固定0.5/0.5','ΔvsSOTA']:+.3f}，稍差于 A4 符合预期）；A2滚动择优 → {sas.loc['SOTA换核心 C2保留:A2滚动择优36月','净_sharpe']:.3f}（Δ{sas.loc['SOTA换核心 C2保留:A2滚动择优36月','ΔvsSOTA']:+.3f}）。</p>
<h3>④ B2 采纳级核验（子时段 + 成本敏感性 + 族内诊断）</h3>
{table_df(zh(b2sub.set_index("对象")))}
{table_df(zh(b2cost.set_index("对象")))}
<p class="note">B2 核心 vs A4 核心相关 <b>{_corr:+.3f}</b>（族内精炼非新维度）、B2 核心同窗 standalone {_b2same:.3f}。
子时段 Δ 与 @15bp 部分敏感性（B2 核心升 15bp、其余保持 10bp）见上表——采纳前证据链。</p>
{img(RESULTS / "sota_additions_u3000.png")}
<div class="verdict"><b>判定：近年强因子可以并入 SOTA，但渠道要对——B2 三信号逆波动核心（mom/intra/high52w）＝新领先候选 {_b2['净_sharpe']:.3f}（Δ{_b2['ΔvsSOTA']:+.3f}）。</b>
high52w 作资本腿负、进核心正＝两渠道教义再验证；L1 BAB 拼腿 Δ{_l1['ΔvsSOTA']:+.3f} 是 beta/风险溢价渠道（⑩-d）；seas_mom_hs 独立但弱＝MDD 改善候选。
<b>诚实保留</b>：B2 为 3 个 OOS 变体中择优（轻度选择，已记账）；MDD {_b2['净_mdd']*100:.1f}% 略深于基线 −24.4%；2016+ {_b2['净夏普2016起']:.3f} 略低于基线 1.590（2021+ {_b2['净夏普2021起']:.3f} 更高）；窗 2010+ {int(sam['SOTA月数'])} 月。
<b>采纳 B2 核心（⑪）+ L1 BAB（⑩-d）+ seas 小 tilt 须负责人拍板</b>；⑩-a A4 已采纳、⑩-b/c 仍待拍板。</div>
"""
    return card("batch-7 SOTA 并入", "good", "batch-7 · 近年强因子并入 SOTA（B2 三信号逆波动核心＝新领先候选）+ 采纳记录", body)


def batch8_card():
    so2 = pd.read_csv(RESULTS / "sota_optimize2_stats_u3000.csv", index_col=0)
    som2s = pd.read_csv(RESULTS / "sota_optimize2_meta_u3000.csv", index_col=0)["value"]
    som2 = pd.to_numeric(som2s, errors="coerce")
    ss2 = pd.read_csv(RESULTS / "sota_signals2_stats_u3000.csv", index_col=0)
    ssm2s = pd.read_csv(RESULTS / "sota_signals2_meta_u3000.csv", index_col=0)["value"]
    ssm2 = pd.to_numeric(ssm2s, errors="coerce")

    def _t(df, rows, cols, signed=(), pct=()):
        sub = df.loc[[r for r in rows if r in df.index],
                     [c for c in cols if c in df.columns]]
        out = pd.DataFrame(index=sub.index)
        for c in sub.columns:
            if c in signed:
                out[c] = sub[c].map(lambda v: "" if pd.isna(v) else f"{v:+.3f}")
            elif c in pct:
                out[c] = sub[c].map(lambda v: "" if pd.isna(v) else f"{v*100:.1f}%")
            else:
                out[c] = sub[c].map(lambda v: "" if pd.isna(v) else f"{v:.3f}")
        return table_df(zh(out))

    w1rows = [r for r in so2.index if r.startswith("W1 core")]
    w2rows = [r for r in so2.index if r.startswith("W2 ")]
    dcores = [r for r in ss2.index if r.startswith("核心:")]
    dmix = [r for r in ss2.index if r.startswith("拼腿 ")]
    a4_30 = som2s["A4_30pct采纳"] == "是"
    b2_30 = som2s["B2_30pct采纳"] == "是"
    menu = [("O1 稳健", "SOTA基线(A4/24/20)", "已采纳⑩-a")]
    if "W1 coreB2 ws=0.24 w40=0.2" in so2.index:
        menu.append(("O2 进取B2", "W1 coreB2 ws=0.24 w40=0.2", "等⑪拍板"))
    o3 = "W1 coreB2 ws=0.30 w40=0.2" if "W1 coreB2 ws=0.30 w40=0.2" in so2.index else "W1 coreA4 ws=0.30 w40=0.2"
    menu.append(("O3 小盘30%", o3, "30%条件采纳" if (a4_30 or b2_30) else "30%不成立→维持20%"))
    w2bab = so2.loc[[r for r in w2rows if "BAB=0.1" in r or "BAB=0.2" in r]]
    if len(w2bab):
        menu.append(("O4 +BAB溢价", w2bab["净_sharpe"].idxmax(), "风险溢价⑩-d"))
    w2seas = so2.loc[[r for r in w2rows if "BAB=0.0" in r and "seas=0.00" not in r]]
    if len(w2seas):
        menu.append(("O5 +seas回撤", w2seas["净_sharpe"].idxmax(), "MDD渠道"))
    if ssm2s["最佳方案"] in ss2.index:
        menu.append(("O6 信号层最佳", ssm2s["最佳方案"], "等拍板"))
    mrows = []
    for tg, nm, st in menu:
        r = so2.loc[nm] if nm in so2.index else ss2.loc[nm]
        mrows.append(dict(选项=tg, 方案=nm, 净夏普=f"{r['净_sharpe']:.3f}",
                          ΔvsSOTA=f"{r['ΔvsSOTA']:+.3f}" if pd.notna(r.get("ΔvsSOTA")) else "—",
                          净MDD=f"{r['净_mdd']*100:.1f}%",
                          **{"2016+": f"{r['净夏普2016起']:.3f}", "2021+": f"{r['净夏普2021起']:.3f}"},
                          状态=st))
    body = f"""
<p class="note"><b>batch-8 · 负责人「主策略保留若干选项 + 继续组合优化 + 小盘 20→30 有增强就用 30% + 多因子并入比较 + 多路并行找 alpha」。</b>
两路并行：<b>资本层</b>（W1 小盘×wq40 网格 + W2 BAB×seas 多腿）/ <b>信号层</b>（D1–D5 多因子 ERC 核心 + FIP 条件化动量 + V1 成交量条件反转新构造）。
全部 2010+ 同窗 {int(som2['同窗月数'])} 月、净@10bp；静态网格＝描述性（事后选择记账），新核心＝滚动 OOS（shift(1)）。
sanity：SOTA {som2['sanity_SOTA']:.4f} / B2 核心 {som2['sanity_B2核心']:.4f} 逐位复现。</p>
{intuition("<b>FIP 条件化动量（alpha 搜寻）</b>：Da-Gur-Warachka(2014)「温水煮青蛙」——信息连续到达（低 ID）的动量更稳健，"
           "离散跳跃信息（高 ID）的动量易反转。构造 zm_fip = zm·(1−0.5·rank01(ID))，先验 λ=0.5 单值非网格。"
           "<b>V1 成交量条件反转（自有新构造）</b>：高成交量日的价格移动更可能是过度反应（attention/情绪），"
           "故「高量日累计收益−低量日累计收益」取反号作反转信号——条件化语法（按成交量拆分日取条件矩之差）的落地。"
           "<b>多信号 ERC</b>：w_i∝1/σ_i 推广到 4/5 资产，仍只估 σ 不估 μ；高换手因子（pv_diverge/wq12）单飞被成本杀，"
           "但进复合核心后换手由核心整体决定——检验能否「借壳存活」。")}
<h3>① W1 小盘×wq40 权重网格（双核心，描述性）+ 30% 条件采纳判定</h3>
{_t(so2, w1rows, ["净_sharpe", "ΔvsSOTA", "净_mdd", "净夏普2016起", "净夏普2021起"], signed=("ΔvsSOTA",), pct=("净_mdd",))}
<p class="note"><b>30% 条件采纳（负责人预批准「有增强就用」）</b>：A4 核心 Δ{som2['A4_30vs20Δ']:+.4f} → <b>{'采纳 30%' if a4_30 else '维持 20%'}</b>；
B2 核心 Δ{som2['B2_30vs20Δ']:+.4f} → <b>{'采纳 30%' if b2_30 else '维持 20%'}</b>（w_40=0.2 固定，30% vs 20% 同窗对比）。</p>
<h3>② W2 多腿联合网格（BAB×seas）</h3>
{_t(so2, w2rows, ["净_sharpe", "ΔvsSOTA", "净_mdd", "净夏普2016起", "净夏普2021起"], signed=("ΔvsSOTA",), pct=("净_mdd",))}
<p class="note">BAB＝风险溢价倾斜（beta 渠道，⑩-d）；seas＝最独立但弱（MDD 改善渠道）。多腿联合＝描述性，采纳须拍板。</p>
<h3>③ D1–D5 多因子核心 + V1 新构造（滚动 OOS）→ SOTA 结构拼腿</h3>
{_t(ss2, dcores + ["腿:V1成交量条件反转"], ["净_sharpe", "净夏普2016起", "净夏普2021起", "换手"])}
{_t(ss2, dmix, ["净_sharpe", "ΔvsSOTA", "净_mdd", "净夏普2016起", "净夏普2021起"], signed=("ΔvsSOTA",), pct=("净_mdd",))}
<p class="note"><b>信号层最佳＝{ssm2s['最佳方案']}</b>（Δ{ssm2['最佳Δ']:+.4f}）；V1 新构造 standalone {ssm2['V1净夏普']:.3f}（好坏都记，zoo +1）。</p>
<h3>④ 策略选项族（主策略保留若干选项）</h3>
{table_df(pd.DataFrame(mrows))}
{img(RESULTS / "sota_optimize2_u3000.png")}
{img(RESULTS / "sota_signals2_u3000.png")}
<div class="verdict"><b>判定：选项族 O1–O6 并列交付，主策略不锁死单一配置。</b>
O1 稳健（A4/24/20，{so2.loc['SOTA基线(A4/24/20)','净_sharpe']:.3f}）已采纳；30% 小盘条件采纳{'成立' if (a4_30 or b2_30) else '不成立'}（A4 Δ{som2['A4_30vs20Δ']:+.3f}/B2 Δ{som2['B2_30vs20Δ']:+.3f}）；
信号层最佳 {ssm2s['最佳方案']} Δ{ssm2['最佳Δ']:+.3f}。<b>诚实保留</b>：W1/W2 描述性事后选择（网格最大 {so2.loc[[r for r in so2.index if r.startswith('W1 core')],'净_sharpe'].idxmax()}，w40=0.3 超批准须⑩-c 扩展）、D 核心 5 变体择优轻度选择、V1/FIP 单值先验新构造、窗 2010+ {int(som2['同窗月数'])} 月；<b>batch-6 全样本 30% 峰值在 2010+ SOTA 结构不延续</b>。
<b>O2–O6 采纳须负责人拍板（⑪/⑩-b/c/d 延续）。</b></div>
"""
    return card("batch-8 选项族", "good", "batch-8 · 组合优化二轮：策略选项族 + 30%条件采纳 + 多因子核心 + alpha 搜寻", body)


def batch9_card():
    drs = pd.read_csv(RESULTS / "daily_rebalance_stats_u3000.csv", index_col=0)
    drm = pd.read_csv(RESULTS / "daily_rebalance_meta_u3000.csv", index_col=0)["value"]
    drows = [i for i in drs.index if drs.loc[i, "类型"] == "日频调仓"]
    brows = [i for i in drs.index if drs.loc[i, "类型"] != "日频调仓"]
    dbest = drs.loc[drows, "净夏普2016+"].idxmax()

    def _t(rows, cols, signed=()):
        sub = drs.loc[[r for r in rows if r in drs.index],
                      [c for c in cols if c in drs.columns]]
        out = pd.DataFrame(index=sub.index)
        for c in sub.columns:
            if c in signed:
                out[c] = sub[c].map(lambda v: "" if pd.isna(v) else f"{v:+.3f}")
            else:
                out[c] = sub[c].map(lambda v: v if isinstance(v, str) else ("" if pd.isna(v) else f"{v:.3f}"))
        return table_df(zh(out))

    body = f"""
<p class="note"><b>batch-9 · 负责人「日频调仓 + 近10/15年 + 复用/新搜因子（含IPCA/AP-tree）+ 与月频对比；
先写代码→审查→通过才跑」。</b>子智能体因 credit 限额不可用 → 数值级自审 T1–T8（换手等价/无前视探针/
成本时点/月末对齐/秩等价/drift对账）ALL PASS 后运行。引擎：每日收盘打分→持仓1天；qcut 十分位与月频同口径；
to_t=0.25·(Σ|ΔwL|+Σ|ΔwS|)；net=gross−2·c·to_t；overlay=日频target-vol+126日beta对冲；日净→日历月复利→perf(√12)同口径。
wq40d 符号学习：训练&lt;2010 IC {float(drm['wq40d训练IC均值']):+.4f} → {int(drm['wq40d学到符号']):+d}。</p>
<h3>① 日频信号（净@10bp，月聚合夏普；近15年/近10年/2022+）</h3>
{_t(drows, ["日均换手", "净夏普2011+", "净夏普2016+", "净夏普2022+", "净夏普2016+_15bp", "净H夏普2016+"])}
<h3>② 同窗基准：月频SOTA / IPCA K* / AP-tree / drift回锚</h3>
{_t(brows, ["类型", "净夏普2011+", "净夏普2016+", "净夏普2022+", "净夏普2023+"])}
{img(RESULTS / "daily_rebalance_u3000.png")}
<div class="verdict"><b>判定：日频最佳＝{dbest}（2016+ {drs.loc[dbest, '净夏普2016+']:.3f}）vs 月频O2 {drs.loc['月频O2(B2/24/20)', '净夏普2016+']:.3f} / O1 {drs.loc['月频O1(A4/24/20)', '净夏普2016+']:.3f}。</b>
快信号（rev1d/on1d/intra1d）被逐日换手成本吞噬；慢信号（mom/52w/lowvol）成本可控但与月频同源增量有限；
D3 drift回锚＝毛不变＋额外drift成本→实施频率无免费午餐。<b>月频仍是成本最优实施频率</b>；
日频价值在快信号alpha搜索（本批结果如实记录，未产出超越月频SOTA者则不采纳）。
诚实保留：日频逐日to比月频标量口径更严；AP-tree净=毛−2c·0.30假设换手。</div>
"""
    return card("batch-9 日频实验", "mix", "batch-9 · 日频调仓 vs 月频SOTA（近10/15年，含IPCA/AP-tree同窗对比）", body)


def batch10_card():
    cv2s = pd.read_csv(RESULTS / "sota_costv2_stats_u3000.csv")
    wsg = pd.read_csv(RESULTS / "sota_costv2_ws_grid_u3000.csv")
    legcost = cv2s[cv2s["对象"].isin(["小盘腿", "wq40腿", "核心"]) & (cv2s["窗口"] == "全样本")]
    o12 = cv2s[cv2s["对象"].isin(["O1(A4)", "O2(B2)"])]
    sl = legcost[legcost["对象"] == "小盘腿"]
    k1leg = legcost[legcost["K"] == 1e6].set_index("对象")
    o1k1 = o12[(o12["对象"] == "O1(A4)") & (o12["K"] == 1e6)].iloc[0]
    o2k1 = o12[(o12["对象"] == "O2(B2)") & (o12["K"] == 1e6)].iloc[0]
    bestws1 = wsg[wsg["K"] == 1e6].sort_values("净夏普", ascending=False).iloc[0]
    body = f"""
<p class="note"><b>batch-10 · 负责人「滑点假设是否准确？查文献给不同股票合理估计（不乐观不保守），按合理估计重跑原策略看效果与是否调载荷」。</b>
模型：单边成本 c_i = MI_decile·sqrt((K/k)/ADV_i/0.01)。Frazzini-Israel-Moskowitz(2018) 机构级冲击按市值档：
大盘 10.25bp / 小盘 21bp（1998–2013 执行数据，85%永久冲击）；Kissell(2013) 参与率平方根缩放；隔夜腿开盘溢价+2bp（Berkman 2012）。
按名聚合（与平价 2c·to 恒等）。K=$1M/$10M/$100M 单腿名义。</p>
<h3>① 各腿有效单边成本与净夏普（全样本）</h3>
{table_df(zh(legcost.rename(columns={"K": "名义本金K($)"})))}
<h3>② 组合 O1/O2（2010+ 同窗，FIM vs 平价10bp）</h3>
{table_df(zh(o12.rename(columns={"K": "名义本金K($)"})))}
<h3>③ 小盘腿权重网格（FIM 成本下，B2核心，描述性）</h3>
{table_df(zh(wsg.rename(columns={"K": "名义本金K($)"})))}
{img(RESULTS / "sota_costv2_u3000.png")}
<div class="verdict"><b>判定：默认10bp 在小资金下偏乐观——FIM 有效单边成本（$1M 单腿）＝小盘 {k1leg.loc['小盘腿','FIM有效单边成本bp']:.1f}bp /
wq40 {k1leg.loc['wq40腿','FIM有效单边成本bp']:.1f}bp / A4核心 {o1k1['FIM有效单边成本bp']:.1f}bp。</b>
成本对参与率是凸的：低流动性/退市候选名字主导平均成本（中位 ADV 不代表真实成本）。
策略仍成立：O1 {o1k1['FIM净夏普']:.3f} / O2 {o2k1['FIM净夏普']:.3f}
（vs 平价10bp {o1k1['flat10净夏普']:.3f}/{o2k1['flat10净夏普']:.3f}）。
载荷：$1M 小盘网格最优 {bestws1['小盘权重']:.0%}（净夏普 {bestws1['净夏普']:.3f}），$10M+ 降至 10%；wq40 成本最敏感。
本卡已按真实收益月索引重跑并覆盖旧数字；组合默认可用15bp或按名 FIM，V0T/V4 另用总资金逐名权重口径。
诚实保留：参与率缩放近似、开盘溢价为文献点估计、K 为单腿名义假设。</div>
"""
    return card("batch-10 成本模型", "mix", "batch-10 · 滑点假设检验：FIM 冲击×参与率模型 vs 平价10bp", body)


def execution_capacity_card():
    ec = pd.read_csv(RESULTS / "execution_capacity_stats_u3000.csv", index_col=0)
    single = ec[ec["成本口径"] == "单腿$1M近似"]
    total = ec[ec["成本口径"] == "总资金$1M逐名权重"]
    best = single["FIM净夏普"].idxmax()
    best_total = total["FIM净夏普"].idxmax()
    v0 = ec.loc["V0 基线(B2 56/24/20)"]
    v0t = ec.loc["V0T 总资金精确权重基线(56/24/20)"]
    b = ec.loc[best]
    bt = ec.loc[best_total]
    passed = (best != "V0 基线(B2 56/24/20)" and b["FIM净夏普"] > v0["FIM净夏普"]
              and b["FIM有效单边成本bp"] < v0["FIM有效单边成本bp"]
              and min(b["净夏普2016起"], b["净夏普2021起"], b["净夏普2016_2020"]) > 0)
    passed_total = (best_total != "V0T 总资金精确权重基线(56/24/20)"
                    and bt["FIM净夏普"] > v0t["FIM净夏普"]
                    and bt["容量帽触发月占比"] > 0
                    and min(bt["净夏普2016起"], bt["净夏普2021起"], bt["净夏普2016_2020"]) > 0)
    decision = "进入负责人采纳候选" if passed else "不采纳，保留基线"
    if passed_total:
        decision_total = "进入负责人采纳候选"
    elif bt["FIM净夏普"] > v0t["FIM净夏普"] and bt["容量帽触发月占比"] == 0:
        decision_total = "容量帽未触发；仅支持较优静态权重"
    else:
        decision_total = "不采纳动态容量帽"
    body = f"""
<p class="note"><b>方案二 · 执行/容量/成本工程（审计修正版）。</b>首版 V1/V2/V3 错用基线毛收益、V1 持仓收缩、V4 错用整个 size band，
旧变体数字全部作废。修正版：V1 十分位入场/二十分位退出且补足名数；V2 wq40 季末调仓；V3 ADV≥$1M、价≥$5、stale≤20%；
所有变体的持仓、毛收益、覆盖层与 FIM 成本同步重算。全样本逐月名单强一致、基线 LS/覆盖层/open→open 收益复现、缓冲带换手、资本权重计费自测均通过。</p>
<h3>① 两种资金口径分开比较（不可跨口径排名）</h3>
{table_df(zh(ec))}
{img(RESULTS / "execution_capacity_u3000.png")}
<div class="verdict"><b>单腿 $1M 口径：{best} 净夏普 {b['FIM净夏普']:.3f} vs V0 {v0['FIM净夏普']:.3f}，
成本 {b['FIM有效单边成本bp']:.2f} vs {v0['FIM有效单边成本bp']:.2f}bp → {decision}。</b><br>
<b>总资金 $1M 逐名权重口径：{best_total} 净夏普 {bt['FIM净夏普']:.3f} vs V0T {v0t['FIM净夏普']:.3f} → {decision_total}。</b><br>
V4 的 Q=K|Δw| 包含换股与资本权重变化，核心股票腿计 target-vol 杠杆；P50 容量帽同时披露 P90 与触发比例。
所有 V4 容量帽触发均为0：ws=0.24 与 V0T 完全相同，ws=0.20 的改善只能归因于静态 60/20/20，不宣称动态帽有效。
V3 流动性筛选以收益换防御（MDD {ec.loc['V3 流动性筛选(ADV≥$1M+价≥5+stale≤20%)','FIM净MDD']:.2%}、成本 {ec.loc['V3 流动性筛选(ADV≥$1M+价≥5+stale≤20%)','FIM有效单边成本bp']:.2f}bp），保留为防御备选；V1 保留为近期更强的次优备选。</div>
"""
    return card("方案二 执行容量", "good" if passed or passed_total else "mix",
                "方案二 · 执行/容量/成本工程（FIM 口径）", body)


def regime_card():
    rg_at = pd.read_csv(RESULTS / "regime_attrib_stats_u3000.csv")
    rg_sw = pd.read_csv(RESULTS / "regime_switch_stats_u3000.csv", index_col=0)
    rg_cb = pd.read_csv(RESULTS / "regime_condbeta_stats_u3000.csv", index_col=0)
    meta = pd.to_numeric(pd.read_csv(RESULTS / "regime_analysis_meta_u3000.csv", index_col=0)["value"],
                         errors="coerce")
    hi = rg_at[rg_at["regime"] == "高风险(trend<0且vol高)"].set_index("腿")
    other = rg_at[rg_at["regime"] == "其他"].set_index("腿")
    body = f"""
<p class="note"><b>方案三 · regime 条件化与崩溃管理升级（FIM 口径）。</b>针对 O2（B2 核心）2016–2020 弱段：
日频市场累计指数/200日均线−1、126日市场波动 → R1 高风险用 A4、R2 高于截至当月过去0.7分位时 wq40 减半 →
条件 beta 下行加强（Daniel-Moskowitz 2016）。所有阈值均用截至 t 的扩张窗口，未来数据扰动自测通过。
高风险月 {int(meta['高风险月数'])}，高波动月 {int(meta['高波动月数'])}。</p>
<h3>① regime 归因（各腿在不同 regime 的表现）</h3>
{table_df(zh(rg_at))}
<h3>② R1 核心切换 + R2 wq40 减半 vs 固定 O2</h3>
{table_df(zh(rg_sw))}
<h3>③ 条件 beta vs 固定 beta（核心，崩溃管理）</h3>
{table_df(zh(rg_cb))}
{img(RESULTS / "regime_analysis_u3000.png")}
<div class="verdict"><b>判定：R1/R2 不采纳，条件 beta 仅保留备选。</b>高风险月 A4/B2 净夏普分别为
{hi.loc['A4核心','净夏普']:.3f}/{hi.loc['B2核心','净夏普']:.3f}，A4 并未更稳；wq40 在高风险月为
{hi.loc['wq40腿','净夏普']:.3f}，反而高于其他月的 {other.loc['wq40腿','净夏普']:.3f}，减半规则方向被数据否定。
组合切换净夏普 {meta['切换净夏普']:.3f} &lt; 固定 O2 {meta['固定O2净夏普']:.3f}，2016–2020 与 MDD 也未改善。
条件 beta 核心夏普 {rg_cb.loc['B2条件beta核心','FIM净夏普']:.3f} vs {rg_cb.loc['B2固定beta核心','FIM净夏普']:.3f}，
但 MDD {rg_cb.loc['B2条件beta核心','FIM净MDD']:.3f} 未优于 {rg_cb.loc['B2固定beta核心','FIM净MDD']:.3f}，未达崩溃管理门槛。
成本边界：R1 跨核心换仓与 R2 资本再配置的额外交易未计，故切换结果是乐观上界；上界仍失败，拒绝结论稳健。
真衍生品数据列入方案一 P2；当前仅为 mktrf 合成 proxy。</div>
"""
    return card("方案三 regime", "mix", "方案三 · regime 条件化与崩溃管理升级（FIM 口径）", body)


def ipca_improve_card():
    frames, dsr_frames = [], []
    for label in ["long2015", "recent15y", "recent10y"]:
        sp = RESULTS / f"ipca_improve_selected_{label}.csv"
        dp = RESULTS / f"ipca_improve_dsr_{label}.csv"
        if sp.exists():
            frames.append(pd.read_csv(sp))
        if dp.exists():
            dsr_frames.append(pd.read_csv(dp))
    if not frames:
        return card("IPCA 改进实验", "info", "IPCA 改进实验（P0–P3）", "尚未运行。")
    sel = pd.concat(frames, ignore_index=True)
    overall = sel[sel["stage"] == "overall"]
    positive = float((overall["test_pred_r2"] > 0).mean()) if len(overall) else np.nan
    d = pd.concat(dsr_frames, ignore_index=True) if dsr_frames else pd.DataFrame()
    p_overall = d[d["stage"] == "overall"]["DSR_p"].min() if not d.empty else np.nan
    body = f"""
<p class="note"><b>P0–P3 预登记实验（22变体/窗口）。</b>P0 超额收益+常数/历史均值/偏离+秩变换+正确 total/predictive R²；
P1 total+predictive联合目标与60月EWMA风险价格；P2 Huber、缺失指示与训练半窗稳定K；P3仅9个基函数与小型条件β网络。
验证集选参，测试集仅评估；组合按逐名FIM成本。</p>
<h3>事前选择及测试表现</h3>
{table_df(zh(sel))}
{img(RESULTS / "ipca_improve_summary.png")}
<div class="verdict"><b>overall 规则测试 predictive R² 为正窗口占比 {positive:.0%}；overall DSR 最小 p={p_overall:.4f}。</b>
逐窗口变体均由验证集决定，不用测试集选参。total R²（风险结构）与 predictive R²（风险补偿）分开评价；
若 predictive 持续为负或 DSR 不显著，不把 IPCA 当预期收益引擎，仅保留协方差/风险载荷用途。</div>
"""
    return card("IPCA 改进实验", "mix", "IPCA 改进实验（P0–P3）", body)


def main():
    cards = [verdict_card(), momentum_portfolio_card(), fundamentals_ext_card(),
             ipca_full_card(), multifactor_card(),
             alpha_batch_card(), gate4_card(), on_mom_verify_card(), batch2_card(),
             smallcap_leg_card(), batch3_card(), batch4_card(),
             multifactor_flagship_card(), pead_card(),
             recent_reeval_card(), flagship_opt_card(), flagship_revisit_card(),
             sota_additions_card(), batch8_card(), batch9_card(), batch10_card(),
             execution_capacity_card(), regime_card(), ipca_improve_card(),
             ipca_oos_card(), kselect_card(), aptree_card(), fundamentals_card()]

    # R2-P1-9：T0 表若早于审计修复日 → vintage 警告；散文不再宣称"强显著"与校准矛盾
    _t0p = RESULTS / "t0_factor_summary.csv"
    _t0mt = pd.Timestamp(_t0p.stat().st_mtime, unit="s") if _t0p.exists() else None
    _t0stale = _t0mt is not None and _t0mt < pd.Timestamp("2026-11-18")
    _t0 = pd.read_csv(_t0p, index_col=0)
    _a4m = pd.read_csv(RESULTS / "alpha4_summary.csv", index_col=0)
    _t0warn = (f'<p class="note"><b>[vintage 警告] 本表生成于 {_t0mt:%Y-%m-%d %H:%M}，早于 2026-11-18 审计修复'
               f'（原始价 universe/统一成本），数字为修复前口径、待重跑作废。修复后动量：IC {_a4m.loc["mom","IC"]:.4f}、'
               f'月频 NW-t {_a4m.loc["mom","IC_t_NW"]:.2f}&lt;3（见核心结论校准）。</b></p>') if _t0stale else ''
    cards.append(card("T0 单因子", "mix", "单因子检验（top3000，月频，单边10bp默认）",
        _t0warn + table(_t0p) + img(RESULTS / "t0_raw_momentum.png") +
        f'<p class="note">仅<b>原始 12-1 动量</b>统计最强（本表 IC t={_t0.loc["raw_momentum","IC_t"]:.2f}、'
        f'净夏普 {_t0.loc["raw_momentum","net_sharpe"]:.2f}，{"修复前口径" if _t0stale else "当前口径"}），但其多空承受深崩溃'
        f'（2009，当前口径见 target-vol 卡）。残差动量弱（月频 t={_t0.loc["residual_momentum_monthly","IC_t"]:.2f}、日频≈0）；'
        'PS 流动性 beta 无干净溢价；短期反转符号正确但高换手使其成本后为负。结论：一个可用阿尔法（动量）+ 一个择时叠加'
        '（comomentum）；崩溃是必须管理的核心风险。</p>'))

    cards.append(card("IPCA 风险模型", "info", "IPCA 潜因子（样本内，K=4；特征 size,mom,rev,bm,gp；中位数插补）",
        table(RESULTS / "ipca_factor_stats.csv") + img(RESULTS / "ipca_factor_cumulative.png") +
        '<p class="note">样本内拟合：组合 R²≈0.84、个股 R²≈0.03。IPCA 是<b>风险/载荷模型，不是阿尔法'
        '引擎</b>：潜因子给截面定价，但本身不是可交易阿尔法，且符号/旋转跨运行不识别。用于估计特征驱动'
        '贝塔、风险分解 / 张成检验，而非独立策略。样本内 R² 偏乐观。（ipca_run.py 早期拟合，与上方 OOS 组合优化不同。）</p>'))

    _lh = pd.read_csv(RESULTS / "longshort_hedge_stats.csv", index_col=0)
    cards.append(card("想法1 · 对冲", "good", "动量多空 + 合成股指期货市场对冲",
        table(RESULTS / "longshort_hedge_stats.csv") + img(RESULTS / "longshort_hedge.png") +
        f'<p class="note">美股可做空（Reg SHO 融券规则），多空可行。动量多空净：夏普 {_lh.loc["LS_net","sharpe"]:.2f}、最大回撤 '
        f'{_lh.loc["LS_net","mdd"]*100:.1f}%。其滚动市场贝塔均值 <b>-0.39</b>（空腿=高贝塔输家），故贝塔中性化实为<b>做多股指'
        f'期货</b>：对冲后净夏普 <b>{_lh.loc["LS_hedged_net","sharpe"]:.2f}</b>、最大回撤 {_lh.loc["LS_hedged_net","mdd"]*100:.1f}%。对冲改善风险调整收益但<b>不消除'
        '</b>动量崩溃（空腿反弹是特质风险）——仍需目标波动缩放/崩溃管理。此为<b>代理</b>对冲（mktrf）；'
        '真期权/期货对冲需本地没有的衍生品价格数据。</p>'))

    cards.append(targetvol_card())

    cards.append(card("想法2 · 行为", "mix", "隔夜 / 交易间隔反转（行为金融）",
        table(RESULTS / "behavioral_gap_descriptive.csv") +
        table(RESULTS / "behavioral_gap_summary.csv") + img(RESULTS / "behavioral_gap.png") +
        '<p class="note">用户「长间隔→价格变化」的模式<b>存在</b>：周末/假日间隔后隔夜收益抬升'
        '（+10.3bp vs +8.4bp）、日内收益转<b>负</b>（-10.6bp vs +4.9bp）——情绪开盘表达、日内套利'
        '（Lou-Polk-Skouras 2019；Berkman 2012）。截面上累计隔夜收益是<b>反转</b>信号：隔夜反转 IC t=+3.83'
        '（过 Harvey-Liu-Zhu t≥3）、市值中性 IC 仍 +0.011。但可交易十分位价差相对换手太小：月频净夏普'
        '≈0.10（+1.4%/年、换手81%）；周频净为<b>负</b>（-4%/年）。仅长间隔版更弱（t=2.1）。结论：'
        '<b>统计真、成本后经济边际/负</b>（top3000 月/周频）——需日频+便宜开盘执行，或作小倾斜。'
        '累计 IC 稳步上升而净 LS 走平：信号真、钱不真。</p>'))

    refs = """<ul class="refs">
<li>Kelly, B., Pruitt, S., Su, Y. (2019). Characteristics are covariances: A unified model of risk and return. Journal of Financial Economics 134(3):501–524. [IPCA]</li>
<li>CESifo (2020). Are Characteristics Covariances? A Comment on Instrumented Principal Components. Working Paper. ifo.de. [IPCA 循环论证批评]</li>
<li>Bryzgalova, S., Pelger, M., Zhu, J. (2025). Forest through the Trees: Building Cross-Sections of Stock Returns. Journal of Finance 80(5):2447–2506. [AP-tree]</li>
<li>Gu, S., Kelly, B., Xiu, D. (2020). Empirical Asset Pricing via Machine Learning. Review of Financial Studies 33(5):2223–2273. [特征/ML]</li>
<li>Harvey, C., Liu, Y., Zhu, H. (2016). …and the Cross-Section of Expected Returns. RFS 29(1):5–68. [t≥3 多重检验]</li>
<li>Hou, K., Xue, C., Zhang, L. (2020). Replicating Anomalies. RFS 33(5):2019–2133. [市值权+NYSE 断点下多数异象不显著]</li>
<li>Bailey, D., López de Prado, M. (2014). The Deflated Sharpe Ratio. Journal of Portfolio Management 40(5):94–107. [DSR/PBO 防过拟合]</li>
<li>Newey, W., West, K. (1987). A Simple, Positive Semi-definite, HAC Consistent Covariance Matrix. Econometrica 55(3):703–708. [NW-t]</li>
<li>McLean, R., Pontiff, J. (2016). Does Academic Research Destroy Stock Return Predictability? JF 71(1):5–32. [发表后衰减]</li>
<li>Novy-Marx, R., Velikov, M. (2016). A Taxonomy of Anomalies and Their Trading Costs. RFS 29(1):104–147. [交易成本/降换手]</li>
<li>Barroso, P., Santa-Clara, P. (2015). Momentum has its moments. JFE 116(1):111–120；Daniel, K., Moskowitz, T. (2016). Momentum crashes. JFE 122(2):221–247. [崩溃/target-vol]</li>
<li>Moreira, A., Muir, T. (2017). Volatility-Managed Portfolios. Journal of Finance 72(4):1611–1644. [波动缩放一般化]</li>
<li>Lou, D., Polk, C., Skouras, S. (2019). A tug of war: Overnight versus intraday expected returns. JFE 134(1):192–213. [想法2]</li>
<li>Berkman, H., Koch, P., Tuttle, L., Zhang, Y. (2012). Paying Attention: Overnight Returns and the Hidden Cost of Buying at the Open. JFQA 47(4):715–41. [想法2 情绪]</li>
<li>Blitz, D., Huij, J., Martens, M. (2011). Residual momentum. Journal of Empirical Finance 18(3):506–521；Pástor, L., Stambaugh, R. (2003). Liquidity Risk and Expected Stock Returns. JPE 111(3):642–685. [T0]</li>
<li>Basu, S. (1977). Investment Performance of Common Stocks in Relation to Their Price-Earnings Ratios. JF 32(3):663–682；Fama, E., French, K. (1992). The Cross-Section of Expected Stock Returns. JF 47(2):427–465. [EP/账面市值比]</li>
<li>Novy-Marx, R. (2013). The Other Side of Value: The Gross Profitability Premium. JFE 108(1):1–28；Asness, C., Frazzini, A., Pedersen, L. (2019). Quality Minus Junk. Review of Accounting Studies 24(1):34–112. [ROE/ROA/QMJ 质量]</li>
<li>Sloan, R. (1996). Do Stock Prices Fully Reflect Information in Accruals and Cash Flows about Future Earnings? Accounting Review 71(3):289–315；Richardson, S., Sloan, R., Soliman, M., Tuna, I. (2005). Accrual Reliability, Earnings Persistence and Stock Prices. JAE 39(3):437–485. [应计/CFO/资产负债表应计]</li>
<li>Hou, K., Xue, C., Zhang, L. (2015). Digesting Anomalies: An Investment Approach. RFS 28(3):650–705. [q 因子/投资/盈利]</li>
<li>Pontiff, J., Woodgate, A. (2008). Share Issuance and Cross-Sectional Returns. JF 63(4):1653–1685；Cooper, M., Gulen, H., Schill, M. (2008). Asset Growth and the Cross-Section of Stock Returns. JF 63(4):1609–1651. [净股票发行/资产增长]</li>
<li>Moskowitz, T., Grinblatt, M. (1999). Do Industries Explain Momentum? JF 54(4):1249–1290. [行业中性照妖镜]</li>
<li>Green, J., Hand, J., Zhang, X. (2017). The Characteristics that Provide Independent Information about Average U.S. Monthly Stock Returns. RFS 30(12):4382–4436；Ball, R., Gerakos, J., Linnainmaa, J., Nikolaev, V. (2015). Deflating Profitability. JFE 116(2):227–248. [特征独立信息/盈利能力]</li>
<li>Koh, P.-S., Reeb, D. (2015). Missing R&D. Journal of Accounting and Economics 60(1):73–94. [rd_at 零填缺失 R&D 有偏]</li>
<li>Chen, Q., Welch, I. (2026). What Useful Alphas? Working Paper arXiv:2607.06502. [新 alpha 筛选筛子：约 200 异象 2005 后大市值池几乎全灭，仅 7 幸存者]</li>
<li>Ball, R., Gerakos, J., Linnainmaa, J., Nikolaev, V. (2020). Cash-based operating profitability and the cross-section of stock returns. Journal of Financial Economics 136(2):331–352. [cash_op/cash_op_q：现金 OP 预测更强]</li>
<li>Foster, G., Olsen, C., Shevlin, T. (1984). Earnings Releases, Anomalies, and the Behavior of Security Returns. Accounting Review 59(4):574–603；Bernard, V., Thomas, J. (1989). Post-Earnings-Announcement Drift: Delayed Price Response or Risk Premium? Journal of Accounting Research 27:1–36. [sue/PEAD]</li>
<li>Chan, L., Jegadeesh, N., Lakonishok, J. (1996). Momentum Strategies. Journal of Finance 51(5):1681–1713. [动量部分吸收 PEAD：SUE 与动量高相关]</li>
<li>Martineau, M. (2021). The evolution of the post-earnings-announcement drift. Journal of Financial Economics 141(2):725–749. [PEAD 大盘消失、小盘存活]</li>
<li>Heston, S., Sadka, R. (2008). Seasonality in the Cross-Section of Stock Returns. Journal of Financial Economics 87(2):418–445. [seas_mom 同日历月季节动量期限修正]</li>
<li>Davis, J., Fama, E., French, K. (2000). Characteristics, Covariances, and Average Returns: 1929 to 1997. Journal of Finance 55(1):389–406. [bm_p 优先股按赎回/清算价值精修账面权益]</li>
<li>Ledoit, O., Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. Journal of Multivariate Analysis 88(2):365–411. [batch-6 B3 滚动最大夏普的收缩协方差]</li>
<li>DeMiguel, V., Garlappi, L., Uppal, R. (2009). Optimal versus naive diversification: How inefficient is the 1/N portfolio strategy? Review of Financial Studies 22(5):1915–1953. [batch-6 资本层动态配置 OOS 输固定先验＝估计误差文献佐证]</li>
</ul>"""

    html = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ALPHA STRATEGY — 回测结果仪表盘</title><style>{CSS}</style>{HEAD_MATHJAX}</head><body><div class="wrap">
<h1>ALPHA STRATEGY — 回测结果仪表盘</h1>
<div class="sub">CRSP 美股 2000–2025 · top3000 股票池 · 除注明外月频 · 成本单边默认10bp（2026-11-16 起，整体当滑点；历史各批@15bp 保留参照）
（净=毛−2·c·换手）· 无前视 · tot_ret（含退市）· 仅衍生结果入库、原始授权数据绝不入库 ·
图表离线内嵌，公式用本地 MathJax（CDN 回退）· 生成于 {pd.Timestamp.now():%Y-%m-%d}</div>
{''.join(cards)}
<div class="card"><span class="tag info">约定与参考文献</span>
<h2>如何阅读 / 注意事项</h2>
<p class="note">收益为年化小数、表中以 % 显示；夏普/卡玛/IC 为比率；换手为每个调仓期。多空=顶减底十分位、
等权。市场对冲用滚动仅过去贝塔对 mktrf（合成股指期货），非真实衍生品。IPCA 风险模型数字为样本内；
IPCA/AP-tree 组合对比为 OOS（训练窗拟合、测试窗应用）。行为因子按反转取向（做多低隔夜/做空高隔夜），
故正 IC/LS=异象赚钱。统计显著≠可投资：多个信号过 t≥3 但现实换手下成本后为负。</p>
<h2>参考文献（保留原文名）</h2>
{refs}</div>
</div></body></html>"""
    out = RESULTS / "dashboard.html"
    out.write_text(html, encoding="utf-8")
    print(f"已生成 {out}（{out.stat().st_size/1024:.0f} KB）")


if __name__ == "__main__":
    main()