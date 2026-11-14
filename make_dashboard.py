"""生成单文件自包含 HTML 回测结果仪表盘（中文）。

负责人 2026-11-14：可视化与报告一律中文，仅参考文献保留原文名。
读取 results/ 下的衍生汇总 CSV + PNG，输出 results/dashboard.html：
内联 CSS、base64 嵌图（离线可看）、公式用 MathJax 渲染（需联网一次）。
覆盖：核心结论(IPCA/AP-tree 是否优越) / IPCA 组合优化 OOS / AP-tree OOS /
基本面常规检验 / T0 单因子 / IPCA 风险模型 / 想法1 多空对冲 / 想法2 行为隔夜反转；好坏都展示。

用法：py make_dashboard.py
"""
from __future__ import annotations

import base64
from pathlib import Path

import pandas as pd

from labels_zh import zh

RESULTS = Path(__file__).resolve().parent / "results"
SPLITS = ["2015-01-01", "2010-01-01"]

CSS = """
body{font-family:-apple-system,'Segoe UI','Microsoft YaHei',Roboto,Helvetica,Arial,sans-serif;margin:0;
     background:#f5f6f8;color:#1c1e21;line-height:1.55}
.wrap{max-width:1080px;margin:0 auto;padding:28px 20px 60px}
h1{font-size:26px;margin:0 0 4px} h2{font-size:20px;margin:0 0 8px} h3{font-size:15px;margin:14px 0 4px}
.sub{color:#5f6368;font-size:13px;margin-bottom:22px}
.card{background:#fff;border:1px solid #e3e5e8;border-radius:10px;padding:20px 22px;margin:0 0 22px;
      box-shadow:0 1px 2px rgba(0,0,0,.04)}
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

# MathJax（tex-svg，渲染为 SVG，清晰）。公式需联网加载一次；图表 base64 离线可看。
HEAD_MATHJAX = (
    "<script>window.MathJax={tex:{inlineMath:[['\\\\(','\\\\)']],"
    "displayMath:[['\\\\[','\\\\]']]},svg:{fontCache:'global'}};</script>"
    "<script src='https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js' async></script>"
)

# 公式（普通字符串，避免 f-string 把 LaTeX 花括号当占位符）
F_IPCA = r"\[ r_{i,t+1}=z_{i,t}'\Gamma\, f_{t+1}+\varepsilon_{i,t+1},\qquad \beta_{i,t}=\Gamma' z_{i,t} \]"
F_MU = r"\[ \mu_{i,t}^{\text{IPCA}}=\beta_{i,t}'\lambda=(\Gamma' z_{i,t})'\lambda=z_{i,t}'\underbrace{(\Gamma\lambda)}_{b}=z_{i,t}'\,b \]"
F_TANGENCY = r"\[ w\ \propto\ \Sigma^{-1}\mu,\qquad \Sigma=B\,\mathrm{cov}(f)\,B'+D \quad(\text{低秩}+\text{对角，Woodbury 求逆}) \]"
F_SR2 = r"\[ \mathrm{SR}^2=\mu'\Sigma^{-1}\mu,\qquad \text{增益}=\mathrm{SR}^2(\text{基差}\cup\text{子节点})-\mathrm{SR}^2(\text{基差}) \]"
F_PRUNE = r"\[ \min_{w}\; w'(\Sigma+\lambda_2 I)w-2\tilde\mu'w+\lambda_1\lVert w\rVert_1,\qquad \tilde\mu=(1-\delta)\mu+\delta\,\bar\mu \]"


def _fmt(col, v):
    if isinstance(v, float):
        if any(t in col for t in ("ann", "mdd", "vol", "turnover")):
            return f"{v*100:.1f}%"
        if col.endswith("_bp"):
            return f"{v:.2f}"
        return f"{v:.3f}"
    return str(v)


def table(csv: Path, index_col=0) -> str:
    if not csv.exists():
        return f"<p class='note'>（缺文件 {csv.name}）</p>"
    df = pd.read_csv(csv, index_col=index_col)
    fmt = pd.DataFrame({c: df[c].map(lambda v, c=c: _fmt(c, v)) for c in df.columns},
                       index=df.index)
    fmt = zh(fmt)
    head = "".join(f"<th>{c}</th>" for c in fmt.columns)
    rows = []
    for idx, r in fmt.iterrows():
        cells = "".join(f"<td>{r[c]}</td>" for c in fmt.columns)
        rows.append(f"<tr><td>{idx}</td>{cells}</tr>")
    return f"<table><tr><th></th>{head}</tr>{''.join(rows)}</table>"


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
    body = f"""
<div class="verdict"><b>结论：在本数据与口径下，IPCA 与 AP-tree 均未表现出稳健的样本外优越性；简单基线反而更好。</b></div>
<p class="note"><b>IPCA 组合优化</b>（拆成期望收益渠道 + 协方差渠道看）：
IPCA 低秩条件协方差仅在 2015 切分略胜 PCA/FF3（毛夏普 {g15.loc['IPCA_mu+IPCA_cov','sharpe']:.2f} vs
{g15.loc['IPCA_mu+PCA_cov','sharpe']:.2f} / {g15.loc['IPCA_mu+FF3_cov','sharpe']:.2f}），2010 切分翻车
（{g10.loc['IPCA_mu+IPCA_cov','sharpe']:.2f}）→ <b>不稳健</b>。IPCA 期望 μ=β'λ 换手高、成本后被吞噬；
无约束 OLS 期望反而更稳。<b>所有优化组合都跑不赢市值权</b>（2015 毛 {g15.loc['市值权','sharpe']:.2f} /
2010 毛 {g10.loc['市值权','sharpe']:.2f}）<b>和动量多空</b>（{g15.loc['动量多空','sharpe']:.2f} /
{g10.loc['动量多空','sharpe']:.2f}）。优化唯一确定好处是<b>压回撤</b>（−6~−18% vs 基线 −24~−37%），
但这是均值-方差优化的共性，<b>不是 IPCA 独有</b>。</p>
<p class="note"><b>AP-tree</b>：2015 夏普 {a15.loc['AP-tree_SDF','sharpe']:.2f} 被简单单排序切线
（{a15.loc['单排序切线','sharpe']:.2f}）和等权单排序（{a15.loc['等权(单排序)','sharpe']:.2f}）全面压制；
2010 夏普 {a10.loc['AP-tree_SDF','sharpe']:.2f} 与单排序切线（{a10.loc['单排序切线','sharpe']:.2f}）打平、
仍输等权单排序（{a10.loc['等权(单排序)','sharpe']:.2f}）。唯一亮点是低回撤（−6%），但等权单排序用更高夏普达到同样低回撤。
2010 切分 val 夏普为负——分裂过拟合 + 多重检验的典型症状（须 deflated Sharpe）。</p>
<p class="note"><b>对策略的启示</b>：与其堆复杂模型，不如（a）守住唯一稳健阿尔法＝动量，（b）用波动缩放/崩溃管理治其
−74% 回撤，（c）用均值-方差优化压回撤但别指望跑赢市值权/动量多空，（d）成本与换手是第一约束。</p>
"""
    return card("核心结论", "bad", "IPCA / AP-tree 是否优越？（本次提问的直接回答）", body)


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
        body += f"<h3>split={sp} · 含成本（净=毛−2·15bp·换手）</h3>" + table(RESULTS / f"ipca_portfolio_netstats_{tag}.csv")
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


def main():
    cards = [verdict_card(), ipca_oos_card(), aptree_card(), fundamentals_card()]

    cards.append(card("T0 单因子", "mix", "单因子检验（top3000，月频，单边15bp）",
        table(RESULTS / "t0_factor_summary.csv") + img(RESULTS / "t0_raw_momentum.png") +
        '<p class="note">仅<b>原始 12-1 动量</b>强显著（IC t=3.82、净夏普 0.56），但其多空承受 '
        '<b>-74% 崩溃</b>（2009）。残差动量弱（月频 t=1.21、日频≈0）；PS 流动性 beta 无干净溢价；'
        '短期反转符号正确但 86% 换手使其成本后为负。结论：一个可用阿尔法（动量）+ 一个择时叠加'
        '（comomentum）；崩溃是必须管理的核心风险。</p>'))

    cards.append(card("IPCA 风险模型", "info", "IPCA 潜因子（样本内，K=4；特征 size,mom,rev,bm,gp；中位数插补）",
        table(RESULTS / "ipca_factor_stats.csv") + img(RESULTS / "ipca_factor_cumulative.png") +
        '<p class="note">样本内拟合：组合 R²≈0.84、个股 R²≈0.03。IPCA 是<b>风险/载荷模型，不是阿尔法'
        '引擎</b>：潜因子给截面定价，但本身不是可交易阿尔法，且符号/旋转跨运行不识别。用于估计特征驱动'
        '贝塔、风险分解 / 张成检验，而非独立策略。样本内 R² 偏乐观。（ipca_run.py 早期拟合，与上方 OOS 组合优化不同。）</p>'))

    cards.append(card("想法1 · 对冲", "good", "动量多空 + 合成股指期货市场对冲",
        table(RESULTS / "longshort_hedge_stats.csv") + img(RESULTS / "longshort_hedge.png") +
        '<p class="note">美股可做空（Reg SHO 融券规则），多空可行。动量多空净：夏普 0.56、最大回撤 '
        '-73.8%。其滚动市场贝塔均值 <b>-0.39</b>（空腿=高贝塔输家），故贝塔中性化实为<b>做多股指'
        '期货</b>：对冲后净夏普 <b>0.81</b>、最大回撤 -66.6%、卡玛 0.26。对冲改善风险调整收益但<b>不消除'
        '</b>动量崩溃（空腿反弹是特质风险）——仍需目标波动缩放/崩溃管理。此为<b>代理</b>对冲（mktrf）；'
        '真期权/期货对冲需本地没有的衍生品价格数据。</p>'))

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
<li>Lou, D., Polk, C., Skouras, S. (2019). A tug of war: Overnight versus intraday expected returns. JFE 134(1):192–213. [想法2]</li>
<li>Berkman, H., Koch, P., Tuttle, L., Zhang, Y. (2012). Paying Attention: Overnight Returns and the Hidden Cost of Buying at the Open. JFQA 47(4):715–41. [想法2 情绪]</li>
<li>Blitz, D., Huij, J., Martens, M. (2011). Residual momentum. Journal of Empirical Finance 18(3):506–521；Pástor, L., Stambaugh, R. (2003). Liquidity Risk and Expected Stock Returns. JPE 111(3):642–685. [T0]</li>
</ul>"""

    html = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ALPHA STRATEGY — 回测结果仪表盘</title><style>{CSS}</style>{HEAD_MATHJAX}</head><body><div class="wrap">
<h1>ALPHA STRATEGY — 回测结果仪表盘</h1>
<div class="sub">CRSP 美股 2000–2025 · top3000 股票池 · 除注明外月频 · 成本单边15bp
（净=毛−2·c·换手）· 无前视 · tot_ret（含退市）· 仅衍生结果入库、原始授权数据绝不入库 ·
图表离线内嵌，公式用 MathJax（需联网渲染）· 生成于 {pd.Timestamp.now():%Y-%m-%d}</div>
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