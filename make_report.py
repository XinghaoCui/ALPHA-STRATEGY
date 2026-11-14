"""统一生成中文 RESULTS.md（单一事实来源，避免各脚本重复追加）。

负责人 2026-11-14：可视化与报告一律中文，仅参考文献保留原文名。
本脚本读取 results/ 下所有衍生汇总 CSV，重建一份去重、中文、含诚实结论与参考文献的
RESULTS.md。各回测脚本只写 CSV/PNG，不再追加 RESULTS.md。

覆盖：核心结论 / T0 单因子 / 基本面常规检验 / IPCA 风险模型(样本内) /
IPCA 组合优化 OOS(两切分) / AP-tree OOS(两切分) / 想法1 多空对冲 / 想法2 行为隔夜反转。
好坏都记录。用法：py make_report.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from labels_zh import zh

RESULTS = Path(__file__).resolve().parent / "results"
SPLITS = ["2015-01-01", "2010-01-01"]


def _fmt(col, v):
    if isinstance(v, float):
        if any(t in col for t in ("ann", "mdd", "vol", "turnover")):
            return f"{v*100:.1f}%"
        if col.endswith("_bp"):
            return f"{v:.2f}"
        return f"{v:.3f}"
    return str(v)


def md(csv: Path, index_col=0, decimals=3) -> str:
    """读 CSV -> 数值格式化 -> 中文标签 -> markdown 表。"""
    if not csv.exists():
        return f"_(缺文件 {csv.name})_\n"
    df = pd.read_csv(csv, index_col=index_col)
    fmt = pd.DataFrame({c: df[c].map(lambda v, c=c: _fmt(c, v)) for c in df.columns},
                       index=df.index)
    return zh(fmt).to_markdown() + "\n"


def raw(csv: Path, index_col=0) -> pd.DataFrame:
    return pd.read_csv(csv, index_col=index_col)


def main():
    S = []
    today = f"{pd.Timestamp.now():%Y-%m-%d}"
    S.append(f"""# ALPHA STRATEGY — 回测结果记录（中文）

CRSP 美股 2000–2025 · top3000 股票池 · 除注明外月频调仓 · 成本单边 15bp（净=毛−2·c·换手）·
无前视（t 日信号只用 ≤t 数据）· 收益用 tot_ret（含退市）· 仅衍生结果入库，原始授权数据绝不入库。
生成于 {today}（由 make_report.py 从各 CSV 统一重建，去重）。

> 终极目标＝**可交易策略**（AGENT.md §9 四道关），不是刷 IC。统计显著 ≠ 可投资：
> 多个信号过 t≥3，但现实换手/成本后经济边际为零或负。好坏都记录。
""")

    # ---- 核心结论（从 CSV 取数，避免 prose 与表脱节）----
    g15 = raw(RESULTS / "ipca_portfolio_stats_20150101.csv")
    n15 = raw(RESULTS / "ipca_portfolio_netstats_20150101.csv")
    g10 = raw(RESULTS / "ipca_portfolio_stats_20100101.csv")
    n10 = raw(RESULTS / "ipca_portfolio_netstats_20100101.csv")
    a15 = raw(RESULTS / "aptree_stats_20150101.csv")
    a10 = raw(RESULTS / "aptree_stats_20100101.csv")
    S.append(f"""## 0. 核心结论：IPCA / AP-tree 是否优越？（负责人本次提问）

**结论：在本数据与口径下，IPCA 与 AP-tree 均未表现出稳健的样本外优越性；简单基线反而更好。**

- **IPCA 组合优化**：把「期望收益渠道」与「协方差渠道」拆开看——
  - 协方差渠道：IPCA 低秩条件协方差仅在 2015 切分略胜 PCA/FF3（IPCA期望+IPCA协方差 毛夏普
    {g15.loc['IPCA_mu+IPCA_cov','sharpe']:.2f} vs IPCA期望+PCA协方差 {g15.loc['IPCA_mu+PCA_cov','sharpe']:.2f} /
    IPCA期望+FF3协方差 {g15.loc['IPCA_mu+FF3_cov','sharpe']:.2f}），但 2010 切分翻车
    （{g10.loc['IPCA_mu+IPCA_cov','sharpe']:.2f} / 净 {n10.loc['IPCA_mu+IPCA_cov','sharpe']:.2f}）→ **不稳健**。
  - 期望收益渠道：IPCA 的 μ=β'λ 换手高，成本后被吞噬（2015 净夏普
    {n15.loc['IPCA_mu+IPCA_cov','sharpe']:.2f}，2010 净 {n10.loc['IPCA_mu+IPCA_cov','sharpe']:.2f}）。
    无约束 OLS（Fama-MacBeth）期望反而更稳（2010 OLS期望+IPCA协方差 净 {n10.loc['OLS_mu+IPCA_cov','sharpe']:.2f}）。
  - **所有优化组合都跑不赢简单基线**：市值权（2015 毛 {g15.loc['市值权','sharpe']:.2f} / 2010 毛 {g10.loc['市值权','sharpe']:.2f}）、
    动量多空（2015 毛 {g15.loc['动量多空','sharpe']:.2f} / 2010 毛 {g10.loc['动量多空','sharpe']:.2f}）。
  - 优化的**唯一确定好处是压回撤**（优化组合 MDD −6~−18% vs 基线 −24~−37%），但这是均值-方差优化的共性，
    **不是 IPCA 独有**；用 PCA/FF3 协方差同样能压。
- **AP-tree**：条件排序树 + 弹性网剪枝的 SDF，2015 夏普 {a15.loc['AP-tree_SDF','sharpe']:.2f} 被简单单排序切线
  （{a15.loc['单排序切线','sharpe']:.2f}）和等权单排序（{a15.loc['等权(单排序)','sharpe']:.2f}）全面压制；
  2010 夏普 {a10.loc['AP-tree_SDF','sharpe']:.2f} 与单排序切线（{a10.loc['单排序切线','sharpe']:.2f}）打平、
  仍输等权单排序（{a10.loc['等权(单排序)','sharpe']:.2f}）/市值权（{a10.loc['市值权','sharpe']:.2f}）。
  唯一亮点是低回撤（−6%），但等权单排序用更高夏普达到同样低回撤。2010 切分 val 夏普为负（所有配置都差，选最不差的）——
  分裂过拟合 + 多重检验的典型症状（须 deflated Sharpe，Bailey-López de Prado 2014）。
- **为什么 IPCA 不该被期待成阿尔法引擎**：μ_IPCA=β'λ=(Γ'z)'λ=z'(Γλ) 对特征 z **线性**，等价于一个
  **秩受限**的 Fama-MacBeth 系数 b=Γλ；「常规」OLS 给的是无约束 b。IPCA 的卖点是低秩条件**风险**载荷，
  不是更准的期望收益。且 CESifo(2020) 指出 IPCA 因子由特征本身构造，「零 alpha=风险」部分是循环论证，
  不能干净区分风险 vs 错误定价。**判优越性只能看 OOS，不能看样本内 R²。**

**对策略的启示**：与其堆复杂模型，不如（a）守住唯一稳健阿尔法＝动量，（b）用波动缩放/崩溃管理治其 −74% 回撤，
（c）用均值-方差优化压回撤但别指望它跑赢市值权/动量多空，（d）成本与换手是第一约束。

**本次新增两项（§5 / §8）**：① **IPCA 因子数 K 选择**——训练/验证/测试三分、只在验证集选 K，发现 K=4 并非最优、
K* 跨切分不稳定（2015→3 / 2010→7）、所有 K 的样本外预测 R² 均为负（−0.10~−0.22），**确认而非推翻** IPCA 无优越性；
验证纪律还避开了「2010 K=1 测试净夏普最高 1.26 但验证最差 −0.96」的测试陷阱。IPCA 家族里 OLS期望+IPCA协方差最好
（2015 净 0.39 / 2010 净 0.83）→ **协方差有用、秩受限的 μ 没用**。② **动量 target-vol 崩溃管理**——**关键正面结果**：
目标波动缩放（Barroso-Santa-Clara 2015）把动量多空净夏普 0.53→0.78、最大回撤 −74%→−39%、偏度由负转正，
2009 崩溃窗 −64%→−31%，把唯一稳健阿尔法从「不可投」变「可上组合」（Moreira-Muir 2017 一般化佐证）。
""")

    # ---- T0 ----
    S.append("## 1. T0 单因子检验（top3000，月频，含成本）\n")
    S.append("流水线 sanity：反转符号正确、动量强显著。NW-t 见 §2。\n")
    S.append(md(RESULTS / "t0_factor_summary.csv"))
    S.append("""仅**原始 12-1 动量**强显著（IC t=3.82、净夏普 0.56），但多空承受 **−74% 崩溃**（2009）。
残差动量弱（月频 t=1.21、日频≈0）；PS 流动性 beta 无干净溢价；短期反转符号正确但 86% 换手使成本后为负。
图：t0_raw_momentum.png。
""")

    # ---- 基本面 ----
    S.append("## 2. 基本面/规模因子 常规单因子检验（未用 IPCA 的基线）\n")
    S.append("特征掩码到 universe；含成本（单边15bp）；NW-t=Newey-West(6) HAC。"
             "判有价值：|NW-t|≥3 且子时段 IC 多数同号（Harvey-Liu-Zhu 2016）。\n")
    S.append(md(RESULTS / "fundamentals_summary.csv"))
    S.append("""**只有规模与动量过 |NW-t|≥3**。但规模的市值中性 IC≈0.001 → 纯大盘倾斜，不是阿尔法；
动量中性 IC 仍 0.026（真阿尔法）。毛利率/杠杆 NW-t≈2.7–2.9（边缘）；账面市值比 2008 后 IC 塌缩
（价值因子后 2007 失效，Hou-Xue-Zhang 2020）；资产增长/应计≈0。短期反转 NW-t−2.06 但换手 0.86 → 净负。
图：fundamentals_ls.png（2×4 毛/净多空累计）。
""")

    # ---- IPCA 风险模型（样本内）----
    S.append("## 3. IPCA 风险模型（样本内，K=4；特征 size,mom,rev,bm,gp；中位数插补）\n")
    S.append(md(RESULTS / "ipca_factor_stats.csv"))
    S.append("""样本内组合 R²≈0.84、个股 R²≈0.03。IPCA 是**风险/载荷模型，不是阿尔法引擎**：潜因子给截面定价，
本身不是可交易阿尔法，符号/旋转跨运行不识别，样本内 R² 偏乐观。用于特征驱动贝塔/风险分解/张成检验。
图：ipca_factor_cumulative.png。（此为 ipca_run.py 的早期 K=4 样本内拟合，与 §4 的 OOS 组合优化不同。）
""")

    # ---- IPCA 组合优化 OOS ----
    S.append("## 4. IPCA 组合优化 vs 常规（OOS，top3000，两切分）\n")
    S.append("训练窗拟合 Γ/λ/协方差/PCA/FF3/OLS；测试窗逐月切线优化（gross=1，w∝Σ⁻¹μ，Woodbury 低秩+对角逆），"
             "前向收益含退市。IPCA=特征工具化时变载荷；PCA=统计静态载荷；FF3=预设静态载荷；"
             "OLS=Fama-MacBeth 无约束期望收益。判优越性看 OOS 夏普/回撤/净收益，而非样本内 R²（CESifo 2020）。\n")
    for sp in SPLITS:
        tag = sp.replace("-", "")
        S.append(f"### 4.{SPLITS.index(sp)+1} split={sp} · 毛收益\n")
        S.append(md(RESULTS / f"ipca_portfolio_stats_{tag}.csv"))
        S.append(f"### split={sp} · 含成本（净=毛−2·15bp·换手）\n")
        S.append(md(RESULTS / f"ipca_portfolio_netstats_{tag}.csv"))
        S.append(f"训练窗 IPCA 潜因子（K=4）统计（split={sp}）：\n")
        S.append(md(RESULTS / f"ipca8_factor_stats_{tag}.csv"))
        S.append(f"图：ipca_portfolio_oos_{tag}.png（累计+回撤）。Γ 载荷见 ipca8_gamma_{tag}.csv"
                 f"（F1≈动量/反转，F2≈反转/动量，F3≈杠杆/账面市值/规模，F4≈规模；符号不识别）。\n")

    # ---- IPCA 因子数 K 选择 ----
    S.append("## 5. IPCA 因子数 K 选择（训练/验证/测试，两切分）\n")
    S.append("早先硬编码 K=4 从未调过。本节用三分切分 [train_fit | val 36月 | test]，在 K=1..8 网格上"
             "（K=8 因 Γ 方阵奇异拟合失败，有效网格 1..7）**只在验证集选 K**（净夏普 + 样本外预测 R²），"
             "再在预留测试集诚实评估 K*——在测试集上选 K＝数据窥探。"
             "网格搜索是多重检验，须 deflated Sharpe（Bailey-López de Prado 2014）。\n")
    S.append("**为什么 K 是旋钮不是定值**：μ_IPCA=z'(Γλ)=z'b，rank(b)≤min(K,L)。K 小→b 自由度少→结构真则稳、假则偏；"
             "K=L=8→Γ 方阵→b 无约束→退化 OLS（但 K=8 数值失败：Γ 奇异）。KPS 2019 发表版用 5 因子、工作论文版用 4，"
             "足见 K 是经验选择。样本外预测 R² 用训练期 Γ 在测试截面重估因子 f_OOS=(Γ'Z'ZΓ)⁻¹Γ'Z'y、ŷ=(ZΓ)f_OOS"
             "（手动实现，避开包 predictOOS 的 np.diag 维度 bug：ipca.py:909 把 (N,1) 塌缩成长度 1）。\n")
    for sp in SPLITS:
        tag = sp.replace("-", "")
        meta = raw(RESULTS / f"ipca_kselect_meta_{tag}.csv")["choice"]
        S.append(f"### 5.{SPLITS.index(sp)+1} split={sp} · train {int(meta['train_months'])}月 / val {int(meta['val_months'])} / test {int(meta['test_months'])}\n")
        S.append(f"验证集选出 K*：净夏普→**K={int(meta['Kstar_valsharpe'])}**、预测R²→K={int(meta['Kstar_valr2'])}。K 网格（验证选 K，测试诚实评估）：\n")
        S.append(md(RESULTS / f"ipca_kselect_grid_{tag}.csv"))
        S.append(f"选中 K* vs 基线（测试窗，含成本）：\n")
        S.append(md(RESULTS / f"ipca_kselect_choice_{tag}.csv"))
        S.append(f"图：ipca_kselect_{tag}.png。\n")
    S.append("""**诚实结论：K 选择确认（而非推翻）IPCA 无优越性。**
① 所有 K 的**样本外预测 R² 均为负**（−0.10~−0.22）→ IPCA 的 μ 不能样本外预测收益；
② **验证/测试纪律是关键**：2010 切分 K=1 测试净夏普最高（1.26）但验证最差（−0.96）＝典型测试陷阱，按验证选 K 正好避开；
③ 即便最优 K* 也**跑不赢市值权（净 0.91/0.98）/动量多空（净 0.99/1.04）**基线；
④ IPCA 家族里 **OLS期望+IPCA协方差**最好（2015 净 0.39 / 2010 净 0.83）→ **IPCA 协方差有用、秩受限的 μ 没用**。
K* 跨切分不稳定（3 vs 7）说明低秩结构本身不稳健，与 §4「协方差优势仅 2015 略胜」一致。
""")

    # ---- AP-tree ----
    S.append("## 6. AP-tree vs 常规排序（OOS，top3000，两切分）\n")
    S.append("Bryzgalova-Pelger-Zhu(2025 JF)。阶段1 生长条件排序树：分裂目标=最大化节点组合切线 Sharpe²"
             "（SR²=μ'Σ⁻¹μ），增益=SR²(基差∪子)−SR²(基差)，候选=逐月截面秩中位数二分，贪心，depth=3，min-leaf 约束。"
             "阶段2 弹性网均值-方差剪枝 min_w w'(Σ+λ₂I)w−2μ̃'w+λ₁‖w‖₁（LassoLars 增广），均值收缩 μ̃=(1−δ)μ+δ·grand_mean，"
             "深度归一 1/√(2^depth)，权重去均值+Σ|w|=1，时序 CV(expanding) 选 (δ,λ₁)。树仅 train_fit 生长，"
             "test 应用相对秩规则（无前视）。简化偏离论文：binary 切点/depth3/等权节点；须 deflated Sharpe 防分裂多重检验。\n")
    for sp in SPLITS:
        tag = sp.replace("-", "")
        S.append(f"### 6.{SPLITS.index(sp)+1} split={sp}\n")
        S.append(md(RESULTS / f"aptree_stats_{tag}.csv"))
        S.append(f"图：aptree_oos_{tag}.png。节点与剪枝权重见 aptree_nodes_{tag}.csv。\n")

    # ---- 想法1 ----
    S.append("## 7. 想法1 · 动量多空 + 合成股指期货市场对冲\n")
    S.append("美股可做空（Reg SHO 融券）。对冲=合成股指期货空头：hedged_t=LS_t−beta_{t-1}·mktrf_t，"
             "beta 滚动仅用过去月（无前视）。**代理**对冲，非真实期货/期权（本地无衍生品价格）。\n")
    S.append(md(RESULTS / "longshort_hedge_stats.csv"))
    S.append("""动量多空净夏普 0.56、MDD −73.8%。滚动市场贝塔均值 **−0.39**（空腿=高贝塔输家），故贝塔中性化实为
**做多股指期货**：对冲后净夏普 **0.81**、MDD −66.6%。对冲改善风险调整收益但**不消除**动量崩溃（空腿反弹是特质风险）——
仍需目标波动缩放/崩溃管理（Barroso-Santa-Clara 2015；Daniel-Moskowitz 2016）。图：longshort_hedge.png。
""")

    # ---- 动量 target-vol 崩溃管理 ----
    S.append("## 8. 动量多空 + 目标波动缩放（治 −74% 崩溃，关键正面结果）\n")
    tv_meta = raw(RESULTS / "momentum_targetvol_meta_u3000.csv")["meta"]
    S.append(f"Barroso-Santa-Clara(2015)。w_t=min(σ_target/σ̂_t, cap)，σ̂_t=std(过去{int(tv_meta['window'])}个交易日LS日收益)·√252，"
             "**严格只用 ≤t 的过去日收益（无前视）**。机制：崩溃生于恐慌态（市场大跌后高波动期，Daniel-Moskowitz 2016），"
             "崩溃前波动先飙升→σ̂ 大→w 自动减仓。日频等权再平衡复利，"
             f"{int(tv_meta['n_monthly'])} 月（2001-01..2025-11）。含成本（净=毛−2·15bp·换手）：\n")
    S.append(md(RESULTS / "momentum_targetvol_stats_u3000.csv"))
    S.append("""**关键正面结果：target-vol 把动量从「不可投」变「可上组合」。**
未缩放净夏普 **0.534** / MDD **−74.3%** / 偏度 −0.30 → 目标12%帽1.5 净夏普 **0.779** / MDD **−39.3%** / 偏度 **+0.49**。
2009 崩溃窗（2008-09..2009-12）累计 −64.1%→−30.6%；最差月 2009-03 −30.5%→−11.6%（当月杠杆 0.38）。
机制验证：最差月前已实现波动 31.7% vs 全样本中位 16.2%（波动飙升→自动减仓）。
15%帽2.0 净夏普略高（0.79）但 MDD 更深（−46.7%）→ **12%帽1.5 是更平衡的选择**。
方向/幅度复刻 BSC（文献夏普 0.53→0.97、MDD −88.41%→−49.37%、年化 9.24%→17.87%）；本数据幅度较小因池/样本/成本/频率不同。
交叉校验：日频等权再平衡复利 vs factor_eval.ls_series 月内买入持有，相关 0.9804、平均|差| 0.78bp（口径差异非 bug）；
未缩放夏普 0.579/MDD −73.8% 与已知动量多空 0.56/−74% 一致＝外部验证通过。Moreira-Muir(2017) 一般化佐证。图：momentum_targetvol_u3000.png。
""")

    # ---- 想法2 ----
    S.append("## 9. 想法2 · 隔夜/交易间隔反转（行为金融）\n")
    S.append("取向：因子=−ON（做多低隔夜/做空高隔夜），正 IC/LS=异象赚钱。M=月频，W=周频。"
             "全市场按日历间隔的隔夜/日内均值(bp)：\n")
    S.append(md(RESULTS / "behavioral_gap_descriptive.csv", decimals=2))
    S.append(md(RESULTS / "behavioral_gap_summary.csv"))
    S.append("""用户「长间隔→价格变化」模式**存在**：周末/假日间隔后隔夜收益抬升（+10.3bp vs +8.4bp）、日内转**负**
（−10.6bp vs +4.9bp）——情绪开盘表达、日内套利（Lou-Polk-Skouras 2019；Berkman 2012）。截面上累计隔夜收益是**反转**信号：
隔夜反转 IC t=+3.83（过 t≥3）、市值中性 IC 仍 +0.011。但可交易十分位价差相对换手太小：月频净夏普≈0.10（+1.4%/年、换手81%）；
周频净为**负**（−4%/年）。结论：**统计真、成本后经济边际/负**——需日频+便宜开盘执行，或作小倾斜。图：behavioral_gap.png。
""")

    # ---- 参考文献 ----
    S.append("""## 10. 参考文献（保留原文名）

- Kelly, B., Pruitt, S., Su, Y. (2019). Characteristics are covariances: A unified model of risk and return. *Journal of Financial Economics* 134(3):501–524. [IPCA]
- CESifo (2020). Are Characteristics Covariances? A Comment on Instrumented Principal Components. Working Paper. https://www.ifo.de/en/cesifo/publications/2020/working-paper/are-characteristics-covariances-comment-instrumented-principal [IPCA 循环论证批评]
- Bryzgalova, S., Pelger, M., Zhu, J. (2025). Forest through the Trees: Building Cross-Sections of Stock Returns. *Journal of Finance* 80(5):2447–2506. DOI 10.1111/jofi.13477. [AP-tree]
- Gu, S., Kelly, B., Xiu, D. (2020). Empirical Asset Pricing via Machine Learning. *Review of Financial Studies* 33(5):2223–2273. [特征/ML]
- Harvey, C., Liu, Y., Zhu, H. (2016). …and the Cross-Section of Expected Returns. *RFS* 29(1):5–68. [新因子 t≥3 多重检验]
- Hou, K., Xue, C., Zhang, L. (2020). Replicating Anomalies. *RFS* 33(5):2019–2133. [市值权+NYSE 断点下多数异象不显著]
- Bailey, D., López de Prado, M. (2014). The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting, and Non-Normality. *Journal of Portfolio Management* 40(5):94–107. [DSR/PBO]
- Newey, W., West, K. (1987). A Simple, Positive Semi-definite, Heteroskedasticity and Autocorrelation Consistent Covariance Matrix. *Econometrica* 55(3):703–708. [HAC t]
- McLean, R., Pontiff, J. (2016). Does Academic Research Destroy Stock Return Predictability? *JF* 71(1):5–32. [发表后衰减≈58%]
- Novy-Marx, R., Velikov, M. (2016). A Taxonomy of Anomalies and Their Trading Costs. *RFS* 29(1):104–147. [break-even 成本/降换手]
- Barroso, P., Santa-Clara, P. (2015). Momentum has its moments. *JFE* 116(1):111–120. [波动缩放治崩溃]
- Daniel, K., Moskowitz, T. (2016). Momentum crashes. *JFE* 122(2):221–247. [恐慌态条件 beta 对冲]
- Moreira, A., Muir, T. (2017). Volatility-Managed Portfolios. *Journal of Finance* 72(4):1611–1644. [波动缩放一般化]
- Lou, D., Polk, C., Skouras, S. (2019). A tug of war: Overnight versus intraday expected returns. *JFE* 134(1):192–213. [想法2]
- Berkman, H., Koch, P., Tuttle, L., Zhang, Y. (2012). Paying Attention: Overnight Returns and the Hidden Cost of Buying at the Open. *JFQA* 47(4):715–41. [想法2 情绪]
- Blitz, D., Huij, J., Martens, M. (2011). Residual momentum. *Journal of Empirical Finance* 18(3):506–521. [残差动量]
- Pástor, L., Stambaugh, R. (2003). Liquidity Risk and Expected Stock Returns. *JPE* 111(3):642–685. [PS 流动性]

## 11. 复现命令

```
py factor_fundamentals.py --univ 3000                 # §2 基本面常规检验
py ipca_portfolio.py --univ 3000 --split 2015-01-01   # §4 IPCA OOS（另跑 --split 2010-01-01）
py ipca_kselect.py --univ 3000                        # §5 IPCA 因子数 K 选择（两切分）
py aptree.py --univ 3000 --split 2015-01-01 --depth 3 # §6 AP-tree OOS（另跑 --split 2010-01-01）
py backtest_longshort.py --univ 3000                  # §7 多空+对冲
py momentum_targetvol.py --univ 3000 --cap 1.5        # §8 动量 target-vol 崩溃管理
py backtest_behavioral.py --univ 3000 --win 21        # §9 行为隔夜反转
py make_report.py                                     # 重建本 RESULTS.md
py make_dashboard.py                                  # 重建中文仪表盘 dashboard.html
```
""")

    out = RESULTS / "RESULTS.md"
    out.write_text("\n".join(S), encoding="utf-8")
    print(f"已重建 {out}（{out.stat().st_size/1024:.1f} KB，{len(out.read_text(encoding='utf-8').splitlines())} 行）")


if __name__ == "__main__":
    main()