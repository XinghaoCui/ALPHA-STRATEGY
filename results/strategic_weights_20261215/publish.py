"""Build the Chinese presentation comparison only from audited account outputs."""
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from results.ipca_budget_20261215 import publish as shared
from results.ipca_overlay_20261215 import publish as multi
from results.strategic_weights_20261215 import verify as audit

BASE, MAIN, EDGES = audit.BASE, audit.MAIN, audit.EDGES
LABELS = dict(zip(audit.SPECS, ("正式逆波动", "战略约束", "去等权参考", "去换手惩罚",
    "去资金上限", "参考减半", "参考加倍", "硬限换手", "封顶逆波动", "四腿等权"), strict=True))
FOCUS = [BASE, "half_nav", MAIN]
cs = shared.cs


def capital_table(raw, paths):
    rows = []
    for spec in LABELS:
        data = raw[raw.spec == spec].drop(columns="spec").set_index("month")
        cs.check(data.index.is_unique and len(data) == 130, "重复或缺失预算")
        data = data.loc[shared.a.CALENDAR]
        w = data[shared.LEGS]
        shared.a.compare("同账权重", w, paths[spec, "fixed"][list(shared.current.WEIGHTS)])
        changes = .5 * w.iloc[::6].diff().abs().iloc[1:].sum(axis=1)
        cs.check(len(changes) == 21, "预算变动次数")
        risk = data[shared.RC]
        rows.append(dict(spec=spec, **data.mean().to_dict(), peak_v10=.9*w.max().max(),
                         ipca_avg_v10=.9*w.ipca.mean(), ipca_peak_v10=.9*w.ipca.max(),
                         ipca_min_v10=.9*w.ipca.min(), hhi=w.pow(2).sum(axis=1).mean(),
                         mean_change=changes.mean(), max_change=changes.max(),
                         avg_peak_rc=risk.max(axis=1).mean(),
                         at_limit=(w.iloc[::6].max(axis=1).sub(5/9).abs()<1e-8).sum()))
    return pd.DataFrame(rows).set_index("spec")


def figure(nav, raw, dest):
    plt = shared.plot_tools()
    with plt.rc_context(shared.STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(13, 8.4), layout="constrained")
        fig.suptitle("四腿预算调整的收益、风险与资金分配   ·   V10 单边 10 基点", fontsize=16)
        times = nav.index.to_timestamp("M")
        for spec, color in zip(FOCUS, (shared.BLUE, shared.GREEN, shared.RED), strict=True):
            wealth = nav[shared.nav_key(spec, "fixed", "v10")]
            for ax, series in zip(axes.flat, [wealth-1, wealth/wealth.cummax()-1,
                    .9*raw.loc[raw.spec == spec].sort_values("month").ipca.to_numpy(),
                    wealth/nav.market-1], strict=True):
                ax.plot(times[-len(series):], series, lw=1.9, color=color, label=LABELS[spec])
        for key, label, color in [("rf", "现金", "#756e56"), ("mix", "九成现金加一成市场", "#92509f")]:
            axes[0, 0].plot(times, nav[key]-1, color=color, ls="--", label=label)
        axes[1, 0].axhline(.5, color="#777777", ls=":", lw=1)
        for ax, title in zip(axes.flat, ["累计净收益", "月末回撤", "OLS＋IPCA6 占总本金比例",
                                         "相对美国市场的累计财富差（财富比减一）"], strict=True):
            ax.set_title(title, loc="left")
            shared.format_time(ax, int(ax is axes[0, 1]))
        axes[0, 0].legend(loc="upper left", fontsize=9, frameon=False)
        fig.savefig(dest, dpi=150)
        plt.close(fig)


def report(metrics, pairs, deleted, fits, nav, cap):
    rows, risk = [], []
    for s, label in LABELS.items():
        x, y = cap.loc[s], metrics.loc[s, "fixed", "v10"]
        rows.append([label, *[f"{.9*x[c]:.2%}" for c in shared.LEGS], f"{x.ipca_peak_v10:.2%}",
                     f"{x.mean_change:.2%}", f"{x.max_change:.2%}", f"{y.turnover:.2%}"])
        risk.append([label, *[f"{x[c]:.2%}" for c in shared.RC], f"{x.vol:.2%}",
                     f"{120000*y.trade_cost:.1f}", f"{120000*y.borrow_fee:.1f}"])
    end = nav.iloc[-1]
    # Match the original six-factor presentation interface, isolating the unique formal reference.
    primary = fits.reset_index()
    primary = primary.loc[primary.role.eq("level") | primary.ref.eq(BASE)]
    primary = primary.set_index(["mode", "portfolio", "spec", "role", "lag", "term"])
    cs.check(primary.index.is_unique, "重复的回归项")
    return f"""# 四腿战略约束与逆波动的对照

[结论与实验说明](README.md) · [预登记](PREREG.md) · [独立复算](out/audit.json)

## 1 与 3　投资逻辑和规则

股票机会和筛选沿用[正式策略](../../四腿交易策略完整说明.md)。Core V2 用日内动量和距高点距离捕捉价格延续，按月多空两端十分组并作市场对冲。IBES6 按月交易分析师上修与下修广度之差的六个月均值，取两端五分组。季度净发行每季多低发行、空高发行的十分组。第四腿以冻结的 18 特征 OLS 预测收益，经 IPCA6 协方差调整后按绝对权重之和归一。

新规则检验给低波动模型投入过多资金的代价。只改外层，每半年用已实现的 36 个月交易净损益估计协方差。四腿各 25% 为参考，限制单一模型取得多数总本金，同时惩罚相对上次预算的绝对变动。所有变体见[实验登记](PREREG.md)。首月从空仓建立。股票订单合并后对漂移库存成交，按次收盘可用报价执行，缺价保留旧仓，退市只结算一次。V0 计交易、现金、融资、借券及期货收支，V10 每月投入九成 V0 和一成市场。市场采用项目总收益代理，未另计复制费。

## 4　同窗累计净收益

2015 年 2 月至 2025 年 11 月，130 个实现月。一元现金、九成现金加一成市场、美国市场分别到 {end.rf:.3f}、{end.mix:.3f}、{end.market:.3f} 元。现金混合基准匹配市场配置，实际 β 另见[指标表](scoring/metrics.csv)。

![V10 收益、回撤、资金和相对财富](scoring/primary.png)

![两套账户及两种费率](scoring/wealth.png)

下表依次是单边 10、20 基点。波动为净总收益年化标准差，夏普以同月净收益减日复利 RF 后按样本标准差年化。费用包含 PB 各项支出。月均换手按实际净成交额一半计算。

{shared.performance_tables(metrics, LABELS)}

![九项相对正式版的差值](scoring/intervals.png)

{multi.pair_tables(pairs, deleted)}

全部 15 组使用同月配对 5,000 次循环区块抽样，对 V10 全期 10 基点、12 月块的夏普差统一 Holm 校正。区间是逐项 95% 区间。[完整配对](out/pairs.csv)还含 6、18 月块。[删年检验](out/leave_year.csv)保留原仓位路径。

## 5　六因子归因

{shared.exposure_tables(primary, BASE, MAIN, LABELS)}

水平回归扣 RF，差值直接用同月新减旧。截距和标准误乘 12，载荷不年化。采用 Newey–West 3、4、5 阶和双侧正态近似。[全部 15 对及 10 个水平回归](scoring/ff6.csv)含两费率和两账户的系数、标准误、t、p 和区间。

## 7　机制检验

四腿预算占 V10 总本金，另有 10% 市场。预算调整为建仓后 21 次四腿内部单向调整。实际月换手含腿内换股、期货和合单，已折算至 V10。

{shared.md_table(["规则", "Core", "IBES", "净发行", "IPCA", "IPCA 峰值", "平均调整", "最大调整", "实际月换手"], rows)}

风险贡献为四腿各自加权净损益与合计的协方差占合计方差的比例，允许负值。事前波动用四腿目标估计，均不含市场和 PB。费用仅列 V10 年化交易和借券两项，单位为基点。

{shared.md_table(["规则", "Core 风险", "IBES 风险", "净发行风险", "IPCA 风险", "事前波动", "交易费", "借券费"], risk)}

估计误差可能使简单均分有竞争力，故保留等权对照。等权参考把资金从低波动腿拉回其他腿，协方差则允许向对冲能力强的腿倾斜。只有和相同上限的封顶逆波动比较，才能区分这一组优化项与单独限额的效果。L1 限制目标变化，能否降低执行成本要看合单后的成交费。

## 9 与 10　结论和答辩材料

[主比较及取舍](README.md) · [审计记录](out/audit.json) · [版本清单](out/manifest.json) · [预算](out/budget.csv) · [账户](out/monthly.csv) · [风险贡献](scoring/capital.csv) · [完整指标](scoring/metrics.csv) · [净值](scoring/wealth.csv)

风险史始于 2010 年 2 月，60 月预热后进入开发历史。2015 年以后未用于本次参数选择。滚动只使用决策时已经实现的月损益。重抽固定了已交易的路径，未覆盖重选策略的不确定性。财报有重述风险，借券和冲击仅为代理，缺价检查不能证明相同价格下的成交容量。完整定义与财报版本见[上游研究](../ipca_budget_20261215/SCORING.md)。

参考文献　DeMiguel, V., Garlappi, L. & Uppal, R. (2009). Optimal Versus Naive Diversification: How Inefficient Is the 1/N Portfolio Strategy? Review of Financial Studies 22(5), 1915–1953. DOI 10.1093/rfs/hhm075。优化式来自用户提供的方案五，系数和上限由本实验预先设定。
"""


def main():
    dest = HERE / "scoring"
    doc = HERE / "SCORING.md"
    cs.check(not dest.exists() and not doc.exists(), "已生成报告")
    tables, sources = shared.read_audited(HERE, EDGES, extra=("budget",))
    cs.check(audit.fingerprint()["manifest_hash"] == sources["manifest"], "审计清单")
    paths, scores, pairs, deleted = shared.compare_accounts(tables, EDGES)
    shared.reconcile_official(paths, tables["legs"])
    nav = shared.wealth_table(paths)
    metrics = shared.account_table(paths, scores, nav)
    cap = capital_table(tables["budget"], paths)
    with (patch.object(multi, "LABELS", LABELS), patch.object(multi, "EDGES", EDGES)):
        fits = multi.factor_table(paths, tables["attribution"], EDGES)
        body = report(metrics, pairs, deleted, fits, nav, cap)
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        stage = Path(tmp)
        pack = stage / "scoring"
        pack.mkdir()
        for name, df in (("metrics", metrics), ("capital", cap), ("ff6", fits)):
            df.to_csv(pack / (name+".csv"))
        nav.to_csv(pack/"wealth.csv", index_label="month")
        groups = [(MAIN, "half_nav", "power00"), ("no_anchor", "no_turn", "no_cap"),
                  ("half_anchor", "double_anchor", "hard_turn")]
        shared.draw_comparisons(nav, BASE, groups, LABELS, pack/"wealth.png")
        shared.draw_intervals(pairs, [edge for edge in EDGES if edge[0] == BASE], LABELS, pack/"intervals.png")
        figure(nav, tables["budget"], pack/"primary.png")
        (stage/doc.name).write_text(body, encoding="utf-8")
        cs.check(shared.signatures(HERE, EDGES, [k+".csv" for k in tables]) == sources, "报告期间版本变化")
        sources.update(local_publisher=cs.sha(Path(__file__)),
                       outputs={p.relative_to(stage).as_posix(): cs.sha(p) for p in
                                [stage/doc.name, *sorted(pack.iterdir())]})
        (pack/"sources.json").write_text(json.dumps(sources, indent=2), encoding="utf-8")
        pack.rename(dest)
        (stage/doc.name).rename(doc)
    print(doc)


if __name__ == "__main__":
    main()
