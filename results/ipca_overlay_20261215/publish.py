"""三腿与纯 OLS 四腿的股票风险重配报告。只读取已复核月账和小型因子表。"""
from itertools import product
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from results.ipca_budget_20261215 import publish as shared
from results.ipca_overlay_20261215 import verify as audit

cs, a = shared.cs, shared.a
table, interval = shared.md_table, shared.scoring.interval
BASE, THREE, FOUR = audit.BASE, audit.THREE, audit.FOUR
GROUPS = (THREE, FOUR)
EDGES = tuple(audit.CONTRASTS)  # 清单和配对索引始终是 (旧, 新)
PRIMARY = shared.PRIMARY
LABELS = {
    BASE: "正式四腿",
    "three_raw": "三腿原目标", "three_diag": "三腿仅个股", "three_full": "三腿完整",
    "four_raw": "四腿原目标", "four_diag": "四腿仅个股", "four_full": "四腿完整",
}
FOCUS = [(raw, full) for raw, _, full in GROUPS]
FACTOR_KEYS = ["mode", "portfolio", "role", "ref", "spec", "lag", "term"]


def contrast(old, new):
    return LABELS[new] + " − " + LABELS[old]


def inputs():
    cs.check(len(EDGES) == len(set(EDGES)) == 12 and tuple(LABELS) == audit.SPECS,
             "实验登记已变更，请重新核对展示范围")
    sources = audit.fingerprint()
    tables, versions = shared.read_audited(HERE, EDGES, extra=("overlay",))
    cs.check(versions["manifest"] == sources["manifest_hash"], "两次读取的清单不同")
    sources.update(report_inputs=versions, publisher=cs.sha(Path(__file__)))
    return tables, sources


def factor_table(paths, attribution, edges):
    """按旧账户分批复用首轮回归。批次之间以完整的旧、新键保存每条差值。"""
    parts = []
    seen = set()
    for ref in dict.fromkeys(old for old, _ in edges):
        group = [(old, new) for old, new in edges if old == ref]
        members = {ref, *(new for _, new in group)}
        batch = {key: x for key, x in paths.items() if key[0] in members}
        frame = shared.factor_table(batch, attribution, group).reset_index()
        level = frame.role.eq("level")
        cs.check(frame.loc[~level, "ref"].eq(ref).all(), "配对回归参照错位")
        parts.append(frame.loc[~level | ~frame.spec.isin(seen)])
        seen.update(members)
    rows = pd.concat(parts, ignore_index=True)
    models = [("level", "", s) for s in LABELS] + [("delta", old, new) for old, new in edges]
    ids = pd.MultiIndex.from_tuples(
        [(mode, pf, role, old, new, lag, term)
         for mode, pf, (role, old, new), lag, term in
         product(a.BPS, cs.PORTS, models, (3, 4, 5), cs.TERMS)], names=FACTOR_KEYS)
    result = a.align(rows, ids, "账户与全部配对的六因子回归")
    cs.check(result.n.eq(len(a.MONTHS)).all() and np.isfinite(result.estimate).all(),
             "六因子样本或系数无效")
    return result


def allocation(paths):
    """将第四腿兼容字段还原为真实资金用途，三腿和新四腿各自共用预算。"""
    common = ["core_weight", "weight_ibes", "weight_neissQ"]
    fields = [*common, "weight_ipca", "weight_ols"]
    rows = []
    for s in LABELS:
        x = paths[s, "fixed"]
        a.compare("两档共用预算", x[fields], paths[s, "stress"][fields])
        w = x[fields].copy()
        if s in FOUR:
            a.compare("纯 OLS 兼容位", w.weight_ols, w.weight_ipca)
            w["weight_ipca"] = 0.
        else:
            a.compare("无纯 OLS 预算", w.weight_ols, 0.)
        if s in THREE:
            a.compare("三腿不含第四腿", w.weight_ipca, 0.)
        a.compare("资本只计一次", w.sum(axis=1), 1.)
        rows.append([LABELS[s], *(f"{value:.2%}" for value in w.mean())])
    for raw, diag, full in GROUPS:
        for spec in (diag, full):
            a.compare("重配前资金比例", paths[spec, "fixed"][fields], paths[raw, "fixed"][fields])
    three, four = (paths[g[0], "fixed"] for g in GROUPS)
    a.compare("新增纯 OLS 后原三腿等比例缩小", four[common],
              three[common].mul(1-four.weight_ols, axis=0))
    return table(["V0 月均预算", "核心", "预测修正", "净发行", "独立 OLS＋IPCA6", "纯 OLS"], rows)


def risk_summary(overlay, paths, metrics):
    """预测量是决策日覆盖股票的月方差，按 V0 本金计。保留共同与个股两项。"""
    ids = pd.MultiIndex.from_product([audit.NEW, a.CALENDAR], names=["spec", "month"])
    data = a.align(overlay, ids, "股票重配诊断")
    cols = [*audit.BEFORE, *audit.AFTER, *audit.ADJUST]
    cs.check(set(data) == set(cols) and np.isfinite(data[cols]).all().all()
             and data[cols].ge(0).all().all(), "诊断列缺失或无效")
    cs.check((data.covered > 0).all() and (data.covered <= data.gross + a.EPS).all()
             and (data.fallback <= data.covered + a.EPS).all(), "股票覆盖名义异常")
    cs.check((data.max_rel <= .5+a.EPS).all() and data.side_error.max() < 1e-9
             and data.kkt.max() < 1e-9, "仓位边界、两侧约束或最优性残差超限")
    for side in ("before", "after"):
        var = data["common_"+side] + data["idio_"+side]
        cs.check((var > 0.).all(), "覆盖组合的预测方差退化")
        data["vol_"+side] = np.sqrt(12*var)
    rows = []
    for raw, diag, full in GROUPS:
        original = data.loc[raw]
        # 仅个股方案只约束 D，完整方案约束两项合计。两个目标的检验口径不同。
        diagonal, complete = data.loc[diag], data.loc[full]
        total = complete.common_after + complete.idio_after
        cs.check((diagonal.idio_after <= original.idio_before + a.EPS).all()
                 and (total <= original.common_before + original.idio_before + a.EPS).all()
                 and (total <= diagonal.common_after + diagonal.idio_after + a.EPS).all(),
                 f"{raw} 的风险目标与调整结果不符")
        for spec in (raw, diag, full):
            d = data.loc[spec]
            a.compare("同组原目标及预测风险", d[audit.BEFORE], original[audit.BEFORE])
            if spec == raw:
                a.compare("原目标没有调整", d["shift"], 0.)
                a.compare("原目标前后风险", d.vol_after, d.vol_before)
            for mode in a.BPS:
                actual = paths[spec, mode]
                gap = np.abs(actual.gross_exposure.to_numpy() - d.gross_target.to_numpy())
                cs.check((gap <= actual.unfilled_abs.to_numpy()+a.TOL).all(), "实仓与执行目标不符")
            rec = dict(spec=spec, reference=raw, gross=d.gross.mean(), covered=d.covered.mean(),
                       coverage=(d.covered/d.gross).mean(), min_coverage=(d.covered/d.gross).min(),
                       fallback_covered=(d.fallback/d.covered).mean(),
                       fallback_total=(d.fallback/d.gross).mean(),
                       shift=d["shift"].mean(), shift_covered=(d["shift"]/d.covered).mean(),
                       max_rel=d.max_rel.max(), side_error=d.side_error.max(), kkt=d.kkt.max(),
                       proxy_gap=d.proxy_gap.mean(), target=d.gross_target.mean(),
                       vol_before=d.vol_before.mean(), vol_after=d.vol_after.mean(),
                       vol_change=(d.vol_after-d.vol_before).mean(),
                       vol_lower_months=int((d.vol_after < d.vol_before-a.EPS).sum()))
            for side in ("before", "after"):
                for component in ("common", "idio"):
                    key = component + "_" + side
                    rec[key] = d[key].mean()
            for mode, pf in product(a.BPS, cs.PORTS):
                z, ref = (metrics.loc[s, mode, pf] for s in (spec, raw))
                rec[f"{mode}_{pf}_vol"] = z.vol
                rec[f"{mode}_{pf}_vol_change"] = z.vol-ref.vol
            rows.append(rec)
    return data, pd.DataFrame(rows).set_index("spec", verify_integrity=True)


def headline(metrics, risks, pairs):
    rows = []
    for raw, full in FOCUS:
        z = risks.loc[full]
        ref, new = (metrics.loc[s, "fixed", "v10"] for s in (raw, full))
        test = pairs.loc[(raw, full, *PRIMARY)]
        official = pairs.loc[(BASE, full, *PRIMARY)]
        rows.append([contrast(raw, full), f"{z.vol_before:.2%} → {z.vol_after:.2%}",
                     f"{100*z.fixed_v0_vol_change:+.3f}", f"{100*(new.vol-ref.vol):+.3f}",
                     interval(test), f"{test.holm:.5f}", f"{official.ds:+.3f}"])
    return table(["完整减同组原目标", "覆盖股票预测波动", "V0 波动差（百分点）",
                  "V10 波动差（百分点）", "V10 夏普差及 95% 区间", "Holm p",
                  "完整减正式夏普"], rows)


def draw_primary(nav, data, dest):
    """每列对应一个原始决策组合，预测和账户净收益使用各自的口径。"""
    plt = shared.plot_tools()
    dates = nav.index.to_timestamp("M")
    with plt.rc_context(shared.STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(14, 8.6), layout="constrained", sharex=True)
        fig.suptitle("股票重配前后  ·  2015 年 2 月至 2025 年 11 月", fontsize=16)
        for j, (raw, diag, full) in enumerate(GROUPS):
            top, bottom = axes[:, j]
            top.set_title(LABELS[raw] + "及两种调整的覆盖股票预测年化波动", loc="left")
            bottom.set_title("V10 单边 10 基点累计净收益", loc="left")
            for s, color, style in ((raw, shared.BLUE, "--"), (diag, shared.GREEN, ":"),
                                    (full, shared.RED, "-")):
                top.plot(dates[1:], data.loc[s].vol_after.to_numpy(), color=color, ls=style,
                         lw=1.6, label=LABELS[s])
                path = nav[shared.nav_key(s, "fixed", "v10")]
                bottom.plot(dates, path-1, color=color, ls=style, lw=1.9, label=LABELS[s])
            base = nav[shared.nav_key(BASE, "fixed", "v10")]
            bottom.plot(dates, base-1, lw=1.4, color="#6b6477", label=LABELS[BASE])
            for ax in (top, bottom):
                shared.format_time(ax, 1 if ax is top else 0)
                ax.legend(loc="upper left", bbox_to_anchor=(0, -.09), ncol=4, fontsize=9,
                          columnspacing=1.1, frameon=False)
        fig.savefig(dest, dpi=155, bbox_inches="tight")
        plt.close(fig)


def draw_benchmarks(nav, dest):
    plt = shared.plot_tools()
    dates = nav.index.to_timestamp("M")
    with plt.rc_context(shared.STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8), layout="constrained", sharey=True)
        for ax, pf in zip(axes, cs.PORTS, strict=True):
            lines = [(shared.nav_key(s, "fixed", pf), LABELS[s], color, "-")
                     for s, color in zip((BASE, THREE[-1], FOUR[-1]),
                                         (shared.BLUE, shared.GREEN, shared.RED), strict=True)]
            lines += [("market", "美国市场", "#828f9d", "--"), ("mix", "九成现金加一成市场", "#915595", ":"),
                      ("rf", "现金", "#98701a", "-.")]
            for key, name, color, style in lines:
                r = nav[key]-1
                ax.plot(dates, r, lw=1.8, color=color, ls=style, label=f"{name}  {r.iloc[-1]:.1%}")
            ax.set_title(pf.upper() + "  ·  单边 10 基点累计净收益", loc="left")
            shared.format_time(ax)
            ax.legend(loc="upper left", bbox_to_anchor=(0, -.08), ncol=2, fontsize=9, frameon=False)
        fig.savefig(dest, dpi=150, bbox_inches="tight")
        plt.close(fig)


def pair_tables(pairs, deleted):
    first, second = [], []
    for old, new in EDGES:
        name = contrast(old, new)
        p = pairs.loc[(old, new, *PRIMARY)]
        first.append([name, interval(p), f"{p.p:.5f}", f"{p.holm:.5f}", interval(p, "dc")])
        sub = pairs.xs((old, new), level=["ref", "spec"])
        years = deleted.xs((old, new, *PRIMARY[:3]),
                           level=["ref", "spec", "mode", "portfolio", "period"]).ds
        cases = [("fixed", "v10", "early"), ("fixed", "v10", "late"),
                 ("fixed", "v0", "full"), ("stress", "v10", "full"), ("stress", "v0", "full")]
        second.append([name, *(f"{sub.at[(*key, 12), 'ds']:+.3f}" for key in cases),
                       f"{int(p.loo_positive)}/{len(years)}", f"{years.min():+.3f} 至 {years.max():+.3f}"])
    return "\n\n".join([
        table(["新减旧", "夏普差及 95% 区间", "原始 p", "Holm p", "复合年化差及 95% 区间（百分点）"], first),
        "以下均为超额夏普差。前 60 月为 2015 年 2 月至 2020 年 1 月，后 70 月为 2020 年 2 月至 2025 年 11 月。"
        "分段和逐一删除实现年均看单边 10 基点的 V10。费率列为全期结果。",
        table(["新减旧", "前 60 月", "后 70 月", "V0 10 基点", "V10 20 基点", "V0 20 基点",
               "删年正差次数", "删年差值范围"], second)])


def factor_tables(fits):
    def fmt(value, style):
        return format(value, style) if np.isfinite(value) else "不可估"

    def row(old, new, lag, term):
        role = "delta" if old else "level"
        return fits.loc[("fixed", "v10", role, old, new, lag, term), :]

    rows = []
    for old, new in [*(("", spec) for spec in LABELS), *EDGES]:
        label = contrast(old, new) if old else LABELS[new]
        alpha = row(old, new, 5, "alpha")
        rows.append([label, fmt(alpha.estimate, "+.3%"), fmt(alpha.p, ".4g"),
                     *(fmt(row(old, new, 5, term).estimate, "+.4f") for term in cs.ff.FF6)])
    details = []
    for raw, full in FOCUS:
        for term, name in shared.TERMS.items():
            z = row(raw, full, 5, term)
            style = "+.3%" if term == "alpha" else "+.4f"
            ps = [fmt(row(raw, full, lag, term).p, ".4g") for lag in (3, 4, 5)]
            details.append([LABELS[full], name, fmt(z.estimate, style), fmt(z.se, style),
                            fmt(z.t, "+.2f"), " / ".join(ps),
                            f"[{fmt(z.lo, style)}, {fmt(z.hi, style)}]"])
    return "\n\n".join([
        table(["V10 水平或差值", "年化 α", "NW5 的 α 检验 p", *list(shared.TERMS.values())[1:]], rows),
        "下表只看两组完整重配减同组原目标。标准误、t 和区间用 NW5，双侧 p 按 NW3、4、5 顺序列示。",
        table(["相对同组原目标", "回归项", "增量", "标准误", "t", "p（NW3 / 4 / 5）", "95% 区间"], details)])


def risk_tables(risks, metrics):
    coverage, risk, execution = [], [], []
    for raw, _, _ in GROUPS:
        z = risks.loc[raw]
        coverage.append([LABELS[raw], f"{z.gross:.2%}", f"{z.covered:.2%}",
                         f"{z.gross-z.covered:.2%}", f"{z.coverage:.2%}", f"{z.min_coverage:.2%}",
                         f"{z.fallback_covered:.2%}", f"{z.fallback_total:.2%}"])
    for s, z in risks.iterrows():
        v0, v10 = (metrics.loc[s, "fixed", pf] for pf in ("v0", "v10"))
        risk.append([LABELS[s], *(f"{1e6*z[k+'_before']:.2f} → {1e6*z[k+'_after']:.2f}"
                                  for k in ("common", "idio")),
                     f"{z.vol_before:.2%} → {z.vol_after:.2%}", int(z.vol_lower_months),
                     f"{v0.vol:.3%}", f"{v10.vol:.3%}"])
        execution.append([LABELS[s], f"{z['shift']:.2%}", f"{z.shift_covered:.2%}",
                          f"{z.max_rel:.1%}", f"{z.proxy_gap:.3%}", f"{z.target:.2%}",
                          f"{v0.stock_gross:.2%}", f"{v0.unfilled:.3%}", f"{v0.free_cash:.1%}"])
    return "\n\n".join([
        "### 哪些仓位进入预测",
        "同组三种处理的调整前目标相同。股票名义按多头与空头绝对金额相加，再除以 V0 期初资本。"
        "覆盖率按每月覆盖名义除以决策毛名义后取平均，另列最低月。替补指有当月特征、缺少训练期个股方差的仓位，"
        "分别以覆盖名义和全部决策毛名义为分母。表中比例衡量资金覆盖，无法据此推断股票只数。",
        table(["决策组合", "毛名义", "覆盖", "未覆盖", "平均覆盖率", "最低覆盖率",
               "替补占覆盖", "替补占全部"], coverage),
        "### 预测下降是否传到实际账户",
        "共同项和个股项是调整前后月度预测方差的均值，单位为百万分之一。每月先把两项相加，乘 12 再开方，"
        "最后按月平均得到预测年化波动。下降月数与同组原目标比较。实际波动按 10 基点总资本净收益的样本标准差乘 √12。"
        "正式四腿没有同口径的合并股票预测记录，实际表现见第 4 项。",
        table(["方案", "共同方差", "个股方差", "预测年化波动", "下降月数", "实际 V0", "实际 V10"], risk),
        "### 从决策目标到成交",
        "调整量是单只股票目标变化的绝对值之和，另列其占覆盖名义的月均比例。单股最大值取全期最大相对变化。"
        "原目标差距是调整前执行目标与决策估计的逐股绝对差之和。执行目标、实仓和未成交名义按股票统计，"
        "实仓、未成交和自由现金列取单边 10 基点 V0。调整量比较两套目标，实际换手还取决于成交前的漂移库存。",
        table(["方案", "调整量", "占覆盖", "单股最大", "原目标差距", "执行目标", "实仓", "未成交", "自由现金"], execution),
        f"两侧名义约束的最大误差为 {risks.side_error.max():.2e}，最优性条件（KKT）最大残差为 "
        f"{risks.kkt.max():.2e}。这些误差检验决策目标的求解精度，不能保证成交后逐股仍在原约束内。"])


def outcomes(metrics, pairs, risks):
    lines = []
    for raw, diag, full in GROUPS:
        r, d, f = (metrics.loc[s, "fixed", "v10"] for s in (raw, diag, full))
        z = risks.loc[full]
        test, versus_d, versus_base = (pairs.loc[(s, full, *PRIMARY)] for s in (raw, diag, BASE))
        stress = pairs.loc[(raw, full, "stress", "v10", "full", 12)]
        evidence = ("未通过 5% 的 Holm 检验" if test.holm >= .05 else
                    "通过 5% 的 Holm 检验，方向为正" if test.ds > 0 else "通过 5% 的 Holm 检验，方向为负")
        gross = f.gross_ann-r.gross_ann
        interest = f.interest_ann-r.interest_ann
        cost = r.fees_ann-f.fees_ann
        a.compare("净超额年化差", gross+interest+cost, f.excess_ann-r.excess_ann)
        vol_readout = ("降低了" if f.vol < r.vol else "未降低")
        return_readout = ("没有下降" if test.dc >= 0 else "有所下降")
        lines.append(
            f"**{LABELS[full]}相对{LABELS[raw]}。** 在单边 10 基点下，重配{vol_readout} V10 实际波动，"
            f"扣费后复合年化收益{return_readout}（差 {100*test.dc:+.3f} 个百分点）。"
            f"覆盖股票的平均预测波动变化 {100*z.vol_change:+.3f} 个百分点，"
            f"实际 V0、V10 波动分别变化 {100*z.fixed_v0_vol_change:+.3f}、{100*z.fixed_v10_vol_change:+.3f} 个百分点。"
            f"V10 回撤变化 {100*(f.mdd-r.mdd):+.3f} 个百分点，正值表示变浅。"
            f"年化算术超额变化 {10000*(f.excess_ann-r.excess_ann):+.1f} 基点，其中费前交易损益、利息收入和费用变化"
            f"分别贡献 {10000*gross:+.1f}、{10000*interest:+.1f}、{10000*cost:+.1f} 基点。"
            f"月均换手变化 {100*(f.turnover-r.turnover):+.2f} 个百分点。"
            f"净超额夏普差 {interval(test)}，{evidence}。20 基点时为 {interval(stress)}。"
            f"\n\n同组加入共同风险项后，相对仅用个股项的 V10 夏普差为 {interval(versus_d)}，"
            f"实际波动变化 {100*(f.vol-d.vol):+.3f} 个百分点。与正式四腿相比，夏普差为 {interval(versus_base)}，"
            f"复合年化差为 {interval(versus_base, 'dc')} 个百分点。")
    return "\n\n".join(lines)


def report(metrics, pairs, deleted, fits, nav, risks, budgets, errors):
    benchmarks = []
    for s in LABELS:
        z = metrics.loc[s, "fixed", "v10"]
        benchmarks.append([LABELS[s], f"{z.cagr:.3%}", f"{100*z.geo_rf:+.3f}", f"{100*z.geo_market:+.3f}",
                           f"{z.beta:+.3f}", f"{z.te:.2%}", f"{z.ir:+.3f}", f"{z.win36:.1%}"])
    market = table(["V10", "复合年化", "减现金（百分点）", "减市场（百分点）", "市场 β",
                    "跟踪误差", "信息比率", "三年胜率"], benchmarks)
    bands = []
    for old, new in FOCUS:
        for block in a.BLOCKS:
            p = pairs.loc[(old, new, *PRIMARY[:3], block)]
            bands.append([contrast(old, new), block, interval(p), interval(p, "dc")])
    sensitivity = table(["新减旧", "块长（月）", "夏普差及 95% 区间",
                         "复合年化差及 95% 区间（百分点）"], bands)
    end = nav.iloc[-1]
    raw_gap = pairs.loc[(THREE[0], FOUR[0], *PRIMARY)]
    full_gap = pairs.loc[(THREE[-1], FOUR[-1], *PRIMARY)]
    return f"""# 把 IPCA6 用在合并持仓后，实际账户风险如何变化

## 1. 投资思路

市场可能逐步消化盈利上修、股本收缩和价格接近历史高点的信息，盈利下修、持续融资和弱势股票则可能相对落后。多条信号也可能同时买进一批受相同冲击的股票。若在合并持仓后把资金从共同风险集中的股票转向同侧其他股票，组合有机会保留选股方向并降低净收益波动。反例是调整削弱了收益最强的仓位，或者交易成本抵销了降风险的好处。

主比较以**三腿原目标和四腿原目标**分别为起点。三腿只用动量、盈利修正和净发行，四腿另加纯 OLS 预测。两组都在合并后用完整 K6 重配。最后一列把完整方案和仍单独配置 OLS＋IPCA6 的正式账户比较，衡量替换的机会成本。

{headline(metrics, risks, pairs)}

主表取 2015 年 2 月至 2025 年 11 月的 130 个共同实现月，单边 10 基点。预测只覆盖有特征的主动股票，实际波动涵盖整个账户。两者的变化均以各自原目标为参照。

![两组股票预测风险及对应的实际净收益](scoring/primary.png)

## 3. 策略定义

月末用 CRSP 永久证券编号识别股票。在交易所代码 1、2、3 中，要求原始股价绝对值至少 5 美元、复权收盘价和滞后市值有效，按滞后市值取前 3,000 只。

- 核心动量每月合成跳过近 21 日的 105 日日内动量和 52 周高点接近度，多最高十分组、空最低十分组，各侧等权。按 126 日波动率向年化 12% 缩放，乘数最高 1.5，按 36 月市场 β 对冲。
- IBES6 只用月末形成日前的当月季度预测快照，以上修减下修人数除以预测人数。近六个月至少三个月有效且含当月，多平均广度严格高于 80 分位的股票，空低于 20 分位的股票，每月各侧等权。
- 净发行在季末按 252 个交易日内拆股调整股数的负对数变化排序，多最高十分组、空最低十分组，各侧等权，季中延续漂移持仓。

**三个资金起点。** 正式 four_iv_k6 的第四腿用冻结的 18 项特征 OLS 预测相对收益，通过完整 IPCA6 协方差逆矩阵调整，再按绝对权重合计 1 归一。三腿原目标完全移除第四腿，在其余三腿间重新分配。四腿原目标增加纯 OLS，按预测正负做多或做空，仓位按预测绝对值成比例，毛名义归一至 1。新四腿按纯 OLS 自身交易损益估波。六个候选都没有独立 IPCA 资金。

{budgets}

风险史从 2010 年 2 月开始，预热 60 月。首次决策为 2015 年 1 月 30 日，取 2012 年 2 月至 2015 年 1 月已实现的独立腿净交易损益，按 36 月样本波动率倒数归一，每半年重估，共 22 次。两档共用单边 10 基点的风险史，调整后的账户收益不反馈到资金比例。

| 决策组合 | 原目标 | 仅个股 | 完整 |
|---|---|---|---|
| 三腿 | three_raw | three_diag | three_full |
| 四腿含纯 OLS | four_raw | four_diag | four_full |

**股票如何重配。** 先合并各腿原始股票目标。原目标方案不做风险调整，仅个股方案最小化特异方差，完整方案最小化共同与特异方差之和。对当月特征覆盖的非零仓位，保留方向，绝对金额限于原额的 50% 至 150%，多头和空头总额各自固定。未覆盖股票沿用原目标。核心期货和 V10 被动市场配置均在优化范围之外。

**决策与执行。** 月末计算调整量时不使用下一收盘的报价筛选。季中净发行按截至决策日的持仓漂移估计，剔除已结算股票。把调整量加到执行目标，再与漂移库存按证券净额成交。下一交易日收盘缺有效报价时保留旧仓，未成交额不再分配。退市总收益只结算一次，旧仓等待成交的损益计入发生月。

**资金口径。** V0 是含交易费、现金与抵押利息、融资、分档借券、不可借惩罚和期货展期的总资本净收益。PB 按实仓记账，卖空所得受限，不重复计息。V10 每月按 90% V0 加 10% 美国市场总收益配置，市场部分未另扣复制费用。两档费率各自跟踪库存并重放成交。

## 4. 累计收益和配对结果

初始 1 元。期末现金为 {end.rf:.4f} 元，九成现金加一成美国市场为 {end.mix:.4f} 元，全额美国市场为 {end.market:.4f} 元。被动混合组合按月重置，匹配市场配置比例，实际 β 仍会不同。

![完整重配、正式账户、现金、被动混合和美国市场](scoring/benchmarks.png)

![三腿与四腿各自的原目标、仅个股和完整重配在两档费率下的累计收益](scoring/wealth.png)

每格按**单边 10 基点 / 20 基点**排列。波动按总资本净收益计算，回撤从初始净值 1 起按月末观察。月换手为实际净成交名义的一半除以资本。费用包含交易、借券、不可借惩罚、融资与合约费用，月均乘 12，V10 按九成折算。

{shared.performance_tables(metrics, LABELS)}

下表取 10 基点。年化差按两条复合年化收益直接相减，跟踪误差和信息比率按同期净收益减市场计算，三年胜率为滚动 36 月累计收益超过市场的窗口占比。

{market}

### 预登记的 12 组新减旧

前六项比较替换正式策略的结果。随后四项分别检验完整调整相对同组原目标和仅个股调整的变化。最后两项检验新增纯 OLS 及预算重分的合计影响。主检验为 10 基点 V10 全期超额夏普差，12 项统一进行 Holm 校正，独立于前一轮预算实验。区间按单项给出。

{pair_tables(pairs, deleted)}

两项重点比较另列循环区块长度敏感性。[全组区间和重抽胜率](out/pairs.csv)覆盖两种账户、两档费率、三个时段和三种块长。

{sensitivity}

## 5. FF6 风格归因

日因子分别复利到自然实现月。各账户用净总收益减 RF，配对回归直接用新账户减旧账户，RF 已抵销。截距和对应标准误乘 12，载荷与其标准误保留原尺度。下表前七行是单边 10 基点的 V10 水平，随后为全部增量。

{factor_tables(fits)}

[完整六因子表](scoring/ff6.csv)列出两档费率、V0 和 V10 下七条账户序列与十二条差值的系数、Newey–West 3、4、5 阶标准误、t、双侧正态近似 p、95% 区间和拟合优度。逐项 p 未做家族校正，残差退化时不可估的值留空。[原审计归因](out/attribution.csv)含单市场与 FF6 的常规费率 NW5 摘要。

## 7. 机制与理论

Kelly、Pruitt 与 Su（2019）用公司特征解释风险暴露，见[四腿说明的文献 4](../../四腿交易策略完整说明.md)。两只多头可能各自波动很低，遇到同一种冲击时却同时亏损。仅个股方案看不到这种联动。完整方案用当月特征和冻结映射得到每只股票的六维载荷，把多空净载荷与因子协方差结合得到共同方差，再加各股仓位平方乘特异方差 D 的总和。这里的六个潜在风险方向与 FF6 风格因子定义不同。

对原目标、仅个股和完整方案，预测表始终用上述两项之和评价。仅个股方案即使压低特异方差，也可能提高共同方差。三腿不使用 OLS 预期收益，四腿的预期收益只决定初始持仓。优化时两组均不设预期收益下限。纯 OLS 只持有具备当月特征的股票，加入后原三腿的权重等比例缩小，未覆盖的股票名义也随之缩小。覆盖率的变化包含这种资金重分效应。

{risk_tables(risks, metrics)}

## 9. 结论和局限

{outcomes(metrics, pairs, risks)}

新增纯 OLS 并重分预算后，四腿减三腿的 V10 超额夏普差在原目标下为 {interval(raw_gap)}，完整重配下为 {interval(full_gap)}。这些差值同时包含原三腿预算、核心对冲规模和订单抵销的变化，无法单独识别 OLS 的选股能力。

模型内风险下降是优化目标直接带来的结果。若实际账户波动没有下降，或净收益损失抵销了波动改善，就削弱了重配有利于投资者的解释。未覆盖持仓、特异方差替补、成交偏差、交易费用和市场对冲都可能造成差异。区间跨零不能证明等价。2015 年前不满足原定预热要求，2015 年以来均为反复观察的开发历史，本轮不据此选择参数或更换正式账户。

## 10. 答辩附录

**可得日和标签。** OLS 从 2001 年 7 月至 2006 年 11 月的 65 个形成月逐月做带截距截面回归，冻结平均斜率。最后训练标签于 2007 年 1 月 3 日结算。K6 沿用[原验证决定](../k6_adoption_20261215/README.md)，最后验证标签于 2010 年 1 月 4 日结算，早于 1 月 29 日部署。完整持有标签到再下月首个交易日收盘才结算，资金配权只读取截至决策月末已实现的自然月交易损益。

**缺失和模型版本。** 年报取报告期末加六个月及有效 pdate、fdate 中最晚日再加一天，检查报告日链接。研发缺失记零，其余财务特征按当月中位数填补，价格特征不补。年报重述和申报映射缺口仍在，仅部分重建 S2。个股训练方差缺失用训练截面中位数，月方差下限 0.0025。当前风险史 ipca 对应正式 K6，pit 占位且 WQ40 预算为零。新四腿月账的 weight_ipca 是 weight_ols 的兼容列，两列仅计一次。

**复算口径。** 日 RF 按自然月复利。净总收益减 RF 后，月均乘 12 得算术年化超额，均值除以样本标准差再乘 √12 得年化夏普。按相同月份成块抽取新、旧和现金，共 5,000 次，以 12 月循环块为主，取 2.5% 和 97.5% 分位。主检验 p 用中心化双侧分布。删年按实现年剔除，沿用原仓位路径。

**复核范围。** 190 月四腿风险史和两档正式月账的最大绝对误差分别为 {errors['risk']:.2e}、{errors['fixed']:.2e}、{errors['stress']:.2e}。独立复核覆盖 1,820 行账户月账、780 行股票重配诊断及 12 组配对。聚合表保留了成交与求解残差，无法据此重建每笔订单、逐股持仓或覆盖股票单独的实现收益。实际借券、冲击与容量仍需验证。

- [预登记](PREREG.md) · [来源清单](out/manifest.json) · [独立复核](out/audit.json) · [评分文件摘要](scoring/sources.json)
- [各腿交易损益](out/legs.csv) · [月度预测](out/overlay.csv) · [风险与覆盖汇总](scoring/risk.csv) · [成交检查](out/checks.csv)
- [账户月账](out/monthly.csv) · [净值](scoring/wealth.csv) · [绩效与费用](scoring/metrics.csv) · [分段汇总](out/summary.csv) · [逐年剔除](out/leave_year.csv)
"""


def main():
    document, assets = HERE / "SCORING.md", HERE / "scoring"
    cs.check(not document.exists() and not assets.exists(), "已有评分报告或附件，拒绝覆盖")
    tables, sources = inputs()
    paths, scores, pairs, deleted = shared.compare_accounts(tables, EDGES)
    _, errors = shared.reconcile_official(paths, tables["legs"])
    budgets = allocation(paths)
    nav = shared.wealth_table(paths)
    metrics = shared.account_table(paths, scores, nav)
    data, risks = risk_summary(tables["overlay"], paths, metrics)
    fits = factor_table(paths, tables["attribution"], EDGES)
    body = report(metrics, pairs, deleted, fits, nav, risks, budgets, errors)
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        stage = Path(tmp)
        package = stage / assets.name
        package.mkdir()
        nav.to_csv(package / "wealth.csv", index_label="month")
        metrics.to_csv(package / "metrics.csv")
        fits.to_csv(package / "ff6.csv")
        risks.to_csv(package / "risk.csv")
        draw_primary(nav, data, package / "primary.png")
        draw_benchmarks(nav, package / "benchmarks.png")
        shared.draw_comparisons(nav, BASE, GROUPS, LABELS, package / "wealth.png")
        draft = stage / document.name
        draft.write_text(body, encoding="utf-8")
        final = audit.fingerprint()
        versions = shared.signatures(HERE, EDGES, [name+".csv" for name in tables])
        cs.check(final.items() <= sources.items() and versions == sources["report_inputs"]
                 and sources["publisher"] == cs.sha(Path(__file__)), "出报期间输入版本发生变化")
        sources["outputs"] = {f.relative_to(stage).as_posix(): cs.sha(f)
                              for f in [draft, *sorted(package.iterdir())]}
        (package / "sources.json").write_text(
            json.dumps(sources, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        package.rename(assets)
        try:
            draft.rename(document)
        except OSError:
            assets.rename(package)
            raise
    print(document)


if __name__ == "__main__":
    main()
