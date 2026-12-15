"""独立复核四腿 K6 集中度实验。只读落盘聚合表、版本记录和两份日因子。

单位腿 ls_net 只用于事前风险。PB 从合单成交后的名义和交易净损益复算。
逐证券事件以 checks 为据，目标毛敞口在月账可识别的范围内交叉验证。
"""
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT, OUT = HERE.parents[1], HERE / "out"
sys.path.insert(0, str(ROOT))
from results.ipca_channels_20261215 import verify as channels
from results.k6_adoption_20261215 import verify as k6

a, erc, v = channels.a, channels.erc, channels.v
need, compare = a.require, a.compare
REF = k6.HERE / "out"
ARCHIVE = channels.OUT
DECISION = "f29fb701cc456b217333f6625c10c5c107180bacc84c9340a4628a384ac90218"
BASE = "four_iv_k6"
SPECS = (BASE, "cap50", "cap40", "cap60", "half_nav", "cash50", "match50",
         "power00", "power25", "power50", "power75", "blend50", "erc36")
LEGS = ["core", "ibes", "neissQ", "ipca"]
RC = ["rc_" + s for s in LEGS]
GROSS = ["gross_before", "gross_after"]
ACCOUNTS = {"fixed": "current_monthly.csv", "stress": "stress_monthly.csv"}
FILES = {*(name + ".csv" for name in a.FILES), "budget.csv", "financial.json", "fits.csv"}
ERC_TOL = 1e-6


def document(path):
    return k6.document({path.name: path.read_bytes()}, path.name)


def fingerprint():
    raw = (OUT / "manifest.json").read_bytes()
    manifest = k6.document({"manifest.json": raw}, "manifest.json")
    sources, outputs = manifest["sources"], manifest["outputs"]
    need(manifest["contrasts"] == [[BASE, s] for s in SPECS[1:]], "须按登记次序列出旧、新对照")
    need(set(outputs) == FILES and {p.name for p in OUT.glob("*.csv")} == FILES - {"financial.json"},
         "输出表集合与登记不符")
    for name in FILES:
        path = OUT / name
        need(path.resolve() == path and path.is_file() and a.digest(path) == outputs[name],
             f"{name} 缺失或签名不符")

    # 固定发布决定和原审计的摘要。只核对继承的来源记录，不沿清单扫描原始数据。
    need(a.digest(REF / "decision.json") == DECISION, "K6 发布决定已变更")
    decision = document(REF / "decision.json")
    stamp = document(REF.parent / "audit.json")
    need(stamp["status"] == "PASS" and stamp["outputs"] == {
        **decision["outputs"], "decision.json": DECISION}, "K6 发布审计不符")
    for name in (*ACCOUNTS.values(), "risk_history.csv"):
        need(a.digest(REF / name) == decision["outputs"][name], f"K6 {name} 签名不符")
    need(a.digest(ARCHIVE / "manifest.json") == decision["manifest_hash"] and
         a.digest(ARCHIVE / "audit.json") == decision["source_audit"], "原渠道实验签名不符")
    archive = document(ARCHIVE / "manifest.json")
    review = document(ARCHIVE / "audit.json")
    need(review["status"] == "PASS" and review["manifest_hash"] == decision["manifest_hash"]
         and review["winner"] == "k06" and decision["source_arm"] == "selected", "K6 来源不符")
    for name in ("financial.json", "fits.csv", "coefficients.csv", "legs.csv", "checks.csv",
                 "coverage.csv"):
        need(a.digest(ARCHIVE / name) == archive["outputs"][name], f"原渠道 {name} 签名不符")
    for key, digest in archive["sources"].items():
        if key not in ("strategy_current.py", "compare_strategy.py"):
            need(sources.get(key) == digest, f"继承来源 {key} 已变更")
    for path in (HERE / "PREREG.md", HERE / "run.py", Path(__file__), ROOT / "strategy_current.py",
                 ROOT / "compare_strategy.py", erc.FF, a.FF6, Path(a.__file__), Path(erc.__file__),
                 Path(v.__file__), Path(v.prior.__file__), Path(channels.__file__),
                 REF.parent / "audit.json", REF / "decision.json", REF / "risk_history.csv",
                 *(REF / name for name in ACCOUNTS.values()), ARCHIVE / "manifest.json",
                 ARCHIVE / "audit.json", ARCHIVE / "financial.json", ARCHIVE / "fits.csv",
                 ARCHIVE / "coefficients.csv"):
        key = path.resolve().relative_to(ROOT).as_posix()
        need(sources.get(key) == a.digest(path), f"{key} 缺少签名或版本不符")
    return hashlib.sha256(raw).hexdigest(), [(new, old) for old, new in manifest["contrasts"]]


def model_records(report):
    info = document(OUT / "financial.json")
    need(info == document(ARCHIVE / "financial.json") and info["s2_reproduction_verified"] is False,
         "财报修订或 S2 证据范围已变更")
    # 原财报 K9 仅用于复现原始目标，修订财报的 k06 才是本轮风险模型。
    index = pd.Index(["four_iv", "k06"], name="spec")
    fits = a.align(a.read(OUT / "fits.csv"), index, "fits")
    ref = a.read(ARCHIVE / "fits.csv").set_index("spec", verify_integrity=True).loc[index]
    numeric = ["k", "n", "months", "securities", "median", "iterations", "last_update", "condition"]
    flags = ["converged", "ridge"]
    # 归档表还有未拟合的 K，布尔列可能被读成含空值的 object。
    need(set(fits) == {*numeric, *flags} and all(fits[c].dtype == bool for c in flags)
         and np.array_equal(fits[flags], ref[flags]) and fits.at["k06", "converged"],
         "拟合字段或收敛记录不符")
    report["fits_max_error"] = compare("冻结模型拟合", fits[numeric], ref[numeric], a.EPS)
    report["fits_rows"] = len(fits)


def history(closes, report):
    legs = a.read(OUT / "legs.csv")
    frozen = a.read(REF / "risk_history.csv")
    original = a.read(ARCHIVE / "legs.csv")
    months = a.FORM + 1
    need(list(legs) == ["formation_date", *a.BASE] and list(frozen) == ["month", *k6.LEGS],
         "风险史字段不符")
    need(legs.formation_date.equals(original.formation_date)
         and np.array_equal(pd.DatetimeIndex(legs.formation_date), closes)
         and pd.Index(frozen.month).equals(months.astype(str)) and months[60:].equals(a.MONTHS),
         "形成日、实现月或暖机期错位")
    pnl = legs[list(k6.LEGS)].set_axis(months)
    report["risk_history_error"] = compare("K6 逐月风险史", pnl, frozen[list(k6.LEGS)], a.EPS)
    report["selected_history_error"] = compare(
        "原渠道四腿及占位列", legs[list(a.BASE)], original[["ih", "ibes", "pit", "neissQ", "selected"]],
        a.EPS)
    need((pnl.to_numpy() > -1).all() and pnl.ibes.iloc[:2].eq(0).all(), "无效单位腿损益")
    report["legs_rows"] = len(pnl)
    return pnl


def capped(iv, limit):
    """解 sum(min(limit, scale * iv)) = 1。按原权重从大到小枚举封顶数。"""
    order = np.argsort(-iv)
    for n in range(len(iv)):
        scale = (1. - n * limit) / iv[order[n:]].sum()
        w = np.minimum(limit, scale * iv)
        if abs(w.sum() - 1.) <= a.EPS:
            return w
    raise ValueError(f"无法满配，上限 {limit}")


def equal_risk(cov):
    """在相关矩阵上逐坐标解 x_i (R x)_i = 1，再还原资本权重。"""
    sd = np.sqrt(cov.diagonal())
    corr = cov / np.outer(sd, sd)
    x = np.ones(len(sd))
    for _ in range(1000):
        for i in range(len(x)):
            cross = corr[i] @ x - x[i]
            x[i] = (np.hypot(cross, 2.) - cross) / 2
        if np.max(np.abs(x * (corr @ x) - 1.)) < a.EPS:
            w = x / sd
            return w / w.sum()
    raise ValueError("等风险贡献独立复算未收敛")


def policies(x):
    sd = x.std(axis=0, ddof=1)
    cov = np.cov(x, rowvar=False, ddof=1)
    need(x.shape == (36, 4) and np.linalg.eigvalsh(cov).min() > 0, "四腿样本协方差退化")
    iv = (1 / sd) / (1 / sd).sum()
    weights = {BASE: iv}
    for name, limit in (("cap50", .5), ("cap40", .4), ("cap60", .6), ("half_nav", 5/9)):
        weights[name] = capped(iv, limit)
    weights["cash50"] = np.r_[iv[:-1], min(iv[-1], .5)]
    cap = weights["cap50"]
    scale = min(1., (x @ iv).std(ddof=1) / (x @ cap).std(ddof=1))
    weights["match50"] = scale * cap
    for power in (0, 25, 50, 75):
        raw = sd ** (-power / 100)
        weights[f"power{power:02d}"] = raw / raw.sum()
    weights["blend50"] = .5 * (iv + weights["power00"])
    weights["erc36"] = equal_risk(cov)
    return weights


def budgets(pnl, report):
    index = pd.MultiIndex.from_product([SPECS, a.CALENDAR], names=["spec", "month"])
    table = a.align(a.read(OUT / "budget.csv"), index, "budget")
    need(set(table) == {*LEGS, *RC, "reserve", "vol", *GROSS}
         and np.isfinite(table.to_numpy(float)).all(), "预算字段或数值无效")
    need((table[LEGS + GROSS + ["vol"]] > 0).all().all() and table.reserve.between(0., 1.).all(),
         "权重、未分配额、波动或目标毛敞口越界")
    compare("预算与留存合计", table[LEGS].sum(axis=1) + table.reserve, 1., a.EPS)
    compare("风险贡献合计", table[RC].sum(axis=1), 1., a.EPS)
    errors, erc_errors, risks = [], [], []
    decisions = a.MONTHS[::6]
    for m in decisions:
        # 首笔 2015-02 取 2012-02 至 2015-01。六个月内预算和风险估计一并冻结。
        x = pnl.loc[m-36:m-1].to_numpy(float)
        expected = policies(x)
        centered = x - x.mean(axis=0)
        months = a.CALENDAR[(a.MONTHS >= m) & (a.MONTHS < m+6)]
        for spec in SPECS:
            block = table.loc[spec].loc[months]
            label = f"{spec} {m}"
            w = block[LEGS].iloc[0].to_numpy(float)
            compare(label + " 半年持有", block[LEGS], np.tile(w, (len(block), 1)), a.EPS)
            if spec == "erc36":
                erc_errors.append(compare(label + " 权重", w, expected[spec], ERC_TOL))
            else:
                errors.append(compare(label + " 权重", w, expected[spec], a.EPS))
            reserve = max(0., 1. - expected[spec].sum())
            compare(label + " 留存", block.reserve, reserve, a.EPS)
            # 用各腿加权损益与组合损益的协动复算 Euler 份额，保留负贡献。
            weighted = centered * w
            total = weighted.sum(axis=1)
            ss = total @ total
            need(ss > 0, label + " 组合方差退化")
            shares = weighted.T @ total / ss
            if spec == "erc36":
                erc_errors.append(compare(label + " 等风险", shares, .25, ERC_TOL))
            risk = np.r_[shares, np.sqrt(12 * ss / (len(x) - 1))]
            risks.append(compare(label + " 风险", block[RC + ["vol"]],
                                 np.tile(risk, (len(block), 1)), a.EPS))
    report.update(budget_rows=len(table), rebalances=len(decisions), budget_max_error=max(errors),
                  erc_max_error=max(erc_errors), risk_max_error=max(risks))
    return table


def baseline(df, report):
    errors = {}
    for mode, name in ACCOUNTS.items():
        actual = df.xs((BASE, mode), level=["spec", "mode"], drop_level=False)
        ref = a.align(a.read(REF / name), actual.index, name)
        need(set(actual) == {*ref, "weight_wq40Q"} and actual.formation_date.equals(ref.formation_date)
             and actual.margin_violation.equals(ref.margin_violation), f"{name} 字段、形成日或保证金标记")
        fields = ref.columns.drop(["formation_date", "margin_violation"])
        errors[mode] = {c: compare(f"{name} {c}", actual[c], ref[c], 1e-11) for c in fields}
    report["baseline_errors"] = errors
    report["baseline_max_error"] = max(max(cols.values()) for cols in errors.values())


def execution(df, report):
    v.execution_checks(df.index, report)
    checks = a.align(a.read(OUT / "checks.csv"), df.index, "checks")
    need(checks.blocked.gt(0).equals(df.unfilled_abs.gt(0)), "受阻笔数与未成交名义不符")
    counts = ["blocked", "settled"]
    archived = a.read(ARCHIVE / "checks.csv")
    actual = checks.loc[BASE, counts]
    ref = a.align(archived.loc[archived.spec == "selected"], actual.index, "K6 执行记录")
    compare("基准逐月受阻与结算笔数", actual, ref[counts], 0.)
    compare("两档受阻与结算笔数", checks.xs("fixed", level="mode")[counts],
            checks.xs("stress", level="mode")[counts], 0.)
    # 两档都从空仓启动。后续库存的分母会随费用变化，不能强制每月成交量相等。
    first = df.xs(a.CALENDAR[0], level="month")
    fields = [*a.NOTIONAL, *a.MIX, "turnover", "unfilled_abs"]
    fixed, stress = (first.xs(m, level="mode") for m in ("fixed", "stress"))
    compare("空仓启动名义和换手", fixed[fields], stress[fields], a.EPS)
    compare("空仓启动费前损益", fixed.ls_net + fixed.trade_cost,
            stress.ls_net + stress.trade_cost, a.EPS)


def gross_exposure(table, df, report):
    """合单前按预算线性相加。合单后受阻旧仓会使实际毛敞口偏离目标。"""
    need((table.gross_after <= table.gross_before + a.TOL).all(), "合单增加股票目标毛名义")
    cap, matched = table.loc["cap50"], table.loc["match50"]
    compare("等比例缩放合单前后目标", matched[GROSS],
            cap[GROSS].mul(1. - matched.reserve, axis=0))

    # K6 原目标毛名义为一。用原覆盖表的报价剔除量锁定第四腿，
    # 其余三腿的单位毛名义每月只能有一组，须同时解释所有方案。
    coverage = a.read(ARCHIVE / "coverage.csv")
    masked = coverage.loc[coverage.spec == "selected"].set_index("date", verify_integrity=True)
    dates = df.xs((BASE, "fixed"), level=["spec", "mode"]).formation_date
    unit_ipca = 1. - masked.loc[dates.to_numpy(), "quote_masked_gross"].to_numpy(float)
    errors = []
    for month, ipca in zip(a.CALENDAR, unit_ipca, strict=True):
        block = table.xs(month, level="month")
        w = block[LEGS].to_numpy(float)
        other = block.gross_before.to_numpy(float) - w[:, 3] * ipca
        unit = np.linalg.lstsq(w[:, :3], other, rcond=None)[0]
        need((unit >= -a.TOL).all(), f"{month} 隐含单位腿股票毛名义为负")
        errors.append(compare(f"{month} 合单前毛名义", block.gross_before, w @ np.r_[unit, ipca]))
    report["gross_before_max_error"] = max(errors)

    target = table.gross_after
    opening = a.CALENDAR[0]
    for mode in a.BPS:
        account = df.xs(mode, level="mode")
        need(account.index.equals(target.index), "目标与成交索引不符")
        diff = (target - account.gross_exposure).abs()
        need((diff <= account.unfilled_abs + a.TOL).all(), f"{mode} 目标毛名义偏差超过未成交额")
        start = account.xs(opening, level="month")
        compare(f"{mode} 首月目标毛名义", target.xs(opening, level="month"),
                start.gross_exposure + start.unfilled_abs)
        # 期货来自 Core，始终可成交，不计入股票目标毛名义。
        core = account.loc[BASE]
        future = core.futures_notional / core.core_weight
        compare(f"{mode} Core 期货名义", account.futures_notional,
                account.core_weight.mul(future, level="month"))


def accounts(closes, rates, table, report):
    index = pd.MultiIndex.from_product([SPECS, list(a.BPS), a.CALENDAR],
                                       names=["spec", "mode", "month"])
    df = a.align(a.read(OUT / "monthly.csv"), index, "monthly")
    count = len(SPECS) * len(a.BPS)
    need(np.array_equal(pd.DatetimeIndex(df.formation_date), np.tile(closes[60:], count)),
         "组合形成日错位")
    need(df.weight_wq40Q.eq(0.).all(), "WQ40 占位权重非零")
    baseline(df, report)
    weights = table.loc[index.droplevel("mode"), LEGS].to_numpy(float)
    report["weight_max_error"] = compare("两档月账与预算", df[list(k6.WEIGHTS)], weights, a.EPS)
    report["weight_mode_max_error"] = compare("两档共用预算", df.xs("fixed", level="mode")[a.WEIGHTS],
                                              df.xs("stress", level="mode")[a.WEIGHTS], a.EPS)
    benchmarks = np.tile(rates, (count, 1))
    report["benchmark_max_error"] = compare("实现月 RF 与市场", df[["rf", "mkt"]], benchmarks)
    v.ledger(df, benchmarks, report)
    execution(df, report)
    gross_exposure(table, df, report)
    report.update(paths=count, monthly_rows=len(df))
    return {key: frame.droplevel(["spec", "mode"])
            for key, frame in df.groupby(level=["spec", "mode"], sort=False)}


def ff6_nw(paths, edges, report):
    """归因表只存 NW5 摘要。另验各阶全部系数的标准误及新减旧回归。"""
    factors = ["mktrf", "smb", "hml", "rmw", "cma", "umd"]
    daily = pd.read_parquet(a.FF6, columns=["date", *factors]).set_index("date").sort_index()
    monthly = (1. + daily[factors]).groupby(pd.DatetimeIndex(daily.index).to_period("M")).prod() - 1.
    x = np.column_stack([np.ones(len(a.MONTHS)), monthly.loc[a.MONTHS].to_numpy(float)])
    projection = np.linalg.solve(x.T @ x, x.T)
    attr = a.read(OUT / "attribution.csv")
    ref = attr.loc[attr.model.eq("FF6")].set_index(["portfolio", "spec"], verify_integrity=True)
    errors = []
    for pf in a.PORTS:
        rf = paths[BASE, "fixed"].rf.to_numpy(float)
        returns = {s: paths[s, "fixed"][pf].to_numpy(float) for s in SPECS}
        y = np.column_stack([*(returns[s] - rf for s in SPECS),
                             *(returns[new] - returns[old] for new, old in edges)])
        coef = projection @ y
        delta = np.column_stack([coef[:, SPECS.index(new)] - coef[:, SPECS.index(old)]
                                 for new, old in edges])
        errors.append(compare(pf + " FF6 增量系数", coef[:, len(SPECS):], delta))
        # 每个系数的影响序列按月排列。Bartlett 加权自协方差等价于
        # 两端补零后所有长度 lag+1 的移动和平方之和除以窗口长度。
        influence = (y - x @ coef)[:, None, :] * projection.T[:, :, None]
        for lag in (3, 4, 5):
            variance = (influence ** 2).sum(axis=0)
            for k in range(1, lag + 1):
                cross = (influence[k:] * influence[:-k]).sum(axis=0)
                variance += 2 * (1 - k / (lag + 1)) * cross
            padded = np.pad(influence, ((lag + 1, lag), (0, 0), (0, 0)))
            sums = padded.cumsum(axis=0)
            moving = sums[lag + 1:] - sums[:-lag - 1]
            se = np.sqrt((moving ** 2).sum(axis=0) / (lag + 1))
            need((variance >= 0).all(), f"{pf} NW{lag} 方差无效")
            errors.append(compare(f"{pf} NW{lag} 标准误", se, np.sqrt(variance), a.EPS))
            if lag == 5:
                alpha, width = 12 * coef[0], 1.96 * 12 * se[0]
                expected = np.column_stack([alpha, alpha-width, alpha+width, coef[1], coef[-1]])
                fields = ["alpha_ann", "lo", "hi", "market_beta", "umd"]
                errors.append(compare(pf + " NW5 归因", ref.loc[pf.upper()].loc[list(SPECS), fields],
                                      expected[:len(SPECS)]))
    report.update(ff6_lags=[3, 4, 5], ff6_series=len(a.PORTS) * (len(SPECS) + len(edges)),
                  ff6_max_error=max(errors))


def statistics(paths, edges, report):
    # 复用独立审计计算器。清单为旧、新，配对计算及落盘索引均为新、旧。
    with (patch.object(a, "OUT", OUT), patch.object(a, "BOOKS", dict.fromkeys(SPECS, a.BASE)),
          patch.object(channels, "SPECS", SPECS), patch.object(channels, "BASE", BASE),
          patch.object(erc, "PAIRS", edges)):
        a.summaries(paths, report)
        channels.paired(paths, edges, report)
        # 旧归因器仅从 base 读取同窗市场和 RF。
        a.attribution({**paths, ("base", "fixed"): paths[BASE, "fixed"]}, report)
    ff6_nw(paths, edges, report)
    for name in ("summary", "pairs", "leave_year", "attribution"):
        report[name + "_max_error"] = max(report.pop(name + "_max_errors").values())


def main():
    target = OUT / "audit.json"
    target.unlink(missing_ok=True)  # 复核失败时不能沿用上一次 PASS。
    signature, edges = fingerprint()
    report = dict(manifest_hash=signature, outputs_checked=len(FILES))
    model_records(report)
    closes, rates = v.benchmarks(report)
    pnl = history(closes, report)
    table = budgets(pnl, report)
    with patch.object(v, "OUT", OUT):
        paths = accounts(closes, rates, table, report)
    statistics(paths, edges, report)
    need(fingerprint()[0] == signature, "复核期间清单、来源或落盘版本发生变化")
    result = json.dumps(dict(status="PASS", **report), indent=2, allow_nan=False)
    target.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
