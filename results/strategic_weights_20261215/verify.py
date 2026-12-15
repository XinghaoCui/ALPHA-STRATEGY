"""从四腿净损益、已签名的旧对照和落盘账户复核战略预算实验。

用线性下界逐期验证凸目标的最优性，不调用回放或其优化器。
证券级成交沿用已保存的检查记录，PB、区间与归因从月账重算。
"""
import hashlib
from itertools import product
import json
from pathlib import Path
import re
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
ROOT, OUT = HERE.parents[1], HERE / "out"
sys.path.insert(0, str(ROOT))
from results.ipca_budget_20261215 import verify as prior

a, v = prior.a, prior.v
need, compare = prior.need, prior.compare
LEGS, RC, GROSS = prior.LEGS, prior.RC, prior.GROSS
BASE = "four_iv_k6"
MAIN = "strategic"
SPECS = (BASE, MAIN, "no_anchor", "no_turn", "no_cap", "half_anchor",
         "double_anchor", "hard_turn", "half_nav", "power00")
EDGES = ([(BASE, s) for s in SPECS[1:]]
         + [(s, MAIN) for s in ("half_nav", "power00", "no_anchor", "no_turn", "no_cap")]
         + [(MAIN, "hard_turn")])
CONTROLS = (BASE, "half_nav", "power00")
NEW = tuple(s for s in SPECS if s not in CONTROLS)
FILES = {name + ".csv" for name in (*a.FILES, "budget")}
OLD_OUT = prior.OUT
OLD_MANIFEST = "be049bcad132a4b7ac0445cd1126d65eee0c7a387303dc735dc0c3a381e3b2f5"
OVERLAY = HERE.parent / "ipca_overlay_20261215"
CAP = 5 / 9
GAP_TOL = 2e-6
SIGNS = np.array(list(product((-1., 1.), repeat=4)))


def fingerprint():
    # 必须在切换 prior.OUT 和 prior.SPECS 的上下文之外验证原预算版本。
    old_hash, _ = prior.fingerprint()
    need(old_hash == OLD_MANIFEST, "原预算清单与冻结版本不符")
    old = prior.document(OLD_OUT / "manifest.json")
    audit = prior.document(OLD_OUT / "audit.json")
    published = prior.document(prior.HERE / "scoring/sources.json")
    publisher = prior.HERE / "publish.py"
    key = publisher.relative_to(ROOT).as_posix()
    need(audit["status"] == "PASS" and audit["manifest_hash"] == old_hash == published["manifest"]
         and published["audit"] == a.digest(OLD_OUT / "audit.json")
         and published["publisher"] == a.digest(publisher)
         and published["publisher_at_replay"] == old["sources"][key],
         "原预算回放、独立复核与发布版本不符")

    path = OUT / "manifest.json"
    need(path.is_file() and path.resolve() == path, "本轮清单路径无效")
    raw = path.read_bytes()
    manifest = prior.k6.document({path.name: raw}, path.name)
    need(manifest["contrasts"] == [list(edge) for edge in EDGES], "15 组对照或顺序不符")
    cache = manifest["local_cache_sha256"]
    need(isinstance(cache, str) and re.fullmatch("[0-9a-f]{64}", cache)
         and cache == old["local_cache_sha256"], "模型缓存签名不符")
    outputs = manifest["outputs"]
    need(set(outputs) == FILES and
         {p.name for p in OUT.iterdir()} - {"manifest.json", "audit.json"} == FILES,
         "输出必须为七张通用表及 budget.csv")
    for name in FILES:
        path = OUT / name
        need(path.is_file() and path.resolve() == path and a.digest(path) == outputs[name],
             f"{name} 缺失或签名不符")

    # 独立列出 frozen(HERE) 的增量。原预算发布脚本的回放和发布版本分别验签。
    expected = old["sources"].copy()
    expected[key] = published["publisher"]
    dependencies = {
        HERE / "PREREG.md", HERE / "run.py", HERE / "publish.py", Path(__file__).resolve(),
        *HERE.glob("*.py"), Path(prior.k6.__file__).resolve(), prior.HERE / "scoring/sources.json",
        OVERLAY / "run.py", OVERLAY / "publish.py", OVERLAY / "risk.py",
        OLD_OUT / "manifest.json", OLD_OUT / "audit.json", OLD_OUT / "legs.csv",
        OLD_OUT / "monthly.csv", OLD_OUT / "checks.csv", OLD_OUT / "budget.csv",
    }
    for path in dependencies:
        need(path.is_file() and path.resolve() == path, f"来源文件无效 {path}")
        expected[path.relative_to(ROOT).as_posix()] = a.digest(path)
    sources = manifest["sources"]
    need(set(sources) == set(expected), "继承来源或本轮依赖清单不完整或有多余项")
    for key, digest in expected.items():
        need(sources[key] == digest, f"{key} 来源签名不符")
    return dict(manifest_hash=hashlib.sha256(raw).hexdigest(), budget_manifest_hash=old_hash,
                local_cache_sha256=cache, outputs_checked=len(outputs))


def optimality(spec, month, w, previous, normalized):
    """在已保存权重处只线性化光滑项。目标值减全局下界即次优程度的上界。"""
    label = f"{spec} {month}"
    anchor = {"no_anchor": 0., "half_anchor": 1/16, "double_anchor": 1/4}.get(spec, 1/8)
    cap = 1. if spec == "no_cap" else CAP
    penalty = 0. if previous is None or spec == "no_turn" else .005
    hard = previous is not None and spec == "hard_turn"
    need(w.min() >= 0. and w.max() <= cap + a.EPS, label + " 单腿预算越界")
    distance = 0. if previous is None else np.abs(w - previous).sum()
    need(not hard or distance <= .10 + a.EPS, label + " 单向换手超过 5%")
    gradient = normalized @ w + 2 * anchor * (w - .25)

    # ||x-p||₁ 是 16 个符号向量与 x-p 内积的最大值。
    # 只引入一个上界 t，硬换手时 t <= 0.10。首次及无惩罚时省略该项。
    lhs = rhs = None
    if penalty or hard:
        lhs = np.column_stack((SIGNS, -np.ones(len(SIGNS))))
        rhs = SIGNS @ previous
    result = linprog(np.r_[gradient, penalty], A_ub=lhs, b_ub=rhs,
                     A_eq=[[1., 1., 1., 1., 0.]], b_eq=[1.],
                     bounds=[(0., cap)] * 4 + [(0., .10 if hard else None)],
                     method="highs", options={"primal_feasibility_tolerance": 1e-9,
                                              "dual_feasibility_tolerance": 1e-9})
    need(result.success, f"{label} 线性下界求解失败 {result.message}")
    gap = float(gradient @ w + penalty * distance - result.fun)
    need(-1e-8 <= gap <= GAP_TOL, f"{label} 最优性差距 {gap:.12g} 超限")
    return max(0., gap)


def budgets(pnl, report):
    ids = pd.MultiIndex.from_product([SPECS, a.CALENDAR], names=["spec", "month"])
    table = a.align(a.read(OUT / "budget.csv"), ids, "budget")
    need(set(table) == {*LEGS, *RC, *GROSS, "reserve", "vol"}
         and np.isfinite(table.to_numpy(float)).all(), "预算字段或数值无效")
    need(table[LEGS].ge(0.).all().all() and table[GROSS + ["vol"]].gt(0.).all().all()
         and table.reserve.between(0., a.EPS).all(), "预算、留存、波动或目标毛名义越界")
    allocated = table[LEGS].sum(axis=1)
    compare("四腿满配", allocated, 1., a.EPS)
    compare("预算留存", table.reserve, (1. - allocated).clip(lower=0.), a.EPS)
    compare("风险贡献合计", table[RC].sum(axis=1), 1., a.EPS)
    gaps = {s: [] for s in NEW}
    turns = {s: [] for s in SPECS}
    previous, errors, risks = {}, [], []
    decisions = a.MONTHS[::6]
    for i, month in enumerate(decisions):
        window = pnl.loc[month-36:month-1].to_numpy(float)
        need(window.shape == (36, 4), f"{month} 风险窗口错位")
        centered = window - window.mean(axis=0)
        cov = centered.T @ centered * (12 / 35)
        need(np.linalg.eigvalsh(cov).min() > 0., f"{month} 样本协方差退化")
        normalized = cov / cov.diagonal().mean()
        inv = 1 / np.sqrt(cov.diagonal())
        iv = inv / inv.sum()
        controls = {BASE: iv, "half_nav": prior.capped(iv, CAP), "power00": np.full(4, .25)}
        months = a.CALENDAR[6*i:6*i+6]
        for spec in SPECS:
            label = f"{spec} {month}"
            block = table.loc[spec].loc[months]
            w = block[LEGS].iloc[0].to_numpy(float)
            expected = controls.get(spec, w)
            errors.append(compare(label + " 预算与持有", block[LEGS],
                                  np.tile(expected, (len(block), 1)), a.EPS))
            prev = previous.get(spec)
            if spec in NEW:
                gaps[spec].append(optimality(spec, month, w, prev, normalized))
            if prev is not None:
                turns[spec].append(float(.5 * np.abs(w - prev).sum()))
            previous[spec] = w
            # 各腿加权损益与组合损益的协动，可出现负贡献。
            weighted = centered * w
            total = weighted.sum(axis=1)
            ss = total @ total
            need(ss > 0., label + " 组合方差退化")
            risk = np.r_[weighted.T @ total / ss, np.sqrt(12 * ss / 35)]
            risks.append(compare(label + " 风险", block[RC + ["vol"]],
                                 np.tile(risk, (len(block), 1)), a.EPS))
    need(len(decisions) == 22 and all(len(t) == 21 for t in turns.values()), "调仓期数不符")
    maxima = {s: max(g) for s, g in gaps.items()}
    report.update(budget_rows=len(table), rebalances=len(decisions), budget_max_error=max(errors),
                  risk_max_error=max(risks), optimality_checks=sum(map(len, gaps.values())),
                  optimality_max_gap=max(maxima.values()), optimality_by_spec=maxima,
                  one_way_turnover={s: dict(mean=float(np.mean(t)), maximum=max(t))
                                    for s, t in turns.items()})
    return table


def reconcile_controls(name, actual, report):
    """三项旧对照逐字段核对，保留完整月份和费用档位。"""
    saved = a.read(OLD_OUT / (name + ".csv"))
    live = actual.loc[actual.index.get_level_values("spec").isin(CONTROLS)]
    ref = a.align(saved.loc[saved.spec.isin(CONTROLS)], live.index, "原预算 " + name)
    need(set(live) == set(ref), f"{name} 对照字段不符")
    flags = ["formation_date", "margin_violation"] if name == "monthly" else []
    for field in flags:
        need(live[field].equals(ref[field]), f"{name} 对照 {field} 不符")
    fields = ref.columns.drop(flags)
    report["control_" + name + "_max_error"] = compare(
        name + " 三项旧对照", live[fields], ref[fields], 1e-11 if name == "budget" else 0.)
    report["control_" + name + "_rows"] = len(live)
    return saved


def gross_exposure(table, df, report):
    old = reconcile_controls("budget", table, report)
    reconcile_controls("monthly", df, report)
    reconcile_controls("checks", a.align(a.read(OUT / "checks.csv"), df.index, "checks"), report)
    need((table.gross_after <= table.gross_before + a.TOL).all(), "合单增加股票目标毛名义")
    # 用旧预算的全部组合反推前三腿的单位股票名义，第四腿由冻结报价剔除量确定。
    coverage = a.read(prior.ARCHIVE / "coverage.csv")
    masked = coverage.loc[coverage.spec == "selected"].set_index("date", verify_integrity=True)
    dates = df.xs((BASE, "fixed"), level=["spec", "mode"]).formation_date
    ipca = 1. - masked.loc[dates.to_numpy(), "quote_masked_gross"].to_numpy(float)
    errors = []
    for month, fourth in zip(a.CALENDAR, ipca, strict=True):
        ref = old.loc[old.month == month]
        x = ref[LEGS].to_numpy(float)
        y = ref.gross_before.to_numpy(float) - fourth * x[:, 3]
        unit, _, rank, _ = np.linalg.lstsq(x[:, :3], y, rcond=None)
        need(rank == 3 and (unit >= -a.TOL).all(), f"{month} 单位腿毛名义不可识别")
        block = table.xs(month, level="month")
        expected = block[LEGS].to_numpy(float) @ np.r_[unit, fourth]
        errors.append(compare(f"{month} 合单前股票毛名义", block.gross_before, expected))
    report["gross_before_max_error"] = max(errors)

    target = table.gross_after
    opening = a.CALENDAR[0]
    for mode in a.BPS:
        account = df.xs(mode, level="mode")
        need(account.index.equals(target.index), "目标和账户月份错位")
        actual, missed = account.gross_exposure, account.unfilled_abs
        need(((target - actual).abs() <= missed + a.TOL).all()
             and (missed <= target + actual + a.TOL).all(), f"{mode} 实仓与未成交额不符")
        compare(f"{mode} 首月建仓", target.xs(opening, level="month"),
                (actual + missed).xs(opening, level="month"))
        base = account.loc[BASE]
        future = base.futures_notional / base.core_weight
        compare(f"{mode} Core 期货名义", account.futures_notional,
                account.core_weight.mul(future, level="month"))


def main():
    target = OUT / "audit.json"
    target.unlink(missing_ok=True)
    signature = fingerprint()
    report = signature.copy()
    closes, rates = v.benchmarks(report)
    edges = [(new, old) for old, new in EDGES]
    with (patch.object(prior, "OUT", OUT), patch.object(prior, "SPECS", SPECS),
          patch.object(v, "OUT", OUT), patch.object(prior, "gross_exposure", gross_exposure)):
        pnl = prior.history(closes, report)
        old_legs = a.read(OLD_OUT / "legs.csv")
        legs = a.read(OUT / "legs.csv")
        need(legs.formation_date.equals(old_legs.formation_date), "原预算形成日不符")
        report["shared_leg_max_error"] = compare("原预算五列风险史", legs[list(a.BASE)],
                                                  old_legs[list(a.BASE)], a.EPS)
        table = budgets(pnl, report)
        paths = prior.accounts(closes, rates, table, report)
        prior.statistics(paths, edges, report)
    need(report["holm_count"] == len(EDGES) == 15, "Holm 主检验族大小不符")
    need(fingerprint() == signature, "复核期间来源、清单或输出发生变化")
    result = json.dumps(dict(status="PASS", **report), indent=2, allow_nan=False)
    target.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
