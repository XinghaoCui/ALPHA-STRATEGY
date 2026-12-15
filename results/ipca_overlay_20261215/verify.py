"""从月账独立验收三腿和纯 OLS 四腿的股票风险调整实验。

沿用已审计的 K6 基准和日因子。OLS 净损益、逐证券成交与优化残差取自落盘，
复算预算、资本账及统计，并用同一股票组合的三种处理交叉核验诊断量。
不导入回测或优化程序，不打开证券面板或本地模型缓存。
"""
import hashlib
import json
from pathlib import Path
import re
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT, OUT = HERE.parents[1], HERE / "out"
sys.path.insert(0, str(ROOT))
from results.ipca_budget_20261215 import verify as prior

a, v = prior.a, prior.v
need, compare = prior.need, prior.compare
BASE = "four_iv_k6"
THREE = ("three_raw", "three_diag", "three_full")
FOUR = ("four_raw", "four_diag", "four_full")
NEW = THREE + FOUR
SPECS = (BASE, *NEW)
# 清单的顺序是旧、新。审计统计器的键是新、旧。
CONTRASTS = [(BASE, s) for s in NEW] + [
    ("three_raw", "three_full"), ("four_raw", "four_full"),
    ("three_diag", "three_full"), ("four_diag", "four_full"),
    ("three_raw", "four_raw"), ("three_full", "four_full"),
]
FILES = {name + ".csv" for name in (*a.FILES, "overlay")}
BEFORE = ["gross", "covered", "fallback", "common_before", "idio_before", "proxy_gap"]
AFTER = ["common_after", "idio_after", "gross_target"]
ADJUST = ["shift", "max_rel", "side_error", "kkt"]
WEIGHTS = [*a.WEIGHTS, "weight_ols"]


def fingerprint():
    # 在切换审计模块的输出目录之前，复核第一项签名和正式 K6 发布链。
    previous_hash, _ = prior.fingerprint()
    previous = prior.document(prior.OUT / "manifest.json")
    published = prior.document(prior.HERE / "scoring/sources.json")
    need(published["manifest"] == previous_hash
         and published["audit"] == a.digest(prior.OUT / "audit.json")
         and published["publisher"] == a.digest(prior.HERE / "publish.py")
         and published["publisher_at_replay"] == previous["sources"]["results/ipca_budget_20261215/publish.py"],
         "第一项报告与回放、复核版本不符")
    audit = prior.document(prior.OUT / "audit.json")
    need(audit["status"] == "PASS" and audit["manifest_hash"] == previous_hash,
         "资金集中度实验尚未通过当前版本的审计")
    raw = (OUT / "manifest.json").read_bytes()
    manifest = prior.k6.document({"manifest.json": raw}, "manifest.json")
    need(manifest["contrasts"] == [list(pair) for pair in CONTRASTS], "12 组旧、新对照或次序不符")
    cache = manifest["local_cache_sha256"]
    need(isinstance(cache, str) and re.fullmatch("[0-9a-f]{64}", cache)
         and cache == previous["local_cache_sha256"], "两轮模型缓存签名不一致")
    outputs = manifest["outputs"]
    need(set(outputs) == FILES and {p.name for p in OUT.iterdir()} - {"manifest.json", "audit.json"}
         == FILES, "须且仅须七张通用表和 overlay.csv")
    for name in FILES:
        path = OUT / name
        need(path.resolve() == path and path.is_file() and a.digest(path) == outputs[name],
             f"{name} 缺失或签名不符")

    sources = manifest["sources"]
    # 第一项的登记文件由其清单单独核验。本轮登记文件在本轮 sources 中。
    first_protocol = (prior.HERE / "PREREG.md").relative_to(ROOT).as_posix()
    for key, digest in previous["sources"].items():
        if key=="results/ipca_budget_20261215/publish.py":
            continue  # Prior replay and final published report have separate signatures.
        if key != first_protocol or key in sources:
            need(sources.get(key) == digest, f"继承来源与第一项不符 {key}")
    scripts = {p.relative_to(ROOT).as_posix() for p in HERE.glob("*.py")}
    prefix = HERE.relative_to(ROOT).as_posix() + "/"
    need(scripts == {k for k in sources if k.startswith(prefix) and k.endswith(".py")},
         "本轮脚本清单不完整或有已删除的脚本")
    dependencies = {prior.OUT / "manifest.json", prior.OUT / "audit.json", Path(prior.k6.__file__),
                    prior.HERE / "scoring/sources.json",
                    prior.HERE / "run.py", prior.HERE / "verify.py", prior.HERE / "publish.py",
                    HERE / "PREREG.md", HERE / "risk.py", Path(__file__), *(ROOT / k for k in scripts)}
    for path in sorted(dependencies):
        key = path.resolve().relative_to(ROOT).as_posix()
        need(sources.get(key) == a.digest(path), f"{key} 缺少签名或版本不符")
    return dict(manifest_hash=hashlib.sha256(raw).hexdigest(), budget_manifest_hash=previous_hash,
                local_cache_sha256=cache, outputs_checked=len(outputs))


def history(closes, report):
    # 先按第一项的形成日、正式风险史和原渠道 selected 验收共同的五列。
    frozen = prior.history(closes, report)
    previous = a.read(prior.OUT / "legs.csv")
    legs = a.read(OUT / "legs.csv")
    need(list(legs) == ["formation_date", *a.BASE, "ols"]
         and legs.formation_date.equals(previous.formation_date), "风险史字段或 190 个形成日不符")
    report["shared_leg_max_error"] = compare("两轮共同风险史", legs[list(a.BASE)],
                                             previous[list(a.BASE)], a.EPS)
    ols = legs.ols.to_numpy(float)
    need(np.isfinite(ols).all() and (ols > -1.).all() and np.ptp(ols) > 0,
         "纯 OLS 单腿交易净损益无效")
    need(all(not np.array_equal(ols, legs[name].to_numpy()) for name in a.BASE),
         "纯 OLS 风险史重复使用已有腿")
    pnl = legs[[*prior.k6.LEGS, "ols"]].set_axis(frozen.index)
    official = a.read(prior.REF / "risk_history.csv")
    report["risk_history_error"] = compare("本轮四腿与正式 K6 风险史", pnl[list(prior.k6.LEGS)],
                                           official[list(prior.k6.LEGS)], a.EPS)
    return pnl


def budgets(pnl, report):
    """每个决策日只取截至上个实现月的 36 行交易净损益，持有至下次重估。"""
    core = ["ih", "ibes", "neissQ"]
    groups = [((BASE,), [*core, "ipca"]), (THREE, core), (FOUR, [*core, "ols"])]
    decisions = a.MONTHS[::6]
    result = {}
    for specs, columns in groups:
        rows = []
        for month in decisions:
            window = pnl.loc[month-36:month-1, columns]
            need(len(window) == 36, f"{month} 风险窗口不完整")
            sigma = window.to_numpy(float).std(axis=0, ddof=1)
            need(np.isfinite(sigma).all() and (sigma > 0).all(), f"{month} 单腿波动无效")
            inverse = 1. / sigma
            weights = dict(zip(columns, inverse / inverse.sum(), strict=True))
            # 第四个有效预算位置在新四腿中代表 OLS。别名只用于核对，不再次计入预算。
            ols = weights.get("ols", 0.)
            rows.append([weights["ih"], weights["ibes"], 0., weights["neissQ"],
                         weights.get("ipca", ols), ols])
        monthly = np.repeat(rows, 6, axis=0)[:len(a.MONTHS)]
        result.update(dict.fromkeys(specs, monthly))
    report.update(rebalances=len(decisions), ols_history_rows=len(pnl))
    return result


def accounts(closes, rates, weights, report):
    ids = pd.MultiIndex.from_product([SPECS, list(a.BPS), a.CALENDAR],
                                     names=["spec", "mode", "month"])
    df = a.align(a.read(OUT / "monthly.csv"), ids, "monthly")
    count = len(SPECS) * len(a.BPS)
    need(np.array_equal(pd.DatetimeIndex(df.formation_date), np.tile(closes[60:], count)),
         "账户形成日与实现月不符")
    prior.baseline(df.drop(columns="weight_ols"), report)
    names = df.index.get_level_values("spec")
    four = names.isin(FOUR)
    need(df.weight_wq40Q.eq(0.).all() and df.loc[names.isin(THREE), "weight_ipca"].eq(0.).all()
         and df.loc[~four, "weight_ols"].eq(0.).all() and df.loc[four, "weight_ols"].gt(0.).all(),
         "WQ40、三腿兼容位或纯 OLS 列使用错误")
    compare("四腿 OLS 兼容位", df.loc[four, "weight_ipca"], df.loc[four, "weight_ols"], 0.)
    compare("预算合计", df[a.WEIGHTS].sum(axis=1), 1., a.EPS)
    expected = np.vstack([weights[s] for s in SPECS for _ in a.BPS])
    report["weight_max_error"] = compare("三组 IV36 逐月预算", df[WEIGHTS], expected, a.EPS)
    report["weight_mode_max_error"] = compare("两档共用 10bp 预算", df.xs("fixed", level="mode")[WEIGHTS],
                                              df.xs("stress", level="mode")[WEIGHTS], a.EPS)
    market = np.tile(rates, (count, 1))
    report["benchmark_max_error"] = compare("实现月 RF 和市场", df[["rf", "mkt"]], market)
    v.ledger(df, market, report)
    with patch.object(prior, "OUT", OUT), patch.object(v, "OUT", OUT):
        prior.execution(df, report)
    # 期货完全来自 Core。按同月基准的单位 Core 名义核对所有路径。
    base = df.xs((BASE, "fixed"), level=["spec", "mode"])
    unit = base.futures_notional / base.core_weight
    report["futures_max_error"] = compare("Core 对冲", df.futures_notional,
                                          df.core_weight * np.tile(unit.to_numpy(), count))
    report.update(monthly_rows=len(df), paths=count)
    return {key: frame.droplevel(["spec", "mode"])
            for key, frame in df.groupby(level=["spec", "mode"], sort=False)}


def check_targets(spec, rows, raw_spec, raw, paths):
    # delta 同时加在决策组合与执行组合，两者之差仍为原 proxy_gap。
    # 多空两侧各自的毛名义最多偏移 side_error。股票毛名义不含期货。
    gap = rows.proxy_gap
    target = rows.gross_target
    need(((target - rows.gross).abs() <= gap + 2 * rows.side_error + a.TOL).all(),
         f"{spec} 决策毛名义与执行目标差超过代理误差")
    need((gap <= rows.gross + raw.gross_target + a.TOL).all()
         and ((target - raw.gross_target).abs() <= rows["shift"] + a.TOL).all(),
         f"{spec} 代理误差或调整量无法解释执行目标")
    for mode in a.BPS:
        book = paths[spec, mode]
        actual, missed = book.gross_exposure, book.unfilled_abs
        need(((target - actual).abs() <= missed + a.TOL).all()
             and (missed <= target + actual + a.TOL).all(),
             f"{spec} {mode} 目标股票毛名义、实仓与未成交额不符")
        # 首月没有受阻旧仓，未成交只能是建仓失败。
        compare(f"{spec} {mode} 首月目标", target.iloc[0], actual.iloc[0] + missed.iloc[0])
        # 净头寸的变化还受两本账户各自的受阻库存影响。
        ref = paths[raw_spec, mode]
        bound = 2 * rows.side_error + missed + ref.unfilled_abs
        need(((book.net_exposure - ref.net_exposure).abs() <= bound + a.TOL).all(),
             f"{spec} {mode} 净头寸变化超过方向误差与未成交额")


def overlay(paths, report):
    ids = pd.MultiIndex.from_product([NEW, a.CALENDAR], names=["spec", "month"])
    table = a.align(a.read(OUT / "overlay.csv"), ids, "overlay")
    need(set(table) == {*BEFORE, *AFTER, *ADJUST}, "股票风险诊断字段不符")
    values = table.to_numpy(float)
    need(np.isfinite(values).all() and (values >= 0.).all(), "风险诊断含负值或非有限值")
    need(table[["covered", "gross_target", "idio_before", "idio_after"]].gt(0.).all().all()
         and (table.fallback <= table.covered + a.EPS).all()
         and (table.covered <= table.gross + a.EPS).all(), "覆盖名义或特异方差无效")
    need(table.side_error.lt(1e-9).all() and table.kkt.lt(1e-9).all(), "方向约束或最优性残差超限")
    rel, shift = table.max_rel, table["shift"]
    need(rel.le(.5 + a.EPS).all() and (shift <= rel * table.covered + a.EPS).all()
         and shift.eq(0.).equals(rel.eq(0.)), "单股相对调整上限或合计调整量不符")
    # D 非负，每项调整后的方差均受原仓位上下限约束。
    lo = (1. - rel)**2 * table.idio_before
    hi = (1. + rel)**2 * table.idio_before
    need(((lo - a.EPS <= table.idio_after) & (table.idio_after <= hi + a.EPS)).all(),
         "特异风险变化超过逐股仓位约束")
    unchanged = table.loc[shift.eq(0.)]
    compare("零调整时的共同和特异方差", unchanged[["common_after", "idio_after"]],
            unchanged[["common_before", "idio_before"]], a.EPS)

    for group in (THREE, FOUR):
        raw, diag, full = (table.loc[s] for s in group)
        compare(group[0] + " 无调整", raw[ADJUST], 0., 0.)
        compare(group[0] + " 风险不变", raw[["common_after", "idio_after"]],
                raw[["common_before", "idio_before"]], 0.)
        for spec in group:
            rows = table.loc[spec]
            compare(spec + " 共用调整前股票组合", rows[BEFORE], raw[BEFORE], a.EPS)
            check_targets(spec, rows, group[0], raw, paths)
        # 同一可行域。diag 只最小化 D，full 最小化共同与特异方差之和。
        before = raw.common_before + raw.idio_before
        full_var = full.common_after + full.idio_after
        diag_var = diag.common_after + diag.idio_after
        need((diag.idio_after <= raw.idio_before + 1e-13).all()
             and (full_var <= before + 1e-13).all(), f"{group[0]} 风险目标上升")
        need((diag.idio_after <= full.idio_after + a.EPS).all()
             and (full_var <= diag_var + a.EPS).all(), f"{group[0]} 两种目标的相对最优性不符")

    # 四腿的前三项等比例缩小，新增纯 OLS 的单位毛名义至多为 1。
    # 三腿与四腿的合单目标分别取 raw，风险调整后不再要求线性关系。
    fraction = paths["four_raw", "fixed"].weight_ols
    three, four = table.loc["three_raw"], table.loc["four_raw"]
    # 纯 OLS 只持有当月具备这 18 项特征的股票，未覆盖部分仅来自前三腿。
    compare("未覆盖股票名义随前三腿同比例变化", four.gross - four.covered,
            (1. - fraction) * (three.gross - three.covered))
    for field in ("gross", "covered", "fallback", "gross_target"):
        diff = four[field] - (1. - fraction) * three[field]
        need((diff.abs() <= fraction + a.TOL).all(), f"新增 OLS 无法解释 {field} 的变化")
    report.update(overlay_rows=len(table), side_error_max=float(table.side_error.max()),
                  kkt_max=float(table.kkt.max()), max_rel=float(rel.max()),
                  proxy_gap_max=float(table.proxy_gap.max()))


def main():
    target = OUT / "audit.json"
    target.unlink(missing_ok=True)
    signature = fingerprint()
    report = signature.copy()
    closes, rates = v.benchmarks(report)
    pnl = history(closes, report)
    paths = accounts(closes, rates, budgets(pnl, report), report)
    overlay(paths, report)
    edges = [(new, old) for old, new in CONTRASTS]
    # 第一项的统计复算器同时接受非基准间的对照。仅在本次调用内更换表和账户。
    with patch.object(prior, "OUT", OUT), patch.object(prior, "SPECS", SPECS):
        prior.statistics(paths, edges, report)
    need(report["holm_count"] == 12, "主检验族大小不符")
    need(fingerprint() == signature, "审计期间输入或输出发生变化")
    result = json.dumps(dict(status="PASS", **report), indent=2, allow_nan=False)
    target.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
