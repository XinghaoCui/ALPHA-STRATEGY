"""从本次落盘的五腿损益、组合月账和小型日因子独立复算。

逐证券执行以 checks.csv 记录的事件与日度对账误差为据，不加载证券面板。
"""
import hashlib
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT, OUT = HERE.parents[1], HERE / "out"
sys.path.insert(0, str(ROOT))
from results.four_no_wq_20261215 import verify as prior

a, erc = prior.a, prior.erc
SPECS = prior.SPECS


def fingerprint():
    raw = (OUT / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    names = {f"{name}.csv" for name in a.FILES}
    a.require({p.name for p in OUT.glob("*.csv")} == names, "输出表集合不符")
    a.require(manifest["outputs"] == {n: a.digest(OUT / n) for n in names}, "输出表签名不符")
    # 仅核对本轮脚本、复用代码和两个小因子文件，不读取上游证券数据或旧月账。
    sources = manifest["sources"]
    for path in (HERE / "PREREG.md", HERE / "run_fixed.py", HERE / "execution.py", Path(__file__),
                 prior.HERE / "run.py", Path(prior.__file__), Path(a.__file__), Path(erc.__file__),
                 erc.FF, a.FF6):
        key = path.resolve().relative_to(ROOT).as_posix()
        a.require(sources.get(key) == a.digest(path), f"{key} 缺少签名或版本不符")
    return hashlib.sha256(raw).hexdigest()


def benchmarks(report):
    daily = pd.read_parquet(erc.FF, columns=["date", "rf", "mkt", "mktrf"])
    daily.index = pd.DatetimeIndex(daily.pop("date"))
    a.require(daily.index.is_unique and not daily.index.hasnans and
              np.isfinite(daily.values).all() and (daily.values > -1).all(), "日基准无效")
    report["daily_market_max_error"] = a.compare("日市场收益", daily.mkt, daily.mktrf + daily.rf)
    month = daily.index.to_period("M")
    closes = daily.index.to_series().groupby(month).max().loc[a.FORM]
    rates = np.expm1(np.log1p(daily[["rf", "mkt"]]).groupby(month).sum()).loc[a.MONTHS]
    return pd.DatetimeIndex(closes), rates.to_numpy(float)


def budgets(closes, report):
    legs = a.read(OUT / "legs.csv")
    a.require(list(legs) == ["formation_date", *a.BASE], "单位腿字段或顺序不符")
    dates = pd.DatetimeIndex(legs.formation_date)
    formed = dates.to_period("M")
    a.require(formed.equals(a.FORM) and np.array_equal(dates, closes) and
              (formed[60:] + 1).equals(a.MONTHS), "190 个形成日或实现月错位")
    pnl = legs[list(a.BASE)].set_axis(formed + 1)
    a.require(np.isfinite(pnl.values).all() and (pnl.values > -1).all() and
              pnl.ibes.iloc[:2].eq(0).all(), "单位腿损益或 IBES 预热期无效")

    # 用截至决策月已实现的 36 个月损益，首次窗口为 2012-02 至 2015-01。
    decisions = (a.MONTHS - 1)[::6]
    sd = np.stack([pnl.loc[d-35:d].to_numpy(float).std(axis=0, ddof=1) for d in decisions])
    a.require(np.isfinite(sd).all() and (sd > 0).all(), "36 月波动退化")
    inv = 1. / sd
    base = inv / inv.sum(axis=1, keepdims=True)
    cash = base.copy()
    cash[:, a.BASE.index("pit")] = 0.  # 保留其他四腿原预算
    four = cash / cash.sum(axis=1, keepdims=True)
    weights = dict(base=base, four_iv=four, drop_wq=cash)
    report.update(legs_rows=len(legs), rebalances=len(decisions))
    return {s: np.repeat(w, 6, axis=0)[:len(a.MONTHS)] for s, w in weights.items()}


def execution_checks(index, report):
    checks = a.align(a.read(OUT / "checks.csv"), index, "checks")
    a.require(set(checks) == {"blocked", "settled", "blocked_trade", "settled_inventory", "max_abs"},
              "执行检查字段不符")
    for name in ("blocked", "settled"):
        counts = checks[name].to_numpy(float)
        a.require(np.isfinite(counts).all() and (counts >= 0).all() and
                  (counts == np.floor(counts)).all(), f"{name} 必须为非负整数")
        total = sum(map(int, counts))
        a.require(total > 0, f"{name} 全期未发生，无法验证执行规则")
        report[name + "_total"] = total
    report["blocked_trade_max_error"] = a.compare("受阻证券成交", checks.blocked_trade, 0., 0.)
    report["settled_inventory_max_error"] = a.compare("结算后库存", checks.settled_inventory, 0., 0.)
    a.require(checks.max_abs.between(0., a.TOL).all(), "日损益或成交对账误差无效或超限")
    report.update(checks_rows=len(checks), native_max_error=float(checks.max_abs.max()))


def ledger(df, rates, report):
    """以各路径执行后的实际名义、分档和已扣成交费的 ls_net 复算 PB。"""
    long, short, future = df[a.NOTIONAL].to_numpy(float).T
    mix = df[a.MIX].to_numpy(float)
    rf, market = rates.T
    bp = df.index.get_level_values("mode").map(a.BPS).to_numpy(float)
    nonnegative = df[a.NOTIONAL + a.MIX + a.WEIGHTS + a.FEES].to_numpy(float)
    a.require(np.isfinite(nonnegative).all() and (nonnegative >= 0).all(),
              "名义、借券分档、预算或费用无效")
    a.require((mix <= 1 + a.EPS).all(), "借券分档比例越界")
    a.require((df[["v0", "v10", "ls_net", "rf", "mkt"]].to_numpy(float) > -1).all(),
              "月末净值非正")
    a.require(np.isfinite(df.unfilled_abs.to_numpy(float)).all() and
              df.unfilled_abs.ge(0).all(), "未成交名义无效")
    a.require(df.margin_violation.isin([False, 0]).all(), "保证金违规或标志无效")

    required = .15 * (long + short) + .10 * future
    balance = 1 - long - .15 * short - .10 * future
    debt, cash = np.maximum(-balance, 0.), np.maximum(balance, 0.)
    a.require((required <= 1 + a.EPS).all() and (debt <= .85 * long + a.EPS).all(),
              "保证金或融资超限")
    borrow = .98 * short * (mix @ np.array([.005, .015, .035])) / 12
    penalty = .02 * short * .02 / 12
    roll = .002 * future / 12
    # 合并自由现金、保证金、卖空所得与融资的无风险利息，利差另计。
    v0 = (df.ls_net.to_numpy(float) + (1 - long + short) * rf
          - .005 * debt / 12 - borrow - penalty - roll)
    expected = dict(
        trade_cost=2 * df.turnover.to_numpy(float) * bp / 10000, lev=1.,
        gross_exposure=long + short, net_exposure=long - short, borrowing=debt, free_cash=cash,
        margin_required=required, margin_actual=1 - cash, cash_interest=cash * rf,
        proceeds_interest=short * rf, short_margin_interest=.15 * short * rf,
        futures_margin_interest=.10 * future * rf, financing_cost=debt * (rf + .005 / 12),
        violation_spread_cost=0., borrow_fee=borrow, unborrowable_cost=penalty,
        futures_basis_roll_cost=roll, resid_identity=0., resid_cash=0., resid_equity=0.,
        resid_margin_req=1 - cash - required, v0=v0, v10=.9 * v0 + .1 * market,
    )
    errors = {k: a.compare(k, df[k], v, 1e-11) for k, v in expected.items()}
    errors["mix_sum"] = a.compare("借券分档合计", mix.sum(axis=1), 1.)
    first = df.index.get_level_values("month") == a.CALENDAR[0]
    errors["opening"] = a.compare("空仓启动成交", 2 * df.turnover[first], (long + short + future)[first])
    report.update(max_pb_error=max(errors.values()), margin_violations=0)


def monthly(report):
    closes, rates = benchmarks(report)
    weights = budgets(closes, report)
    index = pd.MultiIndex.from_product([SPECS, list(a.BPS), a.CALENDAR],
                                       names=["spec", "mode", "month"])
    df = a.align(a.read(OUT / "monthly.csv"), index, "monthly")
    execution_checks(index, report)
    count = len(SPECS) * len(a.BPS)
    dates = np.tile(closes[60:].to_numpy(), count)
    a.require(np.array_equal(pd.DatetimeIndex(df.formation_date), dates), "形成日与实现月错位")
    expected = np.vstack([weights[s] for s, _ in product(SPECS, a.BPS)])
    report["weight_max_error"] = a.compare("逐月预算", df[a.WEIGHTS], expected, a.EPS)
    # 费率改变上期库存分母。缺价旧仓延续时，实际持仓及其借券分档也可不同。
    report["weight_mode_max_error"] = a.compare(
        "两档预算", df.xs("stress", level="mode")[a.WEIGHTS],
        df.xs("fixed", level="mode")[a.WEIGHTS], a.EPS)
    rates = np.tile(rates, (count, 1))
    report["benchmark_max_error"] = a.compare("实现月基准", df[["rf", "mkt"]], rates)
    ledger(df, rates, report)
    report.update(monthly_rows=len(df), paths=count)
    return {k: v.droplevel(["spec", "mode"])
            for k, v in df.groupby(level=["spec", "mode"], sort=False)}


def main():
    target = OUT / "audit.json"
    target.unlink(missing_ok=True)  # 复核失败时不保留旧 PASS
    report = dict(manifest_hash=fingerprint())
    paths = monthly(report)
    previous = a.OUT, a.BOOKS, erc.PAIRS
    try:
        a.OUT, a.BOOKS, erc.PAIRS = OUT, dict.fromkeys(SPECS, a.BASE), [prior.EDGE]
        a.summaries(paths, report)
        prior.pairs(paths, report)
        a.attribution(paths, report)
    finally:
        a.OUT, a.BOOKS, erc.PAIRS = previous
    for name in ("summary", "pairs", "leave_year", "attribution"):
        report[name + "_max_error"] = max(report.pop(name + "_max_errors").values())
    a.require(fingerprint() == report["manifest_hash"], "复核期间清单发生变化")
    result = json.dumps(dict(status="PASS", **report), allow_nan=False, indent=2)
    target.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
