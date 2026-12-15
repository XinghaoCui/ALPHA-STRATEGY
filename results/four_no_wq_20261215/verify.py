"""从已保存的单位腿、PB 月账和日因子复核四腿回放。逐证券对账取原生检查记录。"""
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
from results.corrected_research_20261215 import audit as a
from results.fiveleg_erc_20261215 import audit as erc

NEW = ("base", "four_iv")
SPECS = (*NEW, "drop_wq")
EDGE = ("four_iv", "base")


def fingerprint():
    raw = (OUT / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    names = {f"{name}.csv" for name in a.FILES}
    a.require({p.name for p in OUT.glob("*.csv")} == names, "输出表集合不符")
    a.require(manifest["outputs"] == {n: a.digest(OUT / n) for n in names}, "输出表签名不符")
    # 对照冻结清单核验继承的来源记录，只重读本次复核所需的文件。
    frozen = erc.HERE / "out/manifest.json"
    archived = frozen.read_bytes()
    a.require(hashlib.sha256(archived).hexdigest() ==
              "a521dcaea4906329633b460f2f9422a2182aa68551e71a3d25ff851c733db2a7",
              "五腿存档清单签名不符")
    sources = manifest["sources"]
    a.require(json.loads(archived)["sources"].items() <= sources.items(), "继承的来源记录不符")
    for p in (frozen, erc.ARCHIVE / "legs.csv", erc.ARCHIVE / "monthly.csv", erc.FF, a.FF6,
              Path(a.__file__), Path(erc.__file__), HERE / "PREREG.md", HERE / "run.py", Path(__file__)):
        key = p.resolve().relative_to(ROOT).as_posix()
        a.require(sources[key] == a.digest(p), f"{key} 签名不符")
    return hashlib.sha256(raw).hexdigest()


def budgets(report):
    legs = a.read(OUT / "legs.csv")
    cols = ["formation_date", *a.BASE]
    a.require(list(legs) == cols and legs.equals(a.read(erc.ARCHIVE / "legs.csv")[cols]),
              "单位腿与存档不符")
    formed = pd.DatetimeIndex(legs.formation_date).to_period("M")
    a.require(formed.equals(a.FORM) and (formed[60:] + 1).equals(a.MONTHS), "单位腿月份错位")
    pnl = legs[list(a.BASE)].set_axis(formed + 1)
    a.require(np.isfinite(pnl.values).all() and (pnl.values > -1).all(), "单位腿损益无效")
    # 首次在 2015-01 收盘使用 2012-02 至 2015-01 已实现损益，预算自次月生效。
    dates = (a.MONTHS - 1)[::6]
    sd = np.stack([pnl.loc[d-35:d].to_numpy(float).std(axis=0, ddof=1) for d in dates])
    a.require(np.isfinite(sd).all() and (sd > 0).all(), "36 月波动退化")
    inv = 1 / np.repeat(sd, 6, axis=0)[:len(a.MONTHS)]
    base = inv / inv.sum(axis=1, keepdims=True)
    cash = base.copy()
    # 留现金在五腿归一后置零，四腿组合在归一前排除 WQ40。
    cash[:, a.BASE.index("pit")] = inv[:, a.BASE.index("pit")] = 0.
    four = inv / inv.sum(axis=1, keepdims=True)
    report.update(legs_rows=len(legs), rebalances=len(dates))
    return legs.formation_date.to_numpy()[60:], dict(base=base, four_iv=four, drop_wq=cash)


def references(df, report):
    old = a.read(erc.ARCHIVE / "monthly.csv")
    keep = ("base", "drop_wq")
    saved = df.loc[df.index.get_level_values("spec").isin(keep)]
    ref = a.align(old.loc[old.spec.isin(keep)], saved.index, "两档存档月账")
    a.require(set(saved) == set(ref) and saved.formation_date.equals(ref.formation_date),
              "月账字段或存档形成日不符")
    fields = ref.columns.drop("formation_date")
    report["archive_max_error"] = a.compare("base 与 drop_wq 存档", saved[fields], ref[fields])
    index = pd.MultiIndex.from_product([["P03_C1"], NEW, list(a.BPS)],
                                       names=["reference", "spec", "mode"])
    checks = a.align(a.read(OUT / "checks.csv"), index, "checks")
    a.require(set(checks) == {"n", "max_abs"} and checks.n.eq(len(a.MONTHS)).all()
              and checks.max_abs.between(0., a.TOL).all(), "原生 P03/C1 检查不符")
    report.update(checks_rows=len(checks), native_max_error=float(checks.max_abs.max()))


def monthly(report):
    dates, weights = budgets(report)
    index = pd.MultiIndex.from_product([SPECS, list(a.BPS), a.CALENDAR],
                                       names=["spec", "mode", "month"])
    df = a.align(a.read(OUT / "monthly.csv"), index, "monthly")
    count = len(SPECS) * len(a.BPS)
    a.require(np.array_equal(df.formation_date, np.tile(dates, count)), "形成日与实现月错位")
    expected = np.vstack([weights[s] for s, _ in product(SPECS, a.BPS)])
    report["weight_max_error"] = a.compare("逐月预算", df[a.WEIGHTS], expected, a.EPS)
    daily = pd.read_parquet(erc.FF, columns=["date", "rf", "mkt", "mktrf"])
    daily.index = pd.DatetimeIndex(daily.pop("date"))
    a.require(daily.index.is_unique and not daily.index.hasnans and (daily.values > -1).all(),
              "日基准无效")
    a.compare("日市场收益", daily.mkt, daily.mktrf + daily.rf)
    rates = np.expm1(np.log1p(daily[["rf", "mkt"]]).groupby(daily.index.to_period("M")).sum())
    report["benchmark_max_error"] = a.compare("实现月基准", df[["rf", "mkt"]],
                                               np.tile(rates.loc[a.MONTHS].values, (count, 1)))
    references(df, report)
    a.ledger(df, report)
    paths = {k: v.droplevel(["spec", "mode"]) for k, v in df.groupby(level=["spec", "mode"])}
    report.update(monthly_rows=len(df), paths=count, shared_book_max_error=a.shared_books(paths))
    return paths


def pairs(paths, report):
    rows, deleted = [], []
    for period, window in a.PERIODS.items():
        years = a.MONTHS[window].year.to_numpy()
        samples = {b: a.draw_months(len(years), b) for b in a.BLOCKS}
        for mode, pf in product(a.BPS, a.PORTS):
            info = dict(leg="study", mode=mode, portfolio=pf, period=period, spec=EDGE[0], ref=EDGE[1])
            r = {s: paths[s, mode][pf].to_numpy()[window] for s in NEW}
            rf = paths["base", mode].rf.to_numpy()[window]
            ds, dc = erc.contrasts(r, rf, slice(None))[EDGE]
            positive = 0
            for year in np.unique(years):
                sy, cy = erc.contrasts(r, rf, years != year)[EDGE]
                deleted.append(dict(**info, year=year, ds=sy, dc=cy))
                positive += int(sy > a.EPS)
            for block, idx in samples.items():
                bs, bc = erc.contrasts(r, rf, idx)[EDGE]
                (sl, cl), (su, cu) = np.percentile([bs, bc], [2.5, 97.5], axis=1)
                tails = np.count_nonzero(abs(bs - ds) >= abs(ds) - a.EPS)
                p = 1. if abs(ds) < a.EPS else (1 + tails) / (a.DRAWS + 1)
                win_s, win_c = bs > a.EPS, bc > a.EPS
                rows.append(dict(**info, block=block, ds=ds, dc=dc, ds_lo=sl, ds_hi=su,
                                 dc_lo=cl, dc_hi=cu, sh_win=win_s.mean(), cagr_win=win_c.mean(),
                                 both_win=(win_s & win_c).mean(), loo_count=len(np.unique(years)),
                                 loo_positive=positive, p=p))
    keys = ["leg", "mode", "portfolio", "period", "spec", "ref"]
    a.reconcile("leave_year", deleted, [*keys, "year"], report)
    a.reconcile("pairs", rows, [*keys, "block"], report)


def main():
    target = OUT / "audit.json"
    target.unlink(missing_ok=True)  # 复核失败时不保留旧 PASS
    report = dict(manifest_hash=fingerprint())
    previous = a.OUT, a.BOOKS, erc.PAIRS
    try:
        a.OUT, a.BOOKS, erc.PAIRS = OUT, dict.fromkeys(SPECS, a.BASE), [EDGE]
        paths = monthly(report)
        a.summaries(paths, report)
        pairs(paths, report)
        a.attribution(paths, report)
    finally:
        a.OUT, a.BOOKS, erc.PAIRS = previous
    report.pop("pb_max_errors")
    for name in ("summary", "pairs", "leave_year", "attribution"):
        report[name + "_max_error"] = max(report.pop(name + "_max_errors").values())
    a.require(fingerprint() == report["manifest_hash"], "复核期间清单发生变化")
    result = json.dumps(dict(status="PASS", **report), allow_nan=False, indent=2)
    target.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
