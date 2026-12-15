"""独立复核五腿决策、PB 月账和统计。只从聚合表和日因子起算，不重建逐股订单。"""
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

ARCHIVE = a.HERE / "out"
FF = ROOT / "Data/ff_factors_daily.parquet"
SPECS = ("base", "erc36", "corr36", "iv60", "diag60", "erc60")
LEGS = ("core", "ibes", "wq40Q", "neissQ", "ipca")
PAIRS = [(s, "base") for s in SPECS[1:]] + [("erc60", "diag60")]


def fingerprints():
    raw = (OUT / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    outputs = {f"{k}.csv": a.digest(OUT / f"{k}.csv") for k in (*a.FILES, "decisions")}
    a.require(manifest["outputs"] == outputs, "八张输出表与清单不符")
    # 只校验复算依赖的文件，不遍历清单中的原始证券数据。
    for p in (ARCHIVE / "legs.csv", ARCHIVE / "monthly.csv", a.CURRENT, FF, a.FF6,
              Path(a.__file__), HERE / "audit.py", HERE / "PREREG.md"):
        key = p.relative_to(ROOT).as_posix()
        a.require(manifest["sources"][key] == a.digest(p), f"{key} 与清单不符")
    return hashlib.sha256(raw).hexdigest()


def lw(x):
    """用逐月外积的离差手算 Ledoit–Wolf 向等方差单位阵的收缩。"""
    y = x - x.mean(axis=0)
    outer = y[:, :, None] * y[:, None, :]
    cov = outer.mean(axis=0)
    target = np.eye(len(cov)) * cov.diagonal().mean()
    delta = np.square(cov - target).sum()
    beta = np.square(outer - cov).sum() / len(y)**2
    shrink = min(1., beta / delta) if delta else 0.
    return cov + shrink * (target - cov), shrink


def models(x, sample):
    short = x[-36:]
    sd = short.std(axis=0, ddof=0)
    a.require((sd > 0).all(), "36 月波动退化")
    corr, rho = lw((short - short.mean(axis=0)) / sd)
    full, alpha = lw(x)
    yield "base", 36, np.diag(sample.diagonal()), 0.
    yield "erc36", 36, sample, 0.
    yield "corr36", 36, corr * np.outer(sd, sd), rho
    yield "iv60", 60, np.diag(x.var(axis=0)), 0.
    yield "diag60", 60, np.diag(full.diagonal()), alpha
    yield "erc60", 60, full, alpha


def shares(w, cov):
    marginal = cov @ w
    return w * marginal / (w @ marginal)


def budgets(report):
    legs = a.read(OUT / "legs.csv")
    cols = ["formation_date", *a.BASE]
    a.require(list(legs) == cols and legs.equals(a.read(ARCHIVE / "legs.csv")[cols]),
              "单位腿与原存档不一致")
    formed = pd.DatetimeIndex(legs.formation_date).to_period("M")
    a.require(formed.equals(a.FORM) and (formed[60:] + 1).equals(a.MONTHS), "形成月份错位")
    pnl = legs[list(a.BASE)].set_axis(formed + 1)
    a.require(np.isfinite(pnl.values).all() and (pnl.values > -1).all()
              and pnl.ibes.iloc[:2].eq(0).all(), "单位腿损益或 IBES 预热期异常")

    dates = (a.MONTHS - 1)[::6]
    index = pd.MultiIndex.from_product([dates.astype(str), SPECS, LEGS],
                                       names=["decision", "spec", "leg"])
    saved = a.align(a.read(OUT / "decisions.csv"), index, "decisions")
    fields = ["shrinkage", "model_rc", "sample36_rc"]
    a.require(set(saved) == {"start", "end", "weight", *fields}, "决策表字段不符")
    weights = {s: [] for s in SPECS}
    errors, deviations = [], []
    for date in dates:
        # 索引为实现月，决策月收盘时最后可用的是上月形成的损益。
        x = pnl.loc[date-59:date].to_numpy(float)
        sample = np.cov(x[-36:], rowvar=False)
        for spec, n, cov, shrink in models(x, sample):
            label = f"{date} {spec}"
            row = saved.loc[str(date)].loc[spec]
            a.require(row.start.eq(str(date-n+1)).all() and row.end.eq(str(date)).all(),
                      f"{label} 估计窗口错位")
            w = row.weight.to_numpy(float)
            a.require((w > 0).all() and abs(w.sum()-1) <= a.EPS
                      and np.linalg.eigvalsh(cov).min() > 0, f"{label} 权重或协方差无效")
            if spec in ("base", "iv60", "diag60"):
                inv = 1 / np.sqrt(cov.diagonal())
                errors.append(a.compare(label + " 逆波动", w, inv / inv.sum(), 1e-11))
            rc = shares(w, cov)
            deviations.append(a.compare(label + " 等风险", rc, .2, 1e-7))
            a.compare(label + " 登记份额", row.model_rc, .2, 1e-7)
            expected = np.column_stack((np.full(5, shrink), rc, shares(w, sample)))
            errors.append(a.compare(label, row[fields], expected))
            weights[spec].append(w)
    report.update(legs_rows=len(legs), decisions_rows=len(saved), rebalances=len(dates),
                  decision_max_error=max(errors), erc_max_error=max(deviations))
    return legs.formation_date.to_numpy()[60:], {
        s: np.repeat(w, 6, axis=0)[:len(a.MONTHS)] for s, w in weights.items()}


def references(df, report):
    base = df.xs("base", level="spec")
    old = a.read(ARCHIVE / "monthly.csv")
    ref = a.align(old.loc[old.spec.eq("base")].drop(columns="spec"), base.index, "两档基准")
    a.require(set(base) == set(ref) and base.formation_date.equals(ref.formation_date),
              "月账字段或基准形成日不符")
    fields = ref.columns.drop("formation_date")
    report["archive_max_error"] = a.compare("两档基准", base[fields], ref[fields])
    current = a.align(a.read(a.CURRENT), a.CALENDAR, "正式月账")
    fixed = base.xs("fixed", level="mode")
    a.require(current.spec.eq("ih_pit_ibes_10").all()
              and current.formation_date.equals(fixed.formation_date), "正式基准标识或日期不符")
    fields = ["v0", "v10", "rf", "mkt", *a.WEIGHTS]
    report["base_max_error"] = a.compare("正式月账", fixed[fields], current[fields])

    index = pd.MultiIndex.from_product([["P03_C1"], SPECS, list(a.BPS)],
                                       names=["reference", "spec", "mode"])
    checks = a.align(a.read(OUT / "checks.csv"), index, "checks")
    a.require(set(checks) == {"n", "max_abs"} and checks.n.eq(130).all()
              and checks.max_abs.between(0., a.TOL).all(), "原生 PB 检查不符")
    report.update(checks_rows=len(checks), native_max_error=float(checks.max_abs.max()))


def monthly(report):
    dates, weights = budgets(report)
    index = pd.MultiIndex.from_product([SPECS, list(a.BPS), a.CALENDAR],
                                       names=["spec", "mode", "month"])
    df = a.align(a.read(OUT / "monthly.csv"), index, "monthly")
    count = len(SPECS) * len(a.BPS)
    a.require(np.array_equal(df.formation_date, np.tile(dates, count)), "形成日与实现月错位")
    expected = np.vstack([weights[s] for s, _ in product(SPECS, a.BPS)])
    held = df[a.WEIGHTS]
    a.require((held.values > 0).all(), "持有期权重非正")
    a.compare("持有期权重合计", held.sum(axis=1), 1., a.EPS)
    report["weight_max_error"] = a.compare("持有期预算", held, expected, a.EPS)
    daily = pd.read_parquet(FF, columns=["date", "rf", "mkt", "mktrf"])
    daily.index = pd.DatetimeIndex(daily.pop("date"))
    a.require(daily.index.is_unique and not daily.index.hasnans and (daily.values > -1).all(),
              "基准日历或收益无效")
    a.compare("日市场收益", daily.mkt, daily.rf + daily.mktrf)
    rates = np.expm1(np.log1p(daily[["rf", "mkt"]]).groupby(daily.index.to_period("M")).sum())
    report["benchmark_max_error"] = a.compare("实现月基准", df[["rf", "mkt"]],
                                               np.tile(rates.loc[a.MONTHS].values, (count, 1)))
    references(df, report)
    a.ledger(df, report)
    paths = {k: v.droplevel(["spec", "mode"]) for k, v in df.groupby(level=["spec", "mode"])}
    report.update(monthly_rows=len(df), paths=count, shared_book_max_error=a.shared_books(paths))
    return paths


def contrasts(returns, rf, take):
    scores = {s: np.stack((a.sharpe((r-rf)[take]), a.cagr(r[take]))) for s, r in returns.items()}
    return {(s, ref): scores[s] - scores[ref] for s, ref in PAIRS}


def pairs(paths, report):
    rows, deleted = [], []
    for period, window in a.PERIODS.items():
        years = a.MONTHS[window].year.to_numpy()
        samples = {b: a.draw_months(len(years), b) for b in a.BLOCKS}
        for mode, pf in product(a.BPS, a.PORTS):
            r = {s: paths[s, mode][pf].to_numpy()[window] for s in SPECS}
            rf = paths["base", mode].rf.to_numpy()[window]
            point = contrasts(r, rf, slice(None))
            loo = {y: contrasts(r, rf, years != y) for y in np.unique(years)}
            draws = {b: contrasts(r, rf, idx) for b, idx in samples.items()}
            for edge, (ds, dc) in point.items():
                info = dict(leg="study", mode=mode, portfolio=pf, period=period,
                            spec=edge[0], ref=edge[1])
                for year, scores in loo.items():
                    sy, cy = scores[edge]
                    deleted.append(dict(**info, year=year, ds=sy, dc=cy))
                positive = sum(scores[edge][0] > a.EPS for scores in loo.values())
                for block, scores in draws.items():
                    bs, bc = scores[edge]
                    (sl, cl), (su, cu) = np.percentile(scores[edge], [2.5, 97.5], axis=1)
                    tails = np.count_nonzero(abs(bs-ds) >= abs(ds)-a.EPS)
                    p = 1. if abs(ds) < a.EPS else (1 + tails) / (a.DRAWS + 1)
                    win_s, win_c = bs > a.EPS, bc > a.EPS
                    rows.append(dict(**info, block=block, ds=ds, dc=dc, ds_lo=sl, ds_hi=su,
                                     dc_lo=cl, dc_hi=cu, sh_win=win_s.mean(), cagr_win=win_c.mean(),
                                     both_win=(win_s & win_c).mean(), loo_count=len(loo),
                                     loo_positive=positive, p=p, holm=np.nan))

    family = [r for r in rows if (r["mode"], r["portfolio"], r["period"], r["block"])
              == ("fixed", "v10", "full", 12)]
    a.require(len(family) == 6, "Holm 比较数不符")
    adjusted = 0.
    for i, row in enumerate(sorted(family, key=lambda r: r["p"])):
        adjusted = min(1., max(adjusted, (len(family)-i) * row["p"]))
        row["holm"] = adjusted
    report["holm_count"] = len(family)
    keys = ["leg", "mode", "portfolio", "period", "spec", "ref"]
    a.reconcile("leave_year", deleted, [*keys, "year"], report)
    a.reconcile("pairs", rows, [*keys, "block"], report)


def main():
    target = OUT / "audit.json"
    target.unlink(missing_ok=True)  # 复核失败时不保留旧 PASS
    a.OUT, a.BOOKS = OUT, dict.fromkeys(SPECS, a.BASE)
    report = dict(manifest_hash=fingerprints())
    paths = monthly(report)
    a.summaries(paths, report)
    pairs(paths, report)
    a.attribution(paths, report)
    report.pop("pb_max_errors")
    for name in ("summary", "pairs", "leave_year", "attribution"):
        report[name + "_max_error"] = max(report.pop(name + "_max_errors").values())
    a.require(fingerprints() == report["manifest_hash"], "复核期间清单发生变化")
    result = json.dumps(dict(status="PASS", **report), allow_nan=False, indent=2)
    target.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
