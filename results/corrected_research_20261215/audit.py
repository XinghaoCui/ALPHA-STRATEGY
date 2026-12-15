"""从保存的单位腿风险史和 PB 月账独立复算补充研究，不导入回测或统计模块。

从组合净额换手、名义、借券分档及已扣交易费的 ls_net 起算，不重建逐股订单。
形成日当行的单位腿收益在下一月实现，不能用于当日配权。
"""
import csv
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
CURRENT = HERE.parent / "core_choice_20261215/out/current_monthly.csv"
OWN = HERE.parent / "ibes_own_risk_20261214/out"
FOUR = HERE.parent / "four_sleeves_20261214/out/monthly.csv"
FF6 = HERE.parents[1] / "DAta.updated/Compustat/raw/ff_fivefactors.parquet"
FILES = ("legs", "monthly", "checks", "summary", "pairs", "leave_year", "attribution")
FORM = pd.period_range("2010-01", "2025-10", freq="M")
MONTHS = pd.period_range("2015-02", "2025-11", freq="M")
CALENDAR = MONTHS.astype(str).rename("month")
PERIODS = {"full": slice(None), "early": slice(60), "late": slice(60, None)}
PORTS = {"v0": 1., "v10": .9}
BPS = {"fixed": 10, "stress": 20}
BLOCKS, DRAWS, SEED = (6, 12, 18), 5000, 20261214
EPS, TOL = 1e-12, 1e-10

BASE = ("ih", "ibes", "pit", "neissQ", "ipca")
LEGS = [*BASE, "raw", "original", "weighted", "m12", "n504", "h", "core"]
DROP = {"drop_core": 0, "drop_ibes": 1, "drop_wq": 2, "drop_neiss": 3}
BOOKS = {
    "base": BASE, **dict.fromkeys(DROP, BASE),
    "wq_raw": ("ih", "ibes", "raw", "neissQ", "ipca"),
    "wq_original": ("ih", "ibes", "original", "neissQ", "ipca"),
    "wq_weighted": ("ih", "ibes", "weighted", "neissQ", "ipca"),
    "ibes_m12": ("ih", "m12", "pit", "neissQ", "ipca"),
    "neiss_n504": ("ih", "ibes", "pit", "n504", "ipca"),
    "all_train": ("ih", "m12", "raw", "n504", "ipca"),
    "core_h": ("h", "ibes", "pit", "neissQ", "ipca"),
    "core_mih": ("core", "ibes", "pit", "neissQ", "ipca"),
}
WEIGHTS = ["core_weight", "weight_ibes", "weight_wq40Q", "weight_neissQ", "weight_ipca"]
NOTIONAL = ["long_notional", "short_notional", "futures_notional"]
MIX = ["mix_large", "mix_mid", "mix_small"]
FEES = ["turnover", "trade_cost", "borrow_fee"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        header = next(csv.reader(f), [])
        require(header and all(header) and len(set(header)) == len(header), f"{path} 列名空或重复")
        f.seek(0)
        df = pd.read_csv(f, float_precision="round_trip", low_memory=False,
                         keep_default_na=False, na_values=["", "NaN", "nan"])
    require(len(df) and isinstance(df.index, pd.RangeIndex), f"{path} 空表或列错位")
    return df


def align(df, index, name):
    keys = list(index.names)
    require(not df[keys].isna().any().any(), f"{name} 存在空键")
    df = df.set_index(keys, verify_integrity=True)
    missing = index.difference(df.index, sort=False)
    extra = df.index.difference(index, sort=False)
    require(not len(missing) and not len(extra),
            f"{name} 缺少 {list(missing[:3])}，多出 {list(extra[:3])}")
    return df.reindex(index)


def compare(label, actual, expected, tol=TOL):
    a, b = np.asarray(actual, float), np.asarray(expected, float)
    require(a.size and b.shape in ((), a.shape), f"{label} 尺寸不符")
    err = np.abs(a - b)
    if not np.isfinite(err).all() or err.max() > tol:
        pos = np.unravel_index(err.argmax(), err.shape)
        key = actual.index[pos[0]] if isinstance(actual, (pd.Series, pd.DataFrame)) else pos
        field = actual.columns[pos[1]] if isinstance(actual, pd.DataFrame) else ""
        raise ValueError(f"{label} {key} {field} 落盘 {a[pos]}，复算 {np.broadcast_to(b, a.shape)[pos]}")
    return float(err.max())


def budgets(report):
    legs = read(OUT / "legs.csv")
    require(list(legs) == ["formation_date", *LEGS], "单位腿列名或顺序不符")
    dates = pd.DatetimeIndex(legs.formation_date)
    require(dates.to_period("M").equals(FORM) and (FORM[60:] + 1).equals(MONTHS),
            "单位腿形成月份或顺序不符")
    values = legs[LEGS].to_numpy(float)
    require(np.isfinite(values).all() and (values > -1).all(), "单位腿收益无效")
    require(legs.ibes.iloc[:2].eq(0).all() and legs.m12.iloc[:5].eq(0).all(), "IBES 空仓预热期不符")
    old = read(OWN / "leg_returns.csv")
    require(legs.formation_date.equals(old.formation_date), "单位腿形成日与存档不符")
    common = [*BASE, "core"]
    report["leg_max_error"] = compare("存档单位腿", legs[common], old[common])

    # 2015-01 首次决策用 2012-01 至 2014-12 形成、2012-02 至 2015-01 实现的损益。
    starts = range(60, len(legs), 6)
    sd = np.stack([values[k-36:k].std(axis=0, ddof=1) for k in starts])
    require(np.isfinite(sd).all() and (sd > 0).all(), "重估窗口内单位腿波动退化")
    weights = {}
    for spec, names in BOOKS.items():
        inv = 1. / sd[:, [LEGS.index(name) for name in names]]
        w = inv / inv.sum(axis=1, keepdims=True)
        if spec in DROP:
            w[:, DROP[spec]] = 0.  # 先归一再移除，余款留现金
        weights[spec] = np.repeat(w, 6, axis=0)[:len(MONTHS)]
    report.update(legs_rows=len(legs), rebalances=len(starts))
    return legs.formation_date.to_numpy()[60:], weights


def ledger(df, report):
    long, short, future = df[NOTIONAL].to_numpy(float).T
    mix = df[MIX].to_numpy(float)
    rf = df.rf.to_numpy(float)
    bp = df.index.get_level_values("mode").map(BPS).to_numpy(float)
    require((df[NOTIONAL + MIX + WEIGHTS + FEES].to_numpy() >= 0).all(), "负名义、分档、预算或费用")
    require((df[["v0", "v10", "ls_net", "rf", "mkt"]].to_numpy() > -1).all(), "月末净值非正")
    require(df.margin_violation.isin([False, 0]).all(), "保证金违规或标志无效")
    require((mix <= 1 + EPS).all(), "借券比例越界")
    required = .15 * (long + short) + .10 * future
    balance = 1 - long - .15 * short - .10 * future
    debt, cash = np.maximum(-balance, 0.), np.maximum(balance, 0.)
    require((required <= 1 + EPS).all() and (debt <= .85 * long + EPS).all(), "保证金或融资超限")
    borrow = .98 * short * (mix @ np.array([.005, .015, .035])) / 12
    penalty = .02 * short * .02 / 12
    roll = .002 * future / 12
    # 用净现金敞口合并各项利息，ls_net 已扣交易费。
    v0 = df.ls_net.to_numpy() + (1 - long + short) * rf - .005 * debt / 12 - borrow - penalty - roll
    expected = dict(
        trade_cost=2 * df.turnover.to_numpy() * bp / 10000, lev=1.,
        gross_exposure=long + short, net_exposure=long - short, borrowing=debt, free_cash=cash,
        margin_required=required, margin_actual=1 - cash, cash_interest=cash * rf,
        proceeds_interest=short * rf, short_margin_interest=.15 * short * rf,
        futures_margin_interest=.10 * future * rf, financing_cost=debt * (rf + .005 / 12),
        violation_spread_cost=0., borrow_fee=borrow, unborrowable_cost=penalty,
        futures_basis_roll_cost=roll, resid_identity=0., resid_cash=0., resid_equity=0.,
        resid_margin_req=1 - cash - required, v0=v0, v10=.9 * v0 + .1 * df.mkt.to_numpy(),
    )
    errors = {k: compare(k, df[k], v, 1e-11) for k, v in expected.items()}
    errors["mix_sum"] = compare("借券分档合计", mix.sum(axis=1), 1.)
    first = df.index.get_level_values("month") == CALENDAR[0]
    errors["opening"] = compare("首次建仓", 2 * df.turnover[first], (long + short + future)[first])
    # 费率会改变上月收盘后的库存分母，不强求两档后续成交量完全相同。
    same = NOTIONAL + MIX + WEIGHTS + ["core_gross", "borrow_fee"]
    errors["same_targets"] = compare("两档费率的目标", df.xs("stress", level="mode")[same],
                                     df.xs("fixed", level="mode")[same])
    report.update(pb_max_errors=errors, max_pb_error=max(errors.values()), margin_violations=0)


def references(paths, report):
    current = align(read(CURRENT), CALENDAR, "current_monthly")
    require(current.spec.eq("ih_pit_ibes_10").all(), "主路径存档标识不符")
    base = paths["base", "fixed"]
    require(base.formation_date.equals(current.formation_date), "形成日与主路径存档不符")
    fields = ["v0", "v10", "rf", "mkt", *WEIGHTS]
    report["base_max_error"] = compare("主路径", base[fields], current[fields])

    # 只对指定的五份复用月账逐字段对账。四腿历史的 fixed 使用旧预算，须取 adaptive。
    own = read(OWN / "monthly.csv")
    four = read(FOUR)
    frozen = {}
    for spec, core in (("base", "ih"), ("core_mih", "core")):
        for mode, bp in BPS.items():
            mask = own.spec.eq(f"{core}_pit_ibes_{bp}") & own["mode"].eq(mode)
            frozen[spec, mode] = own.loc[mask]
    frozen["all_train", "fixed"] = four.loc[
        four.leg.eq("joint") & four.spec.eq("locked") & four["mode"].eq("adaptive")]
    cols = [c for c in four if c not in ("mode", "spec", "leg", "formation_date", "month")]
    require(set(base) == {*cols, "formation_date"}, "月账字段与 batch 存档不符")
    errors = {}
    for key, source in frozen.items():
        label = "/".join(key)
        ref = align(source, CALENDAR, label)
        require(paths[key].formation_date.equals(ref.formation_date), f"{label} 存档形成日错位")
        errors[label] = compare(label, paths[key][cols], ref[cols])
    report["archive_max_errors"] = errors

    # 原生对账覆盖 21 条新路径及 base、all_train 的常规费率。
    keys = [("P03_C1", s, m) for s, m in product(BOOKS, BPS)
            if (s, m) not in frozen or (m == "fixed" and s in ("base", "all_train"))]
    index = pd.MultiIndex.from_tuples(keys, names=["reference", "spec", "mode"])
    native = align(read(OUT / "checks.csv"), index, "checks")
    require(native.n.eq(len(MONTHS)).all() and native.max_abs.between(0., TOL).all(),
            "原生 P03/C1 对账月份或误差超限")
    report.update(checks_rows=len(native), native_max_error=float(native.max_abs.max()))


def shared_books(paths):
    """同月同一单位腿应能同时解释各路径净敞口、核心贡献和费前损益。"""
    keys = list(product(BOOKS, BPS))
    alloc = np.zeros((len(keys), len(MONTHS), len(LEGS)))
    for i, key in enumerate(keys):
        for name, field in zip(BOOKS[key[0]], WEIGHTS):
            alloc[i, :, LEGS.index(name)] = paths[key][field].to_numpy()
    core = np.isin(LEGS, ["ih", "h", "core"])
    panel = pd.concat([paths[k] for k in keys])
    ls = panel.ls_net.to_numpy().reshape(len(keys), -1)
    gross = (panel.ls_net + panel.trade_cost - panel.core_gross).to_numpy().reshape(ls.shape)
    hedge = panel[["core_gross", "futures_notional"]].to_numpy().reshape(*ls.shape, 2)
    net = panel.net_exposure.to_numpy().reshape(ls.shape)
    worst = 0.
    for t, month in enumerate(CALENDAR):
        now = alloc[:, t]
        other = now[:, ~core]
        if t:
            # 本期核心贡献不含上月跨月损益。所有腿的跨月项均按各自组合上月净值折算。
            carry = alloc[:, t-1] / (1 + ls[:, t-1, None])
            other = np.column_stack([other, carry])
        for label, x, y in (("净敞口", now, net[:, t]), ("核心", now[:, core], hedge[:, t]),
                            ("其余费前损益", other, gross[:, t])):
            fitted = x @ np.linalg.lstsq(x, y, rcond=None)[0]
            worst = max(worst, compare(f"{month} 共享持仓{label}", y, fitted))
    return worst


def monthly(report):
    dates, weights = budgets(report)
    index = pd.MultiIndex.from_product([list(BOOKS), list(BPS), CALENDAR],
                                       names=["spec", "mode", "month"])
    df = align(read(OUT / "monthly.csv"), index, "monthly")
    count = len(BOOKS) * len(BPS)
    require(np.array_equal(df.formation_date, np.tile(dates, count)), "形成日与下一实现月错位")
    expected = np.concatenate([weights[s] for s, _ in product(BOOKS, BPS)])
    report["weight_max_error"] = compare("逐月预算", df[WEIGHTS], expected, 1e-11)
    for col in ("rf", "mkt"):
        compare(f"全部路径 {col}", df[col], np.tile(df[col].to_numpy()[:len(MONTHS)], count), EPS)
    ledger(df, report)
    paths = {k: v.droplevel(["spec", "mode"]) for k, v in df.groupby(level=["spec", "mode"], sort=False)}
    references(paths, report)
    report["shared_book_max_error"] = shared_books(paths)
    report.update(monthly_rows=len(df), paths=count)
    return paths


def reconcile(name, rows, keys, report):
    expected = pd.DataFrame(rows).set_index(keys, verify_integrity=True)
    saved = align(read(OUT / f"{name}.csv"), expected.index, name)
    require(set(saved) == set(expected), f"{name} 字段不符 {set(saved) ^ set(expected)}")
    errors = {}
    for col in saved:
        valid = expected[col].notna()
        require((valid.all() or col in ("holm", "umd")) and saved[col].notna().equals(valid),
                f"{name} {col} 空值位置错误")
        tol = 0. if col in ("n", "loo_count", "loo_positive", "lag") else TOL
        errors[col] = compare(f"{name} {col}", saved.loc[valid, col], expected.loc[valid, col], tol)
    report[name + "_rows"] = len(saved)
    report[name + "_max_errors"] = errors


def sharpe(excess):
    sd = excess.std(axis=-1, ddof=1)
    require(np.isfinite(sd).all() and (sd > 0).all() and (np.ptp(excess, axis=-1) > 0).all(),
            "超额收益波动退化")
    return np.sqrt(12.) * excess.mean(axis=-1) / sd


def cagr(r):
    return np.expm1(12 * np.log1p(r).mean(axis=-1))


def summaries(paths, report):
    rows = []
    for (spec, mode), frame in paths.items():
        for portfolio, period in product(PORTS, PERIODS):
            x = frame.iloc[PERIODS[period]]
            r, rf, mkt = (x[k].to_numpy(float) for k in (portfolio, "rf", "mkt"))
            excess, active = r - rf, r - mkt
            wealth = np.cumprod(np.r_[1., 1 + r])
            scale = PORTS[portfolio]
            rows.append(dict(
                spec=spec, mode=mode, portfolio=portfolio, period=period, n=len(r),
                sharpe=sharpe(excess), cagr=cagr(r), vol=r.std(ddof=1) * np.sqrt(12.),
                mdd=np.min(wealth / np.maximum.accumulate(wealth) - 1),
                rf_cagr=cagr(rf), market_cagr=cagr(mkt), geo_rf=cagr(r)-cagr(rf),
                geo_market=cagr(r)-cagr(mkt), excess_ann=12*excess.mean(),
                ir=sharpe(active), te=active.std(ddof=1)*np.sqrt(12.),
                **{k: scale * x[k].mean() for k in FEES}))
    reconcile("summary", rows, ["spec", "mode", "portfolio", "period"], report)


def draw_months(n, block):
    """每组重置种子，按月下标直接抽取圆块，尾块截到样本长度。"""
    starts = np.random.default_rng(SEED).integers(n, size=(DRAWS, (n + block - 1) // block))
    number, offset = np.divmod(np.arange(n), block)
    return (starts[:, number] + offset) % n


def pairs(paths, report):
    rows, deleted = [], []
    specs = list(BOOKS)
    for period, window in PERIODS.items():
        years = MONTHS[window].year.to_numpy()
        unique = np.unique(years)
        samples = {b: draw_months(len(years), b) for b in BLOCKS}
        for mode, pf in product(BPS, PORTS):
            r = np.stack([paths[s, mode][pf].to_numpy()[window] for s in specs])
            excess = r - paths["base", mode].rf.to_numpy()[window]
            sr, growth = sharpe(excess), cagr(r)
            ds, dc = sr - sr[0], growth - growth[0]
            info = dict(leg="study", mode=mode, portfolio=pf, period=period, ref="base")
            positive = np.zeros(len(specs), dtype=int)
            for year in unique:
                keep = years != year
                sy, cy = sharpe(excess[:, keep]), cagr(r[:, keep])
                positive += sy - sy[0] > EPS
                for j, spec in enumerate(specs[1:], 1):
                    deleted.append(dict(**info, spec=spec, year=year, ds=sy[j]-sy[0], dc=cy[j]-cy[0]))
            for block, idx in samples.items():
                ref_s, ref_c = sharpe(excess[0, idx]), cagr(r[0, idx])
                for j, spec in enumerate(specs[1:], 1):
                    bs = sharpe(excess[j, idx]) - ref_s
                    bc = cagr(r[j, idx]) - ref_c
                    sl, su = np.percentile(bs, [2.5, 97.5])
                    cl, cu = np.percentile(bc, [2.5, 97.5])
                    tails = np.count_nonzero(np.abs(bs - ds[j]) >= abs(ds[j]) - EPS)
                    p = 1. if abs(ds[j]) < EPS else (1 + tails) / (DRAWS + 1)
                    rows.append(dict(**info, spec=spec, block=block, ds=ds[j], dc=dc[j],
                                     ds_lo=sl, ds_hi=su, dc_lo=cl, dc_hi=cu,
                                     sh_win=(bs > EPS).mean(), cagr_win=(bc > EPS).mean(),
                                     both_win=((bs > EPS) & (bc > EPS)).mean(),
                                     loo_count=len(unique), loo_positive=positive[j], p=p, holm=np.nan))

    family = [x for x in rows if (x["mode"], x["portfolio"], x["period"], x["block"])
              == ("fixed", "v10", "full", 12)]
    require(len(family) == 12, "Holm 主比较数量错误")
    previous = 0.
    for rank, row in enumerate(sorted(family, key=lambda x: x["p"])):
        previous = min(1., max(previous, (len(family) - rank) * row["p"]))
        row["holm"] = previous
    report["holm_count"] = len(family)
    keys = ["leg", "mode", "portfolio", "period", "spec", "ref"]
    reconcile("leave_year", deleted, [*keys, "year"], report)
    reconcile("pairs", rows, [*keys, "block"], report)


def attribution(paths, report):
    """日因子复利至实现月，独立最小二乘和截距的 Bartlett HAC(5)，不作小样本调整。"""
    cols = ["mktrf", "smb", "hml", "rmw", "cma", "umd"]
    daily = pd.read_parquet(FF6, columns=["date", *cols])
    daily.index = pd.DatetimeIndex(daily.pop("date"))
    require(daily.index.is_unique and not daily.index.hasnans, "FF6 日历有重复或缺失")
    daily = daily[cols].sort_index().astype(float)
    require(np.isfinite(daily.values).all() and (daily.values > -1).all(), "FF6 日收益无效")
    ff = np.expm1(np.log1p(daily).groupby(daily.index.to_period("M")).sum()).loc[MONTHS]
    base = paths["base", "fixed"]
    market = (base.mkt - base.rf).to_numpy()
    keys = list(product(BOOKS, PORTS))
    y = np.column_stack([paths[s, "fixed"][pf].to_numpy() for s, pf in keys])
    y -= base.rf.to_numpy()[:, None]
    total = np.sum((y - y.mean(axis=0)) ** 2, axis=0)
    require((total > 0).all(), "归因收益退化")
    rows = []
    for model, factors in (("market", market), ("FF6", ff.to_numpy())):
        x = np.column_stack([np.ones(len(MONTHS)), factors])
        coef, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
        require(rank == x.shape[1], f"{model} 回归矩阵不满秩")
        resid = y - x @ coef
        r2 = 1 - np.sum(resid ** 2, axis=0) / total
        influence = np.linalg.pinv(x)[0, :, None] * resid
        variance = np.sum(influence ** 2, axis=0)
        for k in range(1, 6):
            variance += 2 * (1 - k/6) * (influence[k:] * influence[:-k]).sum(axis=0)
        require((variance >= 0).all(), f"{model} 截距方差无效")
        half_width = 1.96 * np.sqrt(variance)
        for j, (spec, pf) in enumerate(keys):
            alpha = coef[0, j]
            rows.append(dict(mode="fixed", spec=spec, portfolio=pf.upper(), model=model, lag=5,
                             alpha_ann=12*alpha, lo=12*(alpha-half_width[j]), hi=12*(alpha+half_width[j]),
                             market_beta=coef[1, j], umd=coef[-1, j] if model == "FF6" else np.nan,
                             r2=r2[j]))
    reconcile("attribution", rows, ["mode", "spec", "portfolio", "model"], report)


def fingerprints():
    raw = (OUT / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    hashes = {f"{k}.csv": digest(OUT / f"{k}.csv") for k in FILES}
    for name, value in hashes.items():
        require(manifest["outputs"][name] == value, f"{name} 与清单签名不符")
    for path in (CURRENT, OWN / "leg_returns.csv", OWN / "monthly.csv", FOUR, FF6):
        key = path.relative_to(HERE.parents[1]).as_posix()
        require(manifest["sources"][key] == digest(path), f"{key} 与回放使用的版本不符")
    return hashlib.sha256(raw).hexdigest(), hashes, manifest["reused"]


def main():
    target = OUT / "audit.json"
    target.unlink(missing_ok=True)  # 失败不能遗留旧 PASS
    signature, hashes, reused = fingerprints()
    report = dict(manifest_hash=signature, outputs=hashes, seed=SEED, draws=DRAWS,
                  blocks=BLOCKS, audit_sha256=digest(Path(__file__)))
    paths = monthly(report)
    require(sorted("/".join(key) for key in reused) == sorted(report["archive_max_errors"]),
            "清单中的复用路径不符")
    summaries(paths, report)
    pairs(paths, report)
    attribution(paths, report)
    require(fingerprints()[0] == signature, "审计期间输入表发生变化")
    result = json.dumps({"status": "PASS", **report}, ensure_ascii=False, allow_nan=False, indent=2)
    target.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
