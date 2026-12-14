"""独立复算 IBES 五腿月账。入口为 py -3.14 -B results/ibes_own_risk_20261214/audit.py。

small 和 ibes 只切换第二腿的波动来源，持仓都是 IBES6。换手为净额成交名义的一半，
ls_net 已扣 2 × 单边费率 × 换手。V0 为 PB 总资本净收益，V10 为 90% V0 加 10% 市场。
复核以落盘的各腿净收益、成交换手、名义和借券分档为起点，不重建逐证券订单。
"""
import csv
import hashlib
import json
from itertools import product
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
H8 = HERE.parent / "new_data_alpha_20261208"
ARCHIVE = HERE.parent / "window_layer_20261204" / "window_layer_leg_returns.csv"
REQUIRED = {"leg_returns.csv", "monthly.csv", "summary.csv", "pairs.csv",
            "checks.csv", "decisions.csv", "leave_year.csv"}
CORES, POOLS, SOURCES, BPS = ("core", "ih"), ("wq40Q", "pit"), ("small", "ibes"), (10, 20)
KEY = ["core_id", "pool", "source", "bp"]
PATHS = list(product(CORES, POOLS, SOURCES, BPS))
PORTS = ("v0", "v10")
BLOCKS, SEED, DRAWS = (6, 12, 18), 20261214, 5000
FORMATION = pd.period_range("2010-01", "2025-10", freq="M")
MONTHS = pd.period_range("2015-02", "2025-11", freq="M")
N, WARMUP, WINDOW, STEP = 130, 60, 36, 6
PERIODS = {"full": slice(None), "early": slice(0, 60), "late": slice(60, N)}
WEIGHTS = ["core_weight", "weight_ibes", "weight_wq40Q", "weight_neissQ", "weight_ipca"]
NOTIONAL = ["long_notional", "short_notional", "futures_notional"]
MIX = ["mix_large", "mix_mid", "mix_small"]
FEES = ["turnover", "trade_cost", "borrow_fee"]
TOL = 1e-10


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compare(label, saved, expected, tol=TOL):
    a, b = np.asarray(saved, float), np.asarray(expected, float)
    require(a.size and (a.shape == b.shape or b.ndim == 0), f"{label} 维度不符")
    gap = np.abs(a - b)
    if not np.isfinite(gap).all() or gap.max() > tol:
        pos = np.unravel_index(gap.argmax(), gap.shape)
        key = saved.index[pos[0]] if isinstance(saved, pd.Series) else pos
        raise ValueError(f"{label} {key} 落盘 {a[pos]}，复算 {np.broadcast_to(b, a.shape)[pos]}")
    return float(gap.max())


def unique_keys(items):
    obj = dict(items)
    require(len(obj) == len(items), "manifest.json 有重复键")
    return obj


def verify_manifest():
    raw = (OUT / "manifest.json").read_bytes()
    outputs = json.loads(raw, object_pairs_hook=unique_keys)["outputs"]
    require(isinstance(outputs, dict) and REQUIRED <= outputs.keys(), "清单缺少必审 CSV")
    files = {p.name: p for p in OUT.glob("*.csv") if p.is_file() and not p.is_symlink()}
    require(outputs.keys() <= files.keys(), f"清单文件缺失或文件名非法 {outputs.keys() - files.keys()}")
    for name, digest in outputs.items():
        with files[name].open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        require(actual == digest, f"{name} SHA256 与清单不符")
    return hashlib.sha256(raw).hexdigest()


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream))
        require(all(header) and len(header) == len(set(header)), f"{path.name} 空列名或重名")
        stream.seek(0)
        df = pd.read_csv(stream, float_precision="round_trip", low_memory=False)
    require(len(df) and isinstance(df.index, pd.RangeIndex), f"{path.name} 空表或列错位")
    return df


def numeric(df, fields, label):
    for col in fields:
        require(col in df and df[col].dtype.kind in "iuf" and np.isfinite(df[col]).all(),
                f"{label} 的 {col} 缺失、非数值或不有限")


def align(df, expected, label):
    keys = list(expected.names)
    require(not df[keys].isna().any().any(), f"{label} 空键")
    df = df.set_index(keys, verify_integrity=True)
    missing = expected.difference(df.index, sort=False)
    extra = df.index.difference(expected, sort=False)
    require(not len(missing) and not len(extra),
            f"{label} 缺少 {list(missing[:3])}，多出 {list(extra[:3])}")
    return df.reindex(expected)


def history(report):
    counts = read(H8 / "h8_replacement_counts.csv")
    counts = counts.loc[counts.signal == "ibes6"].sort_values("formation_date")
    dates = pd.DatetimeIndex(counts.formation_date)
    require(dates.to_period("M").equals(FORMATION), "H8 IBES6 形成月不完整")
    sizes = counts[["n_long", "n_short"]].to_numpy(float)
    require((sizes[:2] == 0).all() and (sizes[2] > 0).all(), "H8 IBES6 空仓预热期不符")

    legs = read(OUT / "leg_returns.csv")
    original = ["core", "small", "wq40Q", "neissQ", "ipca"]
    fields = original + ["ih", "ibes", "pit"]
    numeric(legs, fields, "leg_returns")
    formation = pd.DatetimeIndex(legs.formation_date).to_period("M")
    require(formation.equals(FORMATION), "各腿形成月或行序错误")
    if not legs.formation_date.str.fullmatch(r"\d{4}-\d{2}").all():
        require(pd.DatetimeIndex(legs.formation_date).equals(dates), "各腿形成日与 H8 不符")
    if "month" in legs:
        require(legs.month.tolist() == (FORMATION + 1).astype(str).tolist(), "各腿实现月错位")
    require((legs[fields].to_numpy() > -1).all(), "单腿月末净值非正")
    require((legs.ibes.iloc[:2] == 0).all(), "2010 年 1、2 月 IBES 空仓收益应为零")
    first_window = formation[WARMUP-WINDOW:WARMUP]
    require((formation[WARMUP:] + 1).equals(MONTHS) and
            first_window.equals(pd.period_range("2012-01", "2014-12", freq="M")),
            "首次配权窗口或正式样本错误")

    archived = read(ARCHIVE)
    archived = archived.loc[archived.inner_window == 36].set_index("formation_date", verify_integrity=True)
    frozen = archived.loc[dates.strftime("%Y-%m-%d"), original]
    report["frozen_leg_max_error"] = compare("归档五腿", legs[original], frozen)
    base = read(H8 / "h8_replacement_monthly.csv")
    base = base.loc[base.variant == "replace_small_ibes6"].sort_values("formation_date")
    require(pd.DatetimeIndex(base.formation_date).equals(dates[WARMUP:]) and
            pd.DatetimeIndex(base.realized_month).to_period("M").equals(MONTHS), "H8 月账日历错误")
    report.update(leg_rows=len(legs), ibes_zero_months=2,
                  first_window=[str(first_window[0]), str(first_window[-1])])
    return legs, base.rename(columns={"net": "v0"})


def budget(legs, core, pool, source):
    """每个形成月 k 仅可用 [k-36, k)，重估后保持六个月，末段只留四个月。"""
    values = legs[[core, source, pool, "neissQ", "ipca"]].to_numpy(float)
    weights = np.empty((N, 5))
    for k in range(WARMUP, len(values), STEP):
        sd = values[k-WINDOW:k].std(axis=0, ddof=1)
        require(np.isfinite(sd).all() and (sd > 0).all(), f"{FORMATION[k]} 单腿波动退化")
        inv = 1.0 / sd
        start = k - WARMUP
        weights[start:start+STEP] = inv / inv.sum()
    return weights


def decisions_and_checks(legs, report):
    rows = []
    for core, pool, source in product(CORES, POOLS, SOURCES):
        w = budget(legs, core, pool, source)
        pnl = legs[[core, source, pool, "neissQ", "ipca"]].to_numpy(float)
        fields = ["core", "ibes", "wq40Q", "neissQ", "ipca"]
        for k in range(WARMUP, len(legs), STEP):
            sd = np.std(pnl[k-WINDOW:k], axis=0, ddof=1) * np.sqrt(12.)
            rows.append(dict(core_id=core, pool=pool, source=source,
                             formation_date=legs.formation_date.iloc[k],
                             first_realized=str(FORMATION[k-WINDOW]+1),
                             last_realized=str(FORMATION[k]),
                             **dict(zip(fields, w[k-WARMUP])),
                             **dict(zip(["vol_"+s for s in fields], sd))))
    idx = ["core_id", "pool", "source", "formation_date", "first_realized", "last_realized"]
    reconcile("decisions", pd.DataFrame(rows).set_index(idx, verify_integrity=True), report)
    checks = read(OUT / "checks.csv")
    keys = [("P03_C1", "fixed" if b == 10 else "stress", f"{c}_{p}_{s}_{b}")
            for c, p, s, b in PATHS]
    cols = ["v0", "rf", "mkt", "ls_net", "turnover", "trade_cost", "borrow_fee",
            "long_notional", "short_notional", "cash_interest", "financing_cost"]
    keys.extend((src+"_"+col, "fixed", "mih_12_15") for src in ("h8", "adoption") for col in cols)
    index = pd.MultiIndex.from_tuples(keys, names=["reference", "mode", "spec"])
    checks = align(checks, index, "checks")
    numeric(checks, ["n", "max_abs"], "checks")
    require(checks.n.eq(N).all() and checks.max_abs.between(0., TOL).all(), "原生账本对账不通过")
    report.update(checks_rows=len(checks), native_max_error=float(checks.max_abs.max()))


def ledger(df, report):
    """以每元期初权益复算 PB，按净现金敞口另算 V0，避免重复扣交易费或重复计息。"""
    long, short, future = df[NOTIONAL].to_numpy(float).T
    rf = df.rf.to_numpy(float)
    mix = df[MIX].to_numpy(float)
    bp = df.index.get_level_values("bp").to_numpy(float)
    require((df[NOTIONAL + FEES + MIX].to_numpy() >= 0).all(), "负名义、换手、费用或分档")
    require((df[["ls_net", "v0", "v10", "rf", "mkt"]].to_numpy() > -1).all(), "月末净值非正")
    require(df.margin_violation.isin([False, 0]).all(), "保证金违规或标识无效")
    require((df.lev > 0).all(), "核心杠杆非正")

    required = .15 * (long + short) + .10 * future
    cash_before_debt = 1 - long - .15 * short - .10 * future
    debt = np.maximum(-cash_before_debt, 0.)
    cash = np.maximum(cash_before_debt, 0.)
    require((required <= 1 + 1e-12).all() and (debt <= .85 * long + 1e-12).all(),
            "保证金或融资额度超限")
    borrow = .98 * short * (mix @ np.array([.005, .015, .035])) / 12
    penalty = .02 * short * .02 / 12
    roll = .002 * future / 12
    v0 = df.ls_net.to_numpy() + (1 - long + short) * rf - debt * .005 / 12 - borrow - penalty - roll
    expected = dict(
        trade_cost=2 * df.turnover.to_numpy() * bp / 10000,
        gross_exposure=long + short, net_exposure=long - short,
        free_cash=cash, borrowing=debt, margin_required=required, margin_actual=1 - cash,
        cash_interest=cash * rf, proceeds_interest=short * rf,
        short_margin_interest=.15 * short * rf, futures_margin_interest=.10 * future * rf,
        financing_cost=debt * (rf + .005 / 12), violation_spread_cost=0.,
        borrow_fee=borrow, unborrowable_cost=penalty, futures_basis_roll_cost=roll,
        resid_identity=0., resid_cash=0., resid_equity=0., resid_margin_req=1 - cash - required,
        v0=v0, v10=.9 * v0 + .1 * df.mkt.to_numpy(),
    )
    numeric(df, expected, "PB")
    errors = {col: compare(col, df[col], value, 1e-11) for col, value in expected.items()}
    errors["mix_sum"] = compare("借券分档合计", mix.sum(axis=1), 1.)
    first = df.index.get_level_values("month") == str(MONTHS[0])
    errors["opening"] = compare("首月空仓建仓", 2 * df.turnover[first], (long + short + future)[first])
    report.update(pb_max_errors=errors, max_pb_error=max(errors.values()), margin_violations=0)


def shared_books(df, report):
    """两档费用共用目标。只在首月假定空库存，此后按各路径上月的 LS 净值折算隔夜损益。"""
    same = NOTIONAL + MIX + ["core_gross", "lev", "borrow_fee"]
    report["bp_max_error"] = compare("两档费率的持仓", df.xs(20, level="bp")[same],
                                     df.xs(10, level="bp")[same])
    risk = [c for c in ("sigma", "beta", "wm", "wi", "wh", "cap_hit") if c in df]
    numeric(df, [c for c in risk if c != "cap_hit"], "核心风险")
    if "cap_hit" in risk:
        require(df.cap_hit.isin([0, 1]).all(), "无效的杠杆触顶标记")
    if "beta" in risk:
        compare("核心期货名义", df.futures_notional, df.core_weight * df.lev * df.beta.abs())
    if "sigma" in risk:
        require((df.sigma > 0).all(), "核心波动非正")
        raw = .12 / df.sigma
        compare("核心杠杆", df.lev, np.minimum(raw, 1.5))
        if "cap_hit" in risk:
            compare("杠杆触顶", df.cap_hit, raw > 1.5, 0.)
    if {"wm", "wi", "wh"} <= set(risk):
        w = df[["wm", "wi", "wh"]].to_numpy(float)
        require(((w >= 0) & (w <= .60 + 1e-12)).all(), "核心信号权重越界")
        compare("核心信号合计", w.sum(axis=1), 1.)
        compare("双信号价格权重", df.xs("ih", level="core_id").wm, 0.)

    # 同一 Core 在八条路径上的单位损益、期货名义和风险输入必须一致。
    per_core = df[["core_gross", "futures_notional"]].div(df.core_weight, axis=0)
    per_core = per_core.join(df[["lev", *risk]])
    canonical = per_core.groupby(level=["core_id", "month"], sort=False).transform("first")
    report["core_max_error"] = compare("同一核心的单位贡献", per_core, canonical)

    # 以两种 Core、IBES、两种 WQ、NEISS、IPCA 为七列。small 只提供波动，
    # 不得作为另一条持仓腿。用跨路径线性关系检查月账，不假设各腿换手可直接加总。
    a = df[WEIGHTS].to_numpy(float).reshape(len(PATHS), N, 5)
    core = np.array([p[0] == "core" for p in PATHS])[:, None]
    legacy = np.array([p[1] == "wq40Q" for p in PATHS])[:, None]
    c, i, q, n, p = np.moveaxis(a, 2, 0)
    alloc = np.stack([c * core, c * ~core, i, q * legacy, q * ~legacy, n, p], axis=2)
    ls = df.ls_net.to_numpy().reshape(len(PATHS), N)
    ex_core = (df.ls_net + df.trade_cost - df.core_gross).to_numpy().reshape(len(PATHS), N)
    net = df.net_exposure.to_numpy().reshape(len(PATHS), N)
    max_error = 0.
    for t, month in enumerate(MONTHS):
        current = alloc[:, t]
        design = current[:, 2:]
        if t:
            carry = alloc[:, t-1] / (1 + ls[:, t-1, None])
            design = np.column_stack((design, carry))
        for name, matrix, y in (("净敞口", current, net[:, t]), ("费前损益", design, ex_core[:, t])):
            fitted = matrix @ np.linalg.lstsq(matrix, y, rcond=None)[0]
            max_error = max(max_error, compare(f"{month} 共享持仓{name}", y, fitted))
    report["shared_book_max_error"] = max_error


def monthly(report):
    legs, base = history(report)
    decisions_and_checks(legs, report)
    index = pd.MultiIndex.from_product([CORES, POOLS, SOURCES, BPS, MONTHS.astype(str)],
                                       names=[*KEY, "month"])
    df = align(read(OUT / "monthly.csv"), index, "monthly")
    numeric(df, WEIGHTS + NOTIONAL + MIX + FEES + ["rf", "mkt", "ls_net", "v0", "v10",
                                                  "core_gross", "lev"], "monthly")
    tags = df[["mode", "spec"]]
    require(not tags.isna().any().any() and (tags.groupby(level=KEY).nunique() == 1).all().all(),
            "batch 路径标识缺失或组内变化")
    require(np.array_equal(df.formation_date, np.tile(base.formation_date, len(PATHS))),
            "形成日与下一实现月错位")
    for col in ("rf", "mkt"):
        compare(f"全路径 H8 {col}", df[col], np.tile(base[col], len(PATHS)), 1e-12)
    require((df[WEIGHTS].to_numpy() > 0).all(), "五腿预算必须为正")
    report["budget_sum_error"] = compare("五腿总预算", df[WEIGHTS].sum(axis=1), 1.)
    budgets = {key: budget(legs, *key) for key in product(CORES, POOLS, SOURCES)}
    weights = np.concatenate([budgets[key[:3]] for key in PATHS])
    report["weight_max_errors"] = {
        col: compare(col, df[col], weights[:, j], 1e-11) for j, col in enumerate(WEIGHTS)
    }
    report.update(monthly_rows=len(df), paths=len(PATHS), rebalances=len(range(WARMUP, len(legs), STEP)))
    ledger(df, report)
    shared_books(df, report)
    paths = {key: frame for key, frame in df.groupby(level=KEY, sort=False)}
    control = paths["core", "wq40Q", "small", 10]
    cols = ["v0", "ls_net", "rf", "mkt", "long_notional", "short_notional",
            "cash_interest", "financing_cost", *FEES]
    report["h8_max_errors"] = {col: compare(f"H8 {col}", control[col], base[col]) for col in cols}
    report["h8_max_error"] = max(report["h8_max_errors"].values())
    return paths


def sharpe(excess):
    sd = excess.std(axis=-1, ddof=1)
    require(np.isfinite(sd).all() and (sd > 0).all() and (np.ptp(excess, axis=-1) > 0).all(),
            "超额收益波动退化，夏普无定义")
    return np.sqrt(12.) * excess.mean(axis=-1) / sd


def cagr(r):
    return np.expm1(12 * np.log1p(r).mean(axis=-1))


def summaries(paths):
    rows = []
    for key, df in paths.items():
        for portfolio, period in product(PORTS, PERIODS):
            frame = df.iloc[PERIODS[period]]
            r = frame[portfolio].to_numpy(float)
            excess = r - frame.rf.to_numpy(float)
            nav = np.cumprod(np.r_[1., 1. + r])
            scale = .9 if portfolio == "v10" else 1.
            market = frame.mkt.to_numpy(float)
            active = r - market
            rows.append(dict(zip(KEY, key), portfolio=portfolio, period=period, n=len(r),
                             sharpe=sharpe(excess), cagr=cagr(r), vol=np.std(r, ddof=1) * np.sqrt(12.),
                             rf_cagr=cagr(frame.rf.to_numpy(float)), market_cagr=cagr(market),
                             ir=sharpe(active), te=active.std(ddof=1)*np.sqrt(12.),
                             mdd=np.min(nav / np.maximum.accumulate(nav) - 1.),
                             **{col: scale * frame[col].mean() for col in FEES}))
    return pd.DataFrame(rows).set_index([*KEY, "portfolio", "period"], verify_integrity=True)


def draws(block):
    """每个块长重新设种子。按行拼接环形月份，最后一块只保留所需月份。"""
    starts = np.random.default_rng(SEED).integers(0, N, (DRAWS, ceil(N / block)))
    return ((starts[:, :, None] + np.arange(block)) % N).reshape(DRAWS, -1)[:, :N]


def pairs(paths, report):
    rows = []
    deleted = []
    years = MONTHS.year.to_numpy()
    samples = {block: draws(block) for block in BLOCKS}
    keep = [years != year for year in np.unique(years)]
    for core, pool, bp, port in product(CORES, POOLS, BPS, PORTS):
        own = paths[core, pool, "ibes", bp]
        ref = paths[core, pool, "small", bp]
        a, b = own[port].to_numpy(float), ref[port].to_numpy(float)
        x, y = a - own.rf.to_numpy(float), b - ref.rf.to_numpy(float)
        ds = sharpe(x) - sharpe(y)
        dc = cagr(a) - cagr(b)
        loo = 0
        for year, mask in zip(np.unique(years), keep):
            ds_y = sharpe(x[mask]) - sharpe(y[mask])
            loo += int(ds_y > 1e-12)
            deleted.append(dict(leg="budget", mode=f"{core}_{pool}_{bp}", portfolio=port,
                                period="full", spec="ibes", ref="small", year=year, ds=ds_y,
                                dc=cagr(a[mask])-cagr(b[mask])))
        for block, idx in samples.items():
            boot_s = sharpe(x[idx]) - sharpe(y[idx])
            boot_c = cagr(a[idx]) - cagr(b[idx])
            sl, sh = np.percentile(boot_s, [2.5, 97.5], method="linear")
            cl, ch = np.percentile(boot_c, [2.5, 97.5], method="linear")
            rows.append(dict(core_id=core, pool=pool, bp=bp, portfolio=port, block=block,
                             ds=ds, ds_lo=sl, ds_hi=sh, dc=dc, dc_lo=cl, dc_hi=ch,
                             sh_win=np.mean(boot_s > 1e-12), loo_positive=int(loo)))
    keys = ["leg", "mode", "portfolio", "period", "spec", "ref", "year"]
    reconcile("leave_year", pd.DataFrame(deleted).set_index(keys, verify_integrity=True), report)
    return pd.DataFrame(rows).set_index(["core_id", "pool", "bp", "portfolio", "block"],
                                        verify_integrity=True)


def reconcile(name, expected, report):
    df = align(read(OUT / f"{name}.csv"), expected.index, name)
    if name == "pairs" and "period" in df:
        require(df.period.eq("full").all(), "配对区间只能使用全期")
    numeric(df, expected.columns, name)
    report[name + "_rows"] = len(df)
    report[name + "_max_errors"] = {
        col: compare(f"{name} {col}", df[col], expected[col],
                     0. if col in {"n", "loo_positive"} else TOL)
        for col in expected
    }


def main():
    target = OUT / "audit.json"
    # 重审失败时不能遗留上一次的通过标记。
    target.unlink(missing_ok=True)
    fingerprint = verify_manifest()
    report = dict(manifest_hash=fingerprint, seed=SEED, draws=DRAWS, blocks=BLOCKS,
                  audit_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    paths = monthly(report)
    reconcile("summary", summaries(paths), report)
    reconcile("pairs", pairs(paths, report), report)
    require(verify_manifest() == fingerprint, "审计过程中清单已改变")
    result = json.dumps({"status": "PASS", **report}, ensure_ascii=False, indent=2, allow_nan=False)
    target.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
