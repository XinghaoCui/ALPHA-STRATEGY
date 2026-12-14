"""从 out 的落盘表、训练锁和三张冻结月表独立复算。运行方式为 py -B audit_saved.py。

V0 是 PB 总资本净回报，ls_net 已扣交易费。换手为成交名义的二分之一。
V10 = 0.9 V0 + 0.1 市场总回报，单独核心仅核算 V0。
"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "out"
BASE = "mih_12_15"
SIGNALS = ("mih", "mi", "mh", "ih", "m", "i", "h")
SEED, DRAWS, TIE = 20261214, 5000, 1e-12
MODES = ("core", "fixed", "adaptive", "stress")
KEYS = ["mode", "portfolio", "period", "spec"]
RISK = "lev sigma beta cap_hit wm wi wh".split()
FEES = "turnover trade_cost borrow_fee".split()
CREDIT = "cash_interest proceeds_interest short_margin_interest futures_margin_interest".split()
DEBIT = "financing_cost violation_spread_cost unborrowable_cost futures_basis_roll_cost".split()
NOTIONAL = "long_notional short_notional futures_notional".split()
LEGS = {"weight_ibes": "small", "weight_wq40Q": "wq40Q", "weight_neissQ": "neissQ", "weight_ipca": "ipca"}
FIELDS = "v0 v10 rf mkt ls_net margin_violation core_weight".split() + NOTIONAL + FEES + CREDIT + DEBIT
MONTHS = pd.period_range("2005-01", "2025-11", freq="M").astype(str)
EVAL = {"full": slice(-130, None), "early": slice(-130, -70), "late": slice(-70, None)}
HISTORY = {"train": slice(0, 60), "validation": slice(60, 120)}  # 2015-01 只核账


def require(ok, message):
    if not ok:
        raise ValueError(message)


def compare(label, actual, expected, tol=1e-10):
    a, b = np.broadcast_arrays(np.asarray(actual, float), np.asarray(expected, float))
    error = np.abs(a - b)
    if not np.isfinite(error).all() or error.max() > tol:
        pos = np.unravel_index(error.argmax(), error.shape)
        key = actual.index[pos[0]] if isinstance(actual, pd.Series) else tuple(map(int, pos))
        raise ValueError(f"{label} {key} 落盘 {a[pos]}，复算 {b[pos]}")
    return float(error.max())


def read(name, keys):
    with (OUT / f"{name}.csv").open(encoding="utf-8-sig", newline="") as f:
        header = next(csv.reader(f))
        require(len(header) == len(set(header)), f"{name} 列名重复")
        f.seek(0)
        df = pd.read_csv(f, float_precision="round_trip", low_memory=False,
                         keep_default_na=False, na_values=["", "NaN", "nan"])
    require(len(df) and isinstance(df.index, pd.RangeIndex) and not df[keys].isna().any().any(),
            f"{name} 空表、错列或空键")
    return df.set_index(keys, verify_integrity=True)


def align(frame, expected, label):
    missing = expected.difference(frame.index, sort=False)
    extra = frame.index.difference(expected, sort=False)
    require(not len(missing) and not len(extra),
            f"{label} 缺少 {list(missing[:3])}，多出 {list(extra[:3])}")
    return frame.reindex(expected)


def registry():
    reg = read("registry", ["spec"])
    grid = reg[reg.family == "grid"]
    risks = [(t, c) for t in (.08, .10, .12, .15) for c in (1., 1.5, 2., 0.)] + [(0., 0.)]
    require(list(zip(grid.signals, grid.target, grid.cap)) ==
            [(s, t, c) for s in SIGNALS for t, c in risks], "119 格登记或顺序错误")
    identifiers = [f"{s}_{round(t*100)}_{round(c*10)}" if t else f"{s}_flat"
                   for s in SIGNALS for t, c in risks]
    require(grid.index.tolist() == identifiers, "标准格规格名与参数不符")
    other = {f"{s}_common": (s, .12, 1.5, "common") for s in SIGNALS}
    for suffix in ("equal", "iv60", "vol63", "vol252", "nohedge"):
        other["mih_" + suffix] = ("mih", .12, 1.5, "extra")
    other["mih_plain"] = ("mih", 0., 0., "extra")
    other["cash"] = ("none", 0., 0., "cash")
    rest = reg.loc[reg.family != "grid", ["signals", "target", "cap", "family"]]
    require(dict(zip(rest.index, rest.itertuples(index=False, name=None))) == other,
            "共同覆盖、附加或现金规格错误")
    if "hedge" in reg:
        compare("登记对冲", reg.hedge, ~reg.index.isin(["cash", "mih_plain", "mih_nohedge"]), 0.)
    if "vol_days" in reg:
        days = {"mih_vol63": 63, "mih_vol252": 252}
        compare("波动窗口", reg.vol_days, [days.get(k, 126) for k in reg.index], 0.)
    if "signal_weight" in reg:
        methods = {"mih_equal": "equal", "mih_iv60": "iv60"}
        require(reg.signal_weight.tolist() == [methods.get(k, "iv36") for k in reg.index], "信号加权方式错误")
    return reg


def sharpe(excess):
    sd = excess.std(axis=-1, ddof=1)
    require((sd > 0).all(), "超额收益方差退化")
    return np.sqrt(12.) * excess.mean(axis=-1) / sd


def block_counts(n):
    """先按顺序拼接并截断，再计频。夏普和复利只依赖各月出现次数。"""
    starts = np.random.default_rng(SEED).integers(0, n, size=(DRAWS, (n + 11) // 12))
    idx = (starts[:, :, None] + np.arange(12)).reshape(DRAWS, -1)[:, :n] % n
    bins = idx + n * np.arange(DRAWS)[:, None]
    return np.bincount(bins.ravel(), minlength=DRAWS * n).reshape(DRAWS, n).astype(float)


def boot_sharpe(counts, excess):
    n = counts.shape[1]
    sums = counts @ excess.T
    ss = counts @ np.square(excess).T - sums**2 / n
    require((ss > 0).all(), "抽样方差退化")
    return np.sqrt(12 * (n - 1)) * sums / (n * np.sqrt(ss))


def select_train(grid, net, rf):
    """输入只含 2005-01 至 2009-12 的标准格，按登记顺序排列。"""
    require(net.shape == rf.shape == (119, 60), "选参样本错误")
    excess = net - rf
    ref = grid.index.get_loc(BASE)
    scores = sharpe(excess)
    delta = scores - scores[ref]
    years = np.arange(60) // 12
    loo = np.stack([sharpe(excess[:, years != y]) for y in range(5)])
    floor = (loo - loo[:, [ref]]).min(axis=0)
    signal = ((grid.target == .12) & (grid.cap == 1.5)).to_numpy()
    risk = (grid.signals == "mih").to_numpy()
    single = signal ^ risk
    require((signal.sum(), risk.sum(), single.sum()) == (7, 17, 22), "单项变更集合错误")
    sampled = boot_sharpe(block_counts(60), excess[np.r_[ref, np.flatnonzero(single)]])
    errors = sampled[:, 1:] - sampled[:, :1] - delta[single]
    critical = float(np.quantile(errors.max(axis=1), .95, method="linear"))
    admissible = single & (floor > TIE) & (delta > max(critical, 0.) + TIE)
    admissible[ref] = True

    def pick(mask):
        tied = np.flatnonzero(mask & (scores[mask].max() - scores <= TIE))
        return BASE if ref in tied else str(grid.index[tied[0]])

    choices = dict(primary=pick(admissible), signal=pick(signal), risk=pick(risk),
                   joint=pick(np.ones(len(grid), bool)))
    stats = pd.DataFrame(dict(train_sharpe=scores, delta=delta, loo_floor=floor,
                              one_axis=single, simultaneous_critical=critical,
                              admissible=admissible), index=grid.index)
    return choices, stats


def unique_object(items):
    obj = dict(items)
    require(len(obj) == len(items), "lock.json 存在重复键")
    return obj


def verify_lock(reg, core, dates):
    grid = reg[reg.family == "grid"]
    idx = reg.index.get_indexer(grid.index)
    net, rf = (core[k][idx, HISTORY["train"]] for k in ("v0", "rf"))
    choices, stats = select_train(grid, net, rf)
    selected = read("selection", ["channel"]).chosen.to_dict()
    raw = (OUT / "lock.json").read_bytes()
    lock = json.loads(raw, object_pairs_hook=unique_object)
    require(lock["through"] == "2009-12", "锁定截止月错误")
    with (OUT.parent / "PREREG.md").open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == lock["protocol"], "协议散列改变")
    require(selected == choices == lock["choices"],
            f"选参不符，复算 {choices}，选择表 {selected}，训练锁 {lock['choices']}")

    # 只接受固定文件名，锁内路径不能改变审计范围。
    names = ("training.csv", "training_grid.csv", "registry.csv", "selection.csv")
    hashes = lock.get("sha256", {})
    require(set(hashes) == set(names), "训练锁需要四份散列")
    if hashes:
        require(set(hashes) == set(names), "训练锁散列清单错误")
        for name in names:
            with (OUT / name).open("rb") as f:
                require(hashlib.file_digest(f, "sha256").hexdigest() == hashes[name],
                        f"{name} 与训练锁散列不符")
        keys = ["mode", "spec", "month"]
        expected = pd.MultiIndex.from_product([["core"], grid.index, MONTHS[:60]], names=keys)
        train = align(read("training", keys), expected, "training")
        require({"v0", "rf"} <= set(train), "训练表缺少 V0 或 RF")
        if "formation_date" in train:
            require(np.array_equal(train.formation_date, np.tile(dates[:60], len(grid))), "训练形成日错位")
        for k in sorted(set(core).intersection(train)):
            compare(f"训练回放 {k}", train[k], core[k][idx, :60].ravel(), 1e-11)
        saved = align(read("training_grid", ["spec"]), grid.index, "training_grid")
        for col in grid.columns.intersection(saved.columns):
            require(saved[col].equals(grid[col]), f"训练登记 {col} 错误")
        for col in stats:
            compare(f"training_grid {col}", saved[col], stats[col])
    return dict(choices=choices, through=lock["through"], lock_sha256=hashlib.sha256(raw).hexdigest(),
                locked_csv_count=len(hashes), simultaneous_critical=float(stats.simultaneous_critical.iloc[0]),
                primary_passed=list(stats.index[stats.one_axis & stats.admissible]))


def frozen():
    root = OUT.parents[1]
    joint = root / "window_layer_20261204"
    risk = pd.read_csv(joint / "window_layer_core_risk.csv", float_precision="round_trip")
    risk = risk[(risk.inner_window == 36) &
                risk.formation_date.str[:7].between("2004-12", "2025-10")].sort_values("formation_date")
    dates = pd.DatetimeIndex(risk.formation_date)
    require((dates.to_period("M") + 1).astype(str).equals(MONTHS), "冻结核心形成日历错误")
    risk = risk.set_index("formation_date", verify_integrity=True).rename(columns={"leverage": "lev"})
    w = pd.read_csv(joint / "window_layer_outer_weights.csv", float_precision="round_trip")
    w = w[w.spec_id == "inner36_outer36_reest6"].set_index("formation_date", verify_integrity=True)
    w = align(w.loc[w.index.isin(risk.index[-130:])], risk.index[-130:], "冻结预算")
    base = pd.read_csv(root / "ibes6_baseline_20261209/adoption_monthly_ibes6.csv",
                       float_precision="round_trip").set_index("formation_date", verify_integrity=True)
    base = align(base, w.index, "H8").rename(columns={"net": "v0"})
    require(base.variant.eq("replace_small_ibes6").all() and
            np.array_equal(base.realized_month.str[:7], MONTHS[-130:]), "H8 版本或实现月错位")
    return risk, w, base


def ledger(mode, a):
    """P03 每元权益月初名义。以净现金基数独立核算 RF，避免利息或费用重复。"""
    long, short, future = (a[k] for k in NOTIONAL)
    rf, fee = a["rf"], a["borrow_fee"]
    require(all((a[k] >= 0).all() for k in NOTIONAL + FEES), f"{mode} 负名义、换手或费用")
    require(all((a[k] > -1).all() for k in ("v0", "v10", "ls_net", "rf", "mkt")), f"{mode} 破产")
    margin = .15 * (long + short) + .10 * future
    require((margin <= 1 + 1e-12).all() and not a["margin_violation"].any(), f"{mode} 保证金违规")
    free = 1 - long - .15 * short - .1 * future
    cash, debt = np.maximum(free, 0), np.maximum(-free, 0)
    expected = dict(trade_cost=(.004 if mode == "stress" else .002) * a["turnover"],
                    cash_interest=cash * rf, proceeds_interest=short * rf,
                    short_margin_interest=.15 * short * rf, futures_margin_interest=.1 * future * rf,
                    financing_cost=debt * (rf + .005 / 12), violation_spread_cost=0.,
                    unborrowable_cost=.02 * short * .02 / 12, futures_basis_roll_cost=.002 * future / 12,
                    free_cash=cash, borrowing=debt, margin_required=margin, margin_actual=1 - cash,
                    gross_exposure=long + short, net_exposure=long - short)
    if any(k.startswith("mix_") for k in a):
        mix = np.stack([a["mix_" + k] for k in ("large", "mid", "small")])
        require((mix >= 0).all(), f"{mode} 负借券分档权重")
        compare(f"{mode} 借券分档合计", mix.sum(axis=0), 1.)
        expected["borrow_fee"] = .98 * short * (.005*mix[0] + .015*mix[1] + .035*mix[2]) / 12
    else:
        require(((fee >= .98*short*.005/12 - TIE) & (fee <= .98*short*.035/12 + TIE)).all(),
                f"{mode} 借券费越界")
    for k in expected.keys() & a.keys():
        compare(f"{mode} {k}", a[k], expected[k], 1e-11)
    compare(f"{mode} 首月建仓", 2 * a["turnover"][:, 0], (long + short + future)[:, 0])
    net = (a["ls_net"] + (1 - long + short) * rf - debt * .005 / 12 - fee
           - expected["unborrowable_cost"] - expected["futures_basis_roll_cost"])
    compare(f"{mode} V10", a["v10"], net if mode == "core" else .9*net + .1*a["mkt"])
    return compare(f"{mode} V0", a["v0"], net, 1e-11)


def risk_checks(mode, reg, a):
    active = reg.index != "cash"
    if not active.all():
        for k in ["core_weight", "futures_notional", *RISK, "core_gross"]:
            if k in a:
                compare(f"{mode} cash {k}", a[k][~active], 0.)
    sigma = a["sigma"][active]
    require((sigma > 0).all(), f"{mode} 无效波动估计")
    target, cap = (reg.loc[active, k].to_numpy()[:, None] for k in ("target", "cap"))
    raw = np.where(target > 0, target / sigma, 1.)
    hit = (cap > 0) & (raw > cap)
    compare(f"{mode} lev", a["lev"][active], np.where(hit, cap, raw))
    compare(f"{mode} cap_hit", a["cap_hit"][active], hit, 0.)
    compare(f"{mode} 去对冲", a["beta"][reg.index.isin(["mih_plain", "mih_nohedge"])], 0.)
    compare(f"{mode} 期货名义", a["futures_notional"], a["core_weight"] * a["lev"] * abs(a["beta"]))
    weights = np.stack([a[k] for k in ("wm", "wi", "wh")], axis=1)
    used = np.array([[s in sig for s in "mih"] for sig in reg.signals])
    limits = used * np.where(used.sum(axis=1, keepdims=True) > 1, .6, 1.)
    require(((weights >= 0) & (weights <= limits[:, :, None] + TIE)).all(), f"{mode} 信号权重越界")
    compare(f"{mode} 信号权重合计", weights.sum(axis=1), active[:, None])
    compare(f"{mode} 等权", weights[reg.index.get_loc("mih_equal")], 1/3)
    if mode == "core":
        for k in ("sigma", "beta", "wm", "wi", "wh"):
            by_signal = a[k][(reg.family == "grid").to_numpy()].reshape(7, 17, -1)
            compare(f"同信号不同缩放 {k}", by_signal, by_signal[:, :1])


def monthly(reg, report):
    ref, budgets, base = frozen()
    rows = read("monthly", ["mode", "spec", "month"])
    require(set(rows.index.get_level_values("mode")) == set(MODES), "月表模式错误")
    report["monthly_rows"] = len(rows)
    active = reg.drop(index="cash")
    panels = {}
    extras = ("free_cash borrowing margin_required margin_actual gross_exposure net_exposure "
              "mix_large mix_mid mix_small core_gross").split()
    fields = FIELDS + RISK + [k for k in extras if k in rows]
    if LEGS.keys() & set(rows):
        fields.extend(LEGS)
    for mode in MODES:
        specs = reg if mode in ("fixed", "stress") else active
        n = 251 if mode == "core" else 130
        keys = pd.MultiIndex.from_product([specs.index, MONTHS[-n:]], names=["spec", "month"])
        frame = align(rows.loc[mode], keys, mode)
        require(np.array_equal(frame.formation_date, np.tile(ref.index[-n:], len(specs))),
                f"{mode} 形成日与实现月错位")
        for flag in ("margin_violation", "cap_hit"):
            if frame[flag].dtype.kind in "OUS":
                frame[flag] = frame[flag].map(lambda x: {"True": 1, "False": 0}.get(x, x))
        a = {k: frame[k].to_numpy(float).reshape(len(specs), n) for k in fields}
        panels[mode] = a
        for k in fields:
            require(np.isfinite(a[k]).all(), f"{mode} {k} 非有限值")
        report[mode + "_max_pb_error"] = ledger(mode, a)
        risk_checks(mode, specs, a)
        b = specs.index.get_loc(BASE)
        for k in ("rf", "mkt"):
            compare(f"{mode} {k}", a[k], a[k][b])
            compare(f"{mode} 冻结 {k}", a[k][b, -130:], base[k])
        if mode == "core":
            compare("单独核心预算", a["core_weight"], .5)
            for k in LEGS.keys() & a.keys():
                compare(k, a[k], 0.)
            for k in ("sigma", "lev", "beta"):
                compare(f"冻结核心 {k}", a[k][b], ref[k])
            report.update(verify_lock(active, a, ref.index))
            continue
        live = specs.index != "cash"
        for k in RISK:
            compare(f"{mode} 核心路径 {k}", a[k][live], panels["core"][k][:, -130:])
        if mode != "stress":
            cols = ["v0", "ls_net", "long_notional", "short_notional", "cash_interest", "financing_cost", *FEES]
            report[mode + "_max_h8_error"] = max(compare(f"{mode} H8 {k}", a[k][b], base[k]) for k in cols)
        core, w = panels["core"], a["core_weight"]
        if "core_gross" in a:
            compare(f"{mode} 核心损益", a["core_gross"][live], 2*w[live]*core["core_gross"][:, -n:])
        if mode == "adaptive":
            require(((w > 0) & (w < 1)).all(), "自适应预算越界")
            compare("自适应基准预算", w[b], budgets.core)
            compare("半年更新", w, w[:, (np.arange(n)//6)*6])
            # 其余四腿的逆波动比值保持冻结，小盘预算转给 IBES。
            scale = (1 - w) / (1 - budgets.core.to_numpy())
        else:
            scale = 1.
            compare(f"{mode} 冻结预算", w[live], budgets.core)
            net = a["long_notional"] - a["short_notional"]
            core_net = core["long_notional"] - core["short_notional"]
            compare(f"{mode} 留现金净敞口", net[live] - net[~live], 2*w[live]*core_net[:, -n:])
        for k in LEGS.keys() & a.keys():
            compare(f"{mode} {k}", a[k], scale * budgets[LEGS[k]].to_numpy())
    for k in NOTIONAL + CREDIT + DEBIT + ["borrow_fee"]:
        compare(f"加费前后 {k}", panels["stress"][k], panels["fixed"][k])
    return panels


def cagr(r):
    return np.expm1(12 * np.log1p(r).mean(axis=1))


def metrics(a, portfolio, window):
    r = a[portfolio.lower()][:, window]
    rf, market = a["rf"][:, window], a["mkt"][:, window]
    e, x = r - rf, market - rf
    x = x - x.mean(axis=1, keepdims=True)
    nav = np.cumprod(1 + r, axis=1)
    peak = np.maximum.accumulate(np.maximum(1., nav), axis=1)
    tail = r <= np.quantile(r, .05, axis=1, keepdims=True)
    g = cagr(r)
    stats = dict(n=r.shape[1], sharpe=sharpe(e), cagr=g, vol=r.std(axis=1, ddof=1)*np.sqrt(12),
                 mdd=(nav / peak - 1).min(axis=1), cvar05=r.mean(axis=1, where=tail),
                 excess_ann=12*e.mean(axis=1), geo_rf=g-cagr(rf), geo_market=g-cagr(market),
                 beta=(e*x).sum(axis=1)/(x*x).sum(axis=1))
    scale = .9 if portfolio == "V10" else 1.
    stats.update({k: scale*a[k][:, window].mean(axis=1) for k in FEES + CREDIT + DEBIT})
    return stats


def paired(r, rf, ref, counts, adjust):
    e = r - rf
    s, g = sharpe(e), cagr(r)
    ds, dc = s - s[ref], g - g[ref]
    bs = boot_sharpe(counts, e)
    bg = np.expm1((12 / r.shape[1]) * (counts @ np.log1p(r).T))
    bs = bs - bs[:, [ref]]
    bg = bg - bg[:, [ref]]
    sl, sh = np.quantile(bs, [.025, .975], axis=0)
    cl, ch = np.quantile(bg, [.025, .975], axis=0)
    # Independently count the strict interior; both boundary ties are in the tails.
    interior = (abs(bs - ds) + TIE < abs(ds)).sum(axis=0)
    p = 1. - interior / (DRAWS + 1)
    p[abs(ds) < TIE] = 1.
    holm = np.full(len(ds), np.nan)
    if adjust:
        keep = np.flatnonzero(np.arange(len(ds)) != ref)
        order = keep[np.argsort(p[keep])]
        holm[order] = np.minimum(1., np.maximum.accumulate(p[order] * np.arange(len(order), 0, -1)))
    return dict(ds=ds, ds_lo=sl, ds_hi=sh, dc=dc, dc_lo=cl, dc_hi=ch, p=p, holm=holm)


def tables(reg, panels, report):
    summary, pairs = [], []
    counts = block_counts(130)
    for mode, a in panels.items():
        names = reg.index if mode in ("fixed", "stress") else reg.index.drop("cash")
        windows = EVAL | HISTORY if mode == "core" else EVAL
        for portfolio in (["V0"] if mode == "core" else ["V0", "V10"]):
            for period, window in windows.items():
                idx = pd.MultiIndex.from_product([[mode], [portfolio], [period], names], names=KEYS)
                summary.append(pd.DataFrame(metrics(a, portfolio, window), index=idx))
                if period == "full":
                    vals = paired(a[portfolio.lower()][:, window], a["rf"][:, window],
                                  names.get_loc(BASE), counts, mode == "fixed" and portfolio == "V10")
                    pairs.append(pd.DataFrame(vals, index=idx).loc[names != BASE])

    for name, parts in (("summary", summary), ("pairs", pairs)):
        expected = pd.concat(parts)
        saved = align(read(name, KEYS), expected.index, name)
        errors = {}
        for k in expected:
            if k in CREDIT + DEBIT and k not in saved:
                continue
            valid = expected[k].notna() if k == "holm" else np.ones(len(expected), bool)
            if k == "holm":
                require(valid.sum() == 132 and saved[k].notna().equals(valid), "Holm 校正范围错误")
            errors[k] = compare(f"{name} {k}", saved.loc[valid, k], expected.loc[valid, k])
        report[name + "_rows"] = len(expected)
        report[name + "_max_errors"] = errors


def run():
    report = dict(status="FAIL", seed=SEED, draws=DRAWS, block_months=12)
    try:
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            reg = registry()
            panels = monthly(reg, report)
            tables(reg, panels, report)
        report["status"] = "PASS"
    except Exception as exc:
        report["error"] = f"{type(exc).__name__} {exc}"
    result = json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False)
    (OUT / "audit.json").write_text(result + "\n", encoding="utf-8")
    print(result)
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(run())
