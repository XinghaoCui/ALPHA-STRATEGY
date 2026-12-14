"""独立审计落盘月账。仅依赖两轮月表、训练锁、统计表及冻结的窗口实验月表。"""
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "out"
OLD = OUT.parents[1] / "core_ablation_20261214" / "out"
WINDOW = OUT.parents[1] / "window_layer_20261204"
SEED, DRAWS, EPS = 20261214, 5000, 1e-12
PREFIX = ("mih", "ih")
BASE = "12_15"
HEDGES = [BASE, "nohedge", "half", "b12", "b24", "hold", "blend"]
GRID = {f"{t}_{c}": (t/100, c/10) for t in (8, 10, 12, 15) for c in (10, 15, 20, 0)}
GRID["flat"] = (0., 0.)
SUFFIX = HEDGES + [s for s in GRID if s != BASE] + ["industry","size"]
SPECS = [f"{p}_{s}" for p in PREFIX for s in SUFFIX]
REF = np.repeat([0, len(SUFFIX)], len(SUFFIX))
MODES = ("core", "fixed", "stress", "adaptive")
MONTHS = pd.period_range("2005-01", "2025-11", freq="M").astype(str)
WINDOWS = dict(full=slice(-130, None), early=slice(-130, -70), late=slice(-70, None))
HISTORY = dict(train=slice(0, 60), validation=slice(60, 120))
KEYS = ["mode", "spec", "month"]
STATS = ["mode", "spec", "portfolio", "period"]
RISK = "lev sigma beta cap_hit wm wi wh".split()
LEGS = dict(weight_ibes="small", weight_wq40Q="wq40Q", weight_neissQ="neissQ", weight_ipca="ipca")
MIX = "mix_large mix_mid mix_small".split()
SIZE = "long_notional short_notional futures_notional".split()
FLOWS = ("turnover trade_cost borrow_fee financing_cost cash_interest proceeds_interest "
         "short_margin_interest futures_margin_interest violation_spread_cost "
         "unborrowable_cost futures_basis_roll_cost ls_net").split() + SIZE


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def same(label, actual, expected, tol=1e-10):
    a, b = np.broadcast_arrays(np.asarray(actual, float), np.asarray(expected, float))
    error = abs(a - b)
    if not np.isfinite(error).all() or error.max() > tol:
        i = np.unravel_index(error.argmax(), error.shape)
        key = actual.index[i[0]] if isinstance(actual, pd.Series) else tuple(map(int, i))
        raise ValueError(f"{label} {key} 落盘 {a[i]}，复算 {b[i]}")
    return float(error.max())


def read(name, keys, root=OUT, raw=None):
    src = io.BytesIO(raw) if raw is not None else root / (name + ".csv")
    with (io.TextIOWrapper(src, encoding="utf-8-sig", newline="") if raw is not None
          else src.open(encoding="utf-8-sig", newline="")) as f:
        header = next(csv.reader(f))
        check(all(header) and len(set(header)) == len(header), f"{name} 空列名或重复列")
        f.seek(0)
        df = pd.read_csv(f, float_precision="round_trip", low_memory=False,
                         keep_default_na=False, na_values=[""])
    check(isinstance(df.index, pd.RangeIndex) and not df[keys].isna().any().any(), f"{name} 错列或空键")
    if name in ("monthly", "training"):
        for flag in ("margin_violation", "cap_hit"):
            if df[flag].dtype.kind in "OUS":
                df[flag] = df[flag].map(lambda v: {"True": 1., "False": 0.}.get(v, v)).astype(float)
    indexed = df.set_index(keys)
    check(indexed.index.is_unique, name + " 重复键")
    return indexed


def align(df, wanted, label):
    missing = wanted.difference(df.index, sort=False)
    extra = df.index.difference(wanted, sort=False)
    check(not len(missing) and not len(extra), f"{label} 缺 {list(missing[:3])} 多 {list(extra[:3])}")
    return df.reindex(wanted)


def keys(mode, specs=SPECS, months=None):
    if months is None:
        months = MONTHS if mode == "core" else MONTHS[-130:]
    return pd.MultiIndex.from_product([[mode], specs, months], names=KEYS)


def sharpe(e):
    sd = e.std(axis=-1, ddof=1)
    check((sd > 0).all(), "夏普分母无效")
    return np.sqrt(12) * e.mean(axis=-1) / sd


def unique(items):
    check(len(dict(items)) == len(items), "训练锁重复键")
    return dict(items)


def training(monthly, report):
    lock = json.loads((OUT / "lock.json").read_bytes(), object_pairs_hook=unique)
    raw = (OUT / "training.csv").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    check(lock["through"] == "2009-12" and digest == lock["training_sha256"], "训练截止月或散列错误")
    check(lock["protocol"]==hashlib.sha256((OUT.parent/"PREREG.md").read_bytes()).hexdigest(),"方案变动")
    manifest=json.loads((OUT/"manifest.json").read_bytes())
    check(manifest["lock_sha256"]==hashlib.sha256((OUT/"lock.json").read_bytes()).hexdigest(),"训练锁变动")
    files={"summary.csv","pairs.csv","monthly.csv","training.csv","beta_trace.csv",
           "yearly.csv","attribution.csv","reconciliation.csv","balance.csv"}
    check(set(manifest["outputs"])==files,"月表清单不全")
    for file in files:
        check(hashlib.sha256((OUT/file).read_bytes()).hexdigest()==manifest["outputs"][file],file)
    names = [f"{p}_{s}" for p in PREFIX for s in HEDGES]
    ix = keys("core", names, MONTHS[:60])
    train = align(read("training", KEYS, raw=raw), ix, "训练域")
    check(set(train) == set(monthly), "训练列不一致")
    replay = monthly.loc[ix]
    check(train.formation_date.equals(replay.formation_date), "训练形成日错位")
    err = max(same("训练回放 " + k, train[k], replay[k], 1e-11) for k in train if k != "formation_date")
    scores = sharpe((train.v0 - train.rf).to_numpy().reshape(2, 7, 60))
    choices = {p: f"{p}_{HEDGES[np.argmax(s >= s.max() - EPS)]}" for p, s in zip(PREFIX, scores)}
    check(lock["choices"] == choices, f"七路按登记顺序复选为 {choices}，与训练锁不符")
    report.update(through=lock["through"], choices=choices, training_sha256=digest,
                  training_rows=len(train), training_max_error=err)


def ledger(mode, a):
    long, short, fut = (a[k] for k in SIZE)
    rf, ls = a["rf"], a["ls_net"]
    check(all((a[k] >= 0).all() for k in SIZE + MIX + ["turnover"]), f"{mode} 负名义、换手或借券比例")
    check(all((a[k] > -1).all() for k in ("v0", "v10", "ls_net", "mkt", "rf")), f"{mode} 净值耗尽")
    same(mode + " 借券分档", sum(a[k] for k in MIX), 1.)
    rate = sum(a[k]*v for k, v in zip(MIX, (.005, .015, .035)))
    free = 1 - long - .15*short - .1*fut
    cash, debt = np.maximum(free, 0.), np.maximum(-free, 0.)
    margin = .15*(long + short) + .1*fut
    check((margin <= 1 + EPS).all() and not a["margin_violation"].any(), f"{mode} 保证金违规")
    calc = dict(gross_exposure=long+short, net_exposure=long-short, borrowing=debt, free_cash=cash,
                margin_required=margin, margin_actual=1-cash, resid_margin_req=1-cash-margin,
                resid_identity=0., resid_equity=0., resid_cash=0., cash_interest=cash*rf,
                proceeds_interest=short*rf, short_margin_interest=.15*short*rf,
                futures_margin_interest=.1*fut*rf, financing_cost=debt*(rf+.005/12),
                violation_spread_cost=0., borrow_fee=.98*short*rate/12, unborrowable_cost=.02*.02*short/12,
                futures_basis_roll_cost=.002*fut/12, trade_cost=(.004 if mode == "stress" else .002)*a["turnover"])
    # ls_net 已扣交易费。各现金池和融资的 RF 合并后，利差只计入一次。
    net = (ls + (1-long+short)*rf - debt*.005/12 - calc["borrow_fee"]
           - calc["unborrowable_cost"] - calc["futures_basis_roll_cost"])
    calc.update(v0=net, v10=net if mode == "core" else .9*net + .1*a["mkt"])
    same(mode + " 建仓", 2*a["turnover"][:, 0], (long+short+fut)[:, 0])
    return max(same(f"{mode} {k}", a[k], v, 1e-11) for k, v in calc.items())


def frozen(name, key, value):
    frame = pd.read_csv(WINDOW / f"window_layer_{name}.csv", float_precision="round_trip")
    result = frame.loc[frame[key] == value].set_index("formation_date").sort_index()
    check(result.index.is_unique, name + " 重复日期")
    return result


def hedge(core, dates, risk, report):
    """从未对冲新仓与旧仓等待损益分别复核期货方向。月账无法重算 hold 的逐股回归。"""
    clock = risk.loc[dates]
    through = (clock.market_full - clock.market_carry).to_numpy()
    carry = clock.market_carry.to_numpy()[:-1]
    b, scale = core["beta"], core["lev"] * .5
    stock = core["core_gross"] / scale
    wait = core["ls_net"] + core["trade_cost"] - core["core_gross"]
    same("核心起点无旧仓", wait[:, 0], 0.)
    # 还原每单位核心在下一交易日的等待损益，去掉上一月组合净值漂移。
    boundary = wait[:, 1:] * (1 + core["ls_net"][:, :-1]) / scale[:, :-1]
    same_stocks = np.arange(len(SPECS))-REF < 23
    same("期货方向及新仓损益", stock[same_stocks], (stock[REF+1] - b*through)[same_stocks])
    same("期货跨月等待损益", boundary[same_stocks], (boundary[REF+1] - b[:, :-1]*carry)[same_stocks])
    same("零对冲", b[1::25], 0.)
    same("半对冲", b[2::25], b[::25]/2)
    same("混合对冲", b[6::25], (b[::25]+b[5::25])/2)
    same("风险格对冲", b.reshape(2, 25, -1)[:, 7:23], b[::25, None, :])
    # mih 有冻结的完整预热史。ih 从无对冲月账还原未缩放、未扣费自然月损益，
    # 首月缺上期旧仓，留出 12 月消除初值影响，再用完整的滞后窗口。
    ih = SPECS.index("ih_nohedge")
    raw = stock[ih].copy()
    for j, x in enumerate(boundary[ih], 1):
        raw[j] += x / (1 + raw[j-1])
    hist = risk.loc[:dates[-1]]
    for i, y, market, skip in ((0, hist.raw_core_gross, hist.beta_market, 0),
                               (25, pd.Series(raw, index=clock.index), clock.beta_market, 12)):
        for pos, n in ((3, 12), (4, 24), (0, 36)):
            beta = (y.rolling(n).cov(market) / market.rolling(n).var()).shift(1).loc[clock.index]
            start = skip+n if skip else 0
            same(SPECS[i+pos] + " 滞后贝塔", b[i+pos, start:], beta.iloc[start:], 1e-9)
    # 加入预热期逐月毛收益，独立用带截距最小二乘核对早期窗口和后续所有月。
    trace = read("beta_trace", ["signals","formation_date"])
    for prefix, i in (("mih",0),("ih",25)):
        frame = trace.loc[prefix].sort_index()
        coverage=frame.loc[dates,["long_coverage","short_coverage"]].to_numpy()
        check(((coverage>0)&(coverage<=1+EPS)).all(), "贝塔覆盖率")
        same(prefix+" 市场因子", frame.loc[dates].mktrf, clock.beta_market)
        same(prefix+" 持仓方向", frame.loc[dates].long_beta-frame.loc[dates].short_beta, b[i+5])
        for j, date in enumerate(dates):
            end = frame.index.get_loc(date)
            for pos, n in ((0,36),(3,12),(4,24)):
                prior = frame.iloc[end-n:end]
                check(len(prior)==n, "预热历史不足")
                result = np.linalg.lstsq(np.column_stack([np.ones(n),prior.mktrf]),prior.raw_gross,rcond=None)[0]
                same(prefix+" 逐月贝塔 "+date, [b[i+pos,j]], [result[1]], 1e-9)
    report["beta_replay_start"] = {"mih": MONTHS[0], "ih": MONTHS[0]}


def combined(panels):
    """扣除带方向的核心损益后，四条共同腿只剩当期和上期两组预算系数。"""
    c = panels["core"]
    waiting = (c["ls_net"] + c["trade_cost"] - c["core_gross"])[:, -129:]
    waiting *= 1 + c["ls_net"][:, -130:-1]
    rows = []
    for mode in MODES[1:]:
        a = panels[mode]
        w, ls = a["core_weight"], a["ls_net"]
        other = ls + a["trade_cost"] - a["core_gross"]
        other[:, 1:] -= 2*w[:, :-1]*waiting/(1+ls[:, :-1])
        prev = np.zeros_like(w)
        prev[:, 1:] = (1-w[:, :-1])/(1+ls[:, :-1])
        rows.append(np.stack([1-w, prev, other], axis=-1))
    # 各模式共享其余四腿的相对权重。只用旧风险格确定两段损益，再核所有对冲。
    data = np.concatenate(rows)
    old = np.tile([s.split("_", 1)[1] in GRID for s in SPECS], len(rows))
    for month, block in zip(MONTHS[-130:], data.transpose(1, 0, 2)):
        x, y = block[:, :2], block[:, 2]
        coeff = np.linalg.lstsq(x[old], y[old], rcond=None)[0]
        same("组合跨月损益 " + month, y, x @ coeff)


def monthly(report):
    old = read("monthly", KEYS, OLD)
    df = align(read("monthly", KEYS), keys("core").append([keys(m) for m in MODES[1:]]), "月账")
    check(set(df) == set(old) and not df.isna().any().any(), "月账列名改变或有空值")
    fields = df.columns.drop("formation_date")
    check(np.isfinite(df[fields].to_numpy(float)).all(), "月账非有限值")
    training(df, report)
    common = [s for s in SPECS if s.split("_", 1)[1] in GRID or s == "mih_nohedge"]
    ix = df.index[df.index.get_level_values("spec").isin(common)]
    prior, saved = old.loc[ix], df.loc[ix]
    check(prior.formation_date.equals(saved.formation_date), "旧月账形成日不符")
    report.update(monthly_rows=len(df), old_rows=len(ix),
                  old_max_error=max(same("旧账 " + k, saved[k], prior[k]) for k in fields))
    risk = frozen("core_risk", "inner_window", 36)
    dates = risk.loc["2004-12-01":"2025-10-31"].index
    check((pd.to_datetime(dates).to_period("M")+1).astype(str).equals(MONTHS), "冻结日期错位")
    budget = frozen("outer_weights", "spec_id", "inner36_outer36_reest6").loc[dates[-130:]]
    target, cap = np.array([GRID.get(s, GRID[BASE]) for s in SUFFIX]*2).T[:, :, None]
    panels = {}
    for mode in MODES:
        part = df.loc[mode]
        n = 251 if mode == "core" else 130
        check(np.array_equal(part.formation_date, np.tile(dates[-n:], len(SPECS))), mode + " 形成日错位")
        a = panels[mode] = {k: part[k].to_numpy(float).reshape(len(SPECS), n) for k in fields}
        report[mode + "_max_pb_error"] = ledger(mode, a)
        core, w = panels["core"], a["core_weight"]
        for k in ("rf", "mkt"):
            same(mode + " " + k, a[k], core[k][0, -n:])
        same(mode + " 期货绝对名义", a["futures_notional"], w*a["lev"]*abs(a["beta"]))
        if mode == "core":
            same("核心预算", w, .5)
            for k in LEGS:
                same(k, a[k], 0.)
            old_targets = np.arange(len(SPECS))-REF < 23
            same("固定股票的波动", a["sigma"][old_targets],a["sigma"][REF[old_targets]])
            for k in ("wm", "wi", "wh"):
                same("核心 " + k, a[k], a[k][REF])
            check((a["sigma"] > 0).all(), "非正波动率")
            raw = np.where(target > 0, target/a["sigma"], 1.)
            hit = (cap > 0) & (raw > cap)
            same("核心倍数", a["lev"], np.where(hit, cap, raw))
            same("触顶", a["cap_hit"], hit, 0.)
            hedge(a, dates, risk, report)
            continue
        for k in RISK:
            same(mode + " " + k, a[k], core[k][:, -n:])
        same(mode + " 核心损益", a["core_gross"], 2*w*core["core_gross"][:, -n:])
        if mode == "adaptive":
            check(((w > 0) & (w < 1)).all(), "自适应预算越界")
            same("半年重配", w, w[:, np.arange(n)//6*6])
        else:
            same(mode + " 固定预算", w, budget.core)
        for k, leg in LEGS.items():
            same(mode + " " + k, a[k], (1-w)*(budget[leg]/(1-budget.core)).to_numpy())
    for k in SIZE + MIX + ["borrow_fee", "core_gross"]:
        same("压力名义 " + k, panels["stress"][k], panels["fixed"][k])
    combined(panels)
    return panels


def cagr(r):
    return np.expm1(12 * np.log1p(r).mean(axis=-1))


def summary(a, r, rf, window, portfolio):
    m = a["mkt"][0, window]
    e, active = r-rf, r-m
    x = m-rf
    x = x-x.mean()
    nav = (1+r).cumprod(axis=1)
    peak = np.maximum.accumulate(np.maximum(nav, 1.), axis=1)
    tail = r <= np.quantile(r, .05, axis=1, keepdims=True)
    rolling = sharpe(np.lib.stride_tricks.sliding_window_view(e, 36, axis=1))
    te = np.sqrt(12)*active.std(axis=1, ddof=1)
    run = longest = np.zeros(len(r), int)
    for month in active.T:
        run = np.where(month < 0, run+1, 0)
        longest = np.maximum(longest, run)
    g = cagr(r)
    scale = .9 if portfolio == "V10" else 1.
    avg = {k: v[:, window].mean(axis=1) for k, v in a.items()}
    return dict(n=r.shape[1], sharpe=sharpe(e), cagr=g, vol=np.sqrt(12)*r.std(axis=1, ddof=1),
                mdd=(nav/peak-1).min(axis=1), cvar05=r.mean(axis=1, where=tail), excess_ann=12*e.mean(axis=1),
                geo_rf=g-cagr(rf), geo_market=g-cagr(m), beta=(e @ x)/(x @ x),
                **{k: scale*avg[k] for k in FLOWS}, market_weight=1-scale,
                market_contribution=(1-scale)*m.mean(), margin_violations=a["margin_violation"][:, window].sum(1),
                mean_lev=avg["lev"], mean_sigma=avg["sigma"], mean_hedge_beta=avg["beta"],
                cap_hits=a["cap_hit"][:, window].sum(1), core_weight=scale*avg["core_weight"],
                pb_core_weight=avg["core_weight"], wm=avg["wm"], wi=avg["wi"], wh=avg["wh"],
                roll36_sharpe_win=(rolling-rolling[REF] > EPS).mean(axis=1), ir=12*active.mean(axis=1)/te,
                te=te, longest_under=longest)


def paired(r, rf, months, index, main):
    n = len(months)
    starts = np.random.default_rng(SEED).integers(n, size=(DRAWS, (n+11)//12))
    take = (starts.repeat(12, axis=1)[:, :n] + np.arange(n)%12) % n
    e = r-rf
    s, g = sharpe(e), cagr(r)
    ds, dc = s-s[REF], g-g[REF]
    # 直接索引同一组抽样月，逐规格计算，避免构建三维大数组。
    bs = np.stack([sharpe(row[take]) for row in e])
    bc = np.stack([cagr(row[take]) for row in r])
    bs, bc = bs-bs[REF], bc-bc[REF]
    sl, sh = np.quantile(bs, [.025, .975], axis=1)
    cl, ch = np.quantile(bc, [.025, .975], axis=1)
    years = pd.PeriodIndex(months, freq="M").year
    loo = np.stack([sharpe(e[:, years != y]) for y in years.unique()], axis=1)
    p = np.full(len(r), np.nan)
    if main:
        test = np.isin(np.arange(len(r))-REF, [1,2,3,4,5,6,23,24])
        tails = (abs(bs-ds[:, None]) >= abs(ds[:, None])-EPS).sum(axis=1)
        p[test] = (1+tails[test])/(1+DRAWS)
    result = pd.DataFrame(dict(ds=ds, ds_lo=sl, ds_hi=sh, dc=dc, dc_lo=cl, dc_hi=ch,
                               sh_win=(bs > EPS).mean(1), cagr_win=(bc > EPS).mean(1),
                               both_win=((bs > EPS) & (bc > EPS)).mean(1),
                               loo_positive=(loo-loo[REF] > EPS).sum(1), loo_count=loo.shape[1], p=p), index=index)
    return result.loc[np.arange(len(r)) != REF]


def tables(panels, report):
    summaries, pairs = [], []
    for mode, a in panels.items():
        windows = WINDOWS | HISTORY if mode == "core" else WINDOWS
        for portfolio in (["V0"] if mode == "core" else ["V0", "V10"]):
            for period, window in windows.items():
                ix = pd.MultiIndex.from_product([[mode], SPECS, [portfolio], [period]], names=STATS)
                r, rf = a[portfolio.lower()][:, window], a["rf"][0, window]
                summaries.append(pd.DataFrame(summary(a, r, rf, window, portfolio), index=ix))
                if period in ("full", "train", "validation"):
                    main = (mode, portfolio, period) == ("fixed", "V10", "full")
                    pairs.append(paired(r, rf, MONTHS[window], ix, main))
    pairs = pd.concat(pairs)
    extra = pairs.index.get_level_values("spec").str.endswith(("_industry","_size"))
    pairs["holm"] = np.nan
    for group, n in ((extra,4),(~extra,12)):
        p = pairs.loc[group,"p"].dropna().sort_values()
        check(len(p) == n, "主比较族数量错误")
        pairs.loc[p.index,"holm"] = (p*np.arange(n, 0, -1)).cummax().clip(upper=1).to_numpy()
    for name, expected in (("summary", pd.concat(summaries)), ("pairs", pairs)):
        actual = align(read(name, STATS), expected.index, name)
        errors = {}
        for col in expected:
            valid = expected[col].notna()
            if col in ("p", "holm"):
                check(actual[col].notna().equals(valid), f"{name} {col} 非空域错误")
            else:
                check(valid.all(), f"{name} {col} 复算缺失")
            errors[col] = same(f"{name} {col}", actual.loc[valid, col], expected.loc[valid, col])
        report[name+"_rows"] = len(expected)
        report[name+"_max_errors"] = errors
    report["holm_count"] = {"market":12,"constraints":4}


def run():
    report = dict(status="FAIL", seed=SEED, draws=DRAWS, block_months=12)
    try:
        with np.errstate(invalid="raise", divide="raise", over="raise"):
            tables(monthly(report), report)
        report["status"] = "PASS"
    except Exception as exc:
        report["error"] = f"{type(exc).__name__} {exc}"
    (OUT / "audit.json").write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                                    encoding="utf-8")
    return int(report["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(run())
