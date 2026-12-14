"""双版本核心对冲：先截断面板锁定，再复用冻结 H8 的同钟账本。"""
from pathlib import Path
import gc
import json
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "core_ablation_20261214"
OUT = HERE / "out"
sys.path.insert(0, str(OLD))
import run as ab
import metrics
from design import require, digest, TRAIN, TEST, sh
from results.core_v2_20261214 import challenger
from balance import OTHER, SIC, mapping, rebalance

E = ab.ecm
HEDGES = ("12_15", "nohedge", "half", "b12", "b24", "hold", "blend")
RISK = tuple(f"{v}_{k}" for v in (8, 10, 12, 15) for k in (10, 15, 20, 0)) + ("flat",)
SIGNALS = ("mih", "ih")


def choose(train):
    require(train["mode"].eq("core").all(), "只允许独立核心")
    grid = train.assign(e=train.v0-train.rf).pivot(index="month", columns="spec", values="e")
    require(grid.index.equals(TRAIN) and set(grid) == {s+"_"+k for s in SIGNALS for k in HEDGES}
            and np.isfinite(grid.values).all(), "训练日期或规格错误")
    picks = {}
    for s in SIGNALS:
        ids = [s+"_"+k for k in HEDGES]
        sr = sh(grid[ids].to_numpy())
        picks[s] = ids[np.flatnonzero(sr >= sr.max()-1e-12)[0]]
    return picks


def holding_beta(d, t, target):
    """用形成时目标，不依赖下一日价格或执行后的实际成交。按列成对剔除缺失。"""
    w = target[target.ne(0.)].astype(float)
    require(w.index.is_unique and np.isfinite(w).all(), "无效目标")
    block = d.ret.loc[:t].tail(126)
    require(len(block) == 126 and block.index[-1] == t, "历史长度")
    ff = d.ff.loc[block.index]
    x = ff.mktrf.to_numpy(float)[:, None]
    y = block[w.index].to_numpy(float) - ff.rf.to_numpy(float)[:, None]
    require(np.isfinite(x).all() and np.isfinite(ff.rf).all(), "基准缺失")
    mask = np.isfinite(y)
    n = mask.sum(0)
    xm = np.where(mask, x, 0.).sum(0)/np.maximum(n, 1)
    dx = np.where(mask, x-xm, 0.)
    denom = (dx*dx).sum(0)
    valid = (n >= 60) & (denom > 0)
    b = (dx * np.where(mask, y, 0.)).sum(0) / np.where(valid, denom, 1.)
    weights = w.to_numpy()
    result = {}
    for label, side in (("long", weights > 0), ("short", weights < 0)):
        good = side & valid
        require(good.any(), "整侧没有可估计贝塔的股票")
        result[label+"_coverage"] = abs(weights[good].sum()/weights[side].sum())
        b[side & ~valid] = np.average(b[good], weights=np.abs(weights[good]))
        result[label+"_beta"] = np.average(b[side], weights=np.abs(weights[side]))
    result["hold"] = float(weights @ b)
    return result


def paths(d, s, w, z):
    score = ab.composite(z, w, s, False)
    targets = E._targets(d, score, d.rebal, "equal")
    raw = E._target_sleeve(d, targets, d.rebal, d.close, "next_close")
    gross = E._natural_book_series(raw, cost=0.)["net"]
    daily = E.daily_returns_from_targets(targets, d.ret, d.rebal, execution_lag=1)
    mk, original = E.hedge_series(gross, d, 36)
    active = original.dropna().index
    # 复用原来的启动日，使独立历史、重配计算都从同一天开始。
    require(active.equals(gross.index[36:]), "36 月预热或缺月")
    df = pd.DataFrame([holding_beta(d, t, targets[t]) for t in active], index=active)
    df["12_15"] = original
    df["nohedge"] = 0.
    df["half"] = original * .5
    for window in (12, 24):
        df[f"b{window}"] = E.hedge_series(gross, d, window)[1]
    df["blend"] = .5 * (df["hold"] + df["12_15"])
    df["raw_gross"], df["mktrf"] = gross, mk
    df["signals"] = s
    require(np.isfinite(df.drop(columns="signals").values).all(), "对冲数据")
    warmup = pd.DataFrame(dict(raw_gross=gross, mktrf=mk, signals=s)).iloc[:36]
    return raw, daily, df, warmup, targets


def constrained(d, targets):
    raw = E._target_sleeve(d,targets,d.rebal,d.close,"next_close")
    gross = E._natural_book_series(raw,cost=0.)["net"]
    beta = E.hedge_series(gross,d,36)[1].dropna()
    daily = E.daily_returns_from_targets(targets,d.ret,d.rebal,execution_lag=1)
    return raw,daily,beta


def stage(d, reg, cfg, training):
    require(d.ff.index.equals(d.close.index) and np.isfinite(d.ff[["rf","mkt","mktrf"]]).all().all(),
            "日历或市场缺失")
    ab.align(d.ff.mkt, d.ff.rf+d.ff.mktrf, "日市场恒等")
    z, history = ab.signals(d)
    mfull, carry = E._delayed_market(d, d.rebal)
    rf = ab.h8.p01.rf_monthly(d.ff.rf.astype(float))
    market = ab.h8.p01.rf_monthly(d.ff.mkt.astype(float))
    months = TRAIN if training else metrics.CORE
    live = d.rebal[(d.rebal.to_period("M")+1).astype(str).isin(months)]
    require((live.to_period("M")+1).astype(str).equals(months), "实现月")
    tier = ab.tiers(d, live)
    dst = live[-len(TEST):]
    ref = None if training else ab.load_reference(d, dst)
    records, trace, checks, weights = [], [], [], []
    groups = {} if training else mapping(d)
    for row in reg.itertuples():
        s = row.signals
        ab.log("训练" if training else "评价", s)
        w = ab.trailing_mix(history, s, row.signal_weight, d.rebal[:-1])
        raw, daily, betas, warmup, targets = paths(d, s, w, z)
        betas["market_full"], betas["market_carry"] = mfull, carry
        trace.append(pd.concat([warmup,betas]).rename_axis("formation_date").reset_index())
        for key in (*HEDGES, *groups):
            name = s+"_"+key
            if key in OTHER:
                adjusted, stats = rebalance(targets,groups[key],name,live)
                weights.append(stats)
                book, proxy, beta = constrained(d,adjusted)
            else:
                book, proxy, beta = raw, daily, betas[key]
            unit = ab.scaled_core(book, pd.Series(1., index=beta.index), beta, mfull, carry)
            dates = pd.DatetimeIndex(unit)
            require(dates.equals(betas.index) and live.isin(dates).all(), "持仓日历")
            panel = ab.Panel(dates, d.close.columns, unit)
            group = reg.loc[reg.signals.eq(s)].assign(spec=name)
            risk = ab.risk_data(group, dates, proxy, beta, w)
            cr = ab.subset(risk, dates.get_indexer(live))
            core = ab.batch(live, [panel], np.full((1,len(live),1),.5), cr, tier, rf, market, cfg, "core")
            records.append(core)
            if training:
                continue
            natural = ab.scale_core_only(panel, risk["lev"])[0]
            path = pd.Series(natural, index=dates).reindex(ref.legs.index)
            require(np.isfinite(path).all(), "外层缺月")
            if name == ab.BASE:
                ab.align(path, ref.legs.core, "原始核心")
            adaptive = ab.allocation(ref.legs.assign(core=path))
            fr = ab.subset(cr, slice(-len(TEST), None))
            for mode, budget in (("fixed", ref.fixed), ("stress", ref.fixed), ("adaptive", adaptive)):
                require(dst.equals(budget.index), "预算日历")
                frame = ab.batch(dst, [panel,*ref.panels], budget.to_numpy(float)[None], fr,
                                 tier[-len(TEST):], rf, market, cfg, mode)
                records.append(frame)
                if mode=="fixed" and key in ("12_15", "hold", *OTHER):
                    checks.append(ab.compare_exact(d, ref, unit, name, fr["lev"][0], budget,
                                                   frame, rf, cfg, mode))
                if mode=="fixed" and name == ab.BASE:
                    checks.extend(ab.baseline(frame))
            del panel
    if not training:
        pd.concat(weights,ignore_index=True).to_csv(OUT/"balance.csv",index=False)
    return pd.concat(records, ignore_index=True), pd.concat(trace, ignore_index=True), checks


def attach_risk(full, checks):
    ids = [s+"_"+k for s in SIGNALS for k in RISK]
    prev = challenger._table("monthly.csv", parse_dates=["formation_date"], low_memory=False)
    original = prev.loc[prev.spec.isin(ids+["mih_nohedge"])]
    keys = ["mode","spec","month","formation_date"]
    for name in ("mih_12_15","ih_12_15","mih_nohedge"):
        x, y = [table[table.spec.eq(name)].set_index(keys).sort_index() for table in (original, full)]
        require(x.index.equals(y.index), name+" 复现日历")
        diff = ab.align(x, y[x.columns], name+" 复现月账")
        checks.append(dict(reference="archived", mode="all", spec=name, n=len(x), max_abs=diff))
    remaining = original.loc[~original.spec.isin(full.spec.unique())]
    return pd.concat([full, remaining], ignore_index=True).sort_values(keys).reset_index(drop=True)


def paired(mode, names, portfolio, period, r, rf, months):
    # 第一行永远为本版本基准。所有对照复用相同的月份抽样。
    e = r-rf
    n = r.shape[1]
    years = pd.PeriodIndex(months, freq="M").year.to_numpy()
    keep = (years != np.unique(years)[:,None]).astype(float)
    weights = np.vstack([np.ones(n), keep, metrics._counts(n)])
    size = weights.sum(axis=1, keepdims=True)
    means = (weights @ e.T)/size
    sd = np.sqrt(((weights @ (e*e).T)-size*means**2)/(size-1))
    require(np.isfinite(sd).all() and sd.min()>0, "退化抽样")
    sr = np.sqrt(12.)*means/sd
    cagr = np.expm1((12/size)*(weights @ np.log1p(r).T))
    ds, dc = sr[:,1:]-sr[:,[0]], cagr[:,1:]-cagr[:,[0]]
    bs, bc = ds[1+len(keep):], dc[1+len(keep):]
    sl, su = np.quantile(bs,[.025,.975],axis=0)
    cl, cu = np.quantile(bc,[.025,.975],axis=0)
    out = pd.DataFrame(dict(mode=mode, spec=names[1:], portfolio=portfolio, period=period,
        ds=ds[0], ds_lo=sl, ds_hi=su, dc=dc[0], dc_lo=cl, dc_hi=cu,
        sh_win=(bs>1e-12).mean(0), cagr_win=(bc>1e-12).mean(0),
        both_win=((bs>1e-12)&(bc>1e-12)).mean(0),
        loo_count=len(keep), loo_positive=(ds[1:1+len(keep)]>1e-12).sum(0),
        p=np.nan, holm=np.nan))
    if (mode,portfolio,period)==("fixed","V10","full"):
        is_hedge = out.spec.str.split("_",n=1).str[1].isin((*HEDGES[1:],*OTHER))
        p = (1+(abs(bs-ds[0]) >= abs(ds[0])-1e-12).sum(0))/(len(bs)+1)
        out.loc[is_hedge,"p"] = p[is_hedge]
    return out


def rolling_win(e):
    rolling = metrics._sharpe(np.lib.stride_tricks.sliding_window_view(e,36,axis=1))
    return (rolling - rolling[0] > 1e-12).mean(axis=1)


def statistics(full):
    summary, pairs, yearly = [], [], []
    for s in SIGNALS:
        ids = pd.Index([s+"_"+k for k in dict.fromkeys((*HEDGES,*RISK,*OTHER))])
        require(ids[0]==s+"_12_15" and len(ids)==25, "本版基准")
        # 旧统计工具用固定键定位对照。输入仅含本版，临时别名只用于滚动胜率和年度差。
        aliases = pd.Index([metrics.BASE, *ids[1:]])
        for mode in metrics.MODES:
            part = full.loc[full["mode"].eq(mode) & full.spec.isin(ids)]
            months = metrics.CORE if mode=="core" else TEST
            grid = pd.MultiIndex.from_product([ids,months], names=["spec","month"])
            df = part.set_index(["spec","month"]).reindex(grid)
            require(len(part)==len(grid) and not df.isna().any().any(), "缺月或缺失数据")
            data = {k:df[k].to_numpy(float).reshape(len(ids),len(months)) for k in metrics.FIELDS}
            for key in ("rf","mkt"):
                ab.align(data[key], np.broadcast_to(data[key][0],data[key].shape), key)
            start = months.get_loc("2015-02")
            windows = dict(full=slice(start,None), early=slice(start,start+60), late=slice(-70,None))
            if mode=="core":
                windows.update(train=slice(0,60), validation=slice(60,120))
            for portfolio in (("V0",) if mode=="core" else ("V0","V10")):
                for period, window in windows.items():
                    table = metrics._summary(mode,aliases,portfolio,period,data,window)
                    table["roll36_sharpe_win"] = rolling_win((data[portfolio.lower()]-data["rf"])[:,window])
                    summary.append(table.assign(spec=ids))
                    if period in ("full","train","validation"):
                        pairs.append(paired(mode, ids, portfolio, period, data[portfolio.lower()][:,window],
                                            data["rf"][0,window], months[window]))
                valid = months!="2015-01"
                annual = {key:v[:,valid] for key,v in data.items()}
                for table in metrics._yearly(mode,aliases,portfolio,annual,months[valid]):
                    yearly.append(table.assign(spec=ids))
    comparison = pd.concat(pairs,ignore_index=True)
    for family, count in ((HEDGES[1:],12),(OTHER,4)):
        p = comparison.loc[comparison.spec.str.split("_",n=1).str[1].isin(family),"p"].dropna()
        require(len(p)==count,"对冲检验族")
        comparison.loc[p.index,"holm"] = metrics._holm(p.to_numpy())
    for key, table in (("summary",pd.concat(summary)),("pairs",comparison),("yearly",pd.concat(yearly))):
        table.to_csv(OUT/(key+".csv"),index=False)
    ab.attribution(full, OUT)


def main():
    require(not OUT.exists(), "禁止覆盖历史输出")
    reg = challenger.specs()
    require(tuple(reg.signals)==SIGNALS, "版本")
    frozen = challenger._manifest()
    sources = ab.artifacts()
    for name, code in frozen["sources"].items():
        if Path(name).name != "report.py":
            require(sources[name]==code, "源文件漂移 "+name)
    for path in [HERE/"PREREG.md", ab.ROOT/SIC, *HERE.glob("*.py"), OLD/"out"/"manifest.json",
                 OLD/"out"/"monthly.csv", Path(challenger.__file__), challenger.HERE/"core_v2.json"]:
        sources[path.relative_to(ab.ROOT).as_posix()] = digest(path)
    require(sources[(OLD/"out"/"monthly.csv").relative_to(ab.ROOT).as_posix()] ==
            frozen["outputs"]["monthly.csv"], "旧月账散列")
    OUT.mkdir()
    ab.log("来源校验通过，单进程读取 CRSP")
    d0 = E.prepare(None, None, top_univ=3000)
    cols = d0.close.columns[d0.univ.any(axis=0)]
    d = E.FactorData(d0.close[cols],d0.ret[cols],d0.mcap[cols],d0.dollarvol[cols],
                     d0.ff,d0.rebal,d0.univ[cols])
    del d0
    gc.collect()
    require(d.close.shape==(6539,10663), "生产面板")
    cfg = ab.h8.c1.load_cap_configs()["PB"]
    training, _, _ = stage(ab.restrict(d,"2000-01-01","2009-12-31"), reg, cfg, True)
    training.to_csv(OUT/"training.csv",index=False)
    lock = dict(through="2009-12", choices=choose(training), training_sha256=digest(OUT/"training.csv"),
                protocol=digest(HERE/"PREREG.md"), hedge_suffixes=HEDGES)
    (OUT/"lock.json").write_text(json.dumps(lock,indent=2),encoding="utf8")
    token = digest(OUT/"lock.json")
    ab.log("训练已冻结",lock["choices"],token)
    fresh, trace, checks = stage(d, reg, cfg, False)
    del d
    gc.collect()
    keys = ["mode","spec","month","formation_date"]
    replay = fresh.loc[fresh["mode"].eq("core") & fresh.month.isin(TRAIN)
                       & fresh.spec.isin(training.spec)].set_index(keys).sort_index()
    train = training.set_index(keys).sort_index()
    require(train.index.equals(replay.index) and digest(OUT/"lock.json")==token, "锁定结果漂移")
    diff = ab.align(train, replay[train.columns], "训练回放",1e-11)
    full = attach_risk(fresh, checks)
    trace.to_csv(OUT/"beta_trace.csv", index=False)
    pd.DataFrame(checks).to_csv(OUT/"reconciliation.csv", index=False)
    full.to_csv(OUT/"monthly.csv", index=False)
    ab.log("已存月表",len(full),"训练回放最大差",diff)
    statistics(full)
    manifest = dict(lock_sha256=token, sources=sources, training_replay_max_abs=diff,
                    outputs={f.name:digest(f) for f in sorted(OUT.glob("*.csv"))})
    (OUT/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")
    ab.log("统计完成，待独立复算")


if __name__=="__main__":
    main()
