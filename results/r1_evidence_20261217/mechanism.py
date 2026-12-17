"""R1 三条腿的截面诊断。先读 MECH_PROTOCOL.md。默认不运行任何实验。"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = ROOT / "output/k6_repair_20261216"
OUT = HERE / "mech"
PROTOCOL = HERE / "MECH_PROTOCOL.md"
sys.path.insert(0, str(ROOT))

from results.quote_settlement_20261215.execution import Window

FORM = pd.period_range("2015-01", "2025-10", freq="M")
WARM = pd.Period("2014-12", freq="M")
FEE = .001
PINS = {
    "freeze.json": "f6db01110e49f9dfdcc8f24ee96f7a39fe47ff34ab12f0cc7af17242a30c292a",
    "orders.json": "e44b723da06ddd29e30933f8fce794fc0f50349b80dc0e9c8e743411df0c1c96",
}
TAPE = ("ordinary", "terminal", "events", "valid")
PRIMARY = ("core_ih", "joint_i", "joint_h", "low_minus_high", "ibes_joint_six",
           "smooth_minus_raw_gross", "full_contract", "full_expand")
BOOKS = ("six", "raw", "allraw")
PAIRS = {"smooth_minus_raw": ("six", "raw"), "raw_minus_all": ("raw", "allraw")}
MEASURES = ("gross", "volume", "fee", "after_fee")
COEFS = {
    "core": ("ih",), "joint": ("i", "h"), "low": ("ih",), "high": ("ih",),
    "ibes_six": ("six",), "ibes_raw": ("raw",), "ibes_joint": ("six", "raw"),
    "issue": ("score",), "split": ("contract", "expand"),
    "matched": ("contract", "expand"), "full": ("contract", "expand"),
}
BASE = ["mom", "size", "recent"]


def need(ok, why):
    if not ok:
        raise ValueError(why)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, indent=2)


def inputs(prod, fin):
    """Only authenticate inputs used here. Never invoke R1 prepare/build/main."""
    hashes = {}

    def record(path, pin=None):
        key = path.relative_to(ROOT).as_posix()
        if key not in hashes:
            hashes[key] = sha(path)
        need(pin is None or hashes[key] == pin, "签名不符 " + key)

    for key, pin in PINS.items():
        record(CACHE / key, pin)
    freeze = read_json(CACHE / "freeze.json")
    stamp = read_json(CACHE / "orders.json")
    need(stamp["freeze"] == PINS["freeze.json"] and stamp["quarter_continuations"] == 126
         and stamp["quarter_continuation_max_order"] == 0, "R1 冻结版本")
    record(CACHE / "orders.npz", stamp["target"])
    record(Path(prod.__file__).resolve(), stamp["script"])
    for key in ["axes.npz", "financial.json", *(k + ".npy" for k in TAPE)]:
        record(CACHE / key, freeze["outputs"][key])
    manifest = prod.e.ab.WIN / "window_layer_manifest.json"
    record(manifest, "00e024f7f0a60b0ad7e758da07795831f121041ab0ef6b715f12b5bd99d7dd27")
    core = manifest.parent / "window_layer_core_signal_panel.parquet"
    record(core, read_json(manifest)["outputs"][core.name]["sha256"])
    # Supplemental industry panel and mapping pinned to core_hedge_20261214/out/manifest.json.
    official = {**freeze["sources"], **fin.INPUTS,
        "Data/Compustat/raw/crsp_secinfo.parquet":
            "cb1d432e7fcb92161a969bc548f17a75c35a1726e421c2ae5b0752e1556b19b4",
        "results/core_hedge_20261214/balance.py":
            "9125cd97187704c770d5dad30004f65cfb91ddc07d500bc5bc9770d0ccd4b74b"}
    history = manifest.parent / "window_layer_signal_component_returns.csv"
    record(history, read_json(manifest)["outputs"][history.name]["sha256"])
    for name in ("Data/crsp_clean_daily.parquet", prod.p.revision.ibes.SOURCE,
                 prod.e.u.balance.SIC, *fin.INPUTS):
        record(ROOT / name, official[name])
    for obj in (prod.e.ab, prod.e.u, prod.e.u.balance, prod.p.revision,
                prod.p.revision.ibes, prod.p, fin):
        path = Path(obj.__file__).resolve()
        record(path, official[path.relative_to(ROOT).as_posix()])
    for key in ("fiveleg_current.py", "fiveleg_variant_utils.py", "sota_additions.py",
                "research_ibes_fiveleg_ablation.py", "data_loader.py", "exp_combo_methods.py",
                "results/core_ablation_20261214/design.py", "capped_weights.py", "characteristics.py",
                "results/quote_settlement_20261215/execution.py"):
        record(ROOT / key, official[key])
    record(PROTOCOL)
    record(Path(__file__).resolve())
    return hashes


def axes():
    # The daily price array is transient. Retain just endpoint returns and monthly axes.
    with np.load(CACHE / "axes.npz", allow_pickle=False) as a:
        days = pd.DatetimeIndex(a["days"], name="date")
        ids = pd.Index(a["cols"], name="permno")
        t = pd.DatetimeIndex(a["dates"], name="formation_date")
        last = days[~days.to_period("M").duplicated(keep="last")]
        need(days.is_unique and days.is_monotonic_increasing and ids.is_unique
             and not ids.hasnans and t.equals(last)
             and t.to_period("M").equals(pd.period_range("2000-01", "2025-12", freq="M")),
             "R1 日历与证券轴")
        u = pd.DataFrame(a["univ"], index=t, columns=ids)
        m = pd.DataFrame(a["mcap"], index=t, columns=ids)
        need(u.values.dtype == bool and u.sum(axis=1).max() <= 3000, "股票池")
        close = a["close"]
        need(close.shape == (len(days), len(ids)), "日频轴")
        pos = days.get_indexer(t)
        x, y = close[pos], close[(pos - 21).clip(min=0)]
        with np.errstate(divide="ignore", invalid="ignore"):
            recent = np.where((x > 0) & (y > 0) & (pos[:, None] >= 21), x / y - 1., np.nan)
        del close, x, y
    d = SimpleNamespace(rebal=t, univ=u, mcap=m, close=SimpleNamespace(index=days, columns=ids),
                        recent=pd.DataFrame(recent, index=t, columns=ids))
    dates = t[-192:-2]
    need(dates[60:].to_period("M").equals(FORM) and dates[59].to_period("M") == WARM,
         "订单时钟")
    with np.load(CACHE / "orders.npz", allow_pickle=False) as a:
        panel = a["panel"]
        need(panel.shape == (190, 5, len(ids)+1), "冻结订单维度")
        stocks = panel[:, [0, 1, 3], :-1].copy()
        need(np.isfinite(stocks).all(), "非有限目标")
        del panel
    tape = tuple(np.load(CACHE / (key+".npy"), mmap_mode="r", allow_pickle=False) for key in TAPE)
    need(all(a.shape == (len(days), len(ids)) for a in tape)
         and tape[2].dtype == tape[3].dtype == bool, "冻结日频数组")
    return d, dates, stocks, tape


def window(tape, start, end, final=False):
    """start = 成交日；end = 实现月末。最后一期给 Window 一个零桥，不读十二月收益。"""
    ordinary, terminal, events, valid = tape
    sl = slice(start+1, end+1+int(not final))
    r = ordinary[sl].copy()
    ev = events[sl]
    er = terminal[sl][ev]
    need(end > start and len(r) == end-start+int(not final) and not np.isinf(r).any()
         and not np.isinf(er).any() and not (valid[start] & events[start]).any(), "窗口")
    unknown = np.zeros_like(ev)
    unknown[ev] = np.isnan(er)
    r[ev] = (1 + np.nan_to_num(r[ev])) * (1 + np.nan_to_num(er)) - 1
    need(np.isfinite(r[~np.isnan(r)]).all() and not (r < -1).any(), "证券收益")
    if final:
        ev = np.vstack([ev, np.zeros_like(ev[:1])])
        r = np.vstack([r, np.zeros_like(r[:1])])
        unknown = np.vstack([unknown, np.zeros_like(unknown[:1])])
    alive = np.vstack([np.ones_like(ev[:1]), ~np.logical_or.accumulate(ev[:-1], axis=0)])
    missing = (np.isnan(r) & alive)[:-1].sum(axis=0)
    w = Window(valid[start], np.nan_to_num(r, copy=False), ev)
    w.missing_days = missing
    w.unknown = (unknown & alive)[:-1].any(axis=0)
    w.exit = ev[:-1].any(axis=0)
    return w


def period(d, tape, t):
    days = d.close.index
    end = d.rebal[d.rebal.get_loc(t) + 1]
    return window(tape, days.get_loc(t)+1, days.get_loc(end), t == d.rebal[-3])


def dense(target, ids):
    need(target.index.is_unique and target.index.isin(ids).all()
         and np.isfinite(target.to_numpy()).all(), "选股键")
    return target.reindex(ids, fill_value=0.).to_numpy(dtype=float)


def core_inputs(prod, d, tape, dates, frozen):
    # Rebuild only the two component gross histories. No old component returns enter IH.
    z, _ = prod.e.ab.signals(d)
    ids = d.close.columns
    old, carry = np.zeros((2, len(ids))), np.zeros(2)
    hist = []
    axis = d.rebal[:-3]   # through September 2025; realized by last formation
    for t in axis:
        target = np.stack([dense(prod.e.u.tails(z[k].loc[t], d.univ.loc[t], "core", 10), ids)
                           for k in "ih"])
        w = period(d, tape, t)
        _, old, carry, gross, _, _ = w.advance(target, old, carry, 0., True)
        hist.append(gross)
    scores, mix = prod.p.core_scores({k: frame.loc[dates] for k, frame in z.items()},
                                     pd.DataFrame(hist, index=axis, columns=["i", "h"]))
    need((mix.m == 0).all(), "传统动量不得加入 IH")
    for t, ref in zip(dates, frozen, strict=True):
        w = dense(prod.e.u.tails(scores.loc[t], d.univ.loc[t], "core", 10), ids)
        scale = ref.clip(min=0).sum()
        need(scale > 0, "空 Core 目标")
        np.testing.assert_allclose(w * scale, ref, atol=1e-12, rtol=0, err_msg=str(t))
    z["ih"] = scores
    return z, mix


def endpoints(d, quarters):
    """Same float32 arithmetic as universe.shares and crsp_monthend_me, one serial scan."""
    import pyarrow.parquet as pq
    ids, days = d.close.columns, d.close.index
    loc = days.get_indexer(quarters)
    need(loc.min() >= 251, "不足一年股本")
    keys = days[np.unique(np.r_[loc, loc-251])]
    shape = len(keys), len(ids)
    adj, me = (np.full(shape, np.nan, dtype=np.float32) for _ in range(2))
    seen = np.zeros(shape, dtype=bool)
    source = pq.ParquetFile(ROOT / "Data/crsp_clean_daily.parquet")
    for batch in source.iter_batches(batch_size=150000, use_threads=False,
                                     columns=["date", "permno", "shrout", "cfacshr", "mktcap"]):
        x = batch.to_pandas(use_threads=False)
        x = x.loc[x.date.isin(keys) & x.permno.isin(ids)]
        if x.empty:
            continue
        i, j = keys.get_indexer(x.date), ids.get_indexer(x.permno)
        need(not x.duplicated(["date", "permno"]).any() and not seen[i, j].any(), "股本键重复")
        seen[i, j] = True
        adj[i, j] = x.shrout.to_numpy(np.float32) * x.cfacshr.to_numpy(np.float32)
        me[i, j] = x.mktcap.to_numpy(np.float32) / np.float32(1000.)
    now, before = keys.get_indexer(quarters), keys.get_indexer(days[loc-251])
    need(seen.any(axis=1).all() and min(before) >= 0 and min(now) >= 0, "缺股本截面")
    a, b = adj[now], adj[before]
    with np.errstate(divide="ignore", invalid="ignore"):
        value = -np.log(a/b)
    value[(a <= 0) | (b <= 0) | ~np.isfinite(value)] = np.nan
    score = pd.DataFrame(value, index=quarters, columns=ids).where(d.univ.loc[quarters])
    return score, pd.DataFrame(me[now], index=quarters, columns=ids)


def fundamentals(fin, d, equity, receipt):
    """Same report selection and definitions as R1; retain only B/M and asset growth."""
    folder = Path(os.environ.get("ALPHA_LOCAL", ROOT / ".local")) / "research/ALPHA-D04-PUBLIC-PIT"
    extra = {}
    reports, mapped, apple, stats, filing = fin._annual_inputs(folder, extra)
    counts = dict(ambiguous_security_months=0, current=0, prior=0, prior_late=0, prior_gap=0,
                  decision_link_differences=0)
    overlay = []
    blocks = {}
    for t in equity.index:
        me = equity.loc[t].where(d.univ.loc[t] & equity.loc[t].gt(0)).dropna()
        rid, lag = fin._select(mapped, me, t, counts)
        need(len(rid) > 0 and rid.index.is_unique, "年报覆盖 " + str(t))
        cur = reports.reindex(rid.to_numpy()).set_axis(rid.index)
        prev = reports[fin.LAG].reindex(lag.to_numpy()).set_axis(rid.index)
        m = me.reindex(rid.index)
        fin._overlay(cur, prev, rid, lag, apple, t, m, d.univ, overlay)
        values = fin._features(cur, prev, m)
        blocks[t] = pd.DataFrame({k: values[k] for k in ("bm", "ag")})
    facts = fin._events(folder, extra)
    reference = read_json(CACHE / "financial.json")
    need(reference["clock"] == stats and reference["filing"] == filing
         and reference["sources"] == {**fin.INPUTS, **extra}
         and reference["apple"]["facts_file_verified"] == facts, "年报时钟与 R1 不同")
    receipt["annual"] = dict(clock=stats, filing=filing, auxiliary_sha256=extra, mapping=counts,
                             overlay=overlay, scope=fin._scope(filing, facts))
    return blocks


def complete(frame):
    return frame.replace([np.inf, -np.inf], np.nan).dropna()


def ranks(frame):
    r = frame.rank(method="average").astype(float)
    # A constant regressor must fail the rank gate, not change the sample.
    return (r - r.mean()) / r.std(ddof=0).replace(0., 1.)


def fit(out, key, x, y, industry=None):
    """x is scaled on formation data; y is indexed by the executable subset only."""
    names = COEFS[key]
    fields = [key+"_"+v for v in names]
    out.update(dict.fromkeys(fields, np.nan))
    out[key+"_eligible"] = len(x)
    g = x.loc[x.index.isin(y.index)]
    n = len(g)
    out[key+"_n"] = n
    need(x.index.is_unique and y.index.is_unique and np.isfinite(g.values).all()
         and np.isfinite(y.loc[g.index]).all(), "截面键或取值 " + key)
    data = g.assign(response=y.loc[g.index])
    if industry is not None:
        sector = industry.loc[g.index]
        need(sector.notna().all(), "行业缺失")
        groups = data.groupby(sector)
        data = data - groups.transform("mean")
        out[key+"_sectors"] = sector.nunique()
        out[key+"_singleton"] = int(sector.value_counts().eq(1).sum())
        effective = n - out[key+"_sectors"]
    else:
        data = data - data.mean()
        effective = n - 1
    if n < 50 or effective <= x.shape[1]:
        out[key+"_status"] = "few"
        return
    a = data[x.columns].to_numpy(float)
    b = data.response.to_numpy(float)
    coef, _, rank, _ = np.linalg.lstsq(a, b, rcond=None)
    if rank != x.shape[1]:
        out[key+"_status"] = "rank"
        return
    # Independent FWL using residualized variables, before discarding stock-level rows.
    for name, field in zip(names, fields, strict=True):
        j = x.columns.get_loc(name)
        control = np.delete(a, j, axis=1)
        projection = np.linalg.lstsq(control, a[:, j], rcond=None)[0]
        resid = a[:, j] - control @ projection
        alt = (resid @ b) / (resid @ resid)
        need(np.isfinite(coef[j]) and abs(alt-coef[j]) < 1e-9, "分步回归不一致 "+field)
        out[field] = coef[j]
    out[key+"_status"] = "ok"


def basics(d, t, z):
    m = d.mcap.loc[t].astype(float)
    x = pd.DataFrame({"mom": z["m"].loc[t], "size": np.log(m.where(m > 0)),
                      "recent": d.recent.loc[t]})
    return x.loc[d.univ.loc[t]]


def stock_tests(out, d, t, z, ib, six, y):
    base = basics(d, t, z)
    raw, count = ib.breadth.loc[t], ib.count.loc[t]
    ih = complete(base.assign(ih=z["ih"].loc[t]))
    fit(out, "core", ranks(ih), y)
    both = complete(base.assign(i=z["i"].loc[t], h=z["h"].loc[t]))
    fit(out, "joint", ranks(both), y)
    covered = count.reindex(ih.index)
    covered = covered[np.isfinite(covered) & (covered > 0)]
    cut = covered.median() if len(covered) else np.nan
    out["attention_median"] = cut
    out["attention_missing"] = len(ih) - len(covered)
    same = ranks(ih.loc[covered.index])
    fit(out, "low", same.loc[covered <= cut], y)
    fit(out, "high", same.loc[covered > cut], y)
    out["low_minus_high"] = out["low_ih"] - out["high_ih"]
    pair = complete(base.assign(six=six, raw=raw, coverage=count.where(count > 0)))
    joint = ranks(pair)
    fit(out, "ibes_six", joint.drop(columns="raw"), y)
    fit(out, "ibes_raw", joint.drop(columns="six"), y)
    fit(out, "ibes_joint", joint, y)
    out["six_minus_raw"] = out["ibes_six_six"] - out["ibes_raw_raw"]


def issue_frame(d, q, z, score, fundamental, sector):
    base = complete(basics(d, q, z).assign(score=score))
    split = base[BASE].assign(contract=base.score.clip(lower=0),
                              expand=(-base.score).clip(lower=0))
    full = complete(split.join(fundamental).assign(sector=sector))
    return dict(issue=ranks(base), split=ranks(split),
                matched=ranks(full[split.columns]), full=ranks(full.drop(columns="sector")),
                sector=full.sector, sign=np.sign(base.score))


def issue_tests(out, frames, y):
    for key in ("issue", "split", "matched", "full"):
        fit(out, key, frames[key], y, frames["sector"] if key == "full" else None)
    sign = frames["sign"]
    for tag in ("split", "full"):
        ix = frames[tag].index.intersection(y.index)
        for label, code in (("contract", 1), ("flat", 0), ("expand", -1)):
            out[tag+"_"+label+"_count"] = int((sign.loc[ix] == code).sum())


def ibes_demand(prod, d, t, ib, six, ref, out):
    ids = d.close.columns
    pool = d.univ.loc[t] & d.mcap.loc[t].gt(0)
    raw = ib.breadth.loc[t]
    need(not (six.notna() & raw.isna()).any(), "平滑缺当月")
    joint = six.notna() & raw.notna() & pool
    out.update(raw_available=int((pool & raw.notna()).sum()), common_available=int(joint.sum()))
    targets = np.stack([dense(prod.e.u.tails(x, mask, "ibes", 20), ids)
                        for x, mask in ((six, pool), (raw, joint), (raw, pool))])
    np.testing.assert_allclose(targets[0], ref, rtol=0, atol=1e-12, err_msg=str(t))
    targets[0] = ref
    return targets


def book_step(out, w, targets, old, carry):
    held, after, bridge, gross, volume, checks = w.advance(targets, old, carry, 0., True)
    for i, key in enumerate(BOOKS):
        fee = FEE * volume[i]
        stats = dict(gross=gross[i], volume=volume[i], fee=fee, after_fee=gross[i]-fee,
                     prior_bridge=carry[i], current=held[i] @ w.current, next_bridge=bridge[i],
                     long=int((targets[i] > 0).sum()), short=int((targets[i] < 0).sum()),
                     empty=int(not targets[i].any()), blocked=int(checks["blocked"][i]),
                     carried=int(((old[i] != 0) & ~w.valid).sum()),
                     traded=int((held[i] != old[i]).sum()))
        out.update({key+"_"+k: v for k, v in stats.items()})
    for prefix, (a, b) in PAIRS.items():
        for metric in MEASURES:
            out[prefix+"_"+metric] = out[a+"_"+metric] - out[b+"_"+metric]
        out[prefix+"_saving"] = -out[prefix+"_fee"]
    return after, bridge


def monthly(receipt):
    # Import via the production entry point to preserve its dependency search order.
    from results.k6_repair_20261216 import orders as prod
    from results.ipca_channels_20261215 import financial as fin
    receipt["sources"] = inputs(prod, fin)
    d, dates, stocks, tape = axes()
    ids, days = d.close.columns, d.close.index
    quarters = dates[59:][dates[59:].month % 3 == 0]
    need(len(quarters) == 44 and quarters[0] == dates[59], "季度批次")
    print("核对 Core 及两个分量的毛历史", flush=True)
    z, mix = core_inputs(prod, d, tape, dates[60:], stocks[60:, 0])
    print("读取股本端点、年报及行业控制", flush=True)
    scores, me = endpoints(d, quarters)
    fund = fundamentals(fin, d, me, receipt)
    sic = prod.e.u.balance.mapping(SimpleNamespace(rebal=quarters, mcap=d.mcap, univ=d.univ))["industry"]
    print("一次读取 IBES 月度快照", flush=True)
    rev = prod.p.revision
    ib = rev.load(d)
    name, _, _, smooth = next(rev.variants(d, ib))
    need(name == "base", "IBES 基准")
    records = []
    old = np.zeros((len(BOOKS), len(ids)))
    carry = np.zeros(len(BOOKS))
    for j in range(59, len(dates)):
        t = dates[j]
        w = period(d, tape, t)
        reset = t.month % 3 == 0
        if reset:
            q = t
            s = scores.loc[q]
            selection = dense(prod.e.u.tails(s, d.univ.loc[q], "neissQ", 10), ids)
            np.testing.assert_allclose(selection, stocks[j, 2], rtol=0, atol=1e-12, err_msg=str(q))
            cohort = issue_frame(d, q, z, s, fund[q], sic[q])
            survives = w.valid.copy()
        if j == 59:
            survives &= w.drift > 0
            continue
        if j == 60:
            # Flat formal account: the inherited target still requires a fresh fill.
            survives &= w.valid
        i = days.get_loc(t)
        pool = d.univ.loc[t].to_numpy(bool)
        active = pool & w.valid
        out = dict(month=str(t.to_period("M")+1), formation=t.date().isoformat(),
                   fill=days[i+1].date().isoformat(), first_return=days[i+2].date().isoformat(),
                   end=d.rebal[d.rebal.get_loc(t)+1].date().isoformat(),
                   cohort=q.date().isoformat(), reset=int(reset), universe=int(pool.sum()),
                   no_entry=int((pool & ~w.valid).sum()), entries=int(active.sum()),
                   i_mix=mix.at[t, "i"], h_mix=mix.at[t, "h"])
        s6 = smooth.loc[t]
        targets = ibes_demand(prod, d, t, ib, s6, stocks[j, 1], out)
        old, carry = book_step(out, w, targets, old, carry)
        for prefix, mask in (("pool", active), ("cohort", survives & scores.loc[q].notna().to_numpy())):
            out[prefix+"_missing_days"] = int(w.missing_days[mask].sum())
            out[prefix+"_unknown"] = int(w.unknown[mask].sum())
            out[prefix+"_exit"] = int(w.exit[mask].sum())
            out[prefix+"_n"] = int(mask.sum())
        response = pd.Series(w.current, index=ids)
        stock_tests(out, d, t, z, ib, s6, response.loc[active])
        issue_tests(out, cohort, response.loc[survives])
        records.append(out)
        survives &= w.drift > 0  # also removes next fill-day events, only for the next row
    receipt["verified_targets"] = {"core": len(mix), "ibes": len(records),
                                   "quarter_including_seed": 1+sum(x["reset"] for x in records)}
    need(receipt["verified_targets"] == dict(core=130, ibes=130, quarter_including_seed=44),
         "冻结目标核对数量")
    return pd.DataFrame(records)


def series_keys():
    keys = [f"{k}_{v}" for k, names in COEFS.items() for v in names]
    keys += ["low_minus_high", "six_minus_raw"]
    keys += [f"{k}_{m}" for k in (*BOOKS, *PAIRS) for m in MEASURES]
    keys += [k+"_saving" for k in PAIRS]
    return keys


def nw(x, lag):
    u = x - x.mean()
    n = len(u)
    s = u @ u
    for j in range(1, lag+1):
        s += 2 * (1 - j/(lag+1)) * (u[j:] @ u[:-j])
    need(s >= -1e-12, "NW 协方差非正定")
    return math.sqrt(max(0., s) / (n*(n-1)))


def summarize(m):
    rows = []
    quarter = [k+"_"+v for k in ("issue", "split", "matched", "full") for v in COEFS[k]]
    for scope, data, names in (("monthly", m, series_keys()), ("reset", m.loc[m.reset.eq(1)], quarter)):
        for key in names:
            x = data[key].to_numpy(float)
            need(not np.isinf(x).any(), key)
            count = int(np.isfinite(x).sum())
            mean = np.nanmean(x) if count else np.nan
            for lag in (3, 4, 5):
                ok = count == len(x) and np.ptp(x) > 0
                se = nw(x, lag) if ok else np.nan
                stat = mean/se if se > 0 else np.nan
                rows.append(dict(scope=scope, metric=key, lag=lag, expected=len(x), n=count,
                                 mean=mean, se=se, t=stat, p=math.erfc(abs(stat)/math.sqrt(2)),
                                 lower=mean-1.959963984540054*se, upper=mean+1.959963984540054*se,
                                 primary=int(scope == "monthly" and key in PRIMARY),
                                 status="missing" if count < len(x) else ("ok" if se > 0 else "constant")))
    result = pd.DataFrame(rows)
    result["holm"] = np.nan
    for lag in (3, 4, 5):
        subset = result.loc[result.primary.eq(1) & result.lag.eq(lag), "p"].sort_values()
        need(len(subset) == len(PRIMARY), "主族")
        adjusted = (subset * np.arange(len(subset), 0, -1)).cummax().clip(upper=1.)
        result.loc[adjusted.index, "holm"] = adjusted
    return result


def equal(a, b, label):
    np.testing.assert_allclose(a, b, equal_nan=True, rtol=1e-9, atol=2e-12, err_msg=label)


def audit_months(m):
    need(m.month.tolist() == (FORM+1).astype(str).tolist(), "实现月不完整")
    d = {k: pd.DatetimeIndex(pd.to_datetime(m[k]))
         for k in ("formation", "fill", "first_return", "end", "cohort")}
    need(d["formation"].to_period("M").equals(FORM)
         and all(d[k].to_period("M").equals(FORM+1) for k in ("fill", "first_return", "end"))
         and (d["formation"] < d["fill"]).all() and (d["fill"] < d["first_return"]).all()
         and (d["first_return"] <= d["end"]).all()
         and d["end"][:-1].equals(d["formation"][1:])
         and d["cohort"].to_period("M").tolist() == [m - m.month % 3 for m in FORM]
         and (d["cohort"] <= d["formation"]).all(), "日期或季度顺序")
    reset = (FORM.month % 3 == 0)
    need(np.array_equal(m["reset"].values, reset.astype(int)) and sum(reset) == 43
         and d["cohort"][reset].equals(d["formation"][reset])
         and (m.groupby("cohort").size() <= 3).all(), "季度标记")
    equal(m.i_mix + m.h_mix, 1., "IH 系数和")
    need((m[["i_mix", "h_mix"]].to_numpy() <= .6+1e-12).all(), "IH 上限")
    equal(m.universe, m.entries + m.no_entry, "入场")
    equal(m.entries, m.pool_n, "总体覆盖")
    counts = m.filter(regex=r"_(missing_days|exit|unknown|blocked|carried|traded|n|eligible)$")
    need(np.isfinite(counts).all().all() and (counts >= 0).all().all()
         and (counts % 1 == 0).all().all(), "诊断计数")
    for group in ("cohort", "pool"):
        need((m[group+"_unknown"] <= m[group+"_exit"]).all()
             and (m[group+"_exit"] <= m[group+"_n"]).all(), "退出计数")
    equal(m.core_eligible, m.low_eligible + m.high_eligible + m.attention_missing, "覆盖分层")
    equal(m.low_minus_high, m.low_ih - m.high_ih, "低减高")
    equal(m.six_minus_raw, m.ibes_six_six - m.ibes_raw_raw, "平滑减原始")
    equal(m.ibes_six_n, m.ibes_raw_n, "IBES 配对")
    equal(m.ibes_six_n, m.ibes_joint_n, "IBES 联合")
    equal(m.issue_n, m.split_n, "发行拆分")
    equal(m.full_n, m.matched_n, "控制样本")
    need((m.full_n <= m.split_n).all() and (m.split_n <= m.cohort_n).all()
         and (m.common_available <= m.raw_available).all(), "样本嵌套")
    for k in ("split", "full"):
        equal(m[k+"_n"], sum(m[k+"_"+s+"_count"] for s in ("contract","expand","flat")), k)
    for k, fields in COEFS.items():
        ok = m[k+"_status"].eq("ok")
        need(m[k+"_status"].isin(["few", "rank", "ok"]).all()
             and (m[k+"_n"] <= m[k+"_eligible"]).all() and (m.loc[ok, k+"_n"] >= 50).all(), k)
        for field in fields:
            need(np.array_equal(np.isfinite(m[k+"_"+field]), ok), k+" 缺失状态")
    for k in BOOKS:
        def v(name):
            return m[k+"_"+name].to_numpy(float)
        need(np.isfinite(m[[k+"_"+s for s in (*MEASURES, "current", "prior_bridge", "next_bridge")]]
                         .to_numpy()).all() and (v("volume") >= 0).all(), k)
        equal(v("prior_bridge"), np.r_[0., v("next_bridge")[:-1]], k+" 跨期资本")
        equal(v("next_bridge")[-1], 0., "截尾")
        equal(v("gross"), v("current")+v("prior_bridge"), k+" 毛损益")
        equal(v("fee"), v("volume")/1000., k+" 成交费用")
        equal(v("gross"), v("after_fee")+v("fee"), k+" 静态扣费")
        equal(v("empty"), ((v("long") == 0) & (v("short") == 0)).astype(float), k+" 空信号")
    need(m.six_empty.sum() == 0, "IBES6 覆盖")
    for k, (a, b) in PAIRS.items():
        for field in MEASURES:
            equal(m[k+"_"+field], m[a+"_"+field]-m[b+"_"+field], k+" 配对 "+field)
        equal(m[k+"_saving"], -m[k+"_volume"]/1000., k+" 节省")
        equal(m[k+"_after_fee"], m[k+"_gross"]+m[k+"_saving"], k+" 分解")


def check_summary(m, table):
    """Independent covariance via the Bartlett matrix, not the lag-sum implementation."""
    from statistics import NormalDist
    keys = ["scope", "metric", "lag"]
    need(not table.duplicated(keys).any(), "汇总重复")
    lookup = table.set_index(keys)
    expected = set()
    zcrit = NormalDist().inv_cdf(.975)
    quarter = ["issue_score", "split_contract", "split_expand", "matched_contract",
               "matched_expand", "full_contract", "full_expand"]
    for lag in range(3, 6):
        family = {}
        for scope, frame, names in (("monthly", m, series_keys()),
                                    ("reset", m.iloc[2::3], quarter)):
            n = len(frame)
            ix = np.arange(n)
            kernel = np.maximum(0., 1.-np.abs(ix[:, None]-ix)/(lag+1.))
            for key in names:
                index = (scope, key, lag)
                expected.add(index)
                row = lookup.loc[index, :]
                arr = frame[key].dropna().to_numpy(float)
                mu = math.fsum(arr)/len(arr) if len(arr) else np.nan
                se = t = p = np.nan
                if len(arr) == n and max(arr) != min(arr):
                    diff = arr-mu
                    se = math.sqrt(float(diff @ kernel @ diff)/(n-1)/n)
                    if se > 0:
                        t = mu/se
                        p = 2*NormalDist().cdf(-abs(t))
                need(row.expected == n and row.n == len(arr) and row.status ==
                     ("missing" if len(arr) < n else "ok" if se > 0 else "constant"), key)
                equal([row["mean"], row.se, row.t, row.p, row.lower, row.upper],
                      [mu, se, t, p, mu-zcrit*se, mu+zcrit*se], str(index))
                if scope == "monthly" and key in PRIMARY:
                    need(row.primary == 1, key)
                    family[key] = p
                else:
                    need(row.primary == 0 and pd.isna(row.holm), key)
        need(set(family) == set(PRIMARY), "主检验不全")
        for name, p in family.items():
            # At each distinct p, use the number not yet rejected, including missing slots.
            adjusted = np.nan
            if np.isfinite(p):
                adjusted = min(1., max(x*(8-sum(v < x for v in family.values()))
                                      for x in family.values() if x <= p))
            equal(lookup.loc[("monthly", name, lag), "holm"], adjusted, "Holm "+name)
    need(expected == set(lookup.index), "汇总键不符")


def run():
    need(not OUT.exists(), "mech 已存在，请先另行归档；不会覆盖")
    info = dict(strategy="four_iv_k6_r1", python=sys.version.split()[0], numpy=np.__version__,
                pandas=pd.__version__, scope="signal_diagnostics_only", inference="pending")
    m = monthly(info)
    audit_months(m)
    table = summarize(m)
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        stage = Path(tmp)/"mech"
        stage.mkdir()
        m.to_csv(stage/"monthly.csv", index=False)
        table.to_csv(stage/"summary.csv", index=False)
        info["outputs"] = {name: sha(stage/name) for name in ("monthly.csv", "summary.csv")}
        write_json(stage/"manifest.json", info)
        stage.rename(OUT)
    print("已保存聚合结果；另起进程 --verify 后再引用。")


def verify():
    path = OUT/"manifest.json"
    info = read_json(path)
    need(info["strategy"] == "four_iv_k6_r1" and info["verified_targets"] ==
         dict(core=130, ibes=130, quarter_including_seed=44), "发生版本变化")
    for source in (Path(__file__).resolve(), PROTOCOL):
        need(info["sources"][source.relative_to(ROOT).as_posix()] == sha(source), "代码或登记改变")
    for name in ("monthly.csv", "summary.csv"):
        need(sha(OUT/name) == info["outputs"][name], name+" 已变更")
    m, table = (pd.read_csv(OUT/name, float_precision="round_trip")
                for name in ("monthly.csv", "summary.csv"))
    audit_months(m)
    check_summary(m, table)
    status = dict(status="PASS", manifest_sha256=sha(path), months=len(m), summaries=len(table),
                  missing_or_constant=int(table.status.ne("ok").sum()),
                  scope="只复核保存的聚合月表、差值和统计，不独立重建逐券信号")
    receipt = OUT/"audit.json"
    if receipt.exists():
        need(read_json(receipt) == status, "已有不同复核签名")
    else:
        write_json(receipt, status)
    print(status)


def test():
    """Only synthetic inputs: timing, missing marks, event boundary, FWL and inference."""
    r = np.array([[.95, .45, 0.], [.1, np.nan, .1], [.2, .05, -.1], [9., .1, .1]])
    ev = np.zeros_like(r, dtype=bool)
    ev[2, 0] = ev[3, 1] = True
    er = np.full_like(r, np.nan)
    er[2, 0] = -.5
    valid = ~ev
    valid[0, 2] = False
    w = window((r, er, ev, valid), 0, 2)
    equal(w.current, [-.34, .05, -.01], "不计成交日，退市复合")
    equal(w.drift, [0., 0., 1.089], "事件清仓与桥")
    equal(w.missing_days, [0, 1, 0], "缺价保留")
    end = window((r, er, ev, valid), 0, 2, final=True)
    equal(end.carry, np.zeros(3), "末期截断")
    equal(end.drift, [0., 1.05, .99], "不强平")
    old = np.tile([0., 0., .25], (3, 1))
    book = {}
    after, bridge = book_step(book, w, np.tile([1., -1., 0.], (3, 1)), old, np.zeros(3))
    equal([book["six_gross"], book["six_volume"], book["six_fee"]], [-.3925, 2., .002], "无价续仓")
    equal(after[:, 2], np.full(3, .25*1.089/.6075), "漂移")
    equal(bridge, np.full(3, (-.105+.02475)/.6075), "跨月分母")
    rng = np.random.default_rng(411)
    x = pd.DataFrame(rng.normal(size=(160, 5)), columns=BASE+["contract", "expand"])
    sector = pd.Series(np.repeat(np.arange(8), 20))
    y = sector + .2*x.contract - .3*x.expand + x.mom
    out = {}
    fit(out, "full", x, y.iloc[:-4], sector)
    equal([out["full_contract"], out["full_expand"]], [.2, -.3], "行业内回归")
    fit(out, "full", x.assign(expand=x.contract), y, sector)
    need(out["full_status"] == "rank" and np.isnan(out["full_contract"]), "秩亏不可用")
    mock = pd.DataFrame({k: rng.normal(size=130) for k in series_keys()})
    mock["reset"] = (FORM.month % 3 == 0).astype(int)
    mock.loc[21, "joint_h"] = np.nan
    mock["allraw_volume"] = 1.
    check_summary(mock, summarize(mock))
    print("合成轻测通过")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    for key in ("test", "run", "verify"):
        group.add_argument("--"+key, action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.test:
            test()
        elif args.verify:
            verify()
        else:
            run()
