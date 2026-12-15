"""WQ40 季度目标的形成窗与三期毛损益。由主程序传入已有面板，见 FLOW.md。"""
from itertools import islice

import numpy as np
import pandas as pd

SPECS = ("pit", "raw", "original", "weighted")
GROUPS = ("down_up", "up_down", "other", "unknown")
WINDOWS = (("train", "2005-01", "2009-12"), ("validation", "2010-01", "2014-12"),
           ("development", "2015-02", "2025-11"))
EPS = 1e-12


def _require(ok, msg):
    if not ok:
        raise ValueError("WQ40: " + msg)


def _period(entry, exit_date):
    for label, lo, hi in WINDOWS:
        if lo <= entry.strftime("%Y-%m") <= exit_date.strftime("%Y-%m") <= hi:
            return label
    return None


def _features(rh, rv):
    import flow

    paired = np.isfinite(rh) & np.isfinite(rv)
    p, v = (np.where(paired, a, np.nan) for a in (rh, rv))
    dp, dv = flow._half_change(p), flow._half_change(v)
    group = np.select([~np.isfinite(dp + dv), (dp < -EPS) & (dv > EPS),
                       (dp > EPS) & (dv < -EPS)], ["unknown", "down_up", "up_down"], "other")
    # 成交量高低按单股自己的十天划分，与前五日、后五日的时间切分无关。
    med = np.full(v.shape[1], np.nan)
    ok = paired.sum(axis=0) >= 8
    med[ok] = np.nanmedian(v[:, ok], axis=0)

    def avg(mask):
        n = mask.sum(axis=0)
        return np.where(mask, p, 0.).sum(axis=0) / np.where(n, n, np.nan)

    gap = avg(v > med) - avg(v < med)
    return pd.DataFrame(dict(group=group, dp=dp, dv=dv, gap=gap))


def _window(d, cal, data, scores, j):
    import flow

    end = cal.idx[j]
    span = slice(end - 9, end + 1)
    ref = np.searchsorted(cal.idx, np.arange(end - 9, end + 1), side="right") - 1
    _require(ref[0] >= 0 and ref[-1] == j, "月末名单不足")
    pool = d.univ.iloc[ref].to_numpy(dtype=bool, na_value=False)
    idx = np.flatnonzero(pool[-1])
    h, rh = flow._window_side(data.high.iloc[span].to_numpy(), pool, idx)
    v, rv = flow._window_side(data.vol.iloc[span].to_numpy(), pool, idx)
    check = flow._scores(h, v, rh, rv)
    for key in SPECS:
        expected = np.full(len(cal.cols), np.nan)
        expected[idx] = check[key]
        np.testing.assert_allclose(scores[key].iloc[j].to_numpy(), expected, rtol=0,
                                   atol=EPS, equal_nan=True, err_msg=f"{key} {cal.dates[j]}")
    features = _features(rh, rv)
    features.index = cal.cols[idx]
    return features


def _path(cal, j, loc, initial):
    # 初始绝对名义按整侧一元计。没有成交的份额保持为零。
    value = initial
    for age in (1, 2, 3):
        i = j + age - 1
        gain = value * cal.gain[i][loc]
        end = value * cal.drift[i][loc]
        np.testing.assert_allclose(end - value, gain, atol=EPS, rtol=EPS)
        yield age, value, gain, end
        value = end


def _rows(cal, j, period, clocks, key, score, target, filled, features):
    from analysis4 import decay

    t = cal.dates[j]
    # 首个起点、三个年龄、每期十组。限制末日，避免衰减函数取第四期。
    ref = {(r["age"], r["bucket"]): r
           for r in islice(decay(cal, score, key, cal.dates[j:j + 3]), 30)}
    _require(len(ref) == 30 and all(r["formation_date"] == t for r in ref.values()),
             "衰减参照日期")
    for side, sign, bucket in (("long", 1, 10), ("short", -1, 1)):
        names = target.index[sign * target > 0]
        loc = cal.cols.get_indexer(names)
        _require(len(names) > 0 and (loc >= 0).all(), f"{key} {t} {side} 目标缺失")
        initial = sign * filled.loc[names].to_numpy()
        np.testing.assert_allclose(initial, cal.valid[j][loc] / len(names), rtol=0, atol=EPS)
        f = features.loc[names]
        masks = {}
        for group in GROUPS:
            mask = f.group.eq(group).to_numpy()
            g = f.loc[mask]
            masks[group] = (mask, dict(n=len(g), filled=int((initial[mask] > 0).sum()),
                dp=g.dp.mean(), dv=g.dv.mean(), gap=g.gap.mean(), gap_n=int(g.gap.count()),
                low_n=int((g.gap < -EPS).sum())))
        for age, start, gain, end in _path(cal, j, loc, initial):
            r = ref[age, bucket]
            side_pnl = sign * r["increment"]
            _require(r["n"] == len(names) and abs(r["observed"] - initial.sum()) < EPS
                     and abs(side_pnl - sign * gain.sum()) < EPS, f"{key} {t} 衰减对账")
            for group, (mask, stats) in masks.items():
                contribution = sign * gain[mask].sum()
                n = stats["n"]
                yield dict(period=period, spec=key, formation_date=t, side=side, group=group,
                    age=age, start_close=clocks[age-1], end_close=clocks[age], **stats,
                    side_n=r["n"], side_filled=round(r["observed"] * r["n"]), side_pnl=side_pnl,
                    start_value=start[mask].sum(), end_value=end[mask].sum(),
                    contribution=contribution, unit_pnl=contribution * len(names) / n if n else np.nan)

def _tables(m):
    by = ["period", "spec", "side", "age"]
    cohort = by + ["formation_date"]
    total_low = m.groupby(cohort).low_n.transform("sum")
    detail = m.assign(share=m.n / m.side_n, low_share=m.low_n / total_low.where(total_low > 0))
    summary = detail.groupby(by + ["group"], as_index=False).agg(
        quarters=("n", "size"), nonempty=("unit_pnl", "count"), targets=("n", "sum"),
        filled=("filled", "sum"), gap_n=("gap_n", "sum"), low_n=("low_n", "sum"),
        share=("share", "mean"), low_share=("low_share", "mean"), dp=("dp", "mean"),
        dv=("dv", "mean"), gap=("gap", "mean"), unit_pnl=("unit_pnl", "mean"),
        contribution=("contribution", "mean"), side_pnl=("side_pnl", "mean"))
    wide = m.pivot(index=cohort, columns="group", values="unit_pnl")
    comparisons = []
    for other in ("up_down", "other"):
        diff = wide.down_up - wide[other]
        paired = pd.DataFrame(dict(diff=diff, win=diff.gt(0).astype(float).where(diff.notna())))
        comparisons.append(paired.groupby(level=by).agg(
            pairs=("diff", "count"), mean_diff=("diff", "mean"), win_rate=("win", "mean")
        ).reset_index().assign(ref=other))
    return summary, pd.concat(comparisons, ignore_index=True)


def collect(d, cal, data, scores, weights, books, out):
    """在主程序已初始化的 four_sleeves 导入环境内调用。"""
    days, cols = d.close.index, d.close.columns
    ends = np.flatnonzero(~days.to_period("M").duplicated(keep="last"))
    _require(cal.d is d and days.is_unique and days.is_monotonic_increasing and cols.is_unique
             and cal.cols.equals(cols) and np.array_equal(cal.idx, ends)
             and days[ends].equals(d.rebal) and cal.dates.equals(d.rebal[:-1])
             and (np.diff(d.rebal.to_period("M").asi8) == 1).all(), "交易日历或月末不一致")
    for a in (data.high, data.vol, d.ret):
        _require(a.index.equals(days) and a.columns.equals(cols), "日频面板错位")
    for key in SPECS:
        for a in (d.univ, scores[key]):
            _require(a.index.equals(d.rebal) and a.columns.equals(cols), "月末面板错位")

    rows, counts = [], dict.fromkeys((label for label, _, _ in WINDOWS), 0)
    for j, t in enumerate(cal.dates):
        if t.month % 3 or j + 3 >= len(cal.idx) or cal.idx[j + 3] + 1 >= len(days):
            continue
        clocks = days[cal.idx[j:j + 4] + 1]
        period = _period(clocks[0], clocks[-1])
        if period is None:
            continue
        counts[period] += 1
        features = _window(d, cal, data, scores, j)
        for key in SPECS:
            rows.extend(_rows(cal, j, period, clocks, key, scores[key], weights[key][t],
                              books[key][t].target, features))
    _require(counts == dict(train=19, validation=19, development=42), f"完整季度 {counts}")
    monthly = pd.DataFrame(rows)
    summary, pairs = _tables(monthly)
    _require((len(monthly), len(summary), len(pairs)) == (7680, 288, 144), "分组缺失")
    out.mkdir(parents=True, exist_ok=True)
    for name, frame in (("monthly", monthly), ("summary", summary), ("pairs", pairs)):
        frame.to_csv(out / f"flow_{name}.csv", index=False, date_format="%Y-%m-%d")


def selftest():
    """仅使用合成数组。由主程序在统一审查后调用。"""
    from types import SimpleNamespace

    up = np.arange(1., 11.) / 10
    down = up[::-1]
    p = np.stack([down, up, up, down, down], axis=1)
    v = np.stack([up, down, up, up, np.ones(10)], axis=1)
    p[0, 3] = v[1, 3] = np.nan  # 共八对，前半却只有三对
    f = _features(p, v)
    _require(f.group.tolist() == ["down_up", "up_down", "other", "unknown", "other"],
             "时间反转或半窗缺失")
    np.testing.assert_allclose(f.gap.iloc[:3], [-.5, -.5, .5])
    _require(np.isnan(f.gap.iloc[4]) and np.isnan(f.dp.iloc[3]), "并列与缺测")
    for start, stop, label in (("2005-01-03", "2005-04-01", "train"),
                               ("2009-10-01", "2010-01-04", None),
                               ("2010-01-04", "2010-04-01", "validation"),
                               ("2015-01-02", "2015-04-01", None),
                               ("2015-04-01", "2015-07-01", "development"),
                               ("2025-10-01", "2026-01-02", None)):
        _require(_period(pd.Timestamp(start), pd.Timestamp(stop)) == label, "分段")
    gain = np.array([[.1, .9, -1.], [.2, .9, 2.], [-.5, .9, .1]])
    cal = SimpleNamespace(gain=gain, drift=1 + gain)
    path = list(_path(cal, 0, np.arange(3), np.array([1., 0., 1.]) / 3))
    np.testing.assert_allclose([x[2].sum() for x in path], np.array([-.9, .22, -.66]) / 3)
    np.testing.assert_allclose(path[-1][-1], [.22, 0., 0.])
