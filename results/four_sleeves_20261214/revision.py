"""IBES 月度修订广度。调用方提供月末和证券轴，负责选股、成交和账本。"""
from __future__ import annotations

from collections.abc import Iterator
from typing import NamedTuple

import numpy as np
import pandas as pd

import research_ibes_alpha as ibes


class _Inputs(NamedTuple):
    breadth: pd.DataFrame
    count: pd.DataFrame
    neg_dispersion: pd.DataFrame


_Variant = tuple[str, str, bool, pd.DataFrame]
_SELECTABLE = frozenset({"base", "m3", "m12", "front"})
_H8_START = pd.Timestamp("2010-01-01")


def load(d) -> _Inputs:
    """单次流式读取生产快照。只留三张按 d 对齐的月表，不留原始行。"""
    dates, cols = d.rebal, d.close.columns
    if (not len(dates) or dates.hasnans or not dates.is_monotonic_increasing
            or not np.all(np.diff(dates.to_period("M").asi8) == 1)
            or cols.has_duplicates):
        raise ValueError("IBES requires consecutive monthly decisions and unique permnos")
    shape = (len(dates), len(cols))
    breadth, count, neg_disp = (np.full(shape, np.nan) for _ in range(3))
    positions = {p: i for i, p in enumerate(cols)}
    seen = set()
    # iter_ibes_monthly 与 H8 的 build_ibes_monthly 共用同一逐证券生成器。
    for block in ibes.iter_ibes_monthly(dates):
        j = positions.get(block["permno"].iat[0])
        if j is None:
            continue
        months = pd.DatetimeIndex(block["signal_month"])
        rows = dates.get_indexer(months)
        if j in seen or months.has_duplicates or (rows < 0).any():
            raise ValueError("IBES duplicate security-month or unexpected decision date")
        if not (pd.DatetimeIndex(block["source_date"]) < months).all():
            raise ValueError("IBES snapshot must precede the decision day")
        seen.add(j)
        breadth[rows, j] = block["revision_breadth"].to_numpy(dtype=float, na_value=np.nan)
        count[rows, j] = block["analyst_count"].to_numpy(dtype=float, na_value=np.nan)
        neg_disp[rows, j] = block["neg_dispersion"].to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(breadth).any():
        raise ValueError("No valid IBES breadth for the supplied dates and permnos")
    return _Inputs(*(pd.DataFrame(a, index=dates, columns=cols, copy=False)
                     for a in (breadth, count, neg_disp)))


def _weighted(raw: pd.DataFrame, valid: pd.DataFrame, *, recent: bool) -> pd.DataFrame:
    """六个自然月按月龄线性赋权，仅将有效观测的权重计入分母。"""
    x = raw.to_numpy()
    total = np.zeros_like(x)
    weight = np.zeros(x.shape, dtype=np.uint8)  # 上限 21
    for lag in range(min(6, len(x))):
        w = 6 - lag if recent else lag + 1
        v = x[:len(x) - lag]
        ok = np.isfinite(v)
        total[lag:] += np.where(ok, v, 0.0) * w
        weight[lag:] += ok * np.uint8(w)
    keep = valid.to_numpy()
    np.divide(total, weight, out=total, where=keep)
    total[~keep] = np.nan
    return pd.DataFrame(total, index=raw.index, columns=raw.columns, copy=False)


def _base(raw: pd.DataFrame) -> pd.DataFrame:
    # 保留 H8 的 float64 rolling 和当月有效条件。严格分位下不能提前舍入。
    return raw.rolling(6, min_periods=3).mean().where(raw.notna())


def _scores(data: _Inputs) -> Iterator[_Variant]:
    raw, count, neg_disp = data
    current = raw.notna()

    def emit(key, description, score):
        return key, description, key in _SELECTABLE, score

    base = _base(raw)
    yield emit("base", "H8 六个月上修广度，至少三期且当月有效", base)
    yield emit("m1", "当月上修广度", raw.copy())
    near = raw.rolling(3, min_periods=2).mean().where(current)
    yield emit("m3", "三个月上修广度，至少两期且当月有效", near)
    yield emit("m9", "九个月上修广度，至少五期且当月有效",
               raw.rolling(9, min_periods=5).mean().where(current))
    yield emit("m12", "十二个月上修广度，至少六期且当月有效",
               raw.rolling(12, min_periods=6).mean().where(current))

    # 两条纯滞后诊断连当月覆盖状态也不用。另在完全相同的股票月份上比较两段。
    yield emit("skip", "去当月，仅用滞后 1 至 5 个月的广度，至少三期",
               raw.shift(1).rolling(5, min_periods=3).mean())
    old = raw.shift(3).rolling(3, min_periods=2).mean()
    yield emit("old", "仅用滞后 3 至 5 个月的广度，至少两期", old)
    yield emit("near_pair", "共同覆盖，最近三个月广度", near.where(old.notna()))
    yield emit("old_pair", "共同覆盖，较早三个月广度", old.where(near.notna()))
    yield emit("accel", "共同覆盖，最近三个月减较早三个月", near - old)
    del near, old

    yield emit("cover5", "六个月广度，当月至少五位分析师", base.where(count.ge(5)))
    yield emit("full6", "六个月广度，六期均有效", base.where(current.rolling(6).sum().eq(6)))
    valid = base.notna()
    yield emit("front", "六个月广度，线性加重近期", _weighted(raw, valid, recent=True))
    yield emit("back", "六个月广度，线性加重远月", _weighted(raw, valid, recent=False))
    dispersion = neg_disp.where(np.isfinite(neg_disp))
    yield emit("disp", "当月负预测分歧度", dispersion)
    yield emit("agree", "六个月广度按当月预测分歧度收缩", base / (1.0 - dispersion))


def variants(d, data: _Inputs) -> Iterator[_Variant]:
    """先截断原料，再逐个输出 (英文键, 中文说明, 可参选, 月末×证券浮点分数)。"""
    dates, cols = d.rebal, d.close.columns
    n = len(dates)
    if not n or any(not x.index[:n].equals(dates) or not x.columns.equals(cols)
                    for x in data):
        raise ValueError("IBES requires a nonempty calendar prefix and unchanged permno order")
    cut = int(dates.searchsorted(_H8_START))
    # H8 的日历从 2010-01 开始。除 continuous 外同步预热，避免滚动浮点尾差改变并列。
    def segment(start, end):
        return _scores(_Inputs(*(x.iloc[start:end] for x in data)))

    if cut == 0 or cut == n:
        for key, label, eligible, signal in segment(0, n):
            # 调用方就地掩码时也不改变后续变体使用的中间量。
            yield key, label, eligible, signal.copy(deep=False)
    else:
        for left, right in zip(segment(0, cut), segment(cut, n), strict=True):
            if left[:3] != right[:3]:
                raise AssertionError("IBES variant order differs across periods")
            signal = pd.concat([left[3], right[3]], axis=0)
            signal.index = dates
            yield (*left[:3], signal)
    yield "continuous", "六个月上修广度，跨 2010 年连续滚动", False, _base(data.breadth.iloc[:n])


def selftest() -> None:
    """仅用合成快照走生产清洗、单次加载和两次生成。无文件读写。"""
    from types import SimpleNamespace
    from unittest.mock import patch

    dates = pd.date_range("2009-01-01", periods=18, freq="BME")
    cols = pd.Index([33, 11, 22, 44], name="permno")

    def panel(n):
        return SimpleNamespace(rebal=dates[:n], close=pd.DataFrame(index=dates[:n], columns=cols))

    def row(p, i, net, n=4, days=2, horizon=30):
        t = dates[i]
        return dict(permno=p, statpers=t - pd.Timedelta(days=days), fiscalp="QTR",
                    fpedats=t + pd.Timedelta(days=horizon), numest=n, numup=max(net, 0),
                    numdown=max(-net, 0), meanest=2., stdev=.2, score=2)

    # 11 的 7 至 12 月依次为 1、1/2、0、-1/2、-1/2、1。
    rows = [row(11, i, net) for i, net in enumerate([4]*6 + [4, 2, 0, -2, -2, 4] + [-4]*6)]
    rows += [row(11, 11, -4, days=0), row(11, 11, -4, horizon=60)]
    rows += [row(22, i, net, n=6) for i, net in [(6, 6), (9, -6), (11, 3)]]
    rows += [row(33, i, 4) for i in range(6, 12)] + [row(33, 11, -4)]
    source = pd.DataFrame(rows)
    with patch.object(ibes, "iter_parquet_slice", return_value=[source.iloc[:8], source.iloc[8:]]) as scan:
        data = load(panel(18))
        train = list(variants(panel(12), data))
        full = list(variants(panel(18), data))
        scan.assert_called_once()
        assert set(scan.call_args.kwargs["columns"]) == {
            "permno", "statpers", "fiscalp", "fpedats", "numest",
            "numup", "numdown", "meanest", "stdev", "score"}

    scores = {k: x for k, _, _, x in full}
    assert len(scores) == len(full) == 17
    assert [k for k, _, run, _ in full if run] == ["base", "m3", "m12", "front"]
    for a, b in zip(train, full, strict=True):
        assert a[:3] == b[:3] and type(a[2]) is bool
        x = b[3]
        assert x.index.equals(dates) and x.columns.equals(cols) and x.to_numpy().dtype.kind == "f"
        assert x[44].isna().all() and not np.isinf(x.to_numpy()).any()
        pd.testing.assert_frame_equal(a[3], x.iloc[:12], check_exact=True)
    expected = dict(base=.25, m1=1, m3=0, m9=.5, m12=.625, skip=.1, old=.5,
                    near_pair=0, old_pair=.5, accel=-.5, cover5=np.nan, full6=.25,
                    front=1/6, back=1/3, disp=-.1, agree=.25/1.1, continuous=.25)
    for k, value in expected.items():
        np.testing.assert_allclose(scores[k].at[dates[11], 11], value, atol=1e-14, err_msg=k)
    np.testing.assert_allclose(scores["base"][11].iloc[12:15], [np.nan, np.nan, -1])
    np.testing.assert_allclose(scores["continuous"][11].iloc[12:15], [-1/12, -1/3, -.5])
    pd.testing.assert_frame_equal(scores["continuous"].iloc[:12], scores["base"].iloc[:12],
                                  check_exact=True)
    for p, keys, values in [
        (22, ("base", "cover5", "full6", "front", "back", "near_pair", "old_pair"),
         (1/6, 1/6, np.nan, 0, .35, np.nan, np.nan)),
        (33, ("base", "m1", "skip", "old", "old_pair", "disp"),
         (np.nan, np.nan, 1, 1, np.nan, np.nan)),
    ]:
        np.testing.assert_allclose([scores[k].at[dates[11], p] for k in keys], values, atol=1e-14)
