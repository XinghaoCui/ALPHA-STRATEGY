"""WQ40 信号层。接口、候选及逐日参照规则见同目录 flow.md。"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd

import alpha_ops as ops


class _Panels(NamedTuple):
    high: pd.DataFrame
    vol: pd.DataFrame


_CANDIDATES = frozenset({"pit", "original", "raw", "weighted", "pit5", "pit21", "pit42"})
_LABELS = {
    "pit": "双秩负相关，10日，当时已知月末池",
    "original": "论文原式，10日原值负相关乘最高价标准差分位",
    "raw": "10日原值负相关",
    "weighted": "10日双秩负相关乘最高价标准差分位",
    "pit5": "5日双秩负相关",
    "pit21": "21日双秩负相关",
    "pit42": "42日双秩负相关",
    "formation": "形成日名单固定回看10日，双秩负相关",
    "hrank": "10日最高价秩与原成交量负相关",
    "vrank": "10日原最高价与成交量秩负相关",
    "hrank_w": "10日仅排最高价的负相关乘最高价标准差分位",
    "vrank_w": "10日仅排成交量的负相关乘最高价标准差分位",
    "pit_full": "共同完整10日样本，双秩负相关",
    "original_full": "共同完整10日样本，论文原式",
    "level": "10日原值负相关乘平均最高价分位",
    "relative": "10日原值负相关乘最高价变异系数分位",
    "pit_flip": "双秩10日反号安慰剂",
    "original_flip": "论文原式10日反号安慰剂",
    "original5": "论文原式改为5日",
    "original21": "论文原式改为21日",
    "original42": "论文原式改为42日",
    "price": "仅最高价秩，前5日均值减后5日均值",
    "volume": "仅成交量秩，后5日均值减前5日均值",
    "lag1": "双秩10日窗口整体滞后一个交易日",
}


def load(d) -> _Panels:
    """全样本只读一次。原始精度和列顺序与生产版一致，不预计算秩。"""
    from data_loader import load_crsp

    days, cols = d.close.index, d.close.columns
    px = load_crsp(columns=["permno", "date", "high", "vol"], float32=True,
                   start=days.min(), end=days.max(), permnos=cols.tolist())

    def wide(field):
        panel = px.pivot(index="date", columns="permno", values=field)
        return panel.reindex(index=days, columns=cols).astype(np.float32)

    return _Panels(wide("high"), wide("vol"))


def _production_score(high, vol):
    """生产 C1 的固定截面十日公式。legacy 与 formation 仅改变输入列。"""
    rh = np.stack([ops.cs_rank(row) for row in high])
    rv = np.stack([ops.cs_rank(row) for row in vol])
    return -ops.ts_corr(rh, rv, min_obs=8)


def _legacy(d, ends, members, high, vol):
    """逐行复刻 characteristics_alpha4.crsp_daily_chars_alpha4 的 C1。"""
    out = np.full((len(ends), high.shape[1]), np.nan)
    for j, i in enumerate(ends):
        idx = np.flatnonzero(members[j])
        if i < 9 or idx.size < 10:
            continue
        # 仅本对照允许在曾经入池的全部列上排名。两侧独立排，之后才配对。
        out[j, idx] = _production_score(high[i - 9:i + 1], vol[i - 9:i + 1])[idx]
    return pd.DataFrame(out, index=d.rebal, columns=d.close.columns, copy=False)


def _window_side(values, pool, idx):
    # 先用各日已知名单排名，再取形成日股票。退出者仍参与退出前的排名。
    masked = np.where(pool & np.isfinite(values), values, np.nan)
    ranks = np.stack([ops.cs_rank(row)[idx] for row in masked])
    return np.ascontiguousarray(masked[:, idx], dtype=float), ranks


def _neg_corr(x, y, minimum):
    score = -ops.ts_corr(x, y, min_obs=minimum)
    # 重复的小数秩求均值时可能有舍入误差，常数序列的相关系数仍应缺失。
    paired = np.isfinite(x) & np.isfinite(y)
    for side in (x, y):
        lo = np.min(side, axis=0, where=paired, initial=np.inf)
        hi = np.max(side, axis=0, where=paired, initial=-np.inf)
        score[lo >= hi] = np.nan
    return score


def _high_stats(h, minimum):
    """按最高价自身有效日计算，避免成交量缺失改变乘子的截面参照。"""
    valid = np.isfinite(h).sum(axis=0) >= minimum
    mean = np.full(h.shape[1], np.nan)
    std = np.full_like(mean, np.nan)
    mean[valid] = np.nanmean(h[:, valid], axis=0)
    std[valid] = np.nanstd(h[:, valid], axis=0, ddof=1)
    return mean, std


def _half_change(ranks):
    def mean5(block):
        count = np.isfinite(block).sum(axis=0)
        return np.nansum(block, axis=0) / np.where(count >= 4, count, np.nan)

    return mean5(ranks[-5:]) - mean5(ranks[-10:-5])


def _scores(h, v, rh, rv):
    """单个形成日，数组只含当期股票，秩已在各历史日的完整参照池中算好。"""
    result = {}
    for window, minimum in ((5, 4), (10, 8), (21, 17), (42, 34)):
        if len(h) < window:
            continue
        x, y = h[-window:], v[-window:]
        a, b = rh[-window:], rv[-window:]
        raw = _neg_corr(x, y, minimum)
        pit = _neg_corr(a, b, minimum)
        mean, std = _high_stats(x, minimum)
        weight = ops.cs_rank(std)
        original = raw * weight
        if window != 10:
            result[f"pit{window}"] = pit
            result[f"original{window}"] = original
            continue

        hrank = _neg_corr(a, y, minimum)
        vrank = _neg_corr(x, b, minimum)
        complete = np.all(np.isfinite(x) & np.isfinite(y), axis=0)
        common = complete & np.isfinite(pit) & np.isfinite(original)
        relative = std / np.where(mean > 0, mean, np.nan)
        result.update(
            pit=pit, original=original, raw=raw, weighted=pit * weight,
            hrank=hrank, vrank=vrank, hrank_w=hrank * weight, vrank_w=vrank * weight,
            pit_full=np.where(common, pit, np.nan),
            original_full=np.where(common, original, np.nan),
            level=raw * ops.cs_rank(mean), relative=raw * ops.cs_rank(relative),
            pit_flip=-pit, original_flip=-original,
            price=-_half_change(a), volume=_half_change(b),
        )
    if len(h) >= 11:
        result["lag1"] = _neg_corr(rh[-11:-1], rv[-11:-1], 8)
    return result


def variants(d, data):
    """依次产出 (英文键, 中文描述, 可参选, 月末浮点打分表)。"""
    days, cols = d.close.index, d.close.columns
    if not (days.is_monotonic_increasing and days.is_unique and cols.is_unique
            and d.rebal.is_monotonic_increasing and d.rebal.is_unique
            and d.univ.index.equals(d.rebal) and d.univ.columns.equals(cols)):
        raise ValueError("交易日、形成日及股票池标签必须唯一且按顺序对齐")
    ends = days.get_indexer(d.rebal)
    if (ends < 0).any():
        raise ValueError("形成日必须在当前交易日历内")

    def prefix(panel):
        block = panel.iloc[:len(days)]
        if not block.index.equals(days) or not block.columns.equals(cols):
            raise ValueError("原料必须与当前交易日历前缀和证券列逐项一致")
        return block.to_numpy(copy=False)

    high, vol = prefix(data.high), prefix(data.vol)
    members = d.univ.to_numpy(dtype=bool, na_value=False)
    yield "legacy", "生产复核，10日全期曾入池列双秩负相关", False, _legacy(
        d, ends, members, high, vol
    )

    # side=right 使月末当日收盘即可使用新名单；首个月末之前无名单。
    asof = np.searchsorted(ends, np.arange(len(days)), side="right") - 1
    rows = []
    for j, i in enumerate(ends):
        idx = np.flatnonzero(members[j])
        if idx.size < 10 or i < 4:
            continue
        span = slice(max(0, i - 41), i + 1)
        ref = asof[span]
        pool = np.zeros((len(ref), len(cols)), dtype=bool)
        known = ref >= 0
        pool[known] = members[ref[known]]
        h, rh = _window_side(high[span], pool, idx)
        v, rv = _window_side(vol[span], pool, idx)
        scores = _scores(h, v, rh, rv)
        if i >= 9:
            # 形成日已知的同一批股票回看原值，新进者的历史也参与排名。
            scores["formation"] = _production_score(
                high[i - 9:i + 1][:, idx], vol[i - 9:i + 1][:, idx]
            )
        rows.append((j, idx, scores))

    # 只缓存池内向量，按需展开一张宽表，并释放已交付的向量。
    for key, label in _LABELS.items():
        out = np.full((len(ends), len(cols)), np.nan)
        for j, idx, scores in rows:
            if key in scores:
                out[j, idx] = scores.pop(key)
        yield key, label, key in _CANDIDATES, pd.DataFrame(
            out, index=d.rebal, columns=cols, copy=False
        )


def selftest():
    """仅用合成面板。缩短月末间隔，以覆盖窗口边界及换池当日。"""
    from types import SimpleNamespace
    from unittest.mock import patch

    rng = np.random.default_rng(40)
    days = pd.bdate_range("2009-10-01", periods=63, name="date")
    cols = pd.Index(range(100, 114), name="permno")
    dates = days[[0, 8, 9, 10, 19, 20, 40, 41, 52, 62]]
    close = pd.DataFrame(10., index=days, columns=cols)
    univ = pd.DataFrame(True, index=dates, columns=cols)
    univ.iloc[:7, -1] = False
    univ.iloc[7:, -2] = False
    univ.iloc[-1, 9:] = False
    d = SimpleNamespace(close=close, rebal=dates, univ=univ)
    h = rng.uniform(10, 21, size=close.shape)
    v = rng.integers(1, 11, size=close.shape).astype(float) * 100
    h[:10, 0], v[:10, 0] = np.arange(10, 20), np.arange(10, 0, -1) * 100
    h[:2, 1:3], v[2, 1] = np.nan, np.nan  # 第 1、2 列分别有 7、8 对
    h[:10, 3] = 15
    h[0, 4:6] = [12., 12. + 1e-9]  # float32 入库后并列
    h[:41, -1] = np.where(np.arange(41) % 2, 1., 50.)
    v[:41, -1] = np.where(np.arange(41) % 3, 2000., 1.)
    rows = pd.DataFrame({"date": days.repeat(len(cols)), "permno": np.tile(cols, len(days)),
                         "high": h.ravel(), "vol": v.ravel()})
    with patch("data_loader.load_crsp", return_value=rows.iloc[::-1]) as reader:
        data = load(d)
        reader.assert_called_once()
        assert reader.call_args.kwargs["float32"] is True
    assert data.high.iat[0, 4] == data.high.iat[0, 5]

    def collect(panel, inputs):
        signals, candidates = {}, []
        for key, label, allowed, frame in variants(panel, inputs):
            assert key not in signals and label and type(allowed) is bool
            assert frame.index.equals(panel.rebal) and frame.columns.equals(panel.close.columns)
            assert frame.to_numpy().dtype == np.float64 and not np.isinf(frame.to_numpy()).any()
            assert not frame.where(~panel.univ).notna().any().any()
            if len(panel.close) < 42 and key in ("pit42", "original42"):
                assert frame.isna().all().all()
            else:
                assert frame.notna().any().any(), key
            signals[key] = frame
            if allowed:
                candidates.append(key)
        assert len(signals) == 25
        assert candidates == ["pit", "original", "raw", "weighted", "pit5", "pit21", "pit42"]
        return signals

    scores = collect(d, data)
    # 以 pandas 独立重建逐日名单、百分位及相关。在换池日也检查退出者的历史贡献。
    pool = univ.reindex(days, method="ffill")
    for end in (9, 41):
        window = slice(end - 9, end + 1)
        t = days[end]
        high, vol = (panel.iloc[window].astype(float) for panel in data)

        def rank(frame):
            return frame.rank(axis=1, pct=True, method="average")

        def reference(x, y):
            count = (x.notna() & y.notna()).sum()
            with np.errstate(invalid="ignore", divide="ignore"):
                return (-x.corrwith(y)).where((count >= 8) & univ.loc[t])

        def check(key, expected):
            np.testing.assert_allclose(scores[key].loc[t], expected, atol=1e-12, rtol=0,
                                       equal_nan=True, err_msg=key)

        check("legacy", reference(rank(high), rank(vol)))
        fixed = univ.loc[t].index[univ.loc[t]]
        check("formation", reference(rank(high[fixed]), rank(vol[fixed])).reindex(cols))
        high, vol = high.where(pool.iloc[window]), vol.where(pool.iloc[window])
        rh, rv = rank(high), rank(vol)
        std = high.std(ddof=1).where((high.count() >= 8) & univ.loc[t])
        mean = high.mean().where(std.notna())
        for plain, weighted, x, y in (("raw", "original", high, vol),
                                      ("hrank", "hrank_w", rh, vol),
                                      ("vrank", "vrank_w", high, rv),
                                      ("pit", "weighted", rh, rv)):
            ref = reference(x, y)
            check(plain, ref)
            check(weighted, ref * std.rank(pct=True))
        check("level", reference(high, vol) * mean.rank(pct=True))
        check("relative", reference(high, vol) * (std / mean).rank(pct=True))
        both = (high.count() == 10) & (vol.count() == 10)
        both &= reference(rh, rv).notna() & reference(high, vol).notna()
        check("pit_full", reference(rh, rv).where(both))
        check("original_full", (reference(high, vol) * std.rank(pct=True)).where(both))

    assert scores["raw"].iat[2, 0] == 1.
    assert np.isnan(scores["legacy"].iat[2, 1]) and np.isfinite(scores["legacy"].iat[2, 2])
    assert np.isnan(scores["original_full"].iat[2, 2]) and np.isnan(scores["raw"].iat[2, 3])
    assert np.isnan(scores["pit"].iat[7, -1]) and np.isfinite(scores["pit"].iat[8, -1])
    assert np.isfinite(scores["formation"].iat[7, -1])
    for key, first in (("legacy", 2), ("pit", 2), ("lag1", 3), ("pit21", 5), ("pit42", 7)):
        assert scores[key].iloc[:first].isna().all().all()
        assert scores[key].iloc[first].notna().any() and scores[key].iloc[-1].isna().all()
    for key in ("pit", "original"):
        pd.testing.assert_frame_equal(scores[key + "_flip"], -scores[key])
    np.testing.assert_allclose(scores["lag1"].iloc[3], scores["pit"].iloc[2], equal_nan=True)

    # 截断时仍传全量原料。删除未来才入池的整列，只有旧参照允许改变。
    cut = SimpleNamespace(close=close.iloc[:41], rebal=dates[:7], univ=univ.iloc[:7])
    early = collect(cut, data)
    smaller = SimpleNamespace(close=cut.close.iloc[:, :-1], rebal=cut.rebal,
                              univ=cut.univ.iloc[:, :-1])
    reduced = collect(smaller, _Panels(*(p.iloc[:, :-1] for p in data)))
    for key in scores:
        pd.testing.assert_frame_equal(early[key], scores[key].iloc[:7], check_exact=True)
        if key != "legacy":
            pd.testing.assert_frame_equal(early[key].iloc[:, :-1], reduced[key], check_exact=True)
    assert not np.allclose(early["legacy"].iloc[:, :-1], reduced["legacy"], equal_nan=True)
