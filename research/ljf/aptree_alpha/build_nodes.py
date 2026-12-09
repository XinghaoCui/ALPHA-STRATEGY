"""第 1 步：造 AP-tree 节点组合（Bryzgalova-Pelger-Zhu 思路，规模缩小）。

做法
  * 股票池：factors.prepare(top_univ=3000)（月末价格 >= 5 美元、按滞后市值前 3000），
    再要求本脚本用到的 6 个特征（size, mom, rev, bm, gp, ag）在当月全部非缺失（所有树共用
    同一股票集合，这样"同一路径"的节点在不同三元组里是完全相同的组合，可以按路径去重）。
  * 每个三元组 (size, a, b)：枚举所有深度 <= DEPTH 的分裂顺序（每层可以选三个特征中任一个，
    允许重复），每个节点在当月"节点内部"按该特征中位数对半切（条件排序）。
    节点由路径唯一确定，例如 size_L>bm_H>mom_H；不同树、不同三元组的相同路径只算一次。
  * 节点组合：价值加权（权重 d.mcap.loc[t] = mvel1，上一交易日市值），持有 t -> t+1
    （与策略收益同一区间），收益减去同区间日度 rf 复利，得到超额收益。
  * 节点股票数 < MIN_STOCKS 的月份记为缺失（实际是否触发见输出 node_meta.csv 的 n_min 列）。

输出（cache/ 与 out/）
  cache/node_ret_d{DEPTH}.parquet   T x N 节点超额收益（index = 建仓月末交易日 t）
  out/node_meta_d{DEPTH}.csv        每个节点的路径、深度、所属三元组、股票数统计、中文描述
  out/universe_coverage.csv         每月股票池数量与共同股票集合数量
  out/alignment_check.csv           根节点收益 vs 策略文件 mkt_fwd 的对齐抽查
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True
sys.path.insert(0, "/path/to/quant_lab/class/work_legacy")
sys.path.insert(0, "/path/to/quant_lab/class/analysis")

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
OUT = HERE / "out"
FF5 = Path("/path/to/quant_lab/class/data_views/full/Compustat/raw/ff_fivefactors.parquet")
STRAT = Path("/path/to/quant_lab/class/work_legacy/results/new_baseline_components.csv")

DEPTH = 4                    # 造到深度 4；深度 3 的节点是其子集（主结果用深度 3）
MIN_STOCKS = 20
CHARS = ["size", "mom", "rev", "bm", "gp", "ag"]
TRIPLETS = [("size", "bm", "mom"), ("size", "mom", "rev"), ("size", "gp", "mom"),
            ("size", "bm", "gp"), ("size", "gp", "ag"), ("size", "bm", "rev")]

ZH = {"size": ("小市值", "大市值"), "mom": ("低动量", "高动量"),
      "rev": ("上月跌得多", "上月涨得多"), "bm": ("低账面市值比(成长)", "高账面市值比(价值)"),
      "gp": ("低毛利率", "高毛利率"), "ag": ("低资产增长", "高资产增长")}


def path_key(path):
    return "root" if not path else ">".join(f"{c}_{s}" for c, s in path)


NAME = {"size": "市值", "mom": "12-1 动量", "rev": "上月收益", "bm": "账面市值比",
        "gp": "毛利率", "ag": "资产增长"}


def _bucket(sides):
    """同一特征连续切 n 次 -> 组内分位区间，例如 H,H,H -> 最高 1/8。"""
    lo = sum(2.0 ** -(i + 1) for i, s in enumerate(sides) if s == "H")
    hi = lo + 2.0 ** -len(sides)
    return lo, hi


def path_zh(path):
    """中文描述。"→" 表示在上一步得到的组内再按中位数切。同一特征连续切几次合并成分位区间。"""
    if not path:
        return "全部股票(市场)"
    runs = []
    for c, s in path:
        if runs and runs[-1][0] == c:
            runs[-1][1].append(s)
        else:
            runs.append([c, [s]])
    parts = []
    for c, sides in runs:
        if len(sides) == 1:
            parts.append(ZH[c][0 if sides[0] == "L" else 1])
            continue
        lo, hi = _bucket(sides)
        frac = f"1/{2 ** len(sides)}"
        if lo == 0:
            parts.append(f"{NAME[c]}最低的{frac}")
        elif hi == 1:
            parts.append(f"{NAME[c]}最高的{frac}")
        else:
            parts.append(f"{NAME[c]}处于组内{lo*100:g}%-{hi*100:g}%分位")
    return " → ".join(parts)


def load_chars():
    """prepare + 6 个特征 + 下月收益，缓存成 parquet（只在本目录 cache/ 下）。"""
    f = CACHE / "panel_chars.parquet"
    if f.exists():
        return pd.read_parquet(f), pd.read_parquet(CACHE / "rebal.parquet")["rebal"]
    from factors import prepare
    from factor_eval import forward_returns
    from characteristics import all_chars
    t0 = time.time()
    d = prepare(None, None, top_univ=3000)
    print(f"prepare done {time.time()-t0:.0f}s", flush=True)
    fwd = forward_returns(d)
    ch = all_chars(d)
    print(f"chars done {time.time()-t0:.0f}s", flush=True)
    months = d.rebal
    long = {}
    U = d.univ.loc[months]
    long["univ"] = U.stack()
    long["mcap"] = d.mcap.loc[months].where(U).stack()
    long["fwd"] = fwd.loc[months].where(U).stack()
    for c in CHARS:
        long[c] = ch[c].loc[months].where(U).stack()
    panel = pd.DataFrame(long)
    panel = panel[panel["univ"].fillna(False).astype(bool)].drop(columns="univ")
    panel.index.names = ["date", "permno"]
    panel = panel.astype("float64")
    panel.to_parquet(f)
    pd.DataFrame({"rebal": months}).to_parquet(CACHE / "rebal.parquet")
    return panel, pd.Series(months, name="rebal")


def forward_rf(rebal: pd.DatetimeIndex) -> pd.Series:
    ff = pd.read_parquet(FF5).set_index("date").sort_index()["rf"]
    out = {}
    for a, b in zip(rebal[:-1], rebal[1:]):
        w = ff.loc[(ff.index > a) & (ff.index <= b)]
        if len(w):
            out[a] = float((1 + w).prod() - 1)
    return pd.Series(out, name="rf")


def month_nodes(X, w, r, triplets, depth):
    """一个月：返回 {key: (vw_ret, n_stocks)}。X: n x 6 特征, w 市值, r 下月收益。"""
    res = {}
    ci = {c: i for i, c in enumerate(CHARS)}

    def rec(idx, path, trip):
        key = path_key(path)
        if key not in res:
            ok = idx[np.isfinite(r[idx])]
            n = len(idx)
            if n >= MIN_STOCKS and len(ok) > 0 and w[ok].sum() > 0:
                res[key] = (float((w[ok] * r[ok]).sum() / w[ok].sum()), n)
            else:
                res[key] = (np.nan, n)
        if len(path) >= depth:
            return
        for c in trip:
            x = X[idx, ci[c]]
            med = np.median(x)
            rec(idx[x <= med], path + ((c, "L"),), trip)
            rec(idx[x > med], path + ((c, "H"),), trip)

    for trip in triplets:
        rec(np.arange(len(r)), (), trip)
    return res


def main():
    CACHE.mkdir(exist_ok=True); OUT.mkdir(exist_ok=True)
    panel, rebal = load_chars()
    rebal = pd.DatetimeIndex(rebal)
    rf = forward_rf(rebal)
    full = panel.dropna(subset=CHARS + ["mcap"])
    full = full[full["mcap"] > 0]
    cov = pd.DataFrame({"univ_n": panel.groupby(level=0).size(),
                        "common_n": full.groupby(level=0).size()}).reindex(rebal)
    cov["share"] = cov["common_n"] / cov["univ_n"]
    cov.to_csv(OUT / "universe_coverage.csv")
    print(cov.iloc[::12].to_string(), flush=True)

    # 起始月：共同股票集合 >= 1000 只，且有下月收益与 rf
    start = cov.index[(cov["common_n"] >= 1000).fillna(False).to_numpy()][0]
    months = [t for t in rebal if t >= start and t in rf.index]
    print(f"start={start.date()}  months={len(months)}  last={months[-1].date()}", flush=True)

    rets, counts = {}, {}
    t0 = time.time()
    for k, t in enumerate(months):
        g = full.loc[t]
        res = month_nodes(g[CHARS].to_numpy(), g["mcap"].to_numpy(),
                          g["fwd"].to_numpy(), TRIPLETS, DEPTH)
        rets[t] = {kk: v[0] for kk, v in res.items()}
        counts[t] = {kk: v[1] for kk, v in res.items()}
        if k % 50 == 0:
            print(f"  {t.date()} nodes={len(res)} {time.time()-t0:.0f}s", flush=True)
    R = pd.DataFrame(rets).T
    C = pd.DataFrame(counts).T
    Rx = R.sub(rf.reindex(R.index), axis=0)
    Rx.index.name = "date"
    Rx.to_parquet(CACHE / f"node_ret_d{DEPTH}.parquet")

    # 元数据
    meta = []
    for key in R.columns:
        path = () if key == "root" else tuple(tuple(p.split("_")) for p in key.split(">"))
        used = {c for c, _ in path}
        trips = [ "/".join(tr) for tr in TRIPLETS if used <= set(tr)]
        meta.append(dict(key=key, depth=len(path), triplets=";".join(trips),
                         n_min=int(C[key].min()), n_median=float(C[key].median()),
                         n_nan_months=int(R[key].isna().sum()),
                         desc=path_zh(path)))
    meta = pd.DataFrame(meta)
    meta.to_csv(OUT / f"node_meta_d{DEPTH}.csv", index=False)
    print(meta.groupby("depth")[["n_min", "n_median", "n_nan_months"]].agg(["min", "median", "max"]).to_string())
    print("unique nodes:", len(meta), " per depth:", meta.groupby("depth").size().to_dict())

    # 去重复核：收益序列几乎完全相同的不同路径
    Z = Rx.dropna(axis=1)
    cc = np.corrcoef(Z.to_numpy().T)
    np.fill_diagonal(cc, 0)
    print("max |corr| between distinct nodes:", np.abs(cc).max().round(6),
          " pairs >0.9999:", int((np.abs(np.triu(cc)) > 0.9999).sum()))

    # 对齐抽查：根节点（股票池价值加权）vs 策略文件 mkt_fwd
    s = pd.read_csv(STRAT, index_col=0, parse_dates=True)
    root = R["root"]
    chk = pd.DataFrame({"root_vw_raw": root, "rf": rf.reindex(root.index)})
    chk = chk.join(s[["mkt_fwd"]], how="inner")
    print("index exact match (strategy months in node months):",
          s.index.isin(R.index).sum(), "/", len(s))
    for L in (-1, 0, 1):
        print(f"corr(root_t, mkt_fwd_(t+{L})) =", round(chk["root_vw_raw"].corr(chk["mkt_fwd"].shift(-L)), 4))
    chk.to_csv(OUT / "alignment_check.csv")
    print(chk.loc["2008-09":"2008-11"].to_string())


if __name__ == "__main__":
    main()
