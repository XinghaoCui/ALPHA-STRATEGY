"""抽查：用独立的 pandas 写法重算两个月里的几个节点收益，和 cache/node_ret_d4.parquet 对比；
并打印同月根节点（价值加权股票池）、FF 市场、策略文件 mkt_fwd，确认是同一个日历月。"""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
panel = pd.read_parquet(HERE / "cache" / "panel_chars.parquet")
R = pd.read_parquet(HERE / "cache" / "node_ret_d4.parquet")
CH = ["size", "mom", "rev", "bm", "gp", "ag"]
ff = pd.read_parquet("/path/to/quant_lab/class/data_views/full/Compustat/raw/ff_fivefactors.parquet").set_index("date")
s = pd.read_csv("/path/to/quant_lab/class/work_legacy/results/new_baseline_components.csv", index_col=0, parse_dates=True)


def node(g, key):
    if key != "root":
        for step in key.split(">"):
            c, side = step.split("_")
            med = g[c].median()
            g = g[g[c] <= med] if side == "L" else g[g[c] > med]
    ok = g.dropna(subset=["fwd"])
    return (ok["mcap"] * ok["fwd"]).sum() / ok["mcap"].sum(), len(g)


for t in ["2008-10-31", "2015-06-30"]:
    t = pd.Timestamp(t)
    g = panel.loc[t].dropna(subset=CH + ["mcap"])
    g = g[g["mcap"] > 0]
    nxt = R.index[R.index.get_loc(t) + 1]
    w = ff.loc[(ff.index > t) & (ff.index <= nxt)]
    rf = (1 + w["rf"]).prod() - 1
    mkt = (1 + w["mkt"]).prod() - 1
    print(f"\n建仓日 t={t.date()}，持有区间 ({t.date()}, {nxt.date()}]，FF 市场={mkt:.4f}，策略文件 mkt_fwd={s.loc[t,'mkt_fwd']:.4f}")
    for key in ["root", "size_H>bm_H", "mom_L>size_L>rev_H", "gp_H>size_H>size_H"]:
        r, n = node(g, key)
        print(f"  {key:22s} 独立重算超额={r-rf:+.6f}  缓存={R.loc[t,key]:+.6f}  股票数={n}")
