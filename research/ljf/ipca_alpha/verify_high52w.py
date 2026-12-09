"""核对：build_cache.py 里自写的 high52w 与同学 characteristics_alpha3.crsp_daily_chars_alpha3 的输出是否一致。
只比较 IPCA 面板里用到的 (permno, t)。输出打印到 stdout。"""
from __future__ import annotations

import gc
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, "/path/to/quant_lab/class/work_legacy")
from factors import prepare, FactorData                       # noqa: E402
from characteristics_alpha3 import crsp_daily_chars_alpha3    # noqa: E402

CACHE = Path(os.environ.get("IPCA_CACHE",
             "/tmp/ljf/scratchpad/ipca_cache"))


def main():
    d = prepare(None, None, top_univ=3000)
    act = d.close.columns[d.univ.any(axis=0).values]
    d = FactorData(d.close[act], d.ret[act], d.mcap[act], d.dollarvol[act], d.ff, d.rebal, d.univ[act])
    gc.collect()
    h = crsp_daily_chars_alpha3(d)["high52w"]
    ex = pd.read_parquet(CACHE / "extra.parquet")
    tpos = {t: i for i, t in enumerate(h.index)}
    cpos = {p: i for i, p in enumerate(h.columns)}
    theirs = h.values[ex["t"].map(tpos).to_numpy(), ex["permno"].map(cpos).to_numpy()]
    mine = ex["high52w"].to_numpy()
    both = np.isfinite(theirs) & np.isfinite(mine)
    print(f"行数 {len(ex)}；两边都有值 {both.sum()}；只有我有 {(np.isfinite(mine) & ~np.isfinite(theirs)).sum()}；"
          f"只有同学有 {(~np.isfinite(mine) & np.isfinite(theirs)).sum()}")
    print(f"最大绝对差 {np.abs(theirs[both] - mine[both]).max():.3e}")


if __name__ == "__main__":
    main()
