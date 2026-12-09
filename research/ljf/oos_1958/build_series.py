"""按冻结参数构造动量组合的月度序列（只读复用同学代码）。

用法：
  python build_series.py --root /path/to/quant_lab/class/work_legacy --tag legacy --three
  python build_series.py --root /path/to/quant_lab/class/work_full   --tag full

--root   同学代码所在 worktree（其 Data 链接决定用哪份数据）
--three  额外构造三信号（含日内动量）组合，用于复现 core_net、校验接线；需要开盘价，只在 legacy 上用

输出（全部在本目录 out/ 下，索引 = 建仓日 t，值 = t→t+1）：
  series_<tag>.csv    各版本月度序列及中间量
  weights_<tag>.csv   逆波动权重
  univ_<tag>.csv      每月股票池规模、可排序股票数
参数见 PROTOCOL.md，本脚本不含任何可调参数。
"""
from __future__ import annotations

import argparse
import gc
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"

# ---- 冻结参数（与 rerun_new_baseline.py 一致）----
TOP_UNIV = 3000
IV_WIN, IV_CAP = 36, 0.6
BETA_WIN = 36
VOL_WIN = 126
TARGET, CAP = 0.12, 1.5
C10 = 0.0010

T0 = time.time()


def log(msg):
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(f"[{time.time() - T0:7.0f}s | peak {rss:5.1f} GB] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--three", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, a.root)

    from data_loader import load_crsp, CRSP_PATH
    from factors import FactorData, prepare, raw_momentum
    from characteristics_alpha3 import crsp_daily_chars_alpha3, EXPECT_SIGN as ES3
    from momentum_targetvol import build_ls, realized_vol
    from portfolio_multifactor import zscore_frame, hedge_series
    from sota_additions import iv3_weights
    from execution_capacity import ls_names2
    from rerun_fix2_shortside import buyhold_core_monthly
    import factors as _f
    log(f"root={a.root}  data={CRSP_PATH.resolve()}  factors.py={_f.__file__}")
    OUT.mkdir(exist_ok=True)

    d = prepare(None, None, top_univ=TOP_UNIV)
    log(f"prepare 完成：{d.close.shape}，{d.close.index.min().date()}..{d.close.index.max().date()}")
    act = d.close.columns[d.univ.any(axis=0).values]
    d = FactorData(d.close[act], d.ret[act], d.mcap[act], d.dollarvol[act], d.ff, d.rebal, d.univ[act])
    gc.collect()
    log(f"只保留曾入池股票：{len(act)} 列")

    zm = zscore_frame(raw_momentum(d), d.univ)
    log("动量 z 完成")
    ch = crsp_daily_chars_alpha3(d)
    h52 = ch["high52w"]
    del ch; gc.collect()
    zh52 = zscore_frame(ES3["high52w"] * h52.where(d.univ), d.univ)
    log("52 周新高 z 完成")

    _, ls_m, _ = build_ls(d, zm)
    _, ls_h, _ = build_ls(d, zh52)
    w2 = iv3_weights({"m": ls_m, "h": ls_h}, IV_WIN, IV_CAP)
    comp2 = zm.mul(w2["m"], axis=0) + zh52.fillna(0).mul(w2["h"], axis=0)
    comps = {"two": comp2, "mom": zm}
    wout = {"w2_m": w2["m"], "w2_h": w2["h"], "ls_m": ls_m, "ls_h": ls_h}

    if a.three:
        from portfolio_multifactor_strategy import build_intra_mom
        px = load_crsp(columns=["permno", "date", "adjopen"], float32=True)
        op = px.pivot(index="date", columns="permno", values="adjopen").sort_index()
        del px; gc.collect()
        op = op.reindex(index=d.close.index, columns=d.close.columns)
        zi = zscore_frame(build_intra_mom(d, op, d.close), d.univ)
        del op; gc.collect()
        _, ls_i, _ = build_ls(d, zi)
        w3 = iv3_weights({"m": ls_m, "i": ls_i, "h": ls_h}, IV_WIN, IV_CAP)
        comps["three"] = (zm.mul(w3["m"], axis=0) + zi.fillna(0).mul(w3["i"], axis=0)
                          + zh52.fillna(0).mul(w3["h"], axis=0))
        wout.update({"w3_m": w3["m"], "w3_i": w3["i"], "w3_h": w3["h"], "ls_i": ls_i})
        log("三信号合成完成")

    cols = {}
    nsort = {}
    for nm, comp in comps.items():
        bh, to = buyhold_core_monthly(d, comp)
        mk, beta = hedge_series(bh, d, BETA_WIN)
        _, _, daily = ls_names2(d, comp, with_daily=True)
        sigma = realized_vol(daily, bh.index, VOL_WIN)
        lev = (TARGET / sigma).clip(upper=CAP).where(sigma.notna(), 1.0)
        hedged = (bh - beta * mk) * lev
        net = hedged - 2 * C10 * to.reindex(bh.index).fillna(0) * lev
        cols.update({f"{nm}_gross_unhedged": bh, f"{nm}_turnover": to, f"{nm}_beta": beta,
                     f"{nm}_lev": lev, f"{nm}_sigma": sigma, f"{nm}_hedged_scaled_gross": hedged,
                     f"{nm}_net": net})
        cols["mkt_fwd"] = mk
        nsort[nm] = (d.univ & comp.notna()).sum(axis=1)
        log(f"组合 {nm} 完成：{bh.index.min().date()}..{bh.index.max().date()}，"
            f"净序列首个非空 {net.dropna().index.min().date()}")
        gc.collect()

    pd.DataFrame(cols).to_csv(OUT / f"series_{a.tag}.csv")
    pd.DataFrame(wout).to_csv(OUT / f"weights_{a.tag}.csv")
    u = pd.DataFrame({"univ_n": d.univ.sum(axis=1), **{f"sortable_{k}": v for k, v in nsort.items()}})
    u.to_csv(OUT / f"univ_{a.tag}.csv")
    log(f"已写 out/series_{a.tag}.csv 等")


if __name__ == "__main__":
    main()
