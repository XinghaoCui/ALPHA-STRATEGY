# -*- coding: utf-8 -*-
"""共享研究面板：一次构建 broad 可投面板 + A/B/C 所需全部 PIT 信号，磁盘缓存复用。

提示词要求"共用一份数据面板、日期索引与成本函数"。重活串行：本模块构建一次，
路径 A/B/C 从缓存加载（各自轻量），避免每路重建 broad 面板导致 OOM。

所有信号严格 ≤t（PIT）：行业 as-of、基本面 rdq 真 PIT、动量 12-1。
用法：被 run_paths.py 调用 build()；或 py -3.14 -B research_panel.py 预建缓存。
"""
from __future__ import annotations
import sys
import pickle
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
from factors import prepare, raw_momentum
from factor_eval import forward_returns
from characteristics import fundamental_chars, fundamental_chars_ext
from characteristics_alpha3 import all_chars_alpha3, EXPECT_SIGN as ES3
from factor_fundamentals_ext import load_industry_map, industry_neutralize

CACHE = HERE / "panel_cache.pkl"
COST = 0.0010


def build(force=False):
    if CACHE.exists() and not force:
        print(f"[panel] 加载缓存 {CACHE.name}", flush=True)
        with CACHE.open("rb") as f:
            return pickle.load(f)
    print("[panel] 构建 broad 可投面板（重活，串行）...", flush=True)
    d = prepare(None, None, top_univ=100000, min_price=5.0)
    fwd = forward_returns(d)
    ind = load_industry_map(d.close.columns, d.rebal)
    print("[panel] 行业映射就绪；基本面信号 ...", flush=True)
    fund = fundamental_chars(d)            # gp 等（原始项，年报 PIT）
    gp = fund["gp"].where(d.univ)
    del fund
    fext = fundamental_chars_ext(d)        # cfo_at/accr_bs/issuance（扩展项，年报 PIT）
    cfo_at = fext["cfo_at"].where(d.univ)
    accr_bs = fext["accr_bs"].where(d.univ)
    issuance = fext["issuance"].where(d.univ)
    del fext
    g3 = all_chars_alpha3(d)
    neiss = (ES3["net_equity_iss"] * g3["net_equity_iss"]).where(d.univ)
    del g3
    mom = raw_momentum(d).where(d.univ)
    mom_res = industry_neutralize(mom, ind)
    print("[panel] 信号就绪，写缓存 ...", flush=True)
    panel = SimpleNamespace(
        ret=d.ret, mcap=d.mcap, univ=d.univ, rebal=d.rebal, close=d.close,
        fwd=fwd, ind=ind, mom=mom, mom_res=mom_res, gp=gp,
        cfo_at=cfo_at, accr_bs=accr_bs, issuance=issuance, neiss=neiss,
    )
    with CACHE.open("wb") as f:
        pickle.dump(panel, f, protocol=4)
    print(f"[panel] 缓存已写 {CACHE.name}（{CACHE.stat().st_size/1e6:.0f}MB）", flush=True)
    return panel


if __name__ == "__main__":
    build(force="--force" in sys.argv)
    print("done")