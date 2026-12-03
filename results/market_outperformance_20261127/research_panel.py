# -*- coding: utf-8 -*-
"""共享研究面板：一次构建 broad 可投面板 + A/B/C 所需全部 PIT 信号，磁盘缓存复用。

提示词要求"共用一份数据面板、日期索引与成本函数"。重活串行：本模块构建一次，
路径 A/B/C 从缓存加载（各自轻量），避免每路重建 broad 面板导致 OOM。

所有信号严格 ≤t（PIT）：行业 as-of、基本面 rdq 真 PIT、动量 12-1。
用法：被 run_paths.py 调用 build()；或 py -3.14 -B research_panel.py 预建缓存。
"""
from __future__ import annotations
import sys
import json
import os
import hashlib
import pickle
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
from factors import prepare, raw_momentum
from factor_eval import forward_returns_next_close
from characteristics import fundamental_chars, fundamental_chars_ext
from characteristics_alpha3 import all_chars_alpha3, EXPECT_SIGN as ES3
from factor_fundamentals_ext import load_industry_map, industry_neutralize

CACHE_VERSION = "x0-next-close-v1"
LABEL_CLOCK = "next_close_monthly_v1"
CACHE = HERE / f"panel_cache_{CACHE_VERSION}.pkl"
META = HERE / f"panel_cache_{CACHE_VERSION}.json"
COST = 0.0010


def _sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _cache_valid():
    if not CACHE.exists() or not META.exists():
        return False
    try:
        meta = json.loads(META.read_text(encoding="utf-8"))
        size = CACHE.stat().st_size
        digest = _sha256(CACHE)
    except (OSError, ValueError):
        return False
    return (meta.get("version") == CACHE_VERSION
            and meta.get("label_clock") == LABEL_CLOCK
            and meta.get("bytes") == size
            and meta.get("sha256") == digest)


def build(force=False):
    if CACHE.exists() and META.exists() and not force and _cache_valid():
        print(f"[panel] 加载版本化缓存 {CACHE.name}（{LABEL_CLOCK}）", flush=True)
        try:
            with CACHE.open("rb") as f:
                return pickle.load(f)
        except (OSError, EOFError, pickle.UnpicklingError):
            print("[panel] 缓存损坏，自动重建", flush=True)
    if CACHE.exists() and not force:
        print(f"[panel] 缓存版本/时钟/完整性不匹配，重建 {CACHE.name}", flush=True)
    print("[panel] 构建 broad 可投面板（重活，串行）...", flush=True)
    d = prepare(None, None, top_univ=100000, min_price=5.0)
    fwd = forward_returns_next_close(d, execution_lag=1, missing_policy="bridge")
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
    tmp_cache = CACHE.with_name(CACHE.name + ".tmp")
    with tmp_cache.open("wb") as f:
        pickle.dump(panel, f, protocol=4)
    os.replace(tmp_cache, CACHE)
    meta = {"version": CACHE_VERSION, "label_clock": LABEL_CLOCK,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "python": sys.version.split()[0], "pandas": pd.__version__,
            "numpy": np.__version__, "bytes": CACHE.stat().st_size,
            "sha256": _sha256(CACHE)}
    tmp_meta = META.with_name(META.name + ".tmp")
    tmp_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_meta, META)
    print(f"[panel] 缓存已写 {CACHE.name}（{CACHE.stat().st_size/1e6:.0f}MB，{LABEL_CLOCK}）", flush=True)
    return panel


if __name__ == "__main__":
    build(force="--force" in sys.argv)
    print("done")