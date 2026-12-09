"""容量分析公用：路径、缓存、复用机制拆解的 FF6/统计工具。

授权数据派生的面板放 scratch 的 cap_cache/；本目录只放脚本、月度序列、表和图。
"""
from __future__ import annotations
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
MECH = Path("/path/to/quant_lab/class/analysis/mechanism")
if str(MECH) not in sys.path:
    sys.path.insert(0, str(MECH))

import numpy as np            # noqa: E402
import pandas as pd           # noqa: E402
from common import (LEGACY, COMPONENTS, C10, FACTORS, load_panel, load_d, ff6, basic,  # noqa: E402,F401
                    ff_monthly, nw_reg, periods)

OUTC = Path(__file__).resolve().parent
CAPC = Path("/tmp/ljf/scratchpad/cap_cache")
CAPC.mkdir(parents=True, exist_ok=True)

# 组成部分在总资金中的占比（rerun_new_baseline：0.8×(0.56/0.24/0.20) + 0.2 IPCA）
SHARE = {"core": 0.448, "smallcap": 0.192, "wq40": 0.160, "ipca": 0.200}


def save_c(name, obj):
    pd.to_pickle(obj, CAPC / f"{name}.pkl")


def load_c(name):
    return pd.read_pickle(CAPC / f"{name}.pkl")


def win(y: pd.Series, w: str) -> pd.Series:
    y = y.dropna()
    return y if w == "全样本" else y.loc["2010-01-01":]


def stats_row(y: pd.Series) -> dict:
    """年化均值%、波动%、夏普、FF6 alpha% 与 t（NW 4）。y 为自融资多空月收益。"""
    y = y.dropna()
    b = basic(y)
    f = ff6(y)
    return {"起": b["起"], "止": b["止"], "N月": b["N月"], "年化均值%": b["年化均值%"],
            "年化波动%": b["年化波动%"], "夏普": b["夏普"], "FF6_alpha%": f["alpha年化%"],
            "t(alpha)": f["t(alpha)"]}
