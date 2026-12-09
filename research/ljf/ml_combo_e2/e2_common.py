"""E2 共用：路径、变体定义、哈希工具。只读引用 E1 与 capacity，不往这些目录写任何东西。"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = HERE / "out"
LOGS = HERE / "logs"
E1 = Path("/path/to/quant_lab/class/analysis/ml_combo_e1")
CAPDIR = Path("/path/to/quant_lab/class/analysis/capacity")
CAPC = Path("/tmp/ljf/scratchpad/cap_cache")
FF5 = Path("/path/to/quant_lab/class/work_full/Data/Compustat/raw/ff_fivefactors.parquet")
COMP = Path("/path/to/quant_lab/class/work_legacy/results/new_baseline_components.csv")

for p in (str(E1), "/path/to/quant_lab/class/analysis", "/path/to/quant_lab/class/work_full"):
    if p not in sys.path:
        sys.path.insert(0, p)

from e1_common import FEATS, MISS  # noqa: E402

SHORT_FEATS = ["rev1", "vol1m", "ivol", "maxret"]          # 窗口 <= 21 个交易日
X_ALL = ["r_" + f for f in FEATS] + MISS                    # 34 列（E1）
X_SLOW = ["r_" + f for f in FEATS if f not in SHORT_FEATS] + MISS   # 30 列（V2/V4）
assert len(X_ALL) == 34 and len(X_SLOW) == 30

# 模型规格：名称 -> (输入列, 目标, 训练截止月)
MODEL_SPECS = {
    "m0": dict(cols=X_ALL, target="y", cut_month=11),    # V0 / V3
    "m1": dict(cols=X_ALL, target="y3", cut_month=9),    # V1
    "m2": dict(cols=X_SLOW, target="y", cut_month=11),   # V2
    "m12": dict(cols=X_SLOW, target="y3", cut_month=9),  # V4
}
# 变体 -> (模型规格, 是否平滑+缓冲)
VARIANTS = {"V0": ("m0", False), "V1": ("m1", False), "V2": ("m2", False), "V3": ("m0", True), "V4": ("m12", True)}
CONSTRUCTIONS = {"a": "等权十分组全池", "b": "市值权纽交所断点", "c": "前1000大等权", "d": "(a)+缓冲"}
ALGOS = {"lgbm": "LightGBM", "ridge": "Ridge"}
YEARS = {"pseudo": range(1989, 2000), "test": range(1999, 2026)}   # 第一年只作暖启动
EVAL = {"pseudo": {"1990-1999": ("1990-01-01", "1999-11-30"), "1995-1999": ("1995-01-01", "1999-11-30")},
        "test": {"2000-2025": ("2000-01-01", "2025-11-30"), "2010+": ("2010-01-01", "2025-11-30")}}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_freeze_e2():
    rec = (HERE / "PROTOCOL_E2.sha256").read_text().split()[0]
    cur = sha256(HERE / "PROTOCOL_E2.md")
    if rec != cur:
        raise SystemExit(f"PROTOCOL_E2.md 哈希不符：登记 {rec}，当前 {cur}")
    fz = json.loads((HERE / "FREEZE_E2.json").read_text())
    for fn, h in {**fz["file_sha256"], **fz["external_sha256"]}.items():
        p = Path(fn) if fn.startswith("/") else HERE / fn
        c = sha256(p)
        if c != h:
            raise SystemExit(f"{fn} 在冻结后被修改：登记 {h}，当前 {c}")
    return fz
