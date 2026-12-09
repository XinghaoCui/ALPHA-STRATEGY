"""E1 共用：特征清单、数据加载（检验期标签受协议哈希保护）、RankIC、置换重要性。
只依赖 numpy/pandas/pyarrow，CPU 环境与 GPU 环境都能 import。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = HERE / "out"

FEATS = ["mom12_1", "mom6_1", "mom12_7", "rev1", "lt_rev", "high52", "seas", "indmom",
         "beta", "vol1m", "ivol", "maxret", "skew12m",
         "size", "turn", "std_turn", "amihud", "dolvol", "zerotrade",
         "bm", "ep", "gp", "ag", "accr_bs", "lev", "issue"]
FUND = ["bm", "ep", "gp", "ag", "accr_bs", "lev", "issue"]
VOLUME = ["turn", "std_turn", "amihud", "dolvol", "zerotrade"]
MISS = ["m_" + f for f in FUND] + ["m_volume"]
X_COLS = ["r_" + f for f in FEATS] + MISS

# 特征 -> 需要一起置换的列（特征和它的缺失指示一起置换）
def perm_groups_feature() -> dict[str, list[str]]:
    g = {}
    for f in FEATS:
        cols = ["r_" + f]
        if f in FUND:
            cols.append("m_" + f)
        g[f] = cols
    # 成交量缺失指示单独成组（它本身在 1973–82 等价于 NASDAQ 标记）
    g["m_volume"] = ["m_volume"]
    return g


FAMILIES = {
    "中期动量": ["mom12_1", "mom6_1", "mom12_7", "high52", "indmom"],
    "短期反转": ["rev1"],
    "长期反转": ["lt_rev"],
    "季节性": ["seas"],
    "风险与波动": ["beta", "vol1m", "ivol", "maxret", "skew12m"],
    "规模与流动性": ["size", "turn", "std_turn", "amihud", "dolvol", "zerotrade"],
    "价值与杠杆": ["bm", "ep", "lev"],
    "盈利": ["gp"],
    "投资与发行": ["ag", "issue"],
    "应计": ["accr_bs"],
}


def perm_groups_family() -> dict[str, list[str]]:
    fg = perm_groups_feature()
    out = {}
    for fam, fs in FAMILIES.items():
        cols = []
        for f in fs:
            cols += fg[f]
        if fam == "规模与流动性":
            cols.append("m_volume")
        out[fam] = cols
    return out


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_features() -> pd.DataFrame:
    return pd.read_parquet(DATA / "features.parquet")


def load_labels_dev() -> pd.DataFrame:
    return pd.read_parquet(DATA / "labels_dev.parquet")


def verify_freeze() -> dict:
    """检验期入口：PROTOCOL.md 的 sha256 必须与 PROTOCOL.sha256 一致；
    FREEZE.json 里登记的每个脚本 sha256 必须与当前文件一致。否则拒绝读取检验期标签。"""
    rec = (HERE / "PROTOCOL.sha256").read_text().split()[0]
    cur = sha256(HERE / "PROTOCOL.md")
    if rec != cur:
        raise SystemExit(f"PROTOCOL.md 哈希不符：登记 {rec}，当前 {cur}")
    fz = json.loads((HERE / "FREEZE.json").read_text())
    for fn, h in fz["file_sha256"].items():
        c = sha256(HERE / fn)
        if c != h:
            raise SystemExit(f"{fn} 在冻结后被修改：登记 {h}，当前 {c}")
    return fz


def load_labels_all(phase: str) -> pd.DataFrame:
    dev = load_labels_dev()
    if phase != "test":
        return dev
    verify_freeze()
    return pd.concat([dev, pd.read_parquet(DATA / "labels_test.parquet")], ignore_index=True)


def month_groups(t: np.ndarray):
    """返回按月切片的 (start, end) 列表；要求 t 已排序。"""
    _, idx = np.unique(t, return_index=True)
    idx = list(idx) + [len(t)]
    return [(idx[k], idx[k + 1]) for k in range(len(idx) - 1)]


def _rank(a: np.ndarray) -> np.ndarray:
    return pd.Series(a).rank(method="average").to_numpy()


def monthly_rank_ic(pred: np.ndarray, y: np.ndarray, groups) -> np.ndarray:
    """逐月 Spearman：corr(rank(pred), y)，y 已是下月收益截面秩。"""
    out = np.full(len(groups), np.nan)
    for k, (a, b) in enumerate(groups):
        p, yy = pred[a:b], y[a:b]
        m = ~np.isnan(yy)
        if m.sum() < 30:
            continue
        rp = _rank(p[m])
        ry = _rank(yy[m])
        out[k] = np.corrcoef(rp, ry)[0, 1]
    return out


def permutation_importance(predict, X: pd.DataFrame, y: np.ndarray, groups,
                           col_groups: dict[str, list[str]], n_rep: int = 2, seed: int = 0):
    """月内截面置换：每组列在每个月内一起打乱（同一行置换），度量平均月 RankIC 的下降。"""
    base = np.nanmean(monthly_rank_ic(predict(X), y, groups))
    rng = np.random.default_rng(seed)
    res = {}
    Xv = X.copy()
    for name, cols in col_groups.items():
        drops = []
        orig = X[cols].to_numpy().copy()
        for _ in range(n_rep):
            perm = np.empty(len(X), dtype=np.int64)
            for a, b in groups:
                perm[a:b] = a + rng.permutation(b - a)
            Xv[cols] = orig[perm]
            drops.append(base - np.nanmean(monthly_rank_ic(predict(Xv), y, groups)))
        Xv[cols] = orig
        res[name] = float(np.mean(drops))
    return base, res


def partial_dependence(predict, X: pd.DataFrame, feats, n_sample=5000, grid=None, seed=0):
    """偏依赖：抽样 n_sample 行，把某个秩特征依次设为网格值，取平均预测。"""
    grid = np.linspace(-1, 1, 21) if grid is None else grid
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=min(n_sample, len(X)), replace=False)
    S = X.iloc[idx].copy()
    out = {}
    for f in feats:
        col = "r_" + f
        orig = S[col].to_numpy().copy()
        vals = []
        for g in grid:
            S[col] = np.float32(g)
            vals.append(float(np.mean(predict(S))))
        S[col] = orig
        out[f] = vals
    return grid, out


def split_masks(t: pd.Series, phase: str, year: int | None = None):
    """切分（按建仓月 t）：
    val 阶段：训练 1963-01..1989-11，验证 1990-01..1999-12。
    逐年重训（pseudo/test）：预测年 Y 用 t <= (Y-1)-11 训练（标签在 Y-1 年底前已实现）。"""
    if phase == "val":
        tr = (t >= "1963-01-01") & (t <= "1989-11-30")
        va = (t >= "1990-01-01") & (t <= "1999-12-31")
        return tr, va
    tr = (t >= "1963-01-01") & (t <= f"{year - 1}-11-30")
    pr = (t >= f"{year}-01-01") & (t <= f"{year}-12-31")
    return tr, pr
