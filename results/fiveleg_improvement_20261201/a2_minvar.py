# -*- coding: utf-8 -*-
"""A2 受约束最小方差复验（预注册 PRE_REGISTRATION.md §4 第二批 / §5 高优先复验对象 /
trial_registry A2-1）。

旧实验（results/portfolio_opt_20261126/alloc_study.py bounded_minvar36 + 组合优化研究.md）
受约束最小方差曾显示正增量（旧 mean/std 净夏普 +0.248，CI[0.086,0.433]），但：
  (a) 旧 mean/std 口径（无 rf）；(b) 部分底层信号旧成交假设（同日收盘）；
  (c) 全窗已用于研究（伪 OOS，无内层选参切分）。
本脚本用**修正后腿收益**（build_legs books，时点安全：形成收盘信号→次日收盘/开盘成交，
carry 归下月）+ **rf 超额选参**（内层 val 实现月标准夏普 ddof=1）+ **统一资本账本**
（p03.build_ledger，PB 主口径）复验。只读调用生产实现与 p01/p03，不修改任何生产文件。
**默认不启动全量回测**（预注册§6：审查通过后才允许 run_full）。

收益语义（关键，禁止重复入账）
------------------------------
- ls_net = combined_net(books, W) = **绝对**纯多空 P&L（含10bp交易费、carry 归下月、
  跨腿同 session 订单净额化）。配权只改 W，不改腿构造。
- 总资本净收益 = p03.build_ledger(exposure_from_books(books, W), rf实现月, CapitalConfig)：
  现金rf + proceeds rf + 保证金利息 − 融资(rf+利差)×B − 借券 − 不可借 − 基差展期。
  rf 入账一次（净基数 E−N）；本层不再对 ls_net 重复扣 rf/股息/10bp。
- 主指标：总资本 rf 超额标准夏普 = sqrt(12)*mean(total−rf)/std(total−rf, ddof=1)，
  rf 用**实现月**（形成月标签+1）日度复利严格匹配（p01 口径）。
  旧 mean/std 夏普仅作 deprecated 对照（p01.stats_block 已含），禁止冒充标准夏普。

协方差估计与 PIT（审查重点）
----------------------------
- t 月权重只用 legs.iloc[:k]（形成月标签 <t 的**已实现**日历腿收益）。与生产
  rolling_alloc 同一可观测性约定：行 k-1 在行 k 的形成日收盘已完整（含上一目标
  边界 carry）。旧 alloc_study 用 iloc[:k-1]（额外滞后1月）——口径差异如实标注。
- 两级收缩（全部 PIT）：
  S = 样本协方差 tail(cov_win=36)（ddof=1）；
  S1 = (1-delta)*S + delta*diag(S)          （向对角收缩，delta 网格 0.25/0.5/0.75/1.0）
  L1 = (1-delta)*L + delta*diag(L)，L = expanding 全历史(<t)样本协方差（同样向对角收缩）
  Sigma = (1-gamma_long)*S1 + gamma_long*L1 （向长期协方差收缩，gamma 默认 0.5，变体 0）
  正标量缩放（除以 mean diag）不改变最小方差解，仅改善数值条件。
- 样本不足（tail 有效行 < min_cov_obs=24）→ 回退先验权重（防奇异）。

约束求解（精确活跃集枚举，纯 numpy，无 scipy 依赖）
----------------------------------------------------
- min w'Sigma w  s.t. sum(w)=1, (1-m)*prior <= w <= (1+m)*prior（long-only 由
  prior>=0 与 m<1 保证）。prior = 滚动 iv（tail vol_win=36，与生产同约定）或等权。
- n=5 → 3^5=243 个活跃集（每维 free/lo/hi）。固定边界变量后自由变量封闭形式：
  wf = alpha*Qff^-1*1 - Qff^-1*Qfb*wb，alpha=(s+1'v)/(1'u)，s=1-sum(wb)。
  KKT 校验：free 梯度相等=lam；lo 处 g_i>=lam；hi 处 g_i<=lam。凸问题 KKT 点即全局最优。
  取目标最小可行候选；硬校验 sum=1/边界/目标不劣于先验（先验恒可行）。失败 raise。
- 测试与手算 2 资产解析解、scipy SLSQP 交叉核对。禁无约束复杂均值预测（预注册§5）。

阈值交易（缓冲）
----------------
- 每 reest（6/12）月重估 desired；max_i|desired_i - cur_i| <= buffer（绝对权重单位，
  默认 0.01=1pp）→ 持有 cur（不调）；否则采纳 desired。重估间隔内持有目标权重
  （与 rolling_alloc 同约定：生产账本每月按目标再平衡，漂移再平衡费已含在 ls_net）。
- 首个有效月无条件采纳。buffer 比较对象是**上期目标权重**（非漂移后实际权重）。

选参样本切分（内 val 外 test，禁测试期选参）
--------------------------------------------
- 主窗实现月 2015-02..2025-12（131月）= val 2015-02..2020-12（71月）
  + test 2021-01..2025-12（60月）。
- 内层：仅用 val 月总资本 rf 超额标准夏普（ddof=1）在主网格 family="grid"
  （delta×range_mult，prior=iv，gamma=0.5）选 (delta, m)。平手裁决：收缩更强
  （delta 大）优先，其次约束更紧（m 小）——保守确定性规则。
- 外层：冻结选中配置，test 窗评价 + 配对区块 CI vs 滚动 iv 基准（主结论窗）。
  全窗数字 = val+test 混合（val 参与过选参），仅作参考标注。变体面板（prior=equal/
  gamma=0/reest=12/cov_win=60/buffer 敏感性）只报不选。2015-2025 整体仍属开发
  历史/伪 OOS（预注册§7），真正新月份只开封一次。
- 权重本身逐月滚动 OOS（只用 <t 收益），与选参切分正交：test 月权重不含 test 信息。

对照同窗
--------
- IV_ROLL：滚动 iv（warmup=60, reest=6, vol_win=36，生产 rolling_alloc 同参数；
  本地轻量复刻，全量模式与生产 rolling_alloc 逐位硬对账）。= p03_pb 基准路径。
- EQUAL：等权（同 warmup 掩码，保证首月建仓口径一致）。
- IV_FULL_IS：全样本 iv（**前视锚点**，仅参照，不参与采纳/选参）。
- 所有 cell 同 warmup/同窗/同 rf/同资本配置；CI 为配对区块 bootstrap（block=6，
  同抽索引作用于两条超额序列），统计量 = 标准夏普差（ddof=1），非旧 mean/std。

用法
----
    py -3.14 -B results/fiveleg_improvement_20261201/a2_minvar.py --dry-run
        合成玩具（手算 2-3 资产约束最小方差+收缩+rf超额选参），不加载 CRSP。
    py -3.14 -B results/fiveleg_improvement_20261201/a2_minvar.py
        全量（重，审查通过后才允许运行；串行防 OOM）。

输出（全量写本目录 a2_*；dry-run 写 dryrun_a2/，不覆盖正式产物；--force 显式覆盖）：
    a2_grid.csv / a2_surface.csv / a2_monthly.csv / a2_weights.csv / a2_config.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

# 轻量只读导入（numpy/pandas 级，不触发 CRSP/sklearn/scipy）。
from holdings_ledger import combined_net  # noqa: E402
import p01_baseline as p01  # noqa: E402
import p03_capital_ledger as p03  # noqa: E402

VERSION = "a2-minvar-v1"
COST = p01.COST
LEGS = p01.LEGS
WARMUP, REEST, VOL_WIN = p01.WARMUP, p01.REEST, p01.VOL_WIN   # 60, 6, 36
COV_WIN = 36                     # 旧实验同窗（trailing 36mo 样本协方差）
MIN_COV_OBS = 24                 # 与 rolling_alloc erc/mv 回退约定一致
LEG_START = p01.LEG_START
WIN_START, WIN_END = p01.WIN_START, p01.WIN_END
EXPECTED_N = p01.EXPECTED_N
VAL_WINDOW = ("2015-02", "2020-12")     # 内层选参窗（实现月，71月）
TEST_WINDOW = ("2021-01", "2025-12")    # 外层冻结评价窗（实现月，60月）
RECON_TOL = 1e-10

DELTAS = (0.25, 0.5, 0.75, 1.0)         # 向对角收缩率
RANGES = (0.10, 0.25, 0.50)             # 约束半宽 m：lo=(1-m)*prior, hi=(1+m)*prior
REF_DELTA, REF_RANGE = 0.5, 0.25        # 参考点 = 旧实验（50%收缩 + 75-125%）
GAMMA_DEFAULT = 0.5                     # 向长期(expanding)协方差收缩
BUFFER_DEFAULT = 0.01                   # 阈值交易：max|dw|<=1pp 不调
BOOT_BLOCK, BOOT_B, BOOT_SEED = 6, 2000, 3

# p03_pb 验收锚点（IV_ROLL cell 同管线同数据应复现；软校验）。
PB_ANCHOR = {"sharpe_total": 1.3662483821428273, "cagr_total": 0.06244440393676953,
             "source": "p03_pb/p03_stats.csv (commit 7563246, 131月)"}

# 旧实验锚点（旧口径，仅差异说明用，禁止与新标准夏普直接比较）。
OLD_EXPERIMENT = {"sharpe_diff_mean_std": 0.248, "ci_lo": 0.086, "ci_hi": 0.433,
                  "caliber": "旧mean/std净夏普差，无rf，旧成交假设腿，全窗伪OOS",
                  "source": "results/portfolio_opt_20261126/组合优化研究.md"}


# ----------------------------------------------------------------------
# 配置
# ----------------------------------------------------------------------
@dataclass
class MinVarConfig:
    delta: float = REF_DELTA         # 样本协方差向对角收缩率
    gamma_long: float = GAMMA_DEFAULT  # 向长期(expanding)协方差收缩率
    range_mult: float = REF_RANGE    # 约束半宽 m（0.25 → 75%-125% 先验）
    prior: str = "iv"                # iv | equal
    cov_win: int = COV_WIN           # 样本协方差 trailing 窗（月）
    vol_win: int = VOL_WIN           # iv 先验 trailing 窗（月）
    reest: int = REEST               # 重估频率（月）
    warmup: int = WARMUP             # 热身期（月），与生产 rolling_alloc 一致
    buffer: float = BUFFER_DEFAULT   # 阈值交易（绝对权重单位）
    min_cov_obs: int = MIN_COV_OBS   # 协方差最少观测，不足回退先验

    def validate(self) -> None:
        if not (0.0 <= self.delta <= 1.0):
            raise ValueError("delta must be in [0,1]")
        if not (0.0 <= self.gamma_long <= 1.0):
            raise ValueError("gamma_long must be in [0,1]")
        if not (0.0 < self.range_mult < 1.0):
            raise ValueError("range_mult must be in (0,1)")
        if self.prior not in ("iv", "equal"):
            raise ValueError("prior must be iv|equal")
        if self.cov_win < 6 or self.vol_win < 6:
            raise ValueError("cov_win/vol_win must be >= 6")
        if self.reest < 1 or self.warmup < 12:
            raise ValueError("reest must be >= 1 and warmup >= 12")
        if self.buffer < 0.0:
            raise ValueError("buffer must be >= 0")
        if self.min_cov_obs < 3:
            raise ValueError("min_cov_obs must be >= 3")


def pb_capital_config(spread_bp: float = 50.0) -> p03.CapitalConfig:
    """主口径 PB 机构保证金（与 p03_pb / a1 验收配置一致；spread 默认 50bp ESTIMATE）。"""
    return p03.CapitalConfig(
        margin_long=0.15, margin_short=0.15, margin_futures=0.10,
        financing_spread_bp=spread_bp,
        proceeds_earns_rf=True, short_margin_earns_rf=True,
        futures_margin_earns_rf=True, margin_violation_policy="raise",
    )


# ----------------------------------------------------------------------
# 协方差收缩（PIT：hist 已只含 <t 收益）
# ----------------------------------------------------------------------
def shrink_cov(sample: np.ndarray, delta: float) -> np.ndarray:
    """(1-delta)*S + delta*diag(S)。delta=1 → 纯对角；delta=0 → 样本协方差。"""
    S = np.asarray(sample, dtype=float)
    if S.ndim != 2 or S.shape[0] != S.shape[1]:
        raise ValueError("sample covariance must be square")
    if not (0.0 <= delta <= 1.0):
        raise ValueError("delta must be in [0,1]")
    if not np.isfinite(S).all():
        raise ValueError("sample covariance has non-finite entries")
    return (1.0 - delta) * S + delta * np.diag(np.diag(S))


def estimate_cov(hist: pd.DataFrame, cfg: MinVarConfig) -> np.ndarray | None:
    """两级收缩协方差（只用 hist = legs.iloc[:k]，PIT）。

    S1 = shrink(tail(cov_win) 样本协方差, delta)；
    L1 = shrink(expanding 全历史样本协方差, delta)；
    Sigma = (1-gamma)*S1 + gamma*L1；除以 mean diag（正标量，不改解）。
    有效观测 < min_cov_obs → None（调用方回退先验）。
    """
    cfg.validate()
    recent = hist.tail(cfg.cov_win).dropna()
    if len(recent) < cfg.min_cov_obs:
        return None
    S = np.atleast_2d(np.cov(recent.values, rowvar=False, ddof=1))
    S1 = shrink_cov(S, cfg.delta)
    if cfg.gamma_long > 0.0:
        full = hist.dropna()
        L = np.atleast_2d(np.cov(full.values, rowvar=False, ddof=1))
        L1 = shrink_cov(L, cfg.delta)
        out = (1.0 - cfg.gamma_long) * S1 + cfg.gamma_long * L1
    else:
        out = S1
    scale = float(np.mean(np.diag(out)))
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("covariance estimate has nonpositive mean diagonal")
    return out / scale


def prior_weights(hist: pd.DataFrame, cfg: MinVarConfig) -> np.ndarray:
    """先验：iv（tail vol_win 样本 std 倒数归一，与生产 rolling_alloc 同约定）或等权。"""
    n = hist.shape[1]
    if cfg.prior == "equal":
        return np.ones(n) / n
    sd = hist.tail(cfg.vol_win).std(ddof=1)
    inv = 1.0 / sd.replace(0.0, np.nan)
    w = (inv / inv.sum()).fillna(0.0).values
    if not np.isfinite(w).all() or w.sum() <= 0.0:
        return np.ones(n) / n
    return w / w.sum()


# ----------------------------------------------------------------------
# 约束最小方差 QP：精确活跃集枚举（纯 numpy，n 小；KKT 校验）
# ----------------------------------------------------------------------
def minvar_weights(cov: np.ndarray, prior: np.ndarray,
                   range_mult: float) -> np.ndarray:
    """min w'cov w  s.t. sum(w)=1, (1-m)*prior <= w <= (1+m)*prior。

    枚举 3^n 活跃集（free/lo/hi）；固定边界后自由变量封闭形式解；KKT 校验
    （free 梯度=lam；lo 处 g>=lam；hi 处 g<=lam）；凸问题取目标最小 KKT 点。
    硬校验：sum=1、边界、目标不劣于先验（先验恒可行）。失败 raise（不静默回退）。
    """
    cov = np.asarray(cov, dtype=float)
    prior = np.asarray(prior, dtype=float)
    n = len(prior)
    if cov.shape != (n, n) or not np.isfinite(cov).all():
        raise ValueError("cov must be finite square matching prior")
    if not (0.0 < range_mult < 1.0):
        raise ValueError("range_mult must be in (0,1)")
    if abs(prior.sum() - 1.0) > 1e-9 or (prior < -1e-12).any():
        raise ValueError("prior must be nonnegative and sum to 1")
    if (np.diag(cov) <= 0.0).any():
        raise ValueError("cov diagonal must be positive")
    lo = (1.0 - range_mult) * prior
    hi = (1.0 + range_mult) * prior
    scale = float(np.mean(np.diag(cov)))
    Q = cov / scale                      # 正标量缩放不改 argmin
    prior_obj = float(prior @ Q @ prior)

    best_w = None
    best_obj = np.inf
    for state in itertools.product((0, 1, 2), repeat=n):   # 0=free,1=lo,2=hi
        free = [i for i, s in enumerate(state) if s == 0]
        fixed = [i for i, s in enumerate(state) if s != 0]
        wb = np.array([lo[i] if state[i] == 1 else hi[i] for i in fixed], dtype=float)
        sb = float(wb.sum())
        if free:
            if sb + lo[free].sum() > 1.0 + 1e-12 or sb + hi[free].sum() < 1.0 - 1e-12:
                continue                               # 该活跃集不可行
            Qff = Q[np.ix_(free, free)]
            c = Q[np.ix_(free, fixed)] @ wb if fixed else np.zeros(len(free))
            ones = np.ones(len(free))
            try:
                u = np.linalg.solve(Qff, ones)
                v = np.linalg.solve(Qff, c)
            except np.linalg.LinAlgError:
                continue
            denom = float(ones @ u)
            if denom <= 1e-14:
                continue
            alpha = (1.0 - sb + float(ones @ v)) / denom
            wf = alpha * u - v
            w = np.empty(n)
            w[free] = wf
            w[fixed] = wb
        else:
            if abs(sb - 1.0) > 1e-12:
                continue
            w = np.empty(n)
            w[fixed] = wb
        if (w < lo - 1e-9).any() or (w > hi + 1e-9).any():
            continue
        g = 2.0 * (Q @ w)
        if free:
            lam = float(np.mean(g[free]))
            if np.max(np.abs(g[free] - lam)) > 1e-7:
                continue
            if any(g[i] < lam - 1e-7 for i in fixed if state[i] == 1):
                continue
            if any(g[i] > lam + 1e-7 for i in fixed if state[i] == 2):
                continue
        obj = float(w @ Q @ w)
        if obj < best_obj - 1e-14:
            best_obj = obj
            best_w = w.copy()
    if best_w is None:
        raise RuntimeError("constrained minvar: no KKT-feasible active set found")
    if abs(best_w.sum() - 1.0) > 1e-8:
        raise RuntimeError(f"minvar weights sum {best_w.sum()} != 1")
    if (best_w < lo - 1e-8).any() or (best_w > hi + 1e-8).any():
        raise RuntimeError("minvar weights violate bounds")
    if best_obj > prior_obj + 1e-10:
        raise RuntimeError("minvar objective worse than feasible prior")
    return best_w


def apply_buffer(desired: np.ndarray, cur: np.ndarray | None,
                 buffer: float) -> tuple[np.ndarray, bool]:
    """阈值交易：max|desired-cur|<=buffer → 持有 cur；否则采纳。cur=None → 采纳。"""
    if cur is None:
        return desired.copy(), True
    if float(np.max(np.abs(desired - cur))) <= buffer:
        return cur.copy(), False
    return desired.copy(), True


# ----------------------------------------------------------------------
# 滚动 OOS 配权
# ----------------------------------------------------------------------
def rolling_minvar(legs: pd.DataFrame, cfg: MinVarConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """滚动约束最小方差：t 月权重只用 legs.iloc[:k]（<t 已实现收益）。

    每 reest 月重估；间隔内持有；阈值交易缓冲。热身期 NaN。
    返回 (W, meta)；meta 列 reest/adjusted/max_dw（形成月索引）。
    """
    cfg.validate()
    idx = legs.index
    n = legs.shape[1]
    W = pd.DataFrame(np.nan, index=idx, columns=legs.columns)
    meta = pd.DataFrame({"reest": False, "adjusted": False, "max_dw": np.nan}, index=idx)
    cur = None
    for k in range(len(idx)):
        if k < cfg.warmup:
            continue
        if cur is None or (k - cfg.warmup) % cfg.reest == 0:
            hist = legs.iloc[:k]
            prior = prior_weights(hist, cfg)
            cov = estimate_cov(hist, cfg)
            desired = prior if cov is None else minvar_weights(cov, prior, cfg.range_mult)
            prev = cur
            cur, adjusted = apply_buffer(desired, cur, cfg.buffer)
            max_dw = (float(np.max(np.abs(desired - prev))) if prev is not None
                      else float("nan"))
            meta.iloc[k] = {"reest": True, "adjusted": adjusted, "max_dw": max_dw}
        W.iloc[k] = cur
    return W, meta


def rolling_iv_local(legs: pd.DataFrame, warmup: int = WARMUP, reest: int = REEST,
                     vol_win: int = VOL_WIN) -> pd.DataFrame:
    """生产 rolling_alloc(legs,"iv") 的轻量逐行复刻（避免 import 重模块）。

    全量模式与生产 rolling_alloc 输出逐位硬对账（run_full）。
    """
    idx = legs.index
    W = pd.DataFrame(np.nan, index=idx, columns=legs.columns)
    cur = None
    for k in range(len(idx)):
        if k < warmup:
            continue
        if cur is None or (k - warmup) % reest == 0:
            sd = legs.iloc[:k].tail(vol_win).std()
            inv = 1.0 / sd.replace(0.0, np.nan)
            cur = (inv / inv.sum()).fillna(0.0).values
        W.iloc[k] = cur
    return W


def weights_for_cell(legs: pd.DataFrame, spec) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """spec: MinVarConfig（受约束最小方差）或 dict kind=iv_roll|equal|iv_full。

    对照同样施 warmup 掩码（首月建仓口径一致，同窗公平）。
    iv_full 为全样本前视锚点（仅参照）。
    """
    if isinstance(spec, MinVarConfig):
        return rolling_minvar(legs, spec)
    kind = spec["kind"]
    warmup = int(spec.get("warmup", WARMUP))
    n = legs.shape[1]
    if kind == "iv_roll":
        W = rolling_iv_local(legs, warmup, int(spec.get("reest", REEST)),
                             int(spec.get("vol_win", VOL_WIN)))
        return W, None
    if kind == "equal":
        w = np.ones(n) / n
    elif kind == "iv_full":
        sd = legs.std(ddof=1)                    # 全样本（前视锚点，IS）
        inv = 1.0 / sd.replace(0.0, np.nan)
        w = (inv / inv.sum()).fillna(0.0).values
        if w.sum() <= 0:
            w = np.ones(n) / n
    else:
        raise ValueError(f"unknown control kind {kind}")
    W = pd.DataFrame(np.nan, index=legs.index, columns=legs.columns)
    W.iloc[warmup:] = w
    return W, None


def default_cells() -> list[tuple]:
    """稀疏网格：对照3 + 主网格12(delta×m) + 变体8 = 23 cell（粗网格先行，§8）。"""
    cells: list[tuple] = [
        ("IV_ROLL", "control", {"kind": "iv_roll"}),
        ("EQUAL", "control", {"kind": "equal"}),
        ("IV_FULL_IS", "anchor_is", {"kind": "iv_full"}),
    ]
    for d in DELTAS:
        for m in RANGES:
            cells.append((f"MV_D{d:g}_M{m:g}", "grid",
                          MinVarConfig(delta=d, range_mult=m)))
    ref = dict(delta=REF_DELTA, range_mult=REF_RANGE)
    for m in RANGES:
        cells.append((f"VAR_EQUAL_M{m:g}", "variant",
                      MinVarConfig(prior="equal", range_mult=m, delta=REF_DELTA)))
    cells.append(("VAR_GAMMA0", "variant", MinVarConfig(gamma_long=0.0, **ref)))
    cells.append(("VAR_REEST12", "variant", MinVarConfig(reest=12, **ref)))
    cells.append(("VAR_COV60", "variant", MinVarConfig(cov_win=60, **ref)))
    cells.append(("VAR_BUF0.00", "variant", MinVarConfig(buffer=0.0, **ref)))
    cells.append(("VAR_BUF0.02", "variant", MinVarConfig(buffer=0.02, **ref)))
    return cells


# ----------------------------------------------------------------------
# rf 超额配对区块 bootstrap CI（标准夏普 ddof=1，非旧 mean/std）
# ----------------------------------------------------------------------
def boot_sharpe_diff_excess(a_total: pd.Series, b_total: pd.Series, rf: pd.Series,
                            block: int = BOOT_BLOCK, B: int = BOOT_B,
                            seed: int = BOOT_SEED) -> tuple[float, float, float]:
    """配对区块 bootstrap：同一重抽索引作用于两条总资本 rf 超额序列。

    统计量 = sqrt(12)*mean(e)/std(e,ddof=1) 之差。n<2*block → NaN。
    """
    df = pd.concat([pd.Series(a_total).rename("a"), pd.Series(b_total).rename("b"),
                    pd.Series(rf).rename("rf")], axis=1).dropna()
    ea = (df["a"] - df["rf"]).values
    eb = (df["b"] - df["rf"]).values
    n = len(df)
    if n < 2 * block:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    diffs = []
    for _ in range(B):
        st = rng.integers(0, n - block + 1, nb)
        ia = np.concatenate([np.arange(s, s + block) for s in st])[:n]
        sa = (np.sqrt(12.0) * ea[ia].mean() / ea[ia].std(ddof=1)
              if ea[ia].std(ddof=1) > 0 else 0.0)
        sb = (np.sqrt(12.0) * eb[ia].mean() / eb[ia].std(ddof=1)
              if eb[ia].std(ddof=1) > 0 else 0.0)
        diffs.append(sa - sb)
    lo, med, hi = np.percentile(diffs, [2.5, 50, 97.5])
    return float(lo), float(med), float(hi)


def select_params(grid: pd.DataFrame, family: str = "grid") -> pd.Series:
    """内层选参：仅 val 窗 rf 超额标准夏普；平手 → delta 大（强收缩）、m 小（紧约束）。

    只在主网格 family 内选（变体/对照不参与）。禁测试期选参。
    """
    g = grid[grid["family"] == family].copy()
    g = g[np.isfinite(g["sharpe_val"].astype(float))]
    if g.empty:
        raise RuntimeError("selection family has no finite val sharpe")
    g = g.sort_values(["sharpe_val", "delta", "range_mult"],
                      ascending=[False, False, True])
    return g.iloc[0]


# ----------------------------------------------------------------------
# 单 cell / 网格运行（dry-run 与全量共用同一代码路径）
# ----------------------------------------------------------------------
def _window_mask(real: pd.Series, window: tuple[str, str]) -> pd.Series:
    return ((real >= pd.Period(window[0], "M")) & (real <= pd.Period(window[1], "M")))


def _sm(rows: list[dict]) -> dict:
    return {r["metric"]: r["value"] for r in rows}


def run_cell(cell_id: str, family: str, params: dict, books: dict, W: pd.DataFrame,
             meta: pd.DataFrame | None, rf_m: pd.Series, cap_cfg: p03.CapitalConfig,
             window: tuple[str, str], val_window: tuple[str, str],
             test_window: tuple[str, str], expected_n: int | None,
             window_label: str) -> tuple[dict, pd.DataFrame]:
    """一个 cell 的完整账本+指标。返回 (grid行, 主窗逐月表)。

    硬校验：主窗月数；val+test 恰好划分主窗；p03 账本对账（build_ledger 内部）。
    """
    det = combined_net(books, W, cost=COST, details=True)
    exp = p03.exposure_from_books(books, W, cost=COST)
    monthly, recon = p03.build_ledger(exp, rf_m, cap_cfg)
    real = monthly["realized_month"].dt.to_period("M")
    mask = _window_mask(real, window)
    vmask = _window_mask(real, val_window)
    tmask = _window_mask(real, test_window)
    if bool((vmask & tmask).any()) or not bool(((vmask | tmask) == mask).all()):
        raise ValueError(f"{cell_id}: val/test must partition main window")
    win = monthly.loc[mask]
    if expected_n is not None and len(win) != expected_n:
        raise ValueError(f"{cell_id}: 主窗实现月数 {len(win)} != {expected_n}")
    wv, wt = win.loc[vmask.loc[mask]], win.loc[tmask.loc[mask]]

    st_f = _sm(p01.stats_block(win["total_net"], win["rf"], window_label))
    st_v = _sm(p01.stats_block(wv["total_net"], wv["rf"], "val"))
    st_t = _sm(p01.stats_block(wt["total_net"], wt["rf"], "test"))

    to = det["turnover"].reindex(win.index)
    dw = W.diff().abs().sum(axis=1) / 2.0
    dw_win = dw.reindex(win.index)
    if meta is not None:
        mw = meta.reindex(win.index)
        reest_valid = mw["reest"].fillna(False).astype(bool)
        hold_frac = (float((~mw.loc[reest_valid, "adjusted"].astype(bool)).mean())
                     if reest_valid.any() else float("nan"))
        n_reest = int(reest_valid.sum())
    else:
        hold_frac, n_reest = float("nan"), 0

    row = {
        "cell_id": cell_id, "family": family, **params,
        "n_months": int(len(win)), "n_val": int(len(wv)), "n_test": int(len(wt)),
        "sharpe_full": st_f["sharpe_rf_excess_STANDARD"],
        "sharpe_val": st_v["sharpe_rf_excess_STANDARD"],
        "sharpe_test": st_t["sharpe_rf_excess_STANDARD"],
        "sharpe_ls_full": p01.sharpe_excess(win["ls_net"], win["rf"]),
        "sharpe_mean_std_DEPRECATED": st_f["sharpe_mean_std_DEPRECATED"],
        "cagr_total": st_f["port_cagr"], "rf_cagr": st_f["rf_cagr"],
        "cagr_diff_full": st_f["cagr_diff"],
        "cagr_diff_val": st_v["cagr_diff"], "cagr_diff_test": st_t["cagr_diff"],
        "geo_excess_full": st_f["geo_excess_cagr"],
        "arith_excess_annual_full": st_f["arith_excess_annual"],
        "vol_full": st_f["vol_annual"],
        "mdd_full": st_f["mdd"], "mdd_val": st_v["mdd"], "mdd_test": st_t["mdd"],
        "cvar95_full": st_f["cvar95"], "cvar99_full": st_f["cvar99"],
        "worst_month_full": st_f["worst_month"], "skew_full": st_f["skew"],
        "longest_recovery_full": st_f["longest_recovery_months"],
        "turnover_mean": float(to.mean()), "turnover_annual": float(to.mean() * 12.0),
        "weight_turnover_annual": float(dw_win.mean() * 12.0),
        "buffer_hold_frac": hold_frac, "n_reest": n_reest,
        "financing_cost_annual": float(win["financing_cost"].mean() * 12.0),
        "borrow_fee_annual": float(win["borrow_fee"].mean() * 12.0),
        "mean_borrowing": float(win["borrowing"].mean()),
        "mean_free_cash": float(win["free_cash"].mean()),
        "max_resid_identity": recon["max_resid_identity"],
    }
    mon = win.reset_index()
    mon.insert(0, "cell_id", cell_id)
    mon["turnover"] = to.values
    for c in W.columns:
        mon[f"w_{c}"] = W[c].reindex(win.index).values
    return row, mon


SURFACE_METRICS = ("sharpe", "cagr_diff", "mdd")


def run_grid(cells: list[tuple], books: dict, legs: pd.DataFrame, rf_m: pd.Series,
             cap_cfg: p03.CapitalConfig, window: tuple[str, str],
             val_window: tuple[str, str], test_window: tuple[str, str],
             expected_n: int | None, window_label: str,
             boot_B: int = BOOT_B, boot_block: int = BOOT_BLOCK,
             boot_seed: int = BOOT_SEED) -> tuple:
    """跑全部 cell → 选参（仅 val）→ 冻结 test 评价 + CI vs IV_ROLL → 曲面。

    返回 (grid, monthly, surface, weights_out, selection)。
    """
    rows, monthlies, wins = [], [], {}
    weights_out = []
    for cid, fam, spec in cells:
        W, meta = weights_for_cell(legs, spec)
        params = (asdict(spec) if isinstance(spec, MinVarConfig)
                  else {"kind": spec["kind"]})
        row, mon = run_cell(cid, fam, params, books, W, meta, rf_m, cap_cfg,
                            window, val_window, test_window, expected_n, window_label)
        rows.append(row)
        monthlies.append(mon)
        wins[cid] = mon.set_index("formation_date")
        if fam in ("control",) or isinstance(spec, MinVarConfig):
            wvalid = W.loc[W.index.isin(wins[cid].index)].copy()
            wvalid.index.name = "formation_date"
            weights_out.append(wvalid.assign(cell_id=cid).reset_index())
        print(f"[cell] {cid:18s} sharpe_full={row['sharpe_full']:.4f} "
              f"val={row['sharpe_val']:.4f} test={row['sharpe_test']:.4f} "
              f"mdd={row['mdd_full']:.4f} wto={row['weight_turnover_annual']:.3f}",
              flush=True)
    grid = pd.DataFrame(rows)
    if "IV_ROLL" not in wins:
        raise RuntimeError("IV_ROLL baseline cell required for CI")
    base = wins["IV_ROLL"]
    sel = select_params(grid, family="grid")
    sel_cid = str(sel["cell_id"])
    for i, row in enumerate(rows):
        w = wins[row["cell_id"]]
        bt = w.loc[_window_mask(w["realized_month"].dt.to_period("M"), test_window)]
        bb = base.loc[bt.index.intersection(base.index)]
        lo, med, hi = boot_sharpe_diff_excess(bt["total_net"], bb["total_net"],
                                              bt["rf"], boot_block, boot_B, boot_seed)
        row["ci_test_lo"], row["ci_test_med"], row["ci_test_hi"] = lo, med, hi
        lo, med, hi = boot_sharpe_diff_excess(w["total_net"], base["total_net"],
                                              w["rf"], boot_block, boot_B, boot_seed)
        row["ci_full_lo"], row["ci_full_med"], row["ci_full_hi"] = lo, med, hi
        row["sharpe_test_minus_ivroll"] = row["sharpe_test"] - float(
            grid.loc[grid["cell_id"] == "IV_ROLL", "sharpe_test"].iloc[0])
        row["sharpe_full_minus_ivroll"] = row["sharpe_full"] - float(
            grid.loc[grid["cell_id"] == "IV_ROLL", "sharpe_full"].iloc[0])
        row["selected"] = row["cell_id"] == sel_cid
    grid = pd.DataFrame(rows)
    sel = grid.loc[grid["cell_id"] == sel_cid].iloc[0]   # 含 CI 列的选中行
    monthly = pd.concat(monthlies, ignore_index=True)
    weights = pd.concat(weights_out, ignore_index=True)

    surf = []
    g = grid[grid["family"] == "grid"]
    for _, r in g.iterrows():
        for wname in ("val", "test", "full"):
            for metric in SURFACE_METRICS:
                surf.append({"delta": r["delta"], "range_mult": r["range_mult"],
                             "window": wname, "metric": metric,
                             "value": r[f"{metric}_{wname}"]})
    surface = pd.DataFrame(surf)
    selection = {
        "family": "grid", "selected_cell": sel_cid,
        "criterion": "val窗总资本rf超额标准夏普(ddof=1,实现月rf)最大；平手→delta大、m小",
        "val_window": list(val_window), "test_window": list(test_window),
        "selected_delta": float(sel["delta"]), "selected_range_mult": float(sel["range_mult"]),
        "sharpe_val": float(sel["sharpe_val"]), "sharpe_test": float(sel["sharpe_test"]),
        "sharpe_full_MIXED": float(sel["sharpe_full"]),
        "ci_test_vs_ivroll": [float(sel["ci_test_lo"]), float(sel["ci_test_med"]),
                              float(sel["ci_test_hi"])],
        "ci_full_vs_ivroll_REFERENCE": [float(sel["ci_full_lo"]), float(sel["ci_full_med"]),
                                        float(sel["ci_full_hi"])],
        "note": "全窗=val+test混合(val参与选参)，仅参考；主结论窗=test（冻结评价）",
    }
    return grid, monthly, surface, weights, selection


# ----------------------------------------------------------------------
# 合成玩具（dry-run 与测试共用；手算封闭形式，不加载 CRSP）
# ----------------------------------------------------------------------
def toy_legs_exact(n_months: int = 24) -> pd.DataFrame:
    """2 资产零均值交替序列：A=±0.02, B=±0.01 同相位。

    偶数窗 N：mean=0，var=a^2*N/(N-1)，cov=aA*aB*N/(N-1)（完全相关）。
    delta=1 → 纯对角 → minvar w1=varB/(varA+varB)=0.2（先验 iv=(1/3,2/3)，
    m=0.25 → lo1=0.25 binding → w=(0.25,0.75)）。
    """
    idx = pd.period_range("2010-01", periods=n_months, freq="M").to_timestamp(how="end")
    sign = np.where(np.arange(n_months) % 2 == 0, 1.0, -1.0)
    return pd.DataFrame({"A": 0.02 * sign, "B": 0.01 * sign}, index=idx)


def toy_legs_sel(n_months: int = 48) -> pd.DataFrame:
    """3 资产确定性序列（选参/PIT 玩具）：val/test 段 regime 不同。"""
    idx = pd.period_range("2010-01", periods=n_months, freq="M").to_timestamp(how="end")
    k = np.arange(n_months)
    sign = np.where(k % 2 == 0, 1.0, -1.0)
    a = 0.02 * sign
    b = 0.01 * sign
    c = -0.015 * sign + 0.004 * np.sin(0.7 * k) + np.where(k >= 30, 0.008, 0.0)
    return pd.DataFrame({"A": a, "B": b, "C": c}, index=idx)


def toy_books_from_legs(legs: pd.DataFrame) -> dict:
    """每腿=1 股 long-only sleeve（互异名，close 时钟，carry=0，internal=0）。

    gross=腿收益；target=1；end_value=1+ret。权重和=1 → L=1,S=0,F=0 →
    PB 账本 B=0,C=0 → total_net=ls_net（手算可验证）。
    """
    from holdings_ledger import Month
    books: dict = {}
    for name in legs.columns:
        book = {}
        for t, r in legs[name].items():
            tgt = pd.Series({f"s_{name}": 1.0})
            book[t] = Month(float(r), tgt, tgt * (1.0 + float(r)), 0.0, 0.0, 0.0, "close")
        books[name] = book
    return books


def toy_rf_daily(start: str = "2010-01-01", end: str = "2014-02-28",
                 level: float = 0.0001) -> pd.Series:
    days = pd.bdate_range(start, end)
    return pd.Series(level, index=days, name="rf")


TOY_WINDOW = ("2011-02", "2014-01")       # 48月腿，warmup=12 → 36 实现月
TOY_VAL = ("2011-02", "2012-01")          # 12 月
TOY_TEST = ("2012-02", "2014-01")         # 24 月
TOY_N = 36


def toy_cfg(**kw) -> MinVarConfig:
    base = dict(warmup=12, reest=6, cov_win=12, vol_win=12, min_cov_obs=8, buffer=0.0)
    base.update(kw)
    return MinVarConfig(**base)


def toy_cells() -> list[tuple]:
    return [
        ("IV_ROLL", "control", {"kind": "iv_roll", "warmup": 12, "reest": 6, "vol_win": 12}),
        ("EQUAL", "control", {"kind": "equal", "warmup": 12}),
        ("MV_D0.5_M0.25", "grid", toy_cfg(delta=0.5)),
        ("MV_D1_M0.25", "grid", toy_cfg(delta=1.0, gamma_long=0.0)),
        ("MV_D0.5_M0.5", "grid", toy_cfg(delta=0.5, range_mult=0.5)),
    ]


# ----------------------------------------------------------------------
# 落盘
# ----------------------------------------------------------------------
def _commit_hash() -> str:
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                           capture_output=True, text=True, timeout=30)
        return r.stdout.strip() if r.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def _estimate_flags() -> dict:
    flags = dict(p03._estimate_flags())
    flags.update({
        "delta_gamma": "收缩率 delta（向对角）/gamma_long（向expanding长期）为选择，网格+变体报告",
        "range_mult": "约束半宽 m：0.25=旧实验75-125%；0.10更温和/0.50更宽，曲面报告",
        "prior": "iv=trailing36月样本std倒数（生产rolling_alloc同约定）；equal变体只报不选",
        "cov_scale": "除以mean diag为正标量缩放，不改最小方差解（数值条件）",
        "history_slice": "legs.iloc[:k]（<t已实现日历P&L，rolling_alloc可观测性约定）；旧alloc_study用iloc[:k-1]额外滞后1月——口径差异",
        "buffer_semantics": "max|desired-上期目标权重|<=buffer(绝对权重单位,默认0.01)不调；非漂移后实际权重",
        "solver": "精确活跃集枚举(3^n)+KKT校验，纯numpy；测试与2资产解析/scipy SLSQP交叉核对",
        "selection": "仅val(2015-02..2020-12实现月)总资本rf超额标准夏普选(delta,m)；test冻结；全窗混合仅参考",
        "pseudo_oos": "2015-2025整体为开发历史/伪OOS（预注册§7）；真正新月份只开封一次",
        "margin_regime": "主口径 PB 15/15（p03_pb 锚点）；与 a1 一致",
        "iv_full_anchor": "全样本iv=前视锚点，仅参照，不参与采纳/选参",
        "old_vs_new": "旧+0.248为mean/std净夏普差(无rf/旧成交腿/全窗伪OOS)，与本rf超额总资本口径不可直接比较",
    })
    return flags


def _write_outputs(outdir: Path, grid: pd.DataFrame, monthly: pd.DataFrame,
                   surface: pd.DataFrame, weights: pd.DataFrame, mode: str,
                   force: bool, extra: dict) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    files = {"a2_grid.csv": grid, "a2_monthly.csv": monthly,
             "a2_surface.csv": surface, "a2_weights.csv": weights}
    for fname in files:
        p = outdir / fname
        if p.exists() and not force:
            raise FileExistsError(f"{p} 已存在；未核验不得覆盖（预注册§9）。用 --force。")
    for fname, df in files.items():
        df.to_csv(outdir / fname, index=False)
    cfg_path = outdir / "a2_config.json"
    if cfg_path.exists() and not force:
        raise FileExistsError(f"{cfg_path} 已存在；用 --force。")
    config = {
        "version": VERSION, "mode": mode, "commit": _commit_hash(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0], "pandas": pd.__version__,
        "numpy": np.__version__,
        "semantics": ("总资本净收益=配权后纯多空P&L(绝对,含10bp费,carry归下月)"
                      "+现金rf+proceeds rf+保证金利息-融资(rf+利差)*B-借券-不可借-基差展期；"
                      "rf入账一次(净基数E-N)；实现月rf匹配；标准夏普ddof=1；"
                      "选参仅val窗，test冻结评价"),
        "grid": {"deltas": list(DELTAS), "ranges": list(RANGES),
                 "reference": {"delta": REF_DELTA, "range_mult": REF_RANGE},
                 "gamma_default": GAMMA_DEFAULT, "buffer_default": BUFFER_DEFAULT,
                 "n_cells": int(len(grid)),
                 "policy": "粗网格先行，报曲面(delta×m×window)非只最优；有平台才细化（另预注册）"},
        "ci": {"method": "paired block bootstrap on total-capital rf excess",
               "statistic": "sqrt(12)*mean(e)/std(e,ddof=1) difference vs IV_ROLL",
               "block": BOOT_BLOCK, "B": BOOT_B, "seed": BOOT_SEED},
        "estimate_flags": _estimate_flags(),
        "pb_anchor": PB_ANCHOR, "old_experiment_anchor": OLD_EXPERIMENT,
    }
    config.update(extra)
    cfg_path.write_text(json.dumps(config, ensure_ascii=False, indent=2, default=str),
                        encoding="utf-8")
    print(f"[out] {outdir}")


# ----------------------------------------------------------------------
# 运行模式
# ----------------------------------------------------------------------
def run_dry(outdir: Path, force: bool) -> int:
    print("[dry] A2 合成玩具：手算约束最小方差/收缩/缓冲/rf超额选参，不加载 CRSP", flush=True)

    # ---- 1. 收缩公式手算：(S+diag(S))/2 ----
    S = np.array([[4.0, 2.0], [2.0, 1.0]]) * 1e-4
    hand = np.array([[4.0, 1.0], [1.0, 1.0]]) * 1e-4
    np.testing.assert_allclose(shrink_cov(S, 0.5), hand, atol=1e-18, rtol=0)
    np.testing.assert_allclose(shrink_cov(S, 1.0), np.diag(np.diag(S)), atol=1e-18, rtol=0)
    np.testing.assert_allclose(shrink_cov(S, 0.0), S, atol=0, rtol=0)
    print("[dry] shrink_cov 手算 (S+diag)/2 / delta=1 纯对角 / delta=0 样本  PASS")

    # ---- 2. 2资产约束最小方差解析手算 ----
    # binding: cov=diag(.04,.01), prior iv=(1/3,2/3), m=.25 → w1_unc=.2<lo1=.25 → (.25,.75)
    cov = np.diag([0.04, 0.01])
    prior = np.array([1.0 / 3.0, 2.0 / 3.0])
    w = minvar_weights(cov, prior, 0.25)
    np.testing.assert_allclose(w, [0.25, 0.75], atol=1e-10, rtol=0)
    # interior: cov=[[.04,.02],[.02,.04]], prior equal → w1=(b-c)/(a+b-2c)=.5
    cov2 = np.array([[0.04, 0.02], [0.02, 0.04]])
    w2 = minvar_weights(cov2, np.array([0.5, 0.5]), 0.25)
    np.testing.assert_allclose(w2, [0.5, 0.5], atol=1e-10, rtol=0)
    # 宽约束 → 无约束解析解 w1=(b-c)/(a+b-2c)
    cov3 = np.array([[0.09, 0.01], [0.01, 0.04]])
    w3 = minvar_weights(cov3, np.array([0.5, 0.5]), 0.99)
    hand3 = (0.04 - 0.01) / (0.09 + 0.04 - 2 * 0.01)
    np.testing.assert_allclose(w3, [hand3, 1 - hand3], atol=1e-9, rtol=0)
    print(f"[dry] minvar 手算 binding=(.25,.75) interior=(.5,.5) 解析={hand3:.6f}  PASS")

    # ---- 3. estimate_cov 手算（交替序列封闭形式）----
    legs2 = toy_legs_exact(24)
    cfg = toy_cfg(delta=1.0, gamma_long=0.0, warmup=12)
    hist = legs2.iloc[:12]
    got = estimate_cov(hist, cfg)
    varA = 0.02 ** 2 * 12.0 / 11.0
    varB = 0.01 ** 2 * 12.0 / 11.0
    scale = (varA + varB) / 2.0
    np.testing.assert_allclose(got, np.diag([varA / scale, varB / scale]),
                               atol=1e-12, rtol=0)
    # gamma=0.5：与 expanding(12月=同窗) 混合 → 同值（此处 hist 恰=tail 窗）
    cfg_g = toy_cfg(delta=1.0, gamma_long=0.5, warmup=12)
    np.testing.assert_allclose(estimate_cov(hist, cfg_g), got, atol=1e-12, rtol=0)
    # 更长历史：expanding 24月 var=a^2*24/23 → 混合手算
    hist24 = legs2.iloc[:24]
    got24 = estimate_cov(hist24, cfg_g)
    lA = 0.02 ** 2 * 24.0 / 23.0
    lB = 0.01 ** 2 * 24.0 / 23.0
    mixA = 0.5 * varA + 0.5 * lA
    mixB = 0.5 * varB + 0.5 * lB
    sc = (mixA + mixB) / 2.0
    np.testing.assert_allclose(got24, np.diag([mixA / sc, mixB / sc]), atol=1e-12, rtol=0)
    print("[dry] estimate_cov 交替序列封闭形式 var=a^2*N/(N-1) + 长期混合手算  PASS")

    # ---- 4. rolling_minvar 首月手算 + PIT + 缓冲 ----
    W, meta = rolling_minvar(legs2, cfg)
    np.testing.assert_allclose(W.iloc[12].values, [0.25, 0.75], atol=1e-10, rtol=0)
    assert np.isnan(W.iloc[:12].values).all()
    legs2_pert = legs2.copy()
    legs2_pert.iloc[15:, 1] *= 5.0     # 只扰动 B：varB 升 → w1_unc 越过 lo1 → 权重应变
    Wp, _ = rolling_minvar(legs2_pert, cfg)
    np.testing.assert_allclose(Wp.iloc[:18].values, W.iloc[:18].values, atol=0, rtol=0)
    assert np.abs(Wp.iloc[18:].values - W.iloc[18:].values).max() > 1e-9
    # 缓冲手算：desired 微变持有 / 大变采纳
    d1 = np.array([0.25, 0.75])
    d2 = np.array([0.255, 0.745])
    d3 = np.array([0.30, 0.70])
    w_b, adj = apply_buffer(d2, d1, 0.01)
    np.testing.assert_allclose(w_b, d1, atol=0, rtol=0)
    assert not adj
    w_b2, adj2 = apply_buffer(d3, d1, 0.01)
    np.testing.assert_allclose(w_b2, d3, atol=0, rtol=0)
    assert adj2
    print("[dry] rolling_minvar 首月=(.25,.75)；未来扰动不变过去权重；缓冲持有/采纳  PASS")

    # ---- 5. 端到端 toy grid：选参只用 val + rf 实现月 + 夏普 ddof=1 手算 ----
    legs3 = toy_legs_sel(48)
    books = toy_books_from_legs(legs3)
    rf_m = p01.rf_monthly(toy_rf_daily())
    cap_cfg = pb_capital_config(50.0)
    grid, monthly, surface, weights, selection = run_grid(
        toy_cells(), books, legs3, rf_m, cap_cfg, TOY_WINDOW, TOY_VAL, TOY_TEST,
        TOY_N, "toy-36mo", boot_B=200)
    sel_cid = selection["selected_cell"]
    # 手算 val 夏普（独立 numpy）：选中 cell 的 val 月 total-rf。
    mon_sel = monthly[monthly["cell_id"] == sel_cid].copy()
    real = pd.to_datetime(mon_sel["realized_month"]).dt.to_period("M")
    vm = (real >= pd.Period(TOY_VAL[0], "M")) & (real <= pd.Period(TOY_VAL[1], "M"))
    e = (mon_sel.loc[vm, "total_net"] - mon_sel.loc[vm, "rf"]).values
    hand_sharpe = float(np.sqrt(12) * e.mean() / np.std(e, ddof=1))
    np.testing.assert_allclose(selection["sharpe_val"], hand_sharpe, atol=1e-12, rtol=0)
    # long-only 玩具：L=1 → B=0,C=0 → total_net == ls_net（rf 不入账，超额仍扣 rf）。
    np.testing.assert_allclose(mon_sel["total_net"].values, mon_sel["ls_net"].values,
                               atol=1e-12, rtol=0)
    # 选参只用 val：扰动 test 段腿收益 → val 夏普/选中配置不变，test 夏普变。
    legs3_pert = legs3.copy()
    legs3_pert.iloc[24:] = legs3_pert.iloc[24:] * 3.0 + 0.01
    books_p = toy_books_from_legs(legs3_pert)
    grid_p, _, _, _, sel_p = run_grid(
        toy_cells(), books_p, legs3_pert, rf_m, cap_cfg, TOY_WINDOW, TOY_VAL, TOY_TEST,
        TOY_N, "toy-pert", boot_B=50)
    assert sel_p["selected_cell"] == sel_cid
    np.testing.assert_allclose(grid_p["sharpe_val"].values, grid["sharpe_val"].values,
                               atol=1e-12, rtol=0)
    assert np.abs(grid_p["sharpe_test"].values - grid["sharpe_test"].values).max() > 1e-6
    print(f"[dry] 选参只用val：选中 {sel_cid} 不变；val夏普手算 {hand_sharpe:.6f} 一致；"
          "test夏普应变  PASS")

    # ---- 6. CI 性质：同序列差=0；lo<=med<=hi ----
    base_mon = monthly[monthly["cell_id"] == "IV_ROLL"].set_index("formation_date")
    lo, med, hi = boot_sharpe_diff_excess(base_mon["total_net"], base_mon["total_net"],
                                          base_mon["rf"], block=6, B=200, seed=3)
    np.testing.assert_allclose([lo, med, hi], [0.0, 0.0, 0.0], atol=1e-12, rtol=0)
    r = grid[grid["cell_id"] == sel_cid].iloc[0]
    assert r["ci_test_lo"] <= r["ci_test_med"] <= r["ci_test_hi"]
    print("[dry] CI 同序列=0 / 分位有序  PASS")

    extra = {"note": "合成玩具，非生产数据；全量须审查后运行",
             "toy_hand_constants": {"minvar_binding": [0.25, 0.75],
                                    "minvar_interior": [0.5, 0.5],
                                    "varA_12mo": varA, "varB_12mo": varB,
                                    "val_sharpe_hand": hand_sharpe},
             "selection": selection,
             "window": {"main": list(TOY_WINDOW), "val": list(TOY_VAL),
                        "test": list(TOY_TEST), "n_months": TOY_N},
             "capital_config": asdict(cap_cfg)}
    _write_outputs(outdir, grid, monthly, surface, weights, "dry-run-toy", force, extra)
    print("[dry] ALL PASS", flush=True)
    return 0


def run_full(outdir: Path, force: bool, spread_bp: float | None,
             boot_B: int, mix_json: Path | None) -> int:
    # 重导入放全量分支：dry-run 不触碰 CRSP/sklearn/scipy。
    from exp_combo_methods import build_legs, rolling_alloc  # noqa: E402

    print("[1/6] build_legs(books=True)（重：CRSP全量面板）...", flush=True)
    legs_all, cand, holdings = build_legs(books=True)
    l5 = legs_all[LEGS].loc[LEG_START:].dropna()
    print(f"      l5: {len(l5)} 月 {l5.index[0].date()} .. {l5.index[-1].date()}", flush=True)

    print("[2/6] 本地 iv 复刻 vs 生产 rolling_alloc 逐位硬对账 ...", flush=True)
    W_prod = rolling_alloc(l5, "iv", warmup=WARMUP, reest=REEST, vol_win=VOL_WIN)
    W_loc, _ = weights_for_cell(l5, {"kind": "iv_roll"})
    np.testing.assert_allclose(W_loc.values, W_prod.values, atol=0, rtol=0,
                               equal_nan=True, err_msg="iv replica != production")
    print("      PASS（逐位一致）", flush=True)

    print("[3/6] rf 实现月 + 资本配置（PB 主口径）...", flush=True)
    rf_m = p01.rf_monthly(p01.load_rf_daily())
    cap_cfg = pb_capital_config(50.0 if spread_bp is None else spread_bp)
    if mix_json is not None:
        override = json.loads(mix_json.read_text(encoding="utf-8"))
        for key, v in override.items():
            if not hasattr(cap_cfg, key):
                raise ValueError(f"unknown config key {key}")
            setattr(cap_cfg, key, v)
    cap_cfg.validate()

    print("[4/6] 网格 23 cell（对照3+主网格12+变体8）+ val选参 + test冻结CI ...", flush=True)
    cells = default_cells()
    grid, monthly, surface, weights, selection = run_grid(
        cells, holdings, l5, rf_m, cap_cfg, (WIN_START[:7], WIN_END[:7]),
        VAL_WINDOW, TEST_WINDOW, EXPECTED_N,
        f"realized {WIN_START[:7]}..{WIN_END[:7]}", boot_B=boot_B)

    print("[5/6] IV_ROLL 复现 p03_pb 锚点（软校验）...", flush=True)
    base = grid[grid["cell_id"] == "IV_ROLL"].iloc[0]
    repro = {"sharpe_diff_vs_p03_pb": float(base["sharpe_full"] - PB_ANCHOR["sharpe_total"]),
             "cagr_diff_vs_p03_pb": float(base["cagr_total"] - PB_ANCHOR["cagr_total"])}
    ok = (abs(repro["sharpe_diff_vs_p03_pb"]) < 1e-6
          and abs(repro["cagr_diff_vs_p03_pb"]) < 1e-6)
    print(f"      复现 p03_pb: {'PASS' if ok else 'WARN 需人工核查'} {repro}", flush=True)

    print("[6/6] 落盘 ...", flush=True)
    show = grid[["cell_id", "family", "sharpe_val", "sharpe_test", "sharpe_full",
                 "mdd_full", "weight_turnover_annual", "ci_test_lo", "ci_test_hi",
                 "selected"]]
    print(show.round(4).to_string(index=False))
    print(f"      选中（仅val）: {selection['selected_cell']}  "
          f"test夏普={selection['sharpe_test']:.4f}  "
          f"CI_test={selection['ci_test_vs_ivroll']}", flush=True)
    _write_outputs(outdir, grid, monthly, surface, weights, "full", force,
                   extra={"window": {"start": WIN_START, "end": WIN_END,
                                     "n_months": EXPECTED_N,
                                     "val": list(VAL_WINDOW), "test": list(TEST_WINDOW)},
                          "legs": LEGS, "selection": selection,
                          "capital_config": asdict(cap_cfg),
                          "reproduction_vs_p03_pb": repro,
                          "reproduction_pass": bool(ok),
                          "iv_replica_vs_production": "exact (atol=0)",
                          "ff_path": str(p01.FF_PATH)})
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="A2 受约束最小方差复验（预注册第二批，新口径）")
    ap.add_argument("--dry-run", action="store_true", help="合成玩具，不加载CRSP")
    ap.add_argument("--force", action="store_true", help="显式覆盖本脚本先前产物")
    ap.add_argument("--outdir", type=Path, default=None)
    ap.add_argument("--spread-bp", type=float, default=None,
                    help="全量融资利差覆盖（年化bp over rf，默认50 ESTIMATE）")
    ap.add_argument("--boot-B", type=int, default=BOOT_B, help="CI bootstrap 次数")
    ap.add_argument("--mix-json", type=Path, default=None,
                    help="全量资本配置覆盖JSON（实测short_mix/不可借等）")
    args = ap.parse_args()
    if args.dry_run:
        return run_dry(args.outdir or HERE / "dryrun_a2", args.force)
    return run_full(args.outdir or HERE, args.force, args.spread_bp, args.boot_B,
                    args.mix_json)


if __name__ == "__main__":
    raise SystemExit(main())