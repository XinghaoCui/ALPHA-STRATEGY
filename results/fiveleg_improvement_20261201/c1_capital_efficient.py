# -*- coding: utf-8 -*-
"""C1 资本效率腿子集 + 实测逐股市值档借券mix（预注册 PRE_REGISTRATION.md §12，第四批）。

经济假设（只读核实 P04 资本化 LOO + P03 实现）
----------------------------------------------
- P04 资本化 leave-one-out：剔 small 腿夏普 1.366→1.523（+0.157）、CAGR +0.15pp、
  MDD −3.57%→−2.03%（帕累托改善）；剔 neissQ 夏普 +0.096。core(+0.313)/ipca(+0.487)
  是价值创造腿。
- **审计发现**：p03.exposure_from_books 只算聚合 L/S/F，不产逐股市值档 mix；
  build_ledger 虽支持 mix_large/mid/small 列，但 P04/B4/RP2 全量均用统一常数
  short_mix=0.4/0.3/0.3（混合借券率 170bp/年），对所有腿空头一视同仁。故
  "small 因小盘借券贵(350bp)而有害" 的归因**实现层不支持**——模型未区分小盘空头。
  真实机制＝small 腿风险调整后贡献为负（通用空头名义/alpha 效应）。且 small 腿
  空头几乎全小盘，统一 170bp **低估**其真实借券费 → 实测市值档会强化 drop-small。

本实验做什么
------------
1. **实测借券 mix**：按形成日 top3000 宇宙 mcap 三分位（large=顶1/3 cap，
   mid=中1/3，small=底1/3），对每个**净空头** permno 分类，按净空头名义加权得
   mix_large/mid/small（逐月 sum=1）。传入 build_ledger 已支持的 mix 列，去除
   P03 关键 ESTIMATE 限制。**不改 p03**（只读调用）。
2. **腿子集**（经济动机，非数据挖掘）：base5 / no_small / no_neiss /
   no_small_no_neiss / core_ipca。各子集 rolling iv(60/6/36) 自估权重 →
   combined_net → P03 资本账本（PB/regT 两配置）。
3. **配对块自助 CI**：子集 vs base5 的月超额（total_net−rf）配对，圆块自助
   （块长 12 月保自相关，2000 次，种子 20261202），ΔSharpe/ΔCAGR 95% CI。
4. **借券率敏感性**：small 档 {150,350,550}bp（PB 实测 mix），base5/no_small
   ΔSharpe 稳健性。
5. **逐腿 small 档占比诊断**：证 small 腿空头集中小盘（实测 mix 下）。

收益语义（P1-1，AGENT.md 统一口径，禁混用）
------------------------------------------
- 腿/combined_net = 纯多空 P&L（自然月、形成月标签、含 10bp 费、carry 归下月、
  未含现金利息）。**纯 P&L 行只报诊断 Sharpe（√12·mean/std，不减 rf）**，
  标 caliber=pure_pnl_DIAGNOSTIC，不得标 sharpe_rf_excess_STANDARD。
- 正式 rf 超额指标仅 cap_PB/regT 行：p03 total_net = ls_net + 现金/proceeds/
  保证金利息 − 融资/违规缺口利差/借券/不可借/基差展期；rf 入账一次后再减实现月
  rf；标准夏普=√12·mean(e)/std(e,ddof=1)。
- 统一 mix（uniform）vs 实测 mix（measured）并列对照，禁混名。

硬闸门（P0）
------------
- base5 统一 mix 资本化 PB 夏普须复现 P04 full=1.3662（<1e-6）。
- 实测 mix 净空头 S 须与 exposure_from_books.short_notional 逐月一致（<1e-10）。
- 实测 mix 逐月 sum=1（<1e-9），各档 ∈[0,1]。
- 重构 base5 pure P&L 与 p01 基准过渡口径诊断对账（软）。

诚实边界
--------
- 2015-2025＝开发历史/伪 OOS，非独立样本。子集选择有样本内成分；只采纳经济动机
  明确（借券/风险调整贡献）且 CI 支持或含经济意义改善者，不自动选全窗最优冒充 OOS。
- 借券率仍 ESTIMATE（无实测借券数据），用敏感性代替；市值档三分位是建模选择。
- mcap=|prc|×shrout（CRSP，shrout 千股），三分位按 top3000 宇宙截面（与生产同宇宙）。
- IPCA 腿读历史发布版逐股目标（K*=9），RESTATED 同源。

用法
----
    py -3.14 -B results/fiveleg_improvement_20261201/c1_capital_efficient.py --dry-run
        合成玩具（手算实测 mix + 子集重配 + 自助可复现），不加载 CRSP。
    py -3.14 -B results/fiveleg_improvement_20261201/c1_capital_efficient.py
        全量（重：build_legs + mcap 面板，审查通过后才允许运行，串行防 OOM）。

输出（全量写本目录 c1_*；dry-run 写 dryrun_c1/，不覆盖正式产物）：
    c1_subsets.csv / c1_bootstrap.csv / c1_borrow_sensitivity.csv /
    c1_leg_borrow.csv / c1_monthly.csv / c1_config.json
"""
from __future__ import annotations

import argparse
import gc
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

import b4_quality_core as b4  # 复用 helper（轻量导入，不触发 CRSP）
import p01_baseline as p01
import p03_capital_ledger as p03
from holdings_ledger import combined_net
from p01_baseline import align_realized, load_rf_daily, rf_monthly, stats_block

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
VERSION = "c1-capital-efficient-v1"
COST = b4.COST
LEGS = b4.LEGS                      # ["core","small","wq40Q","neissQ","ipca"]
WARMUP, REEST, VOL_WIN = b4.WARMUP, b4.REEST, b4.VOL_WIN
LEG_START = b4.LEG_START
WIN_START, WIN_END = b4.WIN_START, b4.WIN_END
EXPECTED_N = b4.EXPECTED_N
FF_PATH = b4.FF_PATH
FUTURE_KEY = b4.FUTURE_KEY
RECON_TOL = 1e-10

# 腿子集（经济动机；base5 为对照）
SUBSETS: dict[str, list[str]] = {
    "base5": ["core", "small", "wq40Q", "neissQ", "ipca"],
    "no_small": ["core", "wq40Q", "neissQ", "ipca"],
    "no_neiss": ["core", "small", "wq40Q", "ipca"],
    "no_small_no_neiss": ["core", "wq40Q", "ipca"],
    "core_ipca": ["core", "ipca"],
}
MIX_MODES = ("uniform", "measured")
CAP_TAGS = ("PB", "regT")
BORROW_GRID = (150.0, 350.0, 550.0)   # small 档年化 bp 敏感性
BOOT_REPS, BOOT_BLOCK, BOOT_SEED = 2000, 12, 20261202
P04_FULL_PB_SHARPE = 1.3662483821428273   # 硬闸门参考（P04 资本化 full 全精度）
GATE_TOL = 1e-6


# ----------------------------------------------------------------------
# 实测逐股市值档借券 mix（纯函数，可手算验证）
# ----------------------------------------------------------------------
def net_short_by_name(books: dict, weights_row: pd.Series, t) -> dict:
    """形成日 t 的逐 (clock,permno) **净**空头名义（跨腿同 session 净额后取负仓）。

    与 p03.exposure_from_books 完全同口径：先按 (clock,k) 累加 target*w（多空
    相消），再取 v<0 且 k!=FUTURE_KEY 为空头。返回 {(clock,permno): 空头名义>0}。
    任一腿缺 book → 返回 None（该月跳过，与 exposure_from_books 同）。
    """
    net: dict = {}
    for name, w in weights_row.items():
        if w == 0 or not np.isfinite(w):
            continue
        m = books[name].get(t)
        if m is None:
            return None
        clock = m.execution_clock or ("open" if name == "small" else "close")
        for k, v in (m.target * w).items():
            key = (clock, k)
            net[key] = net.get(key, 0.0) + float(v)
    short = {key: -v for key, v in net.items()
             if v < 0 and key[1] != FUTURE_KEY}
    return short


def size_tiers(mcap_row: pd.Series) -> tuple[float, float]:
    """截面 mcap 三分位断点 (q33, q66)。large>=q66, mid∈[q33,q66), small<q33。

    只用当日有限 mcap（top3000 宇宙）。不足 3 个有限值 → 退化 (nan,nan)，
    调用方对该月回退统一 mix 并标记（防覆盖偏差，不静默错分）。
    """
    mc = pd.Series(mcap_row, dtype=float).dropna()
    mc = mc[np.isfinite(mc)]
    if len(mc) < 3:
        return (np.nan, np.nan)
    q33, q66 = mc.quantile([1.0 / 3.0, 2.0 / 3.0])
    return (float(q33), float(q66))


def measured_short_mix(books: dict, weights: pd.DataFrame, mcap: pd.DataFrame,
                       univ: pd.DataFrame, dates=None) -> pd.DataFrame:
    """逐形成月实测借券市值档 mix（按净空头名义加权，**top3000 生产宇宙内**三分位）。

    P1-1 修复（审查 2026-12-02）：市值档断点必须在生产 top3000 宇宙内取（与
    factors.prepare 同：mvel1 mcap、|prc|>=min_price elig、rank<=3000），而非全
    CRSP 截面（含微盘会系统性低估 mix_small）。univ 为生产月末布尔掩码。

    返回 DataFrame indexed by date，列 mix_large/mix_mid/mix_small（sum=1）、
    short_notional（净空头总额，用于与 exposure_from_books 硬对账）、
    n_short_names、fallback_uniform（宇宙断点退化或空头不在宇宙/mcap缺失标记）。
    无空头月 mix=(1,0,0)（borrow_fee=0，mix 不影响），fallback=False。
    """
    idx = weights.index if dates is None else pd.DatetimeIndex(dates)
    # univ 按实现月 period 查找（月末 Timestamp 可能与形成日纳秒级差异）。
    univ_p = univ.copy()
    univ_p.index = pd.DatetimeIndex(univ.index).to_period("M")
    recs = []
    for t in idx:
        if t not in weights.index:
            continue
        row = weights.loc[t]
        if row.isna().any():
            continue
        short = net_short_by_name(books, row, t)
        if short is None:
            continue
        S = float(sum(short.values()))
        if S <= 0:
            recs.append({"date": t, "mix_large": 1.0, "mix_mid": 0.0,
                         "mix_small": 0.0, "short_notional": 0.0,
                         "n_short_names": 0, "n_out_univ": 0, "fallback_uniform": False})
            continue
        mc_row = mcap.loc[t] if t in mcap.index else pd.Series(dtype=float)
        per = pd.Timestamp(t).to_period("M")
        if per in univ_p.index:
            u_row = univ_p.loc[per].reindex(mc_row.index).fillna(False).astype(bool)
        else:
            u_row = pd.Series(False, index=mc_row.index)
        mc_univ = mc_row.where(u_row)        # 宇宙外置 NaN → 三分位只在 top3000 内
        q33, q66 = size_tiers(mc_univ)
        fallback = not (np.isfinite(q33) and np.isfinite(q66))
        n_out_univ = 0
        mix = {"large": 0.0, "mid": 0.0, "small": 0.0}
        if fallback:
            # P2-3：宇宙断点退化（<3 有限值）→ **等权三分位回退**（1/3 each），
            # 非 uniform 模式的 cfg.short_mix(0.4/0.3/0.3)；有 fallback_uniform 标记+计数。
            mix = {"large": 1.0 / 3, "mid": 1.0 / 3, "small": 1.0 / 3}
        else:
            for (clock, k), v in short.items():
                # 按**实际** mcap 对宇宙断点分类：宇宙外（rank>3000 微盘）实际 mcap
                # 低于宇宙最小值 → 自然 <q33 归 small（正确，非盲目回退）。仅真正
                # 缺 mcap（NaN）才保守归 small 并标记 fallback。n_out_univ 透明计数。
                cap = mc_row.get(k, np.nan)
                in_univ = bool(u_row.get(k, False))
                if not in_univ:
                    n_out_univ += 1
                if not np.isfinite(cap):
                    mix["small"] += v
                    fallback = True
                elif cap < q33:
                    mix["small"] += v
                elif cap < q66:
                    mix["mid"] += v
                else:
                    mix["large"] += v
        tot = sum(mix.values())
        mix = {k: v / tot for k, v in mix.items()}
        recs.append({"date": t, "mix_large": mix["large"], "mix_mid": mix["mid"],
                     "mix_small": mix["small"], "short_notional": S,
                     "n_short_names": len(short), "n_out_univ": int(n_out_univ),
                     "fallback_uniform": bool(fallback)})
    out = pd.DataFrame(recs)
    if out.empty:
        return pd.DataFrame(columns=["mix_large", "mix_mid", "mix_small",
                                     "short_notional", "n_short_names",
                                     "n_out_univ", "fallback_uniform"]).rename_axis("date")
    return out.set_index("date")


def attach_measured_mix(exp: pd.DataFrame, mix: pd.DataFrame) -> pd.DataFrame:
    """把实测 mix 列并入 exposure 帧（按 date 对齐），并硬对账净空头 S。

    P0 闸门：mix.short_notional 须与 exp.short_notional 逐月一致（<1e-10）；
    mix 逐月 sum=1（<1e-9）。索引须完全覆盖 exp（无缺月）。
    """
    if not mix.index.equals(exp.index):
        # 允许 mix 是 exp 的子集？不允许——必须逐月覆盖，否则借券口径不一致。
        missing = exp.index.difference(mix.index)
        if len(missing):
            raise RuntimeError(f"实测 mix 缺月 {len(missing)}（前5 {list(missing[:5])}）")
        mix = mix.reindex(exp.index)
    dS = float((mix["short_notional"] - exp["short_notional"]).abs().max())
    if not np.isfinite(dS) or dS >= RECON_TOL:
        raise RuntimeError(f"实测 mix 净空头 S 与 exposure 不一致 max diff={dS}")
    s = mix[["mix_large", "mix_mid", "mix_small"]].sum(axis=1)
    ds = float((s - 1.0).abs().max())
    if not np.isfinite(ds) or ds >= 1e-9:
        raise RuntimeError(f"实测 mix 逐月 sum!=1 max dev={ds}")
    out = exp.copy()
    for c in ("mix_large", "mix_mid", "mix_small"):
        out[c] = mix[c]
    return out


# ----------------------------------------------------------------------
# 资本账本运行（统一/实测 mix × PB/regT）
# ----------------------------------------------------------------------
def load_cap_configs() -> dict:
    cfgs = {}
    for tag, fname in (("regT", "p03_config_regt.json"), ("PB", "p03_config_pb.json")):
        cfg = p03.CapitalConfig()
        p = HERE / fname
        if p.exists():
            for k, val in json.loads(p.read_text(encoding="utf-8")).items():
                if not hasattr(cfg, k):
                    raise ValueError(f"unknown capital config key {k}")
                setattr(cfg, k, val)
        cfg.validate()
        cfgs[tag] = cfg
    return cfgs


def capital_run(hold: dict, W: pd.DataFrame, rf_m: pd.Series, cfg,
                mcap: pd.DataFrame | None, univ: pd.DataFrame | None,
                measured: bool) -> tuple[dict, pd.DataFrame, dict]:
    """子集资本账本：exposure → (实测 mix) → build_ledger → 正式 rf 超额指标。

    返回 (capital_metrics, 主窗逐月 ledger 子帧, 对账摘要)。measured=True 需 mcap+univ。
    """
    exp = p03.exposure_from_books(hold, W, cost=COST)
    mix_info = None
    if measured:
        if mcap is None or univ is None:
            raise ValueError("measured mix 需 mcap + univ 面板")
        mix = measured_short_mix(hold, W, mcap, univ, dates=exp.index)
        exp = attach_measured_mix(exp, mix)
        mix_info = {"n_fallback_uniform": int(mix["fallback_uniform"].sum()),
                    "n_out_univ_months": int((mix["n_out_univ"] > 0).sum()),
                    "mean_mix_small": float(mix["mix_small"].mean()),
                    "mean_mix_large": float(mix["mix_large"].mean())}
    led, recon = p03.build_ledger(exp, rf_m, cfg)
    met, sub = b4.capital_metrics(led)
    if mix_info is not None:
        recon = {**recon, **mix_info}
    return met, sub, recon


def pure_run(hold: dict, W: pd.DataFrame, rf_m: pd.Series) -> tuple[dict, pd.DataFrame]:
    """纯多空 P&L 诊断（不减 rf，P1-1）。"""
    port = combined_net(hold, W, cost=COST).dropna()
    return b4.series_metrics(port, rf_m)


# ----------------------------------------------------------------------
# 配对圆块自助（ΔSharpe / ΔCAGR 显著性）
# ----------------------------------------------------------------------
def _sharpe(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    sd = x.std(ddof=1)
    if sd <= 0 or not np.isfinite(sd):
        return np.nan
    return float(np.sqrt(12.0) * x.mean() / sd)


def _cagr(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n == 0:
        return np.nan
    growth = float(np.prod(1.0 + x))
    if growth <= 0:
        return np.nan
    return growth ** (12.0 / n) - 1.0


def paired_block_bootstrap(excess_a: pd.Series, excess_b: pd.Series,
                           reps: int = BOOT_REPS, block: int = BOOT_BLOCK,
                           seed: int = BOOT_SEED) -> dict:
    """配对圆块自助：重采样 (a,b) 月对，保跨序列同期相关与序列内自相关。

    圆块（circular）：起点 uniform[0,n)，取 block 个连续（模 n）索引，拼到 n 长。
    每 rep 算 Sharpe(a*)−Sharpe(b*) 与 CAGR(a*)−CAGR(b*)。返回点估 + 95% CI。
    点估用全样本（非自助均值）。CI 跨零＝不显著（诚实标注）。
    """
    a = pd.Series(excess_a).dropna()
    b = pd.Series(excess_b).dropna()
    common = a.index.intersection(b.index)
    a = a.reindex(common).to_numpy(dtype=float)
    b = b.reindex(common).to_numpy(dtype=float)
    n = len(a)
    if n < block + 2:
        return {"n": n, "d_sharpe": np.nan, "d_sharpe_lo": np.nan,
                "d_sharpe_hi": np.nan, "d_cagr": np.nan, "d_cagr_lo": np.nan,
                "d_cagr_hi": np.nan, "sig_sharpe": False}
    point_ds = _sharpe(a) - _sharpe(b)
    point_dc = _cagr(a) - _cagr(b)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    ds = np.empty(reps)
    dc = np.empty(reps)
    for r in range(reps):
        starts = rng.integers(0, n, size=n_blocks)
        idx = (starts[:, None] + np.arange(block)[None, :]) % n
        idx = idx.ravel()[:n]
        ds[r] = _sharpe(a[idx]) - _sharpe(b[idx])
        dc[r] = _cagr(a[idx]) - _cagr(b[idx])
    ds = ds[np.isfinite(ds)]
    dc = dc[np.isfinite(dc)]
    lo_s, hi_s = (np.percentile(ds, [2.5, 97.5]) if len(ds) else (np.nan, np.nan))
    lo_c, hi_c = (np.percentile(dc, [2.5, 97.5]) if len(dc) else (np.nan, np.nan))
    return {"n": n, "d_sharpe": float(point_ds),
            "d_sharpe_lo": float(lo_s), "d_sharpe_hi": float(hi_s),
            "d_cagr": float(point_dc), "d_cagr_lo": float(lo_c),
            "d_cagr_hi": float(hi_c),
            "sig_sharpe": bool(np.isfinite(lo_s) and lo_s > 0 or hi_s < 0)}


# ----------------------------------------------------------------------
# 逐腿借券诊断（实测 mix 下，证 small 腿空头集中小盘）
# ----------------------------------------------------------------------
def leg_borrow_diag(books: dict, mcap: pd.DataFrame, univ: pd.DataFrame,
                    rf_m: pd.Series, cfg) -> pd.DataFrame:
    """每腿单独 $1 名义账本：实测 small 档占比 + 年化借券费（**均限主窗**，P2-6）。

    单腿 rolling 不适用（仅一腿），用全 1 权重。隔离每腿借券负担与市值档结构。
    mix 均值/空头名义/fallback 计数与 borrow_fee 同主窗，避免混窗口径。
    """
    rows = []
    for nm in LEGS:
        hold = {nm: books[nm]}
        idx = pd.DatetimeIndex(sorted(books[nm]))
        W = pd.DataFrame({nm: 1.0}, index=idx)
        exp = p03.exposure_from_books(hold, W, cost=COST)
        mix = measured_short_mix(hold, W, mcap, univ, dates=exp.index)
        exp_m = attach_measured_mix(exp, mix)
        led, _ = p03.build_ledger(exp_m, rf_m, cfg)
        sub = led.loc[b4.window_mask(led)]
        win_idx = sub.index
        mix_w = mix.reindex(win_idx)
        exp_w = exp.reindex(win_idx)
        borrow_annual = float(sub["borrow_fee"].mean() * 12.0) if len(sub) else np.nan
        rows.append({"leg": nm, "n_window": int(len(sub)),
                     "mean_mix_small": float(mix_w["mix_small"].mean()),
                     "mean_mix_mid": float(mix_w["mix_mid"].mean()),
                     "mean_mix_large": float(mix_w["mix_large"].mean()),
                     "mean_short_notional": float(exp_w["short_notional"].mean()),
                     "borrow_fee_annual": borrow_annual,
                     "n_fallback": int(mix_w["fallback_uniform"].sum()),
                     "n_out_univ_months": int((mix_w["n_out_univ"] > 0).sum())})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# 合成玩具（dry-run / 单元测试共用；手算封闭形式，不加载 CRSP）
# ----------------------------------------------------------------------
TOY_DATES = pd.to_datetime(["2015-01-31", "2015-02-28", "2015-03-31"])


def toy_mcap() -> pd.DataFrame:
    """6 股 mcap（手算三分位）：a=100,b=200,c=300,d=400,e=500,f=600。
    q33=quantile(1/3), q66=quantile(2/3)（pandas 线性插值）。
    """
    return pd.DataFrame([[100., 200., 300., 400., 500., 600.]] * 3,
                        index=TOY_DATES, columns=list("abcdef"))


def toy_univ() -> pd.DataFrame:
    """玩具宇宙掩码：6 股全 elig（<3000），月末=TOY_DATES。全 True。"""
    return pd.DataFrame(True, index=TOY_DATES, columns=list("abcdef"))


def toy_books_two_leg() -> dict:
    """两腿玩具 book：core 空 a(小)/多 f(大)；small 空 b,c(小)。净空头手算。

    Month(gross, target, end_value, cost, turnover, carry, clock)；gross=target@r。
    逐月 r 微变使 ls_net 非退化。目标固定（mix 手算只依赖目标×权重）。
    """
    from holdings_ledger import Month
    core_tgt = pd.Series({"a": -0.5, "f": 0.5})
    small_tgt = pd.Series({"b": -0.5, "c": -0.5})
    rets = pd.DataFrame([[0.01, 0.02, -0.01, 0.0, 0.0, 0.03],
                         [-0.02, 0.01, 0.02, 0.0, 0.0, -0.01],
                         [0.03, -0.01, 0.01, 0.0, 0.0, 0.02]],
                        index=TOY_DATES, columns=list("abcdef"))
    core, small = {}, {}
    for t in TOY_DATES:
        r = rets.loc[t]
        rc = r.reindex(core_tgt.index).fillna(0.0)
        rs = r.reindex(small_tgt.index).fillna(0.0)
        core[t] = Month(float(core_tgt @ rc), core_tgt.copy(), core_tgt * (1.0 + rc),
                        0.0, 0.0, 0.0, "close")
        small[t] = Month(float(small_tgt @ rs), small_tgt.copy(), small_tgt * (1.0 + rs),
                         0.0, 0.0, 0.0, "open")
    return {"core": core, "small": small}


def toy_weights() -> pd.DataFrame:
    return pd.DataFrame({"core": [0.5, 0.5, 0.5], "small": [0.5, 0.5, 0.5]},
                        index=TOY_DATES)


def toy_rf_m() -> pd.Series:
    return pd.Series([0.002, 0.003, 0.004, 0.002],
                     index=pd.period_range("2015-01", periods=4, freq="M"))


def toy_hand_mix() -> dict:
    """手算实测 mix（t1，core w=0.5/small w=0.5）：
    core 净空 a=0.25（close），small 净空 b=0.25,c=0.25（open）。S=0.75。
    mcap 三分位 q33/q66 由 [100..600] 算：q33=266.67,q66=433.33（线性插值）。
    a=100<q33→small；b=200<q33→small；c=300∈[q33,q66)→mid。
    mix_small=(0.25+0.25)/0.75=2/3；mix_mid=0.25/0.75=1/3；mix_large=0。
    """
    mc = pd.Series([100., 200., 300., 400., 500., 600.])
    q33, q66 = mc.quantile([1 / 3, 2 / 3])
    return {"q33": float(q33), "q66": float(q66),
            "mix_small": 2 / 3, "mix_mid": 1 / 3, "mix_large": 0.0, "S": 0.75}


def toy_excess_pair() -> tuple[pd.Series, pd.Series]:
    """配对月超额玩具（n=40，块长12可跑）：a 均值略高，b 略低，同期相关。"""
    rng = np.random.default_rng(7)
    idx = pd.period_range("2015-01", periods=40, freq="M").to_timestamp(how="end")
    common = rng.normal(0.004, 0.02, 40)
    a = pd.Series(common + rng.normal(0.0015, 0.004, 40), index=idx)
    b = pd.Series(common + rng.normal(0.0, 0.004, 40), index=idx)
    return a, b


# ----------------------------------------------------------------------
# 输出守卫 / 落盘（复用 b4）
# ----------------------------------------------------------------------
def _write_outputs(outdir: Path, tables: dict, config: dict, force: bool) -> None:
    b4._guard_outputs(outdir, list(tables) + ["c1_config.json"], force)
    outdir.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(outdir / name, index=False)
    (outdir / "c1_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def _base_config(mode: str) -> dict:
    return {"version": VERSION, "mode": mode, "cost": COST,
            "warmup": WARMUP, "reest": REEST, "vol_win": VOL_WIN,
            "leg_start": LEG_START, "win": [WIN_START, WIN_END],
            "expected_n": EXPECTED_N, "subsets": SUBSETS,
            "mix_modes": MIX_MODES, "cap_tags": CAP_TAGS,
            "borrow_grid": BORROW_GRID,
            "bootstrap": {"reps": BOOT_REPS, "block": BOOT_BLOCK, "seed": BOOT_SEED},
            "commit": b4._commit_hash(),
            "caliber_note": "纯P&L行=诊断(不减rf)；正式仅cap_PB/regT(total_net−实现月rf)"}


# ----------------------------------------------------------------------
# dry-run（玩具，手算验证，不加载 CRSP）
# ----------------------------------------------------------------------
def run_dry(outdir: Path, force: bool) -> int:
    print("[dry] C1 玩具：实测 mix 手算 + 子集重配 + 自助可复现", flush=True)
    books = toy_books_two_leg()
    W = toy_weights()
    mcap = toy_mcap()
    univ = toy_univ()
    rf_m = toy_rf_m()
    hand = toy_hand_mix()

    # 1. 实测 mix 手算对账
    mix = measured_short_mix(books, W, mcap, univ)
    r0 = mix.iloc[0]
    assert abs(r0["mix_small"] - hand["mix_small"]) < 1e-9, r0["mix_small"]
    assert abs(r0["mix_mid"] - hand["mix_mid"]) < 1e-9, r0["mix_mid"]
    assert abs(r0["mix_large"] - hand["mix_large"]) < 1e-9
    assert abs(r0["short_notional"] - hand["S"]) < 1e-9
    print(f"[dry] 实测mix手算 PASS: small={r0['mix_small']:.4f}(=2/3) "
          f"mid={r0['mix_mid']:.4f}(=1/3) S={r0['short_notional']:.4f}(=0.75)", flush=True)

    # 2. 净空头 S 与 exposure_from_books 硬对账
    exp = p03.exposure_from_books(books, W, cost=COST)
    exp_m = attach_measured_mix(exp, mix)
    assert "mix_small" in exp_m.columns
    print(f"[dry] 净空头S对账 PASS (max diff<1e-10); mix sum=1 PASS", flush=True)

    # 3. 统一 vs 实测 mix 资本账本（玩具 cfg，借券小档高→实测借券费更高）
    cfg = p03.CapitalConfig(margin_long=0.5, margin_short=0.5,
                            financing_spread_bp=120.0,
                            borrow_tiers_bp={"large": 60.0, "mid": 120.0, "small": 240.0},
                            short_mix={"large": 0.4, "mid": 0.3, "small": 0.3},
                            margin_violation_policy="warn")
    led_u, _ = p03.build_ledger(exp, rf_m, cfg)
    led_m, _ = p03.build_ledger(exp_m, rf_m, cfg)
    # 实测 small 占比 2/3 > 统一 0.3 → 实测借券费 >= 统一
    bf_u = float(led_u["borrow_fee"].iloc[0])
    bf_m = float(led_m["borrow_fee"].iloc[0])
    assert bf_m >= bf_u - 1e-12, (bf_m, bf_u)
    print(f"[dry] 实测借券费({bf_m:.6f}) >= 统一({bf_u:.6f}) PASS（small占比2/3>0.3）",
          flush=True)

    # 4. 子集重配（base5 vs no_small 玩具：两腿→单腿）
    hold_full = books
    hold_ns = {"core": books["core"]}
    W_ns = pd.DataFrame({"core": [1.0, 1.0, 1.0]}, index=TOY_DATES)
    port_full = combined_net(hold_full, W, cost=COST).dropna()
    port_ns = combined_net(hold_ns, W_ns, cost=COST).dropna()
    assert len(port_full) == 3 and len(port_ns) == 3
    print(f"[dry] 子集重配 PASS: base5 n={len(port_full)} no_small n={len(port_ns)}",
          flush=True)

    # 5. 自助可复现（同种子同 CI）
    a, b = toy_excess_pair()
    r1 = paired_block_bootstrap(a, b, reps=300, block=12, seed=BOOT_SEED)
    r2 = paired_block_bootstrap(a, b, reps=300, block=12, seed=BOOT_SEED)
    assert r1["d_sharpe_lo"] == r2["d_sharpe_lo"]
    assert r1["d_sharpe_hi"] == r2["d_sharpe_hi"]
    assert np.isfinite(r1["d_sharpe"])
    print(f"[dry] 自助可复现 PASS: ΔSharpe={r1['d_sharpe']:.4f} "
          f"CI[{r1['d_sharpe_lo']:.4f},{r1['d_sharpe_hi']:.4f}] sig={r1['sig_sharpe']}",
          flush=True)

    config = _base_config("dry")
    config["toy_hand_mix"] = hand
    config["toy_borrow_fee"] = {"uniform": bf_u, "measured": bf_m}
    config["toy_bootstrap"] = r1
    tables = {"c1_toy_mix.csv": mix.reset_index(),
              "c1_toy_ledger_uniform.csv": led_u.reset_index(),
              "c1_toy_ledger_measured.csv": led_m.reset_index()}
    _write_outputs(outdir, tables, config, force)
    print(f"[dry] 落盘 {outdir}", flush=True)
    return 0


# ----------------------------------------------------------------------
# 全量（重：build_legs + mcap 面板；审查通过后串行运行）
# ----------------------------------------------------------------------
def run_full(outdir: Path, force: bool) -> int:
    import exp_combo_methods as ecm

    checks: dict = {}
    print("[1/7] build_legs(books=True)（重：生产五腿 book）...", flush=True)
    legs_all, cand, holdings_prod = ecm.build_legs(books=True)
    books = {nm: holdings_prod[nm] for nm in LEGS}
    del legs_all, cand, holdings_prod
    gc.collect()

    print("[2/7] prepare（生产 top3000 宇宙 + mvel1 mcap，实测市值档借券 mix 用）...",
          flush=True)
    from factors import prepare
    # P2-7：start/end 下推降内存（只需 LEG_START 前热身到 WIN_END 的形成日截面）。
    d = prepare(start="2009-06-01", end=WIN_END, top_univ=3000)
    mcap = d.mcap
    univ = d.univ
    del d
    gc.collect()

    print("[3/7] rf 实现月 + 资本配置（PB/regT）...", flush=True)
    rf_m = rf_monthly(load_rf_daily())
    cap_cfgs = load_cap_configs()

    # --- base5 统一 mix 硬闸门：复现 P04 full PB 夏普 ---
    print("[4/7] base5 统一 mix 硬闸门（复现 P04 full PB=1.3662）...", flush=True)
    hold5 = {nm: books[nm] for nm in SUBSETS["base5"]}
    l5 = b4.leg_natural_frame(hold5, LEGS).loc[LEG_START:].dropna()
    W5 = ecm.rolling_alloc(l5, "iv", warmup=WARMUP, reest=REEST, vol_win=VOL_WIN)
    met5_u, sub5_u, _ = capital_run(hold5, W5, rf_m, cap_cfgs["PB"], None, None,
                                    measured=False)
    sh5_u = met5_u["sharpe_rf_excess_STANDARD"]
    diff_gate = abs(sh5_u - P04_FULL_PB_SHARPE)
    checks["base5_uniform_PB_vs_P04_diff"] = diff_gate
    if diff_gate >= GATE_TOL:
        raise RuntimeError(f"base5 统一 mix PB 夏普 {sh5_u:.6f} != P04 {P04_FULL_PB_SHARPE} "
                           f"(diff={diff_gate:.2e})")
    print(f"      base5 统一mix PB Sharpe={sh5_u:.6f} vs P04 diff={diff_gate:.2e} PASS",
          flush=True)
    n_win5 = int(b4.window_mask(sub5_u).sum()) if len(sub5_u) else 0
    checks["base5_n_window"] = n_win5
    if n_win5 != EXPECTED_N:
        raise RuntimeError(f"base5 主窗实现月数 {n_win5} != 预期 {EXPECTED_N}（数据末端/窗口异常）")
    base5_index = sub5_u.index   # P2-5：子集 Δ 同样本断言参考

    # --- 逐子集 × mix_mode × cap_tag ---
    print("[5/7] 逐子集：rolling iv → 纯P&L诊断 + 统一/实测 mix 资本账本...", flush=True)
    subset_rows = []
    monthly_rows = []
    excess_measured_PB: dict[str, pd.Series] = {}
    recon_all = {}
    W_by_subset = {}
    for v, legs in SUBSETS.items():
        hold = {nm: books[nm] for nm in legs}
        lv = b4.leg_natural_frame(hold, legs).loc[LEG_START:].dropna()
        Wv = ecm.rolling_alloc(lv, "iv", warmup=WARMUP, reest=REEST, vol_win=VOL_WIN)
        W_by_subset[v] = Wv
        # 纯 P&L 诊断（不减 rf）
        met_p, mon_p = pure_run(hold, Wv, rf_m)
        det = combined_net(hold, Wv, cost=COST, details=True)
        subset_rows.append({"subset": v, "n_legs": len(legs), "mix_mode": "none",
                            "cap_tag": "none", "caliber": "pure_pnl_DIAGNOSTIC",
                            **met_p, "mean_turnover": float(det["turnover"].mean()),
                            "mean_cost": float(det["cost"].mean())})
        for measured in (False, True):
            mm = "measured" if measured else "uniform"
            for tag in CAP_TAGS:
                met_c, sub_c, recon = capital_run(hold, Wv, rf_m, cap_cfgs[tag],
                                                  mcap if measured else None,
                                                  univ if measured else None, measured)
                # P2-5：同样本 Δ——各子集主窗索引须与 base5 一致；不一致则在
                # base5 主窗共同样本上重算（要求子集覆盖 base5 全部月，否则报错）。
                if not sub_c.index.equals(base5_index):
                    missing = base5_index.difference(sub_c.index)
                    if len(missing):
                        raise RuntimeError(
                            f"子集 {v}/{mm}/{tag} 缺 base5 主窗月 {len(missing)}，无法同样本比较")
                    sub_c = sub_c.reindex(base5_index)
                    sm = {r["metric"]: r["value"]
                          for r in stats_block(sub_c["total_net"], sub_c["rf"], "x")}
                    met_c = {k: sm[k] for k in b4.METRIC_KEYS}
                    recon = {**recon, "resampled_to_base5_window": True}
                recon_all[f"{v}_{mm}_{tag}"] = recon
                row = {"subset": v, "n_legs": len(legs), "mix_mode": mm,
                       "cap_tag": tag, "caliber": "total_capital", **met_c,
                       "n_margin_violations": int(recon.get("n_margin_violations", 0))}
                if measured:
                    row["mean_mix_small"] = recon.get("mean_mix_small")
                    row["n_fallback_uniform"] = recon.get("n_fallback_uniform")
                subset_rows.append(row)
                if measured and tag == "PB":
                    excess_measured_PB[v] = sub_c["excess_total"]
                    for _, r in sub_c.iterrows():
                        monthly_rows.append({
                            "subset": v, "mix_mode": mm, "cap_tag": tag,
                            "formation_date": r.name,
                            "realized_month": r["realized_month"],
                            "total_net": r["total_net"], "rf": r["rf"],
                            "excess": r["excess_total"], "borrow_fee": r["borrow_fee"],
                            "caliber": "total_capital"})
        sh_pb = next(r["sharpe_rf_excess_STANDARD"] for r in subset_rows
                     if r["subset"] == v and r["mix_mode"] == "measured"
                     and r["cap_tag"] == "PB")
        print(f"      {v}: 实测mix PB Sharpe={sh_pb:.4f} "
              f"CAGR={next(r['port_cagr'] for r in subset_rows if r['subset']==v and r['mix_mode']=='measured' and r['cap_tag']=='PB'):.4f}",
              flush=True)

    # Δ vs base5（同 mix_mode 同 cap_tag）
    by_key: dict = {}
    for row in subset_rows:
        if row["caliber"] != "total_capital":
            continue
        by_key.setdefault((row["mix_mode"], row["cap_tag"]), {})[row["subset"]] = row
    for key, rows in by_key.items():
        b = rows.get("base5")
        if b is None:
            continue
        for v, row in rows.items():
            row["delta_sharpe_vs_base5"] = row["sharpe_rf_excess_STANDARD"] - b["sharpe_rf_excess_STANDARD"]
            row["delta_cagr_vs_base5"] = row["port_cagr"] - b["port_cagr"]
            row["delta_mdd_vs_base5"] = row["mdd"] - b["mdd"]

    # --- 自助 CI（实测 PB）+ 借券敏感性 + 逐腿借券诊断 ---
    print("[6/7] 配对块自助 CI + 借券敏感性 + 逐腿借券诊断...", flush=True)
    boot_rows = []
    base_ex = excess_measured_PB.get("base5")
    for v, ex in excess_measured_PB.items():
        if v == "base5" or base_ex is None:
            continue
        r = paired_block_bootstrap(ex, base_ex)
        boot_rows.append({"subset": v, "mix_mode": "measured", "cap_tag": "PB", **r})
    # 借券敏感性：small 档 grid（PB 实测 mix），base5/no_small
    sens_rows = []
    for bp in BORROW_GRID:
        cfg = cap_cfgs["PB"]
        cfg_s = p03.CapitalConfig(**{**asdict(cfg),
                                     "borrow_tiers_bp": {**cfg.borrow_tiers_bp, "small": bp}})
        cfg_s.validate()
        sh = {}
        for v in ("base5", "no_small"):
            hold = {nm: books[nm] for nm in SUBSETS[v]}
            met_c, _, _ = capital_run(hold, W_by_subset[v], rf_m, cfg_s, mcap, univ, True)
            sh[v] = met_c["sharpe_rf_excess_STANDARD"]
        sens_rows.append({"small_borrow_bp": bp, "base5_sharpe": sh["base5"],
                          "no_small_sharpe": sh["no_small"],
                          "delta_sharpe": sh["no_small"] - sh["base5"]})
    leg_borrow = leg_borrow_diag(books, mcap, univ, rf_m, cap_cfgs["PB"])

    print("[7/7] 落盘 ...", flush=True)
    config = _base_config("full")
    config["data"] = {"ff": {"path": str(FF_PATH), "sha256_16": b4._sha16(FF_PATH)},
                      "crsp": "data_loader.load_crsp（运行时加载）",
                      "mcap": "factors.prepare mvel1（生产同口径），top3000 宇宙内截面三分位",
                      "univ": "factors.prepare(top_univ=3000) 生产布尔掩码（|prc|>=min_price elig & rank<=3000）",
                      "other_legs": "exp_combo_methods.build_legs(books=True) 生产 book（只读）",
                      "ipca_targets": "历史发布版 K*=9（RESTATED 同源）"}
    config["capital_configs"] = {tag: asdict(cfg) for tag, cfg in cap_cfgs.items()}
    config["estimate_flags"] = p03._estimate_flags()
    config["checks"] = checks
    config["reconciliation"] = recon_all
    config["tier_definition"] = "large=mcap>=q66, mid=[q33,q66), small<q33；q33/q66=当日top3000生产宇宙内有限mvel1三分位（线性插值）；宇宙外置NaN不参与断点"
    config["honest_caveats"] = [
        "2015-2025开发历史伪OOS，非独立样本",
        "子集选择有样本内成分，只采纳经济动机明确且CI支持/含经济意义改善者",
        "借券率仍ESTIMATE（无实测借券数据），敏感性代替",
        "市值档三分位是建模选择；RESTATED同源"]
    tables = {"c1_subsets.csv": pd.DataFrame(subset_rows),
              "c1_bootstrap.csv": pd.DataFrame(boot_rows),
              "c1_borrow_sensitivity.csv": pd.DataFrame(sens_rows),
              "c1_leg_borrow.csv": leg_borrow,
              "c1_monthly.csv": pd.DataFrame(monthly_rows)}
    _write_outputs(outdir, tables, config, force)
    show = pd.DataFrame(subset_rows)
    show = show[show["caliber"] == "total_capital"]
    cols = ["subset", "mix_mode", "cap_tag", "sharpe_rf_excess_STANDARD",
            "port_cagr", "mdd", "cvar95", "worst_month", "delta_sharpe_vs_base5"]
    print(show[[c for c in cols if c in show.columns]].to_string(index=False), flush=True)
    print("\n[bootstrap 实测PB ΔSharpe vs base5]", flush=True)
    print(pd.DataFrame(boot_rows).to_string(index=False), flush=True)
    print("\n[借券敏感性]", flush=True)
    print(pd.DataFrame(sens_rows).to_string(index=False), flush=True)
    print("\n[逐腿借券诊断]", flush=True)
    print(leg_borrow.to_string(index=False), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="C1 资本效率腿子集 + 实测借券mix")
    ap.add_argument("--dry-run", action="store_true", help="合成玩具，不加载 CRSP")
    ap.add_argument("--force", action="store_true", help="覆盖已有输出（默认拒绝）")
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()
    if args.dry_run:
        outdir = Path(args.outdir) if args.outdir else HERE / "dryrun_c1"
        return run_dry(outdir, args.force)
    outdir = Path(args.outdir) if args.outdir else HERE
    return run_full(outdir, args.force)


if __name__ == "__main__":
    raise SystemExit(main())