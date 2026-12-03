# -*- coding: utf-8 -*-
"""One-load experiment for the three signals inside the five-leg core sleeve."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
FIVELEG = ROOT / "results" / "fiveleg_improvement_20261201"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(FIVELEG))

from exp_combo_methods import build_leg_variants, rolling_alloc  # noqa: E402
from holdings_ledger import combined_net  # noqa: E402
import p01_baseline as p01  # noqa: E402
import p04_attribution as p04  # noqa: E402

VERSION = "core-window-v1"
BASELINE_SHARPE = 1.3662483821428273
NBOOT = 2000
BLOCK = 12
SEED = 20261203
EXPECTED_N = 131
EXPECTED_PERIODS = pd.period_range("2015-02", "2025-12", freq="M")
FROZEN_BASELINE = FIVELEG / "p03_pb" / "p03_ledger_monthly.csv"
OUTPUTS = [
    "core_window_summary.csv",
    "core_window_monthly.csv",
    "core_window_outer_weights.csv",
    "core_window_signal_weights.csv",
    "core_window_inference.csv",
    "core_window_report.md",
    "core_window_manifest.json",
]

VARIANTS = OrderedDict([
    ("iv36_prod", ("equal", 1000, 0.60, 36, "iv")),
    ("iv24", ("equal", 1000, 0.60, 24, "iv")),
    ("iv12", ("equal", 1000, 0.60, 12, "iv")),
    ("iv18", ("equal", 1000, 0.60, 18, "iv")),
    ("iv48", ("equal", 1000, 0.60, 48, "iv")),
    ("iv60", ("equal", 1000, 0.60, 60, "iv")),
    ("equal_1_3", ("equal", 1000, 0.60, 36, "equal")),
    ("ewma_hl12", ("equal", 1000, 0.60, 12, "ewma")),
    ("ewma_hl24", ("equal", 1000, 0.60, 24, "ewma")),
    ("iv36_cap50", ("equal", 1000, 0.50, 36, "iv")),
    ("iv36_cap70", ("equal", 1000, 0.70, 36, "iv")),
])
OUTER_MODES = ("adaptive_outer", "frozen_iv36_outer")


def sharpe(excess) -> float:
    x = np.asarray(excess, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 3 or np.ptp(x) == 0:
        return np.nan
    sd = x.std(ddof=1)
    return float(np.sqrt(12.0) * x.mean() / sd) if sd > 0 else np.nan


def cagr(net) -> float:
    x = np.asarray(net, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 3 or np.any(x <= -1):
        return np.nan
    return float(np.prod(1.0 + x) ** (12.0 / len(x)) - 1.0)


def block_bootstrap(v_ex, b_ex, v_net, b_net, nboot=NBOOT, block=BLOCK, seed=SEED):
    v_ex = np.asarray(v_ex, float)
    b_ex = np.asarray(b_ex, float)
    v_net = np.asarray(v_net, float)
    b_net = np.asarray(b_net, float)
    n = len(v_ex)
    if not (len(b_ex) == len(v_net) == len(b_net) == n) or n < block + 6:
        raise ValueError("paired bootstrap inputs are not aligned")
    rng = np.random.default_rng(seed)
    starts = np.arange(n - block + 1)
    nblocks = int(np.ceil(n / block))
    ds = np.empty(nboot)
    dc = np.empty(nboot)
    for i in range(nboot):
        idx = np.concatenate([
            np.arange(s, s + block)
            for s in rng.choice(starts, nblocks, replace=True)
        ])[:n]
        ds[i] = sharpe(v_ex[idx]) - sharpe(b_ex[idx])
        dc[i] = cagr(v_net[idx]) - cagr(b_net[idx])

    def ci(x):
        return [float(v) for v in np.nanpercentile(x, [2.5, 97.5])]

    def pvalue(x):
        x = x[np.isfinite(x)]
        if len(x) == 0:
            return np.nan
        return float(min(1.0, 2.0 * min((x <= 0).mean(), (x >= 0).mean())))

    slo, shi = ci(ds)
    clo, chi = ci(dc)
    return {
        "d_sharpe": sharpe(v_ex) - sharpe(b_ex),
        "d_sharpe_ci_lo": slo,
        "d_sharpe_ci_hi": shi,
        "d_sharpe_p_boot": pvalue(ds),
        "d_cagr": cagr(v_net) - cagr(b_net),
        "d_cagr_ci_lo": clo,
        "d_cagr_ci_hi": chi,
        "nboot": int(nboot),
        "block": int(block),
    }


def bh_fdr(pvalues) -> np.ndarray:
    p = np.asarray(pvalues, float)
    out = np.full(len(p), np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    if len(valid) == 0:
        return out
    order = valid[np.argsort(p[valid])]
    adjusted = p[order] * len(order) / np.arange(1, len(order) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    out[order] = np.clip(adjusted, 0.0, 1.0)
    return out


def stability_stats(v_ex, b_ex, months: pd.DatetimeIndex) -> dict:
    n = len(months)
    half = n // 2
    early = sharpe(v_ex[:half]) - sharpe(b_ex[:half])
    late = sharpe(v_ex[half:]) - sharpe(b_ex[half:])
    years = months.year
    annual = []
    for year in sorted(set(years)):
        loc = np.flatnonzero(years == year)
        annual.append(sharpe(v_ex[loc]) - sharpe(b_ex[loc]))
    rolling = np.array([
        sharpe(v_ex[i:i + 36]) - sharpe(b_ex[i:i + 36])
        for i in range(n - 36 + 1)
    ])
    return {
        "early_d_sharpe": early,
        "early_n": int(half),
        "late_d_sharpe": late,
        "late_n": int(n - half),
        "early_late_both_positive": bool(early > 0 and late > 0),
        "annual_positive": int(np.sum(np.asarray(annual) > 0)),
        "annual_total": int(len(annual)),
        "rolling36_positive": int(np.sum(rolling > 0)),
        "rolling36_total": int(len(rolling)),
        "rolling36_positive_fraction": float(np.mean(rolling > 0)),
    }


def main_window(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.loc[p04.window_mask(frame)].sort_values("realized_month").copy()
    realized = pd.to_datetime(out["realized_month"], errors="raise")
    periods = pd.PeriodIndex(realized, freq="M")
    if len(out) != EXPECTED_N or not periods.equals(EXPECTED_PERIODS):
        raise RuntimeError(
            "formal window must contain each month from 2015-02 through 2025-12 exactly once"
        )
    required = ["total_net", "rf"]
    if any(column not in out for column in required):
        raise RuntimeError(f"formal window missing required columns: {required}")
    values = out[required].to_numpy(dtype=float)
    if not np.isfinite(values).all() or not np.isfinite(values[:, 0] - values[:, 1]).all():
        raise RuntimeError("formal window contains non-finite total_net/rf/excess")
    return out


def _assert_same_rf(candidate: pd.DataFrame, baseline: pd.DataFrame, label: str) -> None:
    if not np.array_equal(
        candidate["rf"].to_numpy(dtype=float),
        baseline["rf"].to_numpy(dtype=float),
    ):
        raise RuntimeError(f"realized-month RF differs from baseline for {label}")


def _verify_frozen_baseline(ledger: pd.DataFrame) -> None:
    if not FROZEN_BASELINE.exists():
        raise FileNotFoundError(f"frozen PB baseline missing: {FROZEN_BASELINE}")
    expected = pd.read_csv(
        FROZEN_BASELINE,
        parse_dates=["realized_month"],
        float_precision="round_trip",
    )
    expected = main_window(expected)
    observed = main_window(ledger)
    _assert_same_rf(observed, expected, "iv36_prod/frozen PB ledger")
    if not np.allclose(
        observed["total_net"].to_numpy(float),
        expected["total_net"].to_numpy(float),
        atol=1e-12,
        rtol=0.0,
    ):
        diff = float(np.max(np.abs(
            observed["total_net"].to_numpy(float)
            - expected["total_net"].to_numpy(float)
        )))
        raise RuntimeError(f"iv36 production monthly ledger mismatch: max_abs={diff}")


def _formation_diagnostics(holdings, weights, signal_weights, ledger) -> dict:
    dates = pd.DatetimeIndex(main_window(ledger)["formation_date"])
    details = combined_net(holdings, weights, cost=p04.COST, details=True)
    core = p04.leg_natural(holdings["core"], cost=p04.COST)
    outer_change = weights.diff().abs().sum(axis=1).mul(0.5)
    outer_change = outer_change.where(weights.notna().all(axis=1))
    sw = signal_weights.reindex(weights.index)
    signal_change = sw.diff().abs().sum(axis=1).mul(0.5)
    return {
        "portfolio_turnover_mean": float(details["turnover"].reindex(dates).mean()),
        "core_turnover_mean": float(core["turnover"].reindex(dates).mean()),
        "outer_weight_turnover_mean": float(outer_change.reindex(dates).mean()),
        "signal_weight_turnover_mean": float(signal_change.reindex(dates).mean()),
        "signal_weight_hhi_mean": float(sw.pow(2).sum(axis=1).reindex(dates).mean()),
    }


def _metrics_from_ledger(ledger: pd.DataFrame) -> dict:
    sub = main_window(ledger)
    stats = {
        row["metric"]: row["value"]
        for row in p01.stats_block(
            sub.set_index("realized_month")["total_net"],
            sub.set_index("realized_month")["rf"],
            "formal_2015-02_2025-12",
        )
    }
    return stats


def inference_table(monthly: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for mode in OUTER_MODES:
        base = main_window(monthly[
            (monthly["variant"] == "iv36_prod") & (monthly["outer_mode"] == mode)
        ])
        b_ex = (base["total_net"] - base["rf"]).to_numpy()
        b_net = base["total_net"].to_numpy()
        months = pd.DatetimeIndex(base["realized_month"])
        for name in VARIANTS:
            if name == "iv36_prod":
                continue
            candidate = main_window(monthly[
                (monthly["variant"] == name) & (monthly["outer_mode"] == mode)
            ])
            if not np.array_equal(candidate["realized_month"].to_numpy(),
                                  base["realized_month"].to_numpy()):
                raise RuntimeError(f"month mismatch for {name}/{mode}")
            _assert_same_rf(candidate, base, f"{name}/{mode}")
            v_ex = (candidate["total_net"] - candidate["rf"]).to_numpy()
            v_net = candidate["total_net"].to_numpy()
            rows.append({
                "variant": name,
                "outer_mode": mode,
                **block_bootstrap(v_ex, b_ex, v_net, b_net),
                **stability_stats(v_ex, b_ex, months),
            })
    out = pd.DataFrame(rows)
    out["p_bh_within_mode"] = np.nan
    for mode in OUTER_MODES:
        loc = out["outer_mode"] == mode
        out.loc[loc, "p_bh_within_mode"] = bh_fdr(out.loc[loc, "d_sharpe_p_boot"])
    out["strong_positive_evidence"] = (
        out["d_sharpe"].gt(0)
        & out["d_sharpe_ci_lo"].gt(0)
        & out["early_late_both_positive"]
    )
    out["research_status"] = np.select(
        [
            out["strong_positive_evidence"],
            out["d_sharpe"].gt(0) & out["early_late_both_positive"],
            out["d_sharpe"].gt(0),
        ],
        ["strong_positive", "promising_consistent", "promising_point_only"],
        default="not_improved_in_this_run",
    )
    return out


def _record(path: Path) -> dict:
    path = Path(path)
    item = {"path": str(path), "exists": path.exists()}
    if not path.exists():
        return item
    stat = path.stat()
    item.update({"size": stat.st_size, "mtime_ns": stat.st_mtime_ns})
    if stat.st_size <= 100_000_000:
        h = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                h.update(chunk)
        item["sha256"] = h.hexdigest()
    else:
        item["sha256"] = None
        item["hash_note"] = "size above 100MB; size and mtime recorded"
    return item


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def _write_report(summary: pd.DataFrame, inference: pd.DataFrame, path: Path) -> None:
    primary = summary[summary["outer_mode"] == "adaptive_outer"].copy()
    primary = primary.sort_values("sharpe_rf_excess_STANDARD", ascending=False)
    iv24 = inference[
        (inference["variant"] == "iv24")
        & (inference["outer_mode"] == "adaptive_outer")
    ].iloc[0]
    best = primary.iloc[0]
    lines = [
        "# 核心动量内部权重窗口实验",
        "",
        "正式基准是 PB 资本账本的 total_net 减实现月 Ken French RF；"
        "2015-02 至 2025-12，共 131 个实现月。",
        "",
        f"生产 iv36 基线 Sharpe：{summary.loc[(summary.variant == 'iv36_prod') & (summary.outer_mode == 'adaptive_outer'), 'sharpe_rf_excess_STANDARD'].iloc[0]:.6f}。",
        f"正式口径点估计最高变体：{best['variant']}，Sharpe {best['sharpe_rf_excess_STANDARD']:.6f}。",
        f"主要挑战者 iv24 的 Delta Sharpe 为 {iv24['d_sharpe']:+.4f}，"
        f"95% 区间 [{iv24['d_sharpe_ci_lo']:+.4f}, {iv24['d_sharpe_ci_hi']:+.4f}]，"
        f"研究状态：{iv24['research_status']}。",
        "",
        "adaptive_outer 是正式结果；frozen_iv36_outer 只用于隔离核心内部权重变化。"
        "区间跨零的正向变体保留为候选，不因单次不显著而否决。",
        "",
        "## 正式结果",
        "",
        "| 变体 | Sharpe | CAGR | 年化波动 | MDD | CVaR95 | 最差月 | 组合换手 | 核心换手 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in primary.itertuples():
        lines.append(
            f"| {row.variant} | {row.sharpe_rf_excess_STANDARD:.4f} | "
            f"{row.port_cagr:.2%} | {row.vol_annual:.2%} | {row.mdd:.2%} | "
            f"{row.cvar95:.2%} | {row.worst_month:.2%} | "
            f"{row.portfolio_turnover_mean:.3f} | {row.core_turnover_mean:.3f} |"
        )
    lines += [
        "",
        "## 推断纪律",
        "",
        "配对 12 月区块 bootstrap 2000 次；同一重采样索引同时作用于挑战者与基线。"
        "早晚样本互不重叠，另报逐年和滚动 36 月方向。多重比较的 BH 值仅作辅助，"
        "不会把研究闸门写成轻易否决想法的硬性终止条件。",
        "",
        "## 边界",
        "",
        "2015-2025 已被反复用于研究，是开发期伪 OOS，不是从未观察的独立样本。"
        "IPCA 持仓来自既有冻结产物，RESTATED 基本面数据并非严格 as-reported PIT；"
        "这些限制不影响本实验各窗口之间的相对可比性，但限制对绝对可投资性的表述。",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _guard_outputs(outdir: Path, force: bool) -> None:
    existing = [name for name in OUTPUTS if (outdir / name).exists()]
    if existing and not force:
        raise FileExistsError(f"outputs exist; pass --force: {existing}")


def _publish(staging: Path, outdir: Path, force: bool) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    _guard_outputs(outdir, force)
    existing = [name for name in OUTPUTS if (outdir / name).exists()]
    backup = Path(tempfile.mkdtemp(prefix=".core_window_backup_", dir=outdir.parent))
    try:
        for name in existing:
            os.replace(outdir / name, backup / name)
        for name in OUTPUTS:
            os.replace(staging / name, outdir / name)
    except BaseException as original:
        rollback_errors = []
        # A move can complete before Python records any subsequent state.  A
        # missing staged file paired with an output file is the durable signal
        # that the new artifact was promoted and must be moved back.
        for name in OUTPUTS:
            if (outdir / name).exists() and not (staging / name).exists():
                try:
                    os.replace(outdir / name, staging / name)
                except BaseException as exc:
                    rollback_errors.append(f"remove promoted {name}: {exc}")
        # Inspect the directory itself rather than an in-memory list.  An
        # asynchronous interruption can occur after os.replace succeeds but
        # before Python records that move.
        for saved in list(backup.iterdir()):
            if saved.is_file():
                try:
                    os.replace(saved, outdir / saved.name)
                except BaseException as exc:
                    rollback_errors.append(f"restore {saved.name}: {exc}")
        if rollback_errors:
            raise RuntimeError(
                f"publish and rollback failed; backup preserved at {backup}; "
                + "; ".join(rollback_errors)
            ) from original
        shutil.rmtree(backup, ignore_errors=True)
        raise
    else:
        shutil.rmtree(backup, ignore_errors=True)


def run_dry() -> int:
    if list(VARIANTS)[0] != "iv36_prod" or len(set(VARIANTS.values())) != len(VARIANTS):
        raise RuntimeError("variant registry is invalid")
    idx = pd.date_range("2015-02-28", periods=EXPECTED_N, freq="ME")
    rng = np.random.default_rng(SEED)
    base = rng.normal(0.004, 0.01, EXPECTED_N)
    same = block_bootstrap(base, base, base, base, nboot=100)
    if same["d_sharpe"] != 0 or same["d_sharpe_p_boot"] != 1:
        raise RuntimeError("paired bootstrap identity failed")
    stable = stability_stats(base + 0.001, base, idx)
    if stable["early_n"] + stable["late_n"] != EXPECTED_N:
        raise RuntimeError("subperiods overlap or omit a month")
    print("[dry] registry, paired bootstrap and non-overlapping subperiods passed")
    return 0


def run_full(outdir: Path, force: bool) -> int:
    outdir = Path(outdir)
    _guard_outputs(outdir, force)
    print("[1/5] one CRSP load; building all core-window variants serially", flush=True)
    built = build_leg_variants(list(VARIANTS.values()), books=True, diagnostics=True)
    rf_m = p01.rf_monthly(p01.load_rf_daily())
    cap_cfg = p04.load_capital_config()
    summary_rows = []
    monthly_frames = []
    outer_frames = []
    signal_frames = []
    base_weights = None
    baseline_index = None

    print("[2/5] formal PB ledgers and frozen-outer diagnostics", flush=True)
    for name, spec in VARIANTS.items():
        legs_all, _, holdings, diagnostic = built[spec]
        legs = legs_all.loc[p04.LEG_START:, p04.LEGS].dropna()
        weights_adaptive = rolling_alloc(
            legs, "iv", warmup=p04.WARMUP, reest=p04.REEST, vol_win=p04.VOL_WIN
        )
        if name == "iv36_prod":
            base_weights = weights_adaptive.copy()
            baseline_index = legs.index.copy()
        elif not legs.index.equals(baseline_index):
            raise RuntimeError(f"leg index differs from baseline for {name}")

        signal_weights = diagnostic["core_signal_weights"]
        sw_out = signal_weights.reset_index().rename(columns={"index": "formation_date"})
        sw_out.insert(0, "variant", name)
        signal_frames.append(sw_out)

        for mode, weights in (
            ("adaptive_outer", weights_adaptive),
            ("frozen_iv36_outer", base_weights.reindex(legs.index)),
        ):
            _, _, ledger = p04.evaluate_portfolio(
                holdings, weights, rf_m, cap_cfg=cap_cfg
            )
            metrics = _metrics_from_ledger(ledger)
            diagnostics = _formation_diagnostics(
                holdings, weights, signal_weights, ledger
            )
            summary_rows.append({
                "variant": name,
                "outer_mode": mode,
                **metrics,
                **diagnostics,
                "margin_violations": int(ledger["margin_violation"].sum()),
            })
            monthly = ledger.copy()
            monthly.insert(0, "outer_mode", mode)
            monthly.insert(0, "variant", name)
            monthly_frames.append(monthly)
            wout = weights.reset_index().rename(columns={"index": "formation_date"})
            wout.insert(0, "outer_mode", mode)
            wout.insert(0, "variant", name)
            outer_frames.append(wout)

    summary = pd.DataFrame(summary_rows)
    monthly = pd.concat(monthly_frames, ignore_index=True)
    outer = pd.concat(outer_frames, ignore_index=True)
    signal = pd.concat(signal_frames, ignore_index=True)
    got = float(summary.loc[
        (summary["variant"] == "iv36_prod")
        & (summary["outer_mode"] == "adaptive_outer"),
        "sharpe_rf_excess_STANDARD",
    ].iloc[0])
    if abs(got - BASELINE_SHARPE) > 1e-10:
        raise RuntimeError(f"baseline identity failed: {got} vs {BASELINE_SHARPE}")
    if not np.isfinite(got):
        raise RuntimeError("baseline Sharpe is non-finite")
    base_ledger = monthly[
        (monthly["variant"] == "iv36_prod")
        & (monthly["outer_mode"] == "adaptive_outer")
    ]
    _verify_frozen_baseline(base_ledger)
    if int(summary["margin_violations"].sum()) != 0:
        raise RuntimeError("capital ledger has margin violations")

    print("[3/5] paired inference and stability", flush=True)
    inference = inference_table(monthly)

    print("[4/5] staging outputs and manifest", flush=True)
    outdir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".core_window_stage_", dir=outdir.parent))
    try:
        summary.to_csv(staging / OUTPUTS[0], index=False)
        monthly.to_csv(staging / OUTPUTS[1], index=False)
        outer.to_csv(staging / OUTPUTS[2], index=False)
        signal.to_csv(staging / OUTPUTS[3], index=False)
        inference.to_csv(staging / OUTPUTS[4], index=False)
        _write_report(summary, inference, staging / OUTPUTS[5])
        manifest = {
            "version": VERSION,
            "git_commit": _git_commit(),
            "formal_window": [p04.WIN_START, p04.WIN_END, EXPECTED_N],
            "baseline_expected": BASELINE_SHARPE,
            "baseline_observed": got,
            "variants": {name: list(spec) for name, spec in VARIANTS.items()},
            "outer_modes": list(OUTER_MODES),
            "bootstrap": {"n": NBOOT, "block": BLOCK, "seed": SEED},
            "inputs": [
                _record(ROOT / "exp_combo_methods.py"),
                _record(ROOT / "holdings_ledger.py"),
                _record(FIVELEG / "p01_baseline.py"),
                _record(FIVELEG / "p03_capital_ledger.py"),
                _record(FIVELEG / "p03_config_pb.json"),
                _record(FIVELEG / "p04_attribution.py"),
                _record(ROOT / "results" / "ipca_full_ols_holdings_20100101.csv"),
                _record(ROOT / "Data" / "ff_factors_daily.parquet"),
                _record(FROZEN_BASELINE),
            ],
            "outputs": {
                name: {**_record(staging / name), "path": str(outdir / name)}
                for name in OUTPUTS[:-1]
            },
            "caveats": [
                "2015-2025 is repeatedly observed development history, not untouched OOS",
                "IPCA provenance includes RESTATED rather than strict as-reported fundamentals",
                "borrow and financing inputs remain research assumptions",
            ],
        }
        (staging / OUTPUTS[6]).write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        _publish(staging, outdir, force)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        del built

    print("[5/5] completed; independent saved-output audit is still required", flush=True)
    print(summary[
        summary["outer_mode"] == "adaptive_outer"
    ][["variant", "sharpe_rf_excess_STANDARD", "port_cagr", "mdd"]]
          .sort_values("sharpe_rf_excess_STANDARD", ascending=False)
          .to_string(index=False), flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--dry-run", action="store_true")
    action.add_argument("--full", action="store_true")
    parser.add_argument("--outdir", type=Path, default=HERE)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    return run_dry() if args.dry_run else run_full(args.outdir, args.force)


if __name__ == "__main__":
    raise SystemExit(main())
