"""网格最优配比·滚动 OOS 验证（负责人「跑一下」，让网格与 iv/erc 同口径可比）。

背景：exp_weight_opt 的网格最优 1.693 是【全 2010+ 样本内择优】，无真 OOS（选择偏差）。
本脚本做滚动 OOS：每 6 月用 <t 数据在【完整网格候选】（同 exp_weight_opt 搜索空间）择优，
应用到未来 6 月。热身 60 月（2010–2014 不交易）→ OOS 窗 2015+（约131月），与 iv_roll/erc_roll 一致。

对照：滚动等权（同腿）、iv_roll/erc_roll（读 exp_combo_methods）。boot CI vs 滚动等权（同腿，隔离频率）。
判据：网格滚动OOS 若显著低于其 IS 1.693 → 过拟合证实；若 CI 含0 → 择优无 OOS 增量。
复用 combo_legs.csv（已算好的腿，含 Q 腿）。严格无前视：t 月择优只用 legs.iloc[:k]。
用法：py exp_grid_oos.py
"""
from __future__ import annotations
from pathlib import Path
import itertools
import numpy as np
import pandas as pd
from exp_weight_opt import boot_diff

R = Path(__file__).resolve().parent / "results"
LEGS = ["core", "small", "wq40Q", "neissQ", "ipca"]


def sh(x):
    x = pd.Series(x).dropna()
    return float(x.mean() / x.std() * np.sqrt(12)) if len(x) > 2 and x.std() > 0 else float("nan")


def grid_candidates():
    """重建 exp_weight_opt 完整网格搜索空间（权重和=1）。"""
    cands = []
    for wc in [0.45, 0.55, 0.65]:
        for ws in [0.15, 0.25]:
            for ww in [0.0, 0.15, 0.25]:
                for wn in [0.0, 0.10]:
                    for wi in [0.15, 0.25]:
                        if abs(wc + ws + ww + wn + wi - 1.0) < 1e-6:
                            cands.append((wc, ws, ww, wn, wi))
    return np.array(cands)


def rolling_grid(legs, cands, warmup=60, reest=6):
    """每 reest 月用 <t 数据在全网格择优（训练夏普最大），应用未来 reest 月。无前视。"""
    idx = legs.index
    W = pd.DataFrame(np.nan, index=idx, columns=legs.columns)
    sel = []
    cur = None
    for k in range(len(idx)):
        if k < warmup:
            continue
        if cur is None or (k - warmup) % reest == 0:
            hist = legs.iloc[:k]                      # 严格 <t
            best_sh, best_w = -1e9, np.ones(len(LEGS)) / len(LEGS)
            for w in cands:
                s = (hist * w).sum(axis=1)
                v = sh(s)
                if np.isfinite(v) and v > best_sh:
                    best_sh, best_w = v, w
            cur = best_w
            sel.append((idx[k], *cur, best_sh))
        W.iloc[k] = cur
    return W, pd.DataFrame(sel, columns=["t", *LEGS, "train_sh"])


def main():
    legs_all = pd.read_csv(R / "combo_legs.csv", index_col=0, parse_dates=True)
    legs = legs_all.loc["2010-01-01":][LEGS]
    cands = grid_candidates()
    print(f"网格候选 {len(cands)} 个；腿窗 {legs.index.min().date()}→{legs.index.max().date()} {len(legs)}月")

    W, sel = rolling_grid(legs, cands)
    grid_oos = (legs * W).sum(axis=1).where(W.notna().all(axis=1))
    eq = legs.mean(axis=1)                            # 滚动等权（同腿）参照
    # 对照：iv_roll/erc_roll（读已有 OOS）
    cb = pd.read_csv(R / "exp_combo_methods.csv").set_index("方法")

    common = grid_oos.dropna().index
    print(f"OOS 窗 {common.min().date()}→{common.max().date()} {len(common)}月")
    rows = []
    for nm, s in [("网格滚动OOS", grid_oos), ("滚动等权(同腿)", eq)]:
        ss = pd.Series(s)
        lo, med, hi = boot_diff(ss, eq.loc[common])
        rows.append(dict(方法=nm, OOS窗夏普=sh(ss.loc[common]), 近年=sh(ss.loc["2021-01-01":]),
                         弱段=sh(ss.loc["2016-01-01":"2020-12-31"]),
                         CI同腿_lo=lo, CI同腿_hi=hi, 月数=int(ss.loc[common].dropna().shape[0])))
    for nm in ["iv_roll", "erc_roll"]:
        if nm in cb.index:
            r = cb.loc[nm]
            rows.append(dict(方法=nm, OOS窗夏普=r["全样本"], 近年=r["近年"], 弱段=r["弱段"],
                             CI同腿_lo=r["CI同腿_lo"], CI同腿_hi=r["CI同腿_hi"], 月数=int(r["月数"])))
    tbl = pd.DataFrame(rows)
    tbl.to_csv(R / "exp_grid_oos.csv", index=False)
    print(tbl.round(4).to_string(index=False))
    sel.to_csv(R / "exp_grid_oos_selection.csv", index=False)
    # IS vs OOS 对比（过拟合诊断）：IS 取全网格在【全样本】的最大夏普（与 exp_weight_opt 同口径）
    is_best = max(sh((legs * w).sum(axis=1)) for w in cands)
    oos_v = sh(grid_oos.loc[common])
    print(f"\n网格 IS 全样本最优夏普 {is_best:.3f} vs 滚动OOS {oos_v:.3f}"
          f"（落差 {is_best - oos_v:+.3f}＝选择偏差/过拟合）")
    print(f"重估 {len(sel)} 次；选中权重分布见 exp_grid_oos_selection.csv")
    print("已存 results/exp_grid_oos.csv / exp_grid_oos_selection.csv")


if __name__ == "__main__":
    main()