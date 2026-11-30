"""风险平价配比·开发历史压力段验证（采纳前必做，负责人「先做第一个」）。

iv_roll/erc_roll 在 2010+ 开发窗 OOS 显著（1.978/1.921），但需历史分段验证＋与 batch-6 对齐。
风险平价规则【无自由参数】（逆波动 w∝1/σ；ERC 等风险贡献），机械应用即样本外。

验证：
  A. 开发历史压力段：4腿（core/small/wq40Q/neissQ，无IPCA）2004–2009（风险平价在2010+开发，pre-2010曾用于策略设计）。
     热身36月→2007–2009评估。vs 等权 boot CI。
  B. 全期滚动OOS（5腿2010+）分子时段：2010-15/2016-20/2021-25，看一致性。
  C. 参数敏感性：vol_win 24/36/60，reest 3/6/12（规则稳健性，非择优）。
  D. 与 batch-6 对齐：风险平价用波动(稳定)非收益预测(噪声)→不过拟合；等权对照。
判据：开发历史压力段＋子时段风险平价持续≥等权（CI不显著为负）→稳健，可按预批准采纳。
复用 combo_legs.csv + exp_combo_methods.rolling_alloc/erc_weights + exp_weight_opt.boot_diff。
用法：py exp_riskparity_validation.py
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from exp_combo_methods import rolling_alloc, erc_weights, sh, apply_books, build_legs, fixed_weights
from exp_weight_opt import boot_diff

R = Path(__file__).resolve().parent / "results"
LEGS4 = ["core", "small", "wq40Q", "neissQ"]
LEGS5 = ["core", "small", "wq40Q", "neissQ", "ipca"]


def main():
    legs_all, _, books = build_legs(books=True)
    allrows = []

    # ---- A. 开发历史压力段：4腿 2004–2009 ----
    l4 = legs_all[LEGS4].loc[:"2009-12-31"].dropna()
    eq4 = apply_books(books, fixed_weights(l4.index, dict.fromkeys(LEGS4, .25)))
    rows = []
    for method in ["iv", "erc"]:
        W = rolling_alloc(l4, method, warmup=36, reest=6, vol_win=36, cov_win=36)
        s = apply_books(books, W)
        common = s.dropna().index
        lo, med, hi = boot_diff(s.loc[common], eq4.loc[common])
        rows.append(dict(测试="A历史4腿2007-09", 方法=method, 月数=len(common),
                         夏普=sh(s.loc[common]), 等权夏普=sh(eq4.loc[common]),
                         Δ=sh(s.loc[common]) - sh(eq4.loc[common]), CI_lo=lo, CI_hi=hi))
    print("=== A. 开发历史压力段（4腿 pre-2010，非独立确认）===")
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    allrows += rows

    # ---- B. 全期5腿滚动OOS 分子时段 ----
    l5 = legs_all[LEGS5].loc["2010-01-01":].dropna()
    eq5 = apply_books(books, fixed_weights(l5.index, dict.fromkeys(LEGS5, .2)))
    Wiv = rolling_alloc(l5, "iv", warmup=60, reest=6)
    Werc = rolling_alloc(l5, "erc", warmup=60, reest=6)
    siv = apply_books(books, Wiv)
    serc = apply_books(books, Werc)
    rows = []
    for lab, a, b in [("全OOS2015+", "2015-01-01", "2025-12-31"),
                      ("2015-19", "2015-01-01", "2019-12-31"),
                      ("2020-25", "2020-01-01", "2025-12-31"),
                      ("近年2021+", "2021-01-01", "2025-12-31")]:
        for nm, s in [("iv", siv), ("erc", serc)]:
            ss = s.loc[a:b]; ee = eq5.loc[a:b]
            common = ss.dropna().index.intersection(ee.dropna().index)
            lo, med, hi = boot_diff(ss.loc[common], ee.loc[common])
            rows.append(dict(测试=f"B子时段{lab}", 方法=nm, 月数=len(common),
                             夏普=sh(ss.loc[common]), 等权夏普=sh(ee.loc[common]), Δ=sh(ss.loc[common]) - sh(ee.loc[common]), CI_lo=lo, CI_hi=hi))
    print("\n=== B. 全期5腿滚动OOS 分子时段（vs等权）===")
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    allrows += rows

    # ---- C. 参数敏感性（5腿全OOS）----
    rows = []
    for vw in [24, 36, 60]:
        for re in [3, 6, 12]:
            W = rolling_alloc(l5, "iv", warmup=60, reest=re, vol_win=vw)
            s = apply_books(books, W)
            rows.append(dict(vol_win=vw, reest=re, 夏普=sh(s)))
    sens = pd.DataFrame(rows)
    sens.to_csv(R / "exp_riskparity_sensitivity.csv", index=False)
    print("\n=== C. 逆波动参数敏感性（夏普，非择优）===")
    print(sens.round(3).to_string(index=False))

    # 汇总
    pd.DataFrame(allrows).to_csv(R / "exp_riskparity_validation.csv", index=False)
    print("\n已存 exp_riskparity_validation.csv / exp_riskparity_sensitivity.csv")


if __name__ == "__main__":
    main()
