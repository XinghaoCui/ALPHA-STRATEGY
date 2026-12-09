"""事后解释（不在预登记协议内）：LightGBM 前六特征两两交互强度与 rev1×vol1m 二维偏依赖。
按 FREEZE.json 的参数重训 2012 与 2025 两个年度模型（deterministic=True，与检验期模型一致），
在当年数据上抽 4000 行计算。交互强度 = 二维偏依赖去掉两个一维偏依赖之后的残差标准差
（Friedman-Popescu H 统计量的未归一化版本）。输出 out/posthoc/。"""
from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd

from e1_common import OUT, X_COLS, split_masks
from fit_linear_gbm import load, fit_lgb

PO = OUT / "posthoc"
TOP = ["rev1", "vol1m", "ep", "high52", "indmom", "ivol"]
GRID = np.linspace(-1, 1, 9)


def pd2(model, S, a, b):
    out = np.zeros((len(GRID), len(GRID)))
    T = S.copy()
    for i, ga in enumerate(GRID):
        for j, gb in enumerate(GRID):
            T["r_" + a] = ga
            T["r_" + b] = gb
            out[i, j] = model.predict(T[X_COLS].to_numpy()).mean()
    return out


def main():
    ch = json.loads((OUT / "val" / "selection_cpu.json").read_text())["choice"]
    df = load("test")
    rows, grids = [], {}
    for Y in (2012, 2025):
        tr, pr = split_masks(df["t"], "test", Y)
        trn = df[tr & df["y"].notna()]
        m = fit_lgb(trn[X_COLS].to_numpy(), trn["y"].to_numpy(), ch["lgbm_params"], ch["lgbm_rounds"])
        S = df[pr].sample(4000, random_state=Y)
        for a, b in itertools.combinations(TOP, 2):
            P = pd2(m, S, a, b)
            Pa = P.mean(axis=1, keepdims=True)
            Pb = P.mean(axis=0, keepdims=True)
            resid = P - Pa - Pb + P.mean()
            rows.append(dict(year=Y, a=a, b=b, interaction_sd=float(resid.std()), total_sd=float(P.std())))
            if (a, b) in (("rev1", "vol1m"), ("rev1", "high52")):
                grids[(Y, b)] = P
    pd.DataFrame(rows).to_csv(PO / "interaction_lgbm.csv", index=False)
    for (Y, b), P in grids.items():
        pd.DataFrame(P, index=[f"rev1={g:.2f}" for g in GRID], columns=[f"{b}={g:.2f}" for g in GRID]) \
          .to_csv(PO / f"pd2_rev1_{b}_{Y}.csv")


if __name__ == "__main__":
    main()
