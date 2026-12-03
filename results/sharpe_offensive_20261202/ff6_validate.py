# -*- coding: utf-8 -*-
"""FF6 全量结果轻量验收：序列/滞后/n、NW独立复算、报告字段。"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.sandwich_covariance import cov_hac

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
import sys
sys.path.insert(0, str(ROOT))
import ff6_fiveleg_exposure as h


def main():
    reg = pd.read_csv(HERE / "ff6_regressions.csv")
    mon = pd.read_csv(HERE / "ff6_leg_monthly.csv", parse_dates=["realized_month"])
    expected = {"PORT_fiveleg", "leg_core", "leg_small", "leg_wq40Q", "leg_neissQ", "leg_ipca"}
    assert set(reg["series"]) == expected, set(reg["series"])
    assert set(reg["lag"]) == {3, 4, 5}
    assert len(reg) == 18
    assert (reg["n"] == 131).all()
    mon_per = mon["realized_month"].dt.to_period("M")
    mon_win = mon[(mon_per >= pd.Period("2015-02", "M")) & (mon_per <= pd.Period("2025-12", "M"))]
    assert mon_win.groupby("series").size().eq(131).all()
    assert not mon_win.duplicated(["series", "realized_month"]).any()
    # 独立复算组合 NW5
    factors = h.ff6_monthly()
    y = mon[mon["series"] == "PORT_fiveleg"].set_index("realized_month")["excess_total"]
    df = pd.concat([y.rename("y"), factors], axis=1)
    per = df.index.to_period("M")
    df = df.loc[(per >= pd.Period("2015-02", "M")) & (per <= pd.Period("2025-12", "M"))].dropna()
    X = sm.add_constant(df[h.FF6].to_numpy(float), has_constant="add")
    fit = sm.OLS(df["y"].to_numpy(float), X).fit()
    cov = cov_hac(fit, nlags=5, use_correction=False)
    se = np.sqrt(np.diag(cov)); t = fit.params / se
    row = reg[(reg["series"] == "PORT_fiveleg") & (reg["lag"] == 5)].iloc[0]
    diffs = [abs(row["alpha_monthly"] - fit.params[0]), abs(row["alpha_se"] - se[0]),
             abs(row["alpha_t"] - t[0])]
    for j, c in enumerate(h.FF6):
        diffs += [abs(row[f"beta_{c}"] - fit.params[j + 1]), abs(row[f"se_{c}"] - se[j + 1])]
    assert max(diffs) < 1e-10, max(diffs)
    txt = (HERE / "ff6_report.md").read_text(encoding="utf-8")
    for key in ("alpha", "mktrf", "smb", "hml", "rmw", "cma", "umd", "NW3", "NW4", "NW5",
                "Newey-West", "显著性", "adjR²", "条件数", "月频"):
        assert key in txt, key
    cfg = json.loads((HERE / "ff6_config.json").read_text(encoding="utf-8"))
    assert cfg["portfolio_reproduction"]["n"] == 131
    assert len(cfg["input_manifest"]) >= 30
    print("FF6 VALIDATION PASS")
    print(f"series={len(expected)}, lags=3, rows={len(reg)}, n=131")
    print(f"independent NW5 maxdiff={max(diffs):.2e}")
    print(f"manifest inputs={len(cfg['input_manifest'])}")


if __name__ == "__main__":
    main()
