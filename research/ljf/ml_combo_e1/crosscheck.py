"""可选交叉核对：用独立的 numpy 实现重算一个模型（LightGBM）的十分组多空收益与换手，
与 evaluate.py（pandas qcut + 同学 _leg_to）的结果对比。不涉及模型，只核对评价代码。"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from e1_common import OUT, load_features, load_labels_all


def numpy_deciles(t, permno, pred, me, fwd, nq=10):
    rows = []
    prevL = prevS = None
    _, starts = np.unique(t, return_index=True)
    bounds = list(starts) + [len(t)]
    for a, b in zip(bounds[:-1], bounds[1:]):
        p, m, f, pm = pred[a:b], me[a:b], np.nan_to_num(fwd[a:b], nan=0.0), permno[a:b]
        ok = (m > 0) & ~np.isnan(p)
        p, m, f, pm = p[ok], m[ok], f[ok], pm[ok]
        n = len(p)
        order = np.argsort(p, kind="stable")
        dec = np.empty(n, dtype=int)
        dec[order] = np.minimum((np.arange(n) * nq) // n, nq - 1)
        hi, lo = dec == nq - 1, dec == 0
        ew = f[hi].mean() - f[lo].mean()
        vw = (f[hi] * m[hi]).sum() / m[hi].sum() - (f[lo] * m[lo]).sum() / m[lo].sum()
        L, S = pm[hi], pm[lo]
        def leg(new, old):
            if old is None:
                return 0.5
            wn = pd.Series(1.0 / len(new), index=new)
            wo = pd.Series(1.0 / len(old), index=old)
            return 0.5 * wn.sub(wo, fill_value=0).abs().sum()
        rows.append((t[a], ew, vw, leg(L, prevL) + leg(S, prevS)))
        prevL, prevS = L, S
    return pd.DataFrame(rows, columns=["t", "ew_gross", "vw_gross", "ew_to"]).set_index("t")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["pseudo", "test"])
    a = ap.parse_args()
    out = OUT / a.phase
    df = (load_features()[["t", "permno", "me"]]
          .merge(pd.read_parquet(out / "preds_cpu.parquet"), on=["t", "permno"])
          .merge(load_labels_all(a.phase)[["t", "permno", "fwd"]], on=["t", "permno"], how="left")
          .sort_values(["t", "permno"]).reset_index(drop=True))
    ref = pd.read_csv(out / "ls_lgbm.csv", index_col=0, parse_dates=True)
    df = df[df["t"].isin(ref.index)]
    mine = numpy_deciles(df["t"].values, df["permno"].values, df["lgbm"].values,
                         df["me"].values, df["fwd"].values)
    j = ref[["ew_gross", "vw_gross", "ew_to"]].join(mine, rsuffix="_np")
    res = {}
    for c in ["ew_gross", "vw_gross", "ew_to"]:
        d = (j[c] - j[c + "_np"]).abs()
        res[c] = dict(max_abs_diff=float(d.max()), mean_ref=float(j[c].mean()), mean_np=float(j[c + "_np"].mean()),
                      corr=float(j[c].corr(j[c + "_np"])))
    (out / "crosscheck_lgbm.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
