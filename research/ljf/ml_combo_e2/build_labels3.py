"""E2 第 2 步：3 个月累计收益标签、纽交所标记、"下一个调仓日是否有收盘价"。

调用同学 work_full/factors.prepare(top_univ=3000)（只读），仿照 factor_eval.forward_returns，
把窗口从 (t, t+1 个月末] 换成 (t, t+3 个月末]。输出 data/extra.parquet（只含 E1 股票池行）：
  t, permno, fwd1_chk（1 个月版本，用于与 E1 fwd 逐行核对）, fwd3, y3（fwd3 截面秩，[-1,1]，缺失 NaN）,
  nyse（t 日 exchcd == 1）, alive_next（下一个调仓日有收盘价）
"""
from __future__ import annotations

import gc
import resource
import sys
import time

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, "/path/to/quant_lab/class/work_full")
sys.path.insert(0, "/path/to/quant_lab/class/analysis/ml_combo_e1")
from data_loader import load_crsp  # noqa: E402
from factors import prepare  # noqa: E402
from e1_common import load_features, load_labels_all  # noqa: E402
from e2_common import DATA, LOGS  # noqa: E402

START = pd.Timestamp("1963-01-01")


def log(*a):
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(f"[{time.strftime('%H:%M:%S')} maxrss={rss:.1f}GB]", *a, flush=True)


def fwd_h(d, h: int) -> np.ndarray:
    """(t, t+h 个月末] 的 tot_ret 复利；窗口内全缺 -> NaN。返回 (len(rebal), N)。"""
    rv = d.ret.values
    rpos = [d.ret.index.get_loc(t) for t in d.rebal]
    out = np.full((len(d.rebal), rv.shape[1]), np.nan, dtype=np.float64)
    # 与 forward_returns 完全相同的算术（float32 面板上 nanprod），这样 1 个月版本能与 E1 逐行一致
    for k in range(len(d.rebal) - h):
        a, b = rpos[k], rpos[k + h]
        win = rv[a + 1:b + 1]
        with np.errstate(all="ignore"):
            fr = np.nanprod(1.0 + win, axis=0) - 1.0
        cnt = (~np.isnan(win)).sum(0)
        fr[cnt == 0] = np.nan
        out[k] = fr
    return out


def xs_rank_nan(df, col):
    g = df.groupby("t")[col]
    r = g.rank(method="average")
    n = g.transform("count")
    s = 2.0 * (r - 1.0) / (n - 1.0) - 1.0
    return s.where(n > 1).where(df[col].notna()).astype(np.float32).values


def main():
    t0 = time.time()
    d = prepare(None, None, top_univ=3000)
    log("prepare done", d.close.shape)
    f1 = fwd_h(d, 1)
    f3 = fwd_h(d, 3)
    rpos = [d.close.index.get_loc(t) for t in d.rebal]
    cv = d.close.values
    alive = np.zeros((len(d.rebal), cv.shape[1]), dtype=bool)
    for k in range(len(d.rebal) - 1):
        alive[k] = np.isfinite(cv[rpos[k + 1]])
    act = d.close.columns[d.univ.any(axis=0).values]
    ex = load_crsp(columns=["permno", "date", "exchcd"], permnos=list(act))
    ex = ex[ex["date"].isin(d.rebal)]
    exm = ex.pivot(index="date", columns="permno", values="exchcd").reindex(index=d.rebal, columns=d.close.columns)
    exm = exm.astype("float64").to_numpy(dtype=float, na_value=np.nan)
    del ex
    gc.collect()
    log("exchcd done")
    frames = []
    cols = d.close.columns
    for k, t in enumerate(d.rebal):
        if t < START:
            continue
        u = d.univ.values[k]
        frames.append(pd.DataFrame({"t": t, "permno": cols[u].values.astype(np.int64),
                                    "fwd1_chk": f1[k, u], "fwd3": f3[k, u],
                                    "nyse": exm[k, u] == 1, "alive_next": alive[k, u]}))
    X = pd.concat(frames, ignore_index=True)
    del d, f1, f3, cv, alive, exm
    gc.collect()
    X["y3"] = xs_rank_nan(X, "fwd3")
    # ---- 自检：1 个月版本与 E1 fwd 逐行一致；行集合与 E1 features 一致
    feats = load_features()[["t", "permno"]]
    lab = load_labels_all("dev")[["t", "permno", "fwd"]]  # 只用 dev 标签做核对（不读检验期标签）
    assert len(feats) == len(X), (len(feats), len(X))
    j = feats.merge(X[["t", "permno", "fwd1_chk"]], on=["t", "permno"], how="left", indicator=True)
    assert (j["_merge"] == "both").all()
    j = lab.merge(X[["t", "permno", "fwd1_chk"]], on=["t", "permno"], how="left")
    both = j["fwd"].notna() & j["fwd1_chk"].notna()
    na_mismatch = int((j["fwd"].isna() != j["fwd1_chk"].isna()).sum())
    maxdiff = float((j.loc[both, "fwd"] - j.loc[both, "fwd1_chk"]).abs().max())
    msg = f"fwd1 vs E1 fwd (t<2000): rows {len(j)}, max|diff| {maxdiff:.3e}, NaN mismatches {na_mismatch}"
    log(msg)
    assert maxdiff < 1e-6 and na_mismatch == 0, msg
    cov = X.groupby(X["t"].dt.year // 10 * 10).agg(fwd3_cover=("fwd3", lambda s: s.notna().mean()),
                                                   nyse_share=("nyse", "mean"), alive_share=("alive_next", "mean"))
    (LOGS / "build_labels3_check.txt").write_text(msg + "\n" + cov.to_string() + "\n")
    X.drop(columns=["fwd1_chk"]).to_parquet(DATA / "extra.parquet", index=False)
    log("done", round(time.time() - t0), "s; rows", len(X))


if __name__ == "__main__":
    main()
