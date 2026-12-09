"""第 1 步：构造盈利动量信号（不计算任何未来收益）。

用法：
  python 01_build_signals.py --tag legacy     主窗口（work_legacy 数据，2000–2025；股票池与面板直接用 mech_cache）
  python 01_build_signals.py --tag full       1973–1999（work_full 数据；prepare(1968-01-01..2000-01-31)）
季报来源：
  legacy：work_legacy 的季报（2000 年起全部行）∪ work_full 季报中 datadate < 2000-01-01 的行（只为 SUE 分母补历史）；
          链接表用 work_legacy 的。
  full  ：work_full 的季报与链接表。
输出：
  em_cache/<tag>/*.pkl                   信号面板（rebal × permno）；full 另存面板供第 3 步用
  earnings_momentum/coverage_<tag>.csv   逐月股票池、SUE、CAR3、EM 的股票数
  earnings_momentum/build_checks_<tag>.csv  构造核对
"""
from __future__ import annotations
import argparse
import gc
import hashlib
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import em_signals as S  # noqa: E402

SCR = Path("/tmp/ljf/scratchpad")
EMC = SCR / "em_cache"
FULLQ = Path("/path/to/quant_lab/class/data_views/full/Compustat/clean/comp_fundq.parquet")
LEGQ = Path("/path/to/quant_lab/class/data_views/legacy/Compustat/clean/comp_fundq.parquet")
T0 = time.time()


def log(m):
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(f"[{time.time() - T0:6.0f}s 峰值RSS {rss:5.1f}GB] {m}", flush=True)


def check_protocol():
    h = hashlib.sha256((HERE / "PROTOCOL.md").read_bytes()).hexdigest()
    reg = (HERE / "PROTOCOL.sha256").read_text().split()[0]
    if h != reg:
        raise SystemExit(f"PROTOCOL.md 已被改动：{h} != {reg}")
    return h


def read_fq(path, before=None):
    q = pd.read_parquet(path, columns=S.PEAD_COLS)
    if before is not None:
        q = q[q["datadate"] < pd.Timestamp(before)]
    q["ibq"] = q["ibq"].astype(np.float32)          # 与同学 load_comp(float32=True) 一致
    return q


def high52w(close, ah, rebal, univ):
    """characteristics_alpha3 的 high52w：adjclose_t / 过去 252 日 adjhigh 最大值（与 mechanism/build.py 相同）。"""
    cv = close.values
    out = pd.DataFrame(np.nan, index=rebal, columns=close.columns)
    for j, t in enumerate(rebal):
        i = close.index.get_loc(t)
        cidx = np.where(univ.iloc[j].values)[0]
        if len(cidx) < 10 or i < 251:
            continue
        hmax = np.nanmax(ah[i - 251:i + 1][:, cidx], axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            h = cv[i, cidx] / hmax
        h[~np.isfinite(h)] = np.nan
        out.iloc[j, cidx] = h
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, choices=["legacy", "full"])
    a = ap.parse_args()
    ph = check_protocol()
    log(f"protocol sha256 {ph}")
    out_dir = EMC / a.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    checks = []

    if a.tag == "legacy":
        sys.path.insert(0, "/path/to/quant_lab/class/analysis/mechanism")
        from common import load_d, load_panel   # 会把 work_legacy 放进 sys.path
        from data_loader import attach_permno, load_comp_link
        from factors import raw_momentum
        from portfolio_multifactor import zscore_frame
        d = load_d()
        zm = load_panel("zm")
        fq = pd.concat([read_fq(LEGQ), read_fq(FULLQ, before="2000-01-01")], ignore_index=True)
    else:
        sys.path.insert(0, "/path/to/quant_lab/class/work_full")
        from data_loader import attach_permno, load_comp_link, load_crsp
        from factors import FactorData, prepare, raw_momentum
        from portfolio_multifactor import zscore_frame
        d = prepare("1968-01-01", "2000-01-31", top_univ=3000)
        act = d.close.columns[d.univ.any(axis=0).values]
        d = FactorData(d.close[act], d.ret[act], d.mcap[act], d.dollarvol[act], d.ff, d.rebal, d.univ[act])
        gc.collect()
        log(f"prepare 完成 {d.close.shape}")
        zm = zscore_frame(raw_momentum(d), d.univ)
        px = load_crsp(columns=["permno", "date", "adjhigh"], start="1968-01-01", end="2000-01-31", float32=True)
        ah = px.pivot(index="date", columns="permno", values="adjhigh").sort_index().reindex(
            index=d.close.index, columns=d.close.columns).values
        del px; gc.collect()
        h52 = high52w(d.close, ah, d.rebal, d.univ)
        del ah; gc.collect()
        zh52 = zscore_frame(h52.where(d.univ), d.univ)
        for nm, obj in [("close", d.close), ("ret", d.ret), ("mcap", d.mcap), ("dollarvol", d.dollarvol),
                        ("ff", d.ff), ("rebal", d.rebal), ("univ", d.univ), ("zm", zm), ("zh52", zh52)]:
            pd.to_pickle(obj, out_dir / f"d_{nm}.pkl")
        log("full 面板与 zm、zh52 已存")
        fq = read_fq(FULLQ)

    link = load_comp_link()
    cols, rebal, univ = d.close.columns, d.rebal, d.univ
    cal = d.ret.index
    mom_raw = raw_momentum(d)
    log(f"季报 {len(fq)} 行；股票 {len(cols)}；调仓月 {len(rebal)}")

    sueq = S.sue_quarters(fq)
    log(f"逐季 SUE {len(sueq)} 行，非空 {int(sueq['sue'].notna().sum())}，rdq 非空 {int(sueq['rdq'].notna().sum())}")

    if a.tag == "legacy":
        # 核对 1：只用 work_legacy 季报时，本文 SUE 与同学 build_sue_panel 逐行一致
        from characteristics_pead import build_sue_panel
        theirs = build_sue_panel()
        mine = S.sue_quarters(read_fq(LEGQ))
        mm = theirs.merge(mine, on=["gvkey", "datadate"], suffixes=("_t", "_m"))
        both = mm["sue_t"].notna() & mm["sue_m"].notna()
        checks.append(dict(核对="SUE 与同学 build_sue_panel（仅 legacy 季报）", 行数=len(mm),
                           两边都非空=int(both.sum()),
                           只一边非空=int((mm["sue_t"].notna() ^ mm["sue_m"].notna()).sum()),
                           最大绝对差=float((mm.loc[both, "sue_t"] - mm.loc[both, "sue_m"]).abs().max())))
        del theirs, mine, mm; gc.collect()

    ret = d.ret.to_numpy(float)
    mkt = d.ff["mkt"].to_numpy(float)
    ev = S.announcement_events(sueq, link, attach_permno, cal, ret, mkt, cols)
    del ret; gc.collect()
    log(f"公告事件 {len(ev)}；SUE 非空 {int(ev['sue'].notna().sum())}，CAR3 非空 {int(ev['car3'].notna().sum())}")
    assert (ev["rdq"] <= ev["end"]).all()
    sue, car3, _ = S.event_panels(ev, rebal, cols, univ)

    both = sue.notna() & car3.notna()
    zS = zscore_frame(sue.where(both), univ)
    zC = zscore_frame(car3.where(both), univ)
    zEM = zscore_frame((zS + zC) / 2.0, univ)
    poolc = both & mom_raw.notna() & univ
    cEM = S.cond_signal(zEM, mom_raw, poolc)
    zEMr = zscore_frame(S.resid_signal(zEM, zm), univ)
    zSUE = zscore_frame(sue, univ)                       # 单独 SUE（按自身可得样本标准化）
    zCAR3 = zscore_frame(car3, univ)
    cSUE = S.cond_signal(zSUE, mom_raw, zSUE.notna() & mom_raw.notna() & univ)
    sig = {"zEM": zEM, "cEM": cEM, "zEMr": zEMr, "zSUE": zSUE, "zCAR3": zCAR3, "cSUE": cSUE,
           "SUE": sue, "CAR3": car3}
    for k, v in sig.items():
        pd.to_pickle(v, out_dir / f"sig_{k}.pkl")
    log("信号已存")

    # 覆盖率（逐月）
    cov = pd.DataFrame({"股票池": univ.sum(axis=1), "有SUE": sue.notna().sum(axis=1), "有CAR3": car3.notna().sum(axis=1),
                        "有EM": zEM.notna().sum(axis=1), "有12-1动量": zm.notna().sum(axis=1),
                        "控制版可排序": cEM.notna().sum(axis=1)})
    cov["EM占股票池"] = cov["有EM"] / cov["股票池"]
    cov["SUE占股票池"] = cov["有SUE"] / cov["股票池"]
    cov["protocol_sha256"] = ph
    cov.to_csv(HERE / f"coverage_{a.tag}.csv")

    # 核对 2：控制版的多空两端在 12-1 动量上的百分位差应接近 0，在 EM 上的百分位差应与 EM 单独版相近
    sp = {"EM 单独：多空端 12-1 动量百分位差": S.leg_rank_spread(zEM, mom_raw, univ & poolc),
          "EM 控制版：多空端 12-1 动量百分位差": S.leg_rank_spread(cEM, mom_raw, univ),
          "EM 单独：多空端 EM 百分位差": S.leg_rank_spread(zEM, zEM, univ & poolc),
          "EM 控制版：多空端 EM 百分位差": S.leg_rank_spread(cEM, zEM, univ),
          "SUE 控制版：多空端 12-1 动量百分位差": S.leg_rank_spread(cSUE, mom_raw, univ),
          "12-1 动量单独：多空端 EM 百分位差": S.leg_rank_spread(zm.where(poolc), zEM, univ)}
    for k, v in sp.items():
        checks.append(dict(核对=k, 月数=len(v), 均值=float(v.mean()), 最小=float(v.min()), 最大=float(v.max())))

    # 核对 3：截面秩相关（逐月 Spearman 的均值）
    def rc(x, y):
        vals = []
        for t in rebal:
            a_, b_ = x.loc[t], y.loc[t]
            ok = a_.notna() & b_.notna()
            if ok.sum() >= 100:
                vals.append(a_[ok].rank().corr(b_[ok].rank()))
        return float(np.mean(vals)) if vals else np.nan, len(vals)
    for nm, x, y in [("SUE vs 12-1 动量", sue, mom_raw.where(univ)), ("CAR3 vs 12-1 动量", car3, mom_raw.where(univ)),
                     ("SUE vs CAR3", sue, car3)]:
        r, n = rc(x, y)
        checks.append(dict(核对=f"截面秩相关 {nm}", 月数=n, 均值=r))
    if a.tag == "legacy":
        ar = pd.read_parquet(SCR / "newsig_cache" / "sig_AnnouncementReturn.parquet")
        ar.index = pd.DatetimeIndex(ar.index)
        ar = ar.reindex(index=rebal, columns=cols)
        r, n = rc(car3, ar)
        checks.append(dict(核对="截面秩相关 本文 CAR3[−1,+1] vs new_signals AnnouncementReturn[−1,+2]", 月数=n, 均值=r))
    ck = pd.DataFrame(checks)
    ck["protocol_sha256"] = ph
    ck.to_csv(HERE / f"build_checks_{a.tag}.csv", index=False)
    print(ck.to_string(index=False), flush=True)
    yr = cov.groupby(cov.index.year)[["股票池", "有SUE", "有EM"]].sum()
    yr["SUE占比"] = yr["有SUE"] / yr["股票池"]; yr["EM占比"] = yr["有EM"] / yr["股票池"]
    print(yr.round(3).to_string(), flush=True)
    (out_dir / "BUILD_OK").write_text(time.strftime("%Y-%m-%d %H:%M:%S") + " " + ph)
    log("完成")


if __name__ == "__main__":
    main()
