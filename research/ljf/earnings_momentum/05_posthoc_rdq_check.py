"""事后（不参与判定）：rdq 公告日在各年代是否准确。不用任何策略收益。

如果 rdq 准确，那么：
  (1) 个股超额收益的绝对值应在 day0、day0+1 明显高于公告前几天（公告日效应）；
  (2) SUE 与公告期收益 CAR3 应正相关（盈余反应系数）。
如果 rdq 系统性早于真实公告日，SUE 在 t 时点其实还没公布，会有前视；这时 (1) 的峰会出现在 day0 之后。
用法：python 05_posthoc_rdq_check.py --tag legacy|full
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import em_signals as S  # noqa: E402
EMC = Path("/tmp/ljf/scratchpad/em_cache")
FULLQ = Path("/path/to/quant_lab/class/data_views/full/Compustat/clean/comp_fundq.parquet")
LEGQ = Path("/path/to/quant_lab/class/data_views/legacy/Compustat/clean/comp_fundq.parquet")


def rq(p, before=None):
    q = pd.read_parquet(p, columns=S.PEAD_COLS)
    if before is not None:
        q = q[q["datadate"] < pd.Timestamp(before)]
    q["ibq"] = q["ibq"].astype(np.float32)
    return q


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); a = ap.parse_args()
    if a.tag == "legacy":
        sys.path.insert(0, "/path/to/quant_lab/class/analysis/mechanism")
        from common import load_d
        from data_loader import attach_permno, load_comp_link
        d = load_d(); ret, cal, cols, mkt = d.ret.to_numpy(float), d.ret.index, d.close.columns, d.ff["mkt"].to_numpy(float)
        fq = pd.concat([rq(LEGQ), rq(FULLQ, "2000-01-01")], ignore_index=True)
    else:
        sys.path.insert(0, "/path/to/quant_lab/class/work_full")
        from data_loader import attach_permno, load_comp_link
        r = pd.read_pickle(EMC / "full" / "d_ret.pkl"); ff = pd.read_pickle(EMC / "full" / "d_ff.pkl")
        ret, cal, cols, mkt = r.to_numpy(float), r.index, r.columns, ff["mkt"].to_numpy(float)
        fq = rq(FULLQ)
    ev = S.announcement_events(S.sue_quarters(fq), load_comp_link(), attach_permno, cal, ret, mkt, cols)
    day0 = cal.get_indexer(ev["day0"]); ci = cols.get_indexer(ev["permno"])
    ok = (day0 >= 6) & (day0 + 6 < len(cal))
    ev, day0, ci = ev[ok].reset_index(drop=True), day0[ok], ci[ok]
    offs = np.arange(-5, 6)
    W = np.abs(ret[day0[:, None] + offs[None, :], ci[:, None]] - mkt[day0[:, None] + offs[None, :]])
    ev = ev.assign(decade=(ev["day0"].dt.year // 5) * 5)
    rows = []
    for dec, g in ev.groupby("decade"):
        m = np.nanmean(W[g.index.to_numpy()], axis=0)
        base = m[:3].mean()
        r = {"五年段": f"{dec}-{dec + 4}", "事件数": len(g)}
        for o, v in zip(offs, m):
            r[f"|超额|日{o:+d}/前5至前3日均值"] = v / base
        ok2 = g["sue"].notna() & g["car3"].notna()
        r["SUE与CAR3秩相关"] = g.loc[ok2, "sue"].rank().corr(g.loc[ok2, "car3"].rank())
        rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(HERE / f"posthoc_rdq_check_{a.tag}.csv", index=False)
    pd.set_option("display.width", 250)
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
