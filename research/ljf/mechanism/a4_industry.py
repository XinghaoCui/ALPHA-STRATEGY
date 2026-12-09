"""拆解 4：行业动量还是个股动量。

行业：按时点的 CRSP siccd（新 CRSP 文件，只读 2000 年后、permno/date/siccd 三列、只取调仓日的行），
取 SIC 前两位（siccd // 100）。不用 Fama-French 30/49：本地没有官方 SIC→FF 映射文件，凭记忆手敲映射容易错。
  原版         compB2 十分位多空（同学的 buyhold_core_monthly）。
  行业中性版   compB2 在每月、每个 SIC2 行业内减去行业均值后，同一规则十分位多空。
  纯行业动量   (A) 行业内 compB2 的等权均值作为行业信号；(B) 经典 Moskowitz-Grinblatt 式：行业内个股 12-1 收益的
               市值加权均值。行业（池内 ≥5 只股票）按信号排序，做多前 30% 行业的全部股票、做空后 30%，股票等权、买入持有。
全部为毛收益、未对冲、未缩放。
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.compute as pc

from common import OUT, FULL_CRSP, load_d, load_panel, ff6, basic, nw_reg
from factors import raw_momentum
from rerun_fix2_shortside import buyhold_core_monthly


def load_sic2(d):
    flt = pc.field("date").isin([t.to_pydatetime() for t in d.rebal])
    t = ds.dataset(FULL_CRSP).to_table(columns=["permno", "date", "siccd"], filter=flt).to_pandas()
    p = t.pivot_table(index="date", columns="permno", values="siccd", aggfunc="last")
    p = p.reindex(index=d.rebal, columns=d.close.columns)
    sic2 = (p // 100).where(p > 0)
    return sic2


def industry_demean(sig, ind, base):
    out = pd.DataFrame(np.nan, index=sig.index, columns=sig.columns)
    for t in sig.index:
        s = sig.loc[t].where(base.loc[t]); g = ind.loc[t]
        ok = s.notna() & g.notna()
        if ok.sum() == 0:
            continue
        m = s[ok].groupby(g[ok]).transform("mean")
        out.loc[t, ok[ok].index] = (s[ok] - m).values
    return out


def industry_ls(d, ind_sig_fn, ind, base, frac=0.3, min_n=5):
    """行业层面排序：做多前 frac 行业的全部池内股票、做空后 frac，股票等权买入持有。"""
    rv = d.ret.values
    rpos = [d.close.index.get_loc(t) for t in d.rebal]
    vals = {}
    nind = []
    for k in range(len(d.rebal) - 1):
        t = d.rebal[k]
        b = base.loc[t]; g = ind.loc[t].where(b)
        isig = ind_sig_fn(t, g)
        if isig is None:
            continue
        cnt = g.value_counts()
        isig = isig[isig.index.isin(cnt[cnt >= min_n].index)].dropna()
        if len(isig) < 10:
            continue
        r = isig.rank(method="first"); n = len(isig)
        top = r[r > n * (1 - frac)].index; bot = r[r <= n * frac].index
        li = np.where(g.isin(top).values)[0]; si = np.where(g.isin(bot).values)[0]
        a, bb = rpos[k] + 1, rpos[k + 1] + 1
        win = rv[a:bb]
        lr = np.nanmean(np.nanprod(1 + win[:, li], 0) - 1); sr = np.nanmean(np.nanprod(1 + win[:, si], 0) - 1)
        vals[t] = lr - sr; nind.append(n)
    print(f"  平均可排序行业数 {np.mean(nind):.1f}", flush=True)
    return pd.Series(vals)


def main():
    d = load_d()
    comp = load_panel("compB2")
    base = d.univ & comp.notna()
    sic2 = load_sic2(d)
    cover = float((sic2.notna() & base).sum().sum() / base.sum().sum())
    nind = float(sic2.where(base).nunique(axis=1).iloc[12:].mean())
    print(f"SIC2 覆盖池内股票-月比例 {cover:.4f}；平均行业数 {nind:.1f}", flush=True)
    orig, _ = buyhold_core_monthly(d, comp)
    neut_sig = industry_demean(comp, sic2, base)
    neut, _ = buyhold_core_monthly(d, neut_sig)
    # 纯行业动量 (A)：行业内 compB2 均值
    def sigA(t, g):
        s = comp.loc[t].where(base.loc[t])
        return s.groupby(g).mean()
    indA = industry_ls(d, sigA, sic2, base)
    # (B)：行业内 12-1 收益市值加权
    mom = raw_momentum(d)
    mc = d.mcap.reindex(d.rebal)
    def sigB(t, g):
        m = mom.loc[t].where(base.loc[t]); w = mc.loc[t].where(m.notna())
        num = (m * w).groupby(g).sum(); den = w.groupby(g).sum()
        return num / den.replace(0, np.nan)
    indB = industry_ls(d, sigB, sic2, base)
    S = pd.DataFrame({"原版": orig, "行业中性版": neut, "纯行业动量A(行业平均综合信号)": indA,
                      "纯行业动量B(行业12-1市值加权)": indB})
    S.index.name = "t"
    S.to_csv(OUT / "a4_industry_monthly.csv")
    rows = []
    for per, lo in [("全样本", None), ("2010+", "2010-01-01")]:
        for c in S.columns:
            y = S[c].dropna()
            if lo:
                y = y.loc[lo:]
            b = basic(y); f = ff6(y, 4)
            rows.append({"窗口": per, "序列": c, "N月": b["N月"], "年化均值%": b["年化均值%"], "夏普": b["夏普"],
                         "最大回撤%": b["最大回撤%"], "FF6 alpha年化%": f["alpha年化%"], "t(alpha)": f["t(alpha)"],
                         "b_umd": f["b_umd"], "与原版相关": float(y.corr(S["原版"].reindex(y.index)))})
        # 原版与行业中性版在 FF6 + 行业动量 A / B 下的 alpha
        for base_nm in ["原版", "行业中性版"]:
            for fac_nm, lab in [("纯行业动量A(行业平均综合信号)", "A"), ("纯行业动量B(行业12-1市值加权)", "B")]:
                yy = S[base_nm].dropna()
                if lo:
                    yy = yy.loc[lo:]
                f3 = ff6(yy, 4, extra=S[[fac_nm]].rename(columns={fac_nm: "INDMOM"}))
                rows.append({"窗口": per, "序列": f"{base_nm} | FF6+行业动量{lab}", "N月": f3["N月"], "FF6 alpha年化%": f3["alpha年化%"],
                             "t(alpha)": f3["t(alpha)"], "b_umd": f3["b_umd"], "b_INDMOM": f3["b_INDMOM"], "t_INDMOM": f3["t_INDMOM"]})
        # 原版 − 行业中性版 的差
        dlt = (S["原版"] - S["行业中性版"]).dropna()
        if lo:
            dlt = dlt.loc[lo:]
        rows.append({"窗口": per, "序列": "原版−行业中性版", "N月": len(dlt), "年化均值%": dlt.mean() * 1200,
                     "FF6 alpha年化%": ff6(dlt, 4)["alpha年化%"], "t(alpha)": ff6(dlt, 4)["t(alpha)"],
                     "t(均值)": nw_reg(dlt, None, 4).tvalues.iloc[0]})
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "a4_industry_table.csv", index=False)
    pd.DataFrame([{"SIC2覆盖率": cover, "平均SIC2行业数": nind}]).to_csv(OUT / "a4_industry_meta.csv", index=False)
    pd.set_option("display.width", 250)
    print(T.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
