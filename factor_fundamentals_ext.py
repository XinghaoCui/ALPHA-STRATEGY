"""方向 B：L=18 扩展特征过常规单因子流水线 + 行业中性化检验。

在 factor_fundamentals.py（原 8 特征基线）基础上，把 characteristics.all_chars_ext
的 18 个 PIT 特征（3 价格 + 5 原基本面 + 10 新基本面）全部用 factor_eval.evaluate
检验：RankIC/ICIR、Newey-West(6) HAC t、十分组（等权）、含成本多空（单边COST，默认10bp）、
市值中性 IC、换手、三段子时段稳定性、universe 内覆盖率。

行业中性化（本脚本新增）：
  * 行业映射：Data/Compustat/raw/crsp_secinfo.parquet，2 位 SIC（siccd//100）。
    时变 as-of：每个调仓日 t 只取 secinfostartdt<=t 的最新分类（历史重分类不回填）。
  * 每月 t 仅用当月 universe 截面按 as-of 行业去均值（逐月 groupby）→ 严格无前视。
  * 缺失行业（siccd<=0 或无记录）的股票：从当月中性化信号中剔除（置 NaN），
    不做「保留原值」混排，避免未分类股票带着行业水平值污染中性信号。
    剔除比例很小（top3000 内行业覆盖率见运行输出），IC 对比近似同样本。

稳健性关（Harvey-Liu-Zhu 2016）：|NW-t|>=3 且三段子时段 IC 多数同号。
经济方向核对：高 ROE/ROA/gp/cfo/ato/pm/ep/bm/rd → 高收益；
高 accr/accr_bs/ag/issuance/capx → 低收益；mom+ / rev-；size/lev 方向视池而定。

结果（仅派生聚合，无原始授权数据）-> results/fundamentals_ext_*。
中文标签（labels_zh.zh / ROW_ZH）。不改动任何其他文件。

用法：PYTHONIOENCODING=utf-8 py factor_fundamentals_ext.py [--univ 3000]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from factors import prepare
from factor_eval import forward_returns, evaluate, COST
from characteristics import all_chars_ext, PRICE_CHARS, FUND_CHARS, EXT_FUND_CHARS
from factor_fundamentals import nw_t, subperiod_ic   # 复用模板：NW(6) HAC t + 三段子时段
from labels_zh import zh, ROW_ZH

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
SECINFO_PATH = ROOT / "Data" / "Compustat" / "raw" / "crsp_secinfo.parquet"
CHARS = PRICE_CHARS + FUND_CHARS + EXT_FUND_CHARS     # 18 个，顺序与面板一致

# 预期经济方向（+1: 高特征值→高收益; -1: 高→低; 0: 方向不明确/视股票池）
EXPECT_SIGN = {
    "size": 0,      # 经典小市值溢价为负，但 top3000 池内经验上为大市值正溢价
    "mom": +1, "rev": -1,
    "bm": +1, "gp": +1, "ag": -1, "accr": -1, "lev": 0,
    "ep": +1, "roe": +1, "roa": +1, "cfo_at": +1, "ato": +1, "pm": +1,
    "capx_at": -1, "issuance": -1, "accr_bs": -1, "rd_at": +1,
}
SIGN_ZH = {1: "正(高→高收益)", -1: "负(高→低收益)", 0: "不明确"}


def load_industry_map(columns: pd.Index, rebal: pd.DatetimeIndex) -> pd.DataFrame:
    """(rebal x permno) 时变 2 位 SIC 行业，as-of 口径（严格无前视）。

    每个调仓日 t 只取该 permno 在 t 之前已生效（secinfostartdt<=t）的最新行业分类，
    历史重分类绝不回填到早期月份（修复旧版「全样本最终 SIC」的前视泄漏）。
    返回与 (rebal, columns) 对齐的 DataFrame；NaN = 该 permno 在 t 之前无有效 SIC
    （中性化时当月剔除）。用 searchsorted(starts, t, side='right')-1 定位 as-of 记录。
    """
    si = pd.read_parquet(SECINFO_PATH,
                         columns=["permno", "siccd", "secinfostartdt"])
    si = si[si["siccd"] > 0]                          # siccd=0 视为缺失
    si["secinfostartdt"] = pd.to_datetime(si["secinfostartdt"])
    rebal = pd.DatetimeIndex(rebal)
    rv = rebal.values
    colset = set(columns)
    data = {}
    for permno, grp in si.groupby("permno", sort=False):
        if permno not in colset:
            continue
        grp = grp.sort_values("secinfostartdt")
        starts = grp["secinfostartdt"].values
        sic2 = (grp["siccd"].values // 100).astype(float)
        idx = np.searchsorted(starts, rv, side="right") - 1   # 最近一个 start<=t
        valid = idx >= 0
        data[permno] = np.where(valid, sic2[np.clip(idx, 0, None)], np.nan)
    out = pd.DataFrame(data, index=rebal)
    return out.reindex(columns=columns)


def industry_neutralize(sig: pd.DataFrame, ind: pd.DataFrame) -> pd.DataFrame:
    """逐月按 as-of 行业去均值（仅用当月截面，无前视）。无行业(NaN)的股票置 NaN 剔除。

    sig, ind: (rebal x permno)。ind 先对齐到 sig 的行列；逐月用当月行业分组去均值，
    绝不用跨月/全样本行业信息。时变行业下不能再用单次转置 groupby，故逐月循环。
    """
    ind = ind.reindex(index=sig.index, columns=sig.columns)
    out = pd.DataFrame(np.nan, index=sig.index, columns=sig.columns)
    for t in sig.index:
        s = sig.loc[t]
        g = ind.loc[t]
        mask = s.notna() & g.notna()
        if not mask.any():
            continue
        sv = s[mask]
        neu = sv - sv.groupby(g[mask]).transform("mean")
        out.loc[t, neu.index] = neu.values
    return out


def gate_pass(ic: float, ic_t_nw: float, sp: dict) -> tuple[bool, int, int]:
    """关1稳健性：|NW-t|>=3 且子时段 IC 多数同号。返回 (过关, 同号段数, 有效段数)。"""
    vals = [v for v in sp.values() if np.isfinite(v)]
    sgn = np.sign(ic)
    same = int(sum(np.sign(v) == sgn for v in vals))
    ok = bool(np.isfinite(ic_t_nw) and abs(ic_t_nw) >= 3.0 and same > len(vals) / 2)
    return ok, same, len(vals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--univ", type=int, default=3000)
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)

    print("[1/4] 准备数据 + 构造 L=18 PIT 特征 ...", flush=True)
    d = prepare(args.start, args.end, top_univ=args.univ)
    fwd = forward_returns(d)
    chars = all_chars_ext(d)
    univ_n = int(d.univ.values.sum())
    print(f"    {len(d.rebal)} 月, top{args.univ}, 平均 {d.univ.sum(axis=1).mean():.0f} 只",
          flush=True)

    ind = load_industry_map(d.close.columns, d.rebal)
    ind_ok = ind.notna().values
    cov_ind = float((d.univ.values & ind_ok).sum() / univ_n)
    n_ind = int(ind.stack().nunique())
    print(f"    行业映射：{n_ind} 个 2 位 SIC 行业；universe 内行业覆盖率 {cov_ind:.4f}"
          f"（缺失行业的股票当月从中性化信号剔除）", flush=True)

    print("[2/4] 常规单因子检验 + 行业中性化（各 18 个）...", flush=True)
    rows, ind_rows, deciles, series = [], [], {}, {}
    for nm in CHARS:
        sig = chars[nm].where(d.univ)                 # 掩码到 universe，与基线一致
        cov = float(sig.notna().values.sum() / univ_n)
        # 诊断：全 NaN / 常数
        v = sig.values
        if cov == 0.0:
            print(f"    [警告] {nm}: universe 内全 NaN，请检查源字段！", flush=True)
        elif np.nanstd(v) == 0.0:
            print(f"    [警告] {nm}: universe 内为常数，无截面信息！", flush=True)
        if nm == "rd_at":
            z = float((sig == 0).values.sum() / max(sig.notna().values.sum(), 1))
            print(f"    [数据旗标] rd_at 覆盖率 {cov:.3f}，非缺失中 0 值占比 {z:.3f}"
                  f"（xrd 缺失→0，未披露研发≈无研发）", flush=True)
        if nm == "accr_bs":
            print(f"    [数据旗标] accr_bs 覆盖率 {cov:.3f}（资产负债表应计需多字段"
                  f"滞后差分，缺失较多，结论需谨慎）", flush=True)

        r = evaluate(sig, d, fwd, nm, cost=COST)
        series[nm] = r
        sp = subperiod_ic(r["ic_series"])
        rows.append(dict(
            factor=nm, months=r["n_months"],
            IC=r["ic"]["mean"], ICIR=r["ic"]["icir"], IC_t=r["ic"]["tstat"],
            IC_t_NW=nw_t(r["ic_series"].values), IC_neu=r["ic_neutral"]["mean"],
            LS_ann=r["ls_ann"], LS_sharpe=r["ls_sharpe"],
            LS_t_NW=nw_t(r["ls_series"].values),
            net_ann=r["net_ann"], net_sharpe=r["net_sharpe"], turnover=r["turnover"],
            **sp, coverage=cov,
        ))
        deciles[nm] = r["decile_ew_ann"]

        # 行业中性化：当月截面按 2 位 SIC 去均值后再走同一 evaluate
        neu = industry_neutralize(sig, ind)
        rn = evaluate(neu, d, fwd, nm + "_indneu", cost=COST)
        ind_rows.append(dict(
            factor=nm,
            IC=r["ic"]["mean"], IC_neu=r["ic_neutral"]["mean"],
            IC_indneu=rn["ic"]["mean"],
            IC_indneu_NW=nw_t(rn["ic_series"].values),
            IC_t_NW=nw_t(r["ic_series"].values),
            cov_indneu=float(neu.notna().values.sum() / univ_n),
        ))
        print(f"    {nm:9s} IC={r['ic']['mean']:+.4f} NW-t={rows[-1]['IC_t_NW']:+.2f}"
              f" | 行业中性 IC={rn['ic']['mean']:+.4f}"
              f" NW-t={ind_rows[-1]['IC_indneu_NW']:+.2f} | 覆盖 {cov:.3f}", flush=True)

    summary = pd.DataFrame(rows).set_index("factor")
    indneutral = pd.DataFrame(ind_rows).set_index("factor")
    dec_df = pd.DataFrame(deciles)                    # 10 行(D1..D10) x 18 列
    summary.to_csv(RESULTS / "fundamentals_ext_summary.csv")
    indneutral.to_csv(RESULTS / "fundamentals_ext_indneutral.csv")
    dec_df.to_csv(RESULTS / "fundamentals_ext_deciles.csv")

    print(f"\n===== 扩展基本面 L=18 常规检验（top{args.univ}, 月调仓, 含成本 {COST*1e4:.0f}bp）=====")
    print(zh(summary).round(3).to_string())
    print("\n===== 行业中性化对比（2 位 SIC, 当月截面去均值）=====")
    print(zh(indneutral).round(3).to_string())
    print("\n===== 十分组年化收益（等权, D1→D10）=====")
    print(dec_df.T.rename(index=ROW_ZH).rename(
        columns={i: f"D{i+1}" for i in range(10)}).round(3).to_string())

    print("[3/4] 稳健性关 + 经济方向 + 行业中性效果 ...", flush=True)
    gate_rows = []
    for nm in CHARS:
        row = summary.loc[nm]
        sp = {k: row[k] for k in ("IC_00_07", "IC_08_15", "IC_16_25")}
        ok, same, nseg = gate_pass(row["IC"], row["IC_t_NW"], sp)
        exp = EXPECT_SIGN[nm]
        act = int(np.sign(row["IC"]))
        sign_ok = "是" if (exp != 0 and act == exp) else ("—" if exp == 0 else "否")
        irow = indneutral.loc[nm]
        if np.isfinite(irow["IC_indneu_NW"]) and np.isfinite(row["IC_t_NW"]):
            ratio = abs(irow["IC_indneu_NW"]) / max(abs(row["IC_t_NW"]), 1e-9)
            if ratio >= 1.05:
                eff = "提纯(中性后更强)"
            elif ratio <= 0.7:
                eff = "削弱(疑似行业押注)"
            else:
                eff = "变化不大"
        else:
            eff = "—"
        gate_rows.append({
            "因子": ROW_ZH.get(nm, nm), "新因子": "新" if nm in EXT_FUND_CHARS else "",
            "NW-t": round(row["IC_t_NW"], 2),
            "子时段同号": f"{same}/{nseg}", "过关(|NW-t|≥3)": "过" if ok else "不过",
            "预期方向": SIGN_ZH[exp], "方向正确": sign_ok,
            "行业中性NW-t": round(irow["IC_indneu_NW"], 2), "行业中性效果": eff,
        })
    gate_df = pd.DataFrame(gate_rows).set_index("因子")
    print("\n===== 关1稳健性（Harvey-Liu-Zhu 2016: |NW-t|≥3 且子时段多数同号）=====")
    print(gate_df.to_string())
    passed_new = [nm for nm in EXT_FUND_CHARS
                  if gate_pass(summary.loc[nm, "IC"], summary.loc[nm, "IC_t_NW"],
                               {k: summary.loc[nm, k] for k in
                                ("IC_00_07", "IC_08_15", "IC_16_25")})[0]]
    print(f"\n新因子过关名单：{[ROW_ZH.get(x, x) for x in passed_new] or '无'}")

    # 流水线 sanity：mom/rev 应与 T0/基线一致（mom IC≈+0.0292 t≈3.82, rev IC≈-0.0104）
    mom_ic, rev_ic = summary.loc["mom", "IC"], summary.loc["rev", "IC"]
    mom_nw = summary.loc["mom", "IC_t_NW"]
    ok_sanity = abs(mom_ic - 0.0292) < 0.003 and abs(rev_ic + 0.0104) < 0.003
    print(f"\n[流水线 sanity] mom IC={mom_ic:+.4f} (基线+0.0292), NW-t={mom_nw:+.2f}"
          f" (基线≈3.6~3.8); rev IC={rev_ic:+.4f} (基线-0.0104) → "
          f"{'一致 ✓' if ok_sanity else '不一致，需排查 ✗'}")

    print("[4/4] 图（10 个新基本面特征 毛/净多空, 对数轴）...", flush=True)
    fig, axes = plt.subplots(2, 5, figsize=(22, 8))
    for ax, nm in zip(axes.ravel(), EXT_FUND_CHARS):
        r = series[nm]
        gross = (1 + r["ls_series"]).cumprod()
        net = (1 + r["net_series"]).cumprod()
        ax.plot(gross.index, gross.values, label="毛多空", lw=1)
        ax.plot(net.index, net.values, label="净多空", lw=1)
        ax.set_yscale("log")
        ax.set_title(f"{ROW_ZH.get(nm, nm)}  IC={r['ic']['mean']:.3f}"
                     f"  NW-t={nw_t(r['ic_series'].values):.1f}", fontsize=10)
        ax.legend(fontsize=7)
    fig.suptitle(f"扩展基本面新因子 多空累计净值（top{args.univ}, 月调仓, 对数轴, 成本单边{COST*1e4:.0f}bp）",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(RESULTS / "fundamentals_ext_ls.png", dpi=110)
    plt.close(fig)

    print(f"\n已存到 {RESULTS}: fundamentals_ext_summary.csv / _indneutral.csv /"
          f" _deciles.csv / _ls.png")


if __name__ == "__main__":
    main()