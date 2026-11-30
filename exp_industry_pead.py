"""实验2 行业 PEAD 溢出（提示词 Phase 5·2）。

假设：同行业早公告公司的公告反应日行业调整收益，预测尚未公告同行后续表现。
信号：rdq 公告日反应收益（首个交易日≥rdq 的 CRSP ret）→ 减同行业同月其他公告者均值
      （行业基准剔事件公司）→ 月末 t 对同 sic2 股票取近期公告者均值（剔自身）→ 预测 t→t+1。
      仅用 rdq≤t 的公告（真 PIT）；目标公司自身公告单独标记。
对照：自身 PEAD（SUE）、行业内动量。行业分类 as-of（load_industry_map，无前视）。
用法：py exp_industry_pead.py  （重活，后台）
"""
from __future__ import annotations
import gc
from pathlib import Path
import numpy as np
import pandas as pd

from data_loader import load_comp, load_comp_link
from factors import prepare, raw_momentum
from factor_eval import forward_returns, evaluate, COST
from characteristics_pead import build_sue_panel
from factor_fundamentals_ext import load_industry_map
from portfolio_multifactor import zscore_frame

R = Path(__file__).resolve().parent / "results"


def main():
    print("[1/4] 数据 + 行业映射 + rdq 公告面板 ...", flush=True)
    d = prepare(None, None, top_univ=3000)
    act = d.close.columns[d.univ.any(axis=0).values]
    from factors import FactorData
    d = FactorData(d.close[act], d.ret[act], d.mcap[act], d.dollarvol[act],
                   d.ff, d.rebal, d.univ[act])
    fwd = forward_returns(d)
    ind = load_industry_map(d.close.columns, d.rebal)   # rebal×permno 2位SIC as-of
    # gvkey→permno link
    link = load_comp_link()[["gvkey", "permno"]].dropna().drop_duplicates("gvkey")
    link["permno"] = link["permno"].astype(int)
    # 季报 rdq + ibq（反应收益用 rdq）
    fq = load_comp("q", columns=["gvkey", "datadate", "fyearq", "fqtr", "rdq", "ibq"])
    fq = fq.dropna(subset=["rdq"]).copy()
    fq["rdq"] = pd.to_datetime(fq["rdq"], errors="coerce")
    fq = fq.dropna(subset=["rdq"])
    fq = fq.merge(link, on="gvkey", how="inner")
    fq = fq[fq["permno"].isin(d.close.columns)]
    # Report dates have no release times. Observe the full response on the next
    # trading day and use the last known month-end classification/universe.
    rebal_me = d.rebal
    dates = d.ret.index
    events = fq[["permno", "rdq"]].drop_duplicates().copy()
    events = events[(events["rdq"] >= dates.min()) & (events["rdq"] <= dates.max())]
    pos = dates.searchsorted(events["rdq"], side="right")
    events = events.loc[pos < len(dates)].copy()
    events["response_date"] = dates.take(pos[pos < len(dates)])
    events["period"] = events["response_date"].dt.to_period("M")
    raw_counts = events.groupby("period").size()
    reactions = []
    for day, announced in events.groupby("response_date"):
        j = rebal_me.searchsorted(day, side="left") - 1
        if j < 0:
            continue
        known = rebal_me[j]
        panel = pd.concat([d.ret.loc[day].rename("r"), ind.loc[known].rename("sic2")], axis=1)
        panel = panel.loc[d.univ.loc[known]].dropna()
        peers = panel.groupby("sic2")["r"]
        count = peers.transform("count") - 1
        peer_return = (peers.transform("sum") - panel["r"]) / count.where(count > 0)
        panel["ind_adj"] = panel["r"] - peer_return
        selected = panel.reindex(announced["permno"].unique()).dropna()
        selected.index.name = "permno"
        selected["period"] = day.to_period("M")
        reactions.append(selected.reset_index()[["permno", "sic2", "period", "ind_adj"]])
    ann = pd.concat(reactions, ignore_index=True) if reactions else pd.DataFrame(
        columns=["permno", "sic2", "period", "ind_adj"])
    # Average repeated releases by issuer before aggregating across peers.
    ann["ind_adj"] = pd.to_numeric(ann["ind_adj"])
    ann = ann.groupby(["period", "sic2", "permno"], as_index=False)["ind_adj"].mean()
    group_size = ann.groupby(["period", "sic2"])["permno"].transform("size")
    ann = ann[group_size >= 3]
    counts = pd.concat([raw_counts.rename("原始事件"), ann.groupby("period").size().rename("保留公司事件")], axis=1)
    counts.reindex(rebal_me.to_period("M")).fillna(0).astype(int).to_csv(R / "exp_industry_pead_coverage.csv")

    print("[2/4] 构造溢出信号（月末 t 同 sic2 近期公告者 ind_adj 均值，剔自身）...", flush=True)
    # 对每个 rebal t，用 ann_me == t 的公告（rdq<=t），按 sic2 聚合 ind_adj
    sig = pd.DataFrame(np.nan, index=rebal_me, columns=d.close.columns)
    own_ann = pd.DataFrame(False, index=rebal_me, columns=d.close.columns)  # 自身当月公告标记
    cols = pd.Series(d.close.columns)
    for t in rebal_me:
        period = t.to_period("M")
        a_t = ann[ann["period"] == period]
        announced_names = events.loc[(events["period"] == period) & (events["response_date"] <= t), "permno"]
        own_ann.loc[t, announced_names.unique()] = True
        if len(a_t) == 0:
            continue

        g = a_t.groupby("sic2")["ind_adj"].agg(["sum", "count"])
        s2 = pd.Series(ind.loc[t].values)
        ssum = s2.map(g["sum"]).values
        cnt = s2.map(g["count"]).values
        own = a_t.groupby("permno")["ind_adj"].agg(["sum", "count"])
        own_sum = cols.map(own["sum"]).fillna(0).values
        own_cnt = cols.map(own["count"]).fillna(0).values
        adj_sum, adj_cnt = ssum - own_sum, cnt - own_cnt
        with np.errstate(invalid="ignore", divide="ignore"):
            sig.loc[t] = np.where(adj_cnt > 0, adj_sum / adj_cnt, np.nan)
    sig = sig.where(d.univ)
    print(f"    溢出信号非空 {int(sig.notna().sum().sum())} 股月", flush=True)

    print("[3/4] 检验：溢出信号 vs 自身PEAD vs 行业动量 ...", flush=True)
    rows = []
    res = evaluate(sig, d, fwd, "行业PEAD溢出", pit_selection=True)
    rows.append(dict(信号="行业PEAD溢出", IC=res["ic"]["mean"], IC_t=res["ic"]["tstat"],
                     净夏普=res["net_sharpe"], 换手=res["turnover"]))
    # 自身 PEAD（SUE）对照
    sue = build_sue_panel()
    sue = sue.merge(link, on="gvkey", how="inner")
    sue_p = pd.DataFrame(np.nan, index=rebal_me, columns=d.close.columns)
    for t in rebal_me:
        s_t = sue[sue["avail"] <= t].sort_values("avail").groupby("permno").tail(1)
        for row in s_t.itertuples(index=False):
            if row.permno in sue_p.columns:
                sue_p.loc[t, row.permno] = row.sue
    sue_p = sue_p.where(d.univ)
    res_sue = evaluate(sue_p, d, fwd, "自身PEAD_SUE", pit_selection=True)
    rows.append(dict(信号="自身PEAD_SUE", IC=res_sue["ic"]["mean"], IC_t=res_sue["ic"]["tstat"],
                     净夏普=res_sue["net_sharpe"], 换手=res_sue["turnover"]))
    # 行业内动量对照（动量减行业均值）
    zm = zscore_frame(raw_momentum(d), d.univ)
    ind_mom = zm.copy()
    for t in rebal_me:
        iv = ind.loc[t]
        df = pd.DataFrame({"z": zm.loc[t], "ind": iv})
        gm = df.groupby("ind")["z"].transform("mean")
        ind_mom.loc[t] = (df["z"] - gm).values
    res_im = evaluate(ind_mom.where(d.univ), d, fwd, "行业内动量", pit_selection=True)
    rows.append(dict(信号="行业内动量", IC=res_im["ic"]["mean"], IC_t=res_im["ic"]["tstat"],
                     净夏普=res_im["net_sharpe"], 换手=res_im["turnover"]))
    # 溢出信号剔自身公告月（仅未公告同行）
    sig_unann = sig.where(~own_ann)
    res_u = evaluate(sig_unann, d, fwd, "溢出_仅未公告同行", pit_selection=True)
    rows.append(dict(信号="溢出_仅未公告同行", IC=res_u["ic"]["mean"], IC_t=res_u["ic"]["tstat"],
                     净夏普=res_u["net_sharpe"], 换手=res_u["turnover"]))
    out = pd.DataFrame(rows)
    out.to_csv(R / "exp_industry_pead.csv", index=False)
    print("[4/4] 结果：", flush=True)
    print(out.round(4).to_string(index=False), flush=True)
    print("已存 results/exp_industry_pead.csv", flush=True)


if __name__ == "__main__":
    main()
