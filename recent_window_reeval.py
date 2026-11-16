"""被拒因子近年窗口重估（负责人 2026-11-17 指令①④，任务 #93/#96）：
「很多因子虽然在以往很久的年份表现不好，但在最近几年的市场上表现很好」——
对 batch-2/3/4 + PEAD 的全部被拒/边缘因子，在 全样本 / 2011+（15年）/ 2016+（10年）/
2021+（5年）四个窗口重算 IC / LS夏普 / 净夏普，找「近年翻案」候选。

口径：因子构造与既有批次完全一致（read-only import，含 PIT/无前视）；定向用
【经济先验 EXPECT_SIGN】（绝不按实现 IC 挑向）；唯一例外 wq_alpha40 额外并列
「反向+1（描述性）」行供负责人参考——先验重设属重大决定，本脚本只呈现证据不采纳。
净收益 = LS − 2·COST·换手（标量换手，新默认单边 10bp）；窗口切片不改变成本口径。
「近年改善」标记 = 2016+ 净夏普 − 全样本净夏普 > 0.15 且 2016+ 净夏普 > 0.30
（描述性筛选，非采纳；采纳须再过正式关4/组合增量，负责人拍板）。

内存卫生：逐批构造→评估→只存窗口统计→del+gc。结果（派生）->
results/recent_reeval_*。中文标签。
用法：PYTHONIOENCODING=utf-8 py recent_window_reeval.py [--univ 3000]
"""
from __future__ import annotations

import argparse
import gc
from pathlib import Path

import numpy as np
import pandas as pd

from factors import FactorData, prepare, raw_momentum
from factor_eval import forward_returns, evaluate, COST
from characteristics_alpha3 import all_chars_alpha3, EXPECT_SIGN as ES3, ALL_ALPHA3_CHARS
from characteristics_alpha4 import all_chars_alpha4, EXPECT_SIGN as ES4, ALL_ALPHA4_CHARS
from characteristics_alpha2 import all_chars_alpha2
from characteristics_pead import sue_chars
from labels_zh import zh

RESULTS = Path(__file__).resolve().parent / "results"
WINDOWS = [("全样本", None), ("2011起15年", "2011-01-01"),
           ("2016起10年", "2016-01-01"), ("2021起5年", "2021-01-01")]
# batch-2 先验（与 batch-2 记录一致；accr 应计异象为负）
SIGN2 = {"roe_q": +1, "roa_q": +1, "op_q": +1, "cash_op_q": +1, "rd_q": +1,
         "accr_bs_q": -1, "bm_p": +1, "seas_mom": +1, "seas_mom_hs": +1}
SQRT12 = np.sqrt(12.0)


def win_stats(res: dict, start: str | None) -> dict:
    ic = res["ic_series"]
    ls = res["ls_series"]
    net = res["net_series"]
    if start:
        ic, ls, net = ic.loc[start:], ls.loc[start:], net.loc[start:]
    n = len(ic.dropna())
    icm, ics = ic.mean(), ic.std()
    return dict(n月=n, IC=icm, IC_t=icm / ics * np.sqrt(n) if ics else np.nan,
                LS夏普=ls.mean() / ls.std() * SQRT12 if ls.std() else np.nan,
                净夏普=net.mean() / net.std() * SQRT12 if net.std() else np.nan,
                净年化=net.mean() * 12)


def process(rows, name, sig, sign, source, d, fwd, note=""):
    res = evaluate(sign * sig, d, fwd, name)
    for wlab, start in WINDOWS:
        rows.append(dict(因子=name, 来源=source, 先验定向=sign, 窗口=wlab,
                         换手=res["turnover"], **win_stats(res, start), 备注=note))
    full = win_stats(res, None)["净夏普"]
    r16 = win_stats(res, "2016-01-01")["净夏普"]
    flip = (r16 - full > 0.15) and (r16 > 0.30)
    print(f"    {name:16s} 先验{sign:+d} 净夏普 全样本={full:+.3f} → 2016+={r16:+.3f}"
          f"{'  ★近年改善' if flip else ''}", flush=True)
    return flip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--univ", type=int, default=3000)
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    tag = f"u{args.univ}"

    print("[1/5] 准备数据 + 裁活跃列 ...", flush=True)
    d = prepare(args.start, args.end, top_univ=args.univ)
    active = d.close.columns[d.univ.any(axis=0).values]
    d = FactorData(d.close[active], d.ret[active], d.mcap[active],
                   d.dollarvol[active], d.ff, d.rebal, d.univ[active])
    fwd = forward_returns(d)
    print(f"    {len(d.rebal)} 月, top{args.univ}; 活跃列 {len(active)}", flush=True)
    rows, flips = [], []

    print("[2/5] 基线动量 + batch-3 15 因子 ...", flush=True)
    if process(rows, "raw_momentum", raw_momentum(d), +1, "基线", d, fwd):
        flips.append("raw_momentum")
    g3 = all_chars_alpha3(d)
    for nm in ALL_ALPHA3_CHARS:
        if nm in g3 and process(rows, nm, g3[nm], ES3[nm], "batch-3", d, fwd):
            flips.append(nm)
    del g3; gc.collect()

    print("[3/5] batch-4 16 因子（wq_alpha40 并列反向描述行）...", flush=True)
    g4 = all_chars_alpha4(d)
    for nm in ALL_ALPHA4_CHARS:
        if nm not in g4:
            continue
        if process(rows, nm, g4[nm], ES4[nm], "batch-4", d, fwd):
            flips.append(nm)
        if nm == "wq_alpha40":
            process(rows, "wq_alpha40反向", g4[nm], +1, "batch-4", d, fwd,
                    note="描述性：先验重设须负责人批准+多重检验折扣")
    del g4; gc.collect()

    print("[4/5] batch-2 季频/年报/价格因子 + PEAD SUE ...", flush=True)
    g2 = all_chars_alpha2(d)
    for nm, sig in g2.items():
        sgn = SIGN2.get(nm, +1)
        if process(rows, nm, sig, sgn, "batch-2", d, fwd):
            flips.append(nm)
    del g2; gc.collect()
    gp = sue_chars(d)
    if process(rows, "sue", gp["sue"], +1, "PEAD", d, fwd):
        flips.append("sue")
    del gp; gc.collect()

    print("[5/5] 汇总 + CSV ...", flush=True)
    df = pd.DataFrame(rows).set_index(["因子", "窗口"])
    df.to_csv(RESULTS / f"recent_reeval_summary_{tag}.csv")
    piv = df.reset_index().pivot(index="因子", columns="窗口", values="净夏普")
    piv = piv.reindex(columns=[w for w, _ in WINDOWS])
    print("\n===== 净夏普@10bp：全样本 vs 近年窗（先验定向）=====", flush=True)
    print(zh(piv).round(3).to_string(), flush=True)
    pivt = df.reset_index().pivot(index="因子", columns="窗口", values="IC_t")
    pivt = pivt.reindex(columns=[w for w, _ in WINDOWS])
    print("\n===== IC t 值：全样本 vs 近年窗 =====", flush=True)
    print(zh(pivt).round(2).to_string(), flush=True)
    print(f"\n近年改善标记（2016+ 净夏普 − 全样本 > 0.15 且 2016+ > 0.30）：{flips}", flush=True)
    print("提醒：窗口切片=描述性重估（同一信号无前视构造），不是独立 OOS；"
          "「近年改善」候选采纳前须过正式关4/组合增量 + 负责人拍板。", flush=True)
    meta = pd.Series({"近年改善候选": ",".join(flips) if flips else "无",
                      "成本单边": COST, "窗口": ",".join(w for w, _ in WINDOWS)},
                     name="value")
    meta.to_csv(RESULTS / f"recent_reeval_meta_{tag}.csv")
    print(f"\n已存到 {RESULTS}: recent_reeval_summary_{tag}.csv / _meta_{tag}.csv", flush=True)
    del df, piv, pivt, d, fwd
    gc.collect()


if __name__ == "__main__":
    main()