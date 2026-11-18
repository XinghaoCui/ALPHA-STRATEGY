"""IPCA 近年窗口重测（负责人 2026-11-17 指令①，任务 #93）：古早市场与现在差别大，
把训练+评估窗口缩到近 15 年 / 近 10 年，IPCA 的 OOS 结论是否改善？

设计（与 ipca_full.py 同纪律，只换样本窗）：
  15y：样本 2011-01-01 起；train_fit 2011–2018（96月）| val 2019–2021（36月）|
       test 2022–2025（48月），split=2022-01-01。
  10y：样本 2016-01-01 起；train_fit 2016–2019（48月）| val 2020–2022（36月）|
       test 2023–2025（36月），split=2023-01-01。
  K 网格 1..10（高 K 奇异失败自动跳过）；只在 val 选 K*，test 诚实评估；
  OOS R² 分报 total/pred（沿用 ipca_kselect.oos_eval，K*_R² 只用 pred，审计 P0-5）；
  基线（等权/市值权/动量多空）在同一近年窗重算 → 对比公平。成本＝新默认单边 10bp。
  复用 ipca_full.run_split（read-only import），输出文件重命名 ipca_recent15y/10y_*。

严格无前视：Γ/λ/cov_f/D/b_ols 只用 train_fit；z 为 PIT 滞后特征逐月截面标准化。
网格=多重检验 → K* 测试夏普仍须 deflated Sharpe 折扣（结论时标注）。
内存卫生：两窗串行，窗间 del+gc。结果（派生）-> results/ipca_recent*。中文标签。
用法：PYTHONIOENCODING=utf-8 py ipca_recent.py [--univ 3000] [--kmax 10]
"""
from __future__ import annotations

import argparse
import gc
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

import ipca_full
from ipca_full import run_split
from ipca_portfolio import RESULTS
from factors import prepare
from factor_eval import forward_returns
from characteristics import all_chars_ext, build_panel, standardize

WINDOWS = [
    ("15y", "2011-01-01", "2022-01-01"),
    ("10y", "2016-01-01", "2023-01-01"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--univ", type=int, default=3000)
    ap.add_argument("--kmax", type=int, default=10)
    ap.add_argument("--val", type=int, default=36)
    ap.add_argument("--max-iter", type=int, default=100)
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    summaries = []

    for label, start, split in WINDOWS:
        print(f"\n############ 近年窗 {label}：样本 {start} 起，split={split} ############",
              flush=True)
        d = prepare(start, top_univ=args.univ)
        fwd = forward_returns(d)
        chars = all_chars_ext(d)
        panel, complete, nm, cov = build_panel(d, fwd, chars, impute_fund=True)
        z = standardize(complete, nm)
        master = np.sort(z["permno"].unique())
        mpos = {p: i for i, p in enumerate(master)}
        print(f"    L={len(nm)} / {len(master)} 股 / {z['t'].nunique()} 月 / "
              f"complete {len(complete)} 股-月", flush=True)
        del panel, complete, cov; gc.collect()
        ra = SimpleNamespace(univ=args.univ, val=args.val, kmax=args.kmax,
                             max_iter=args.max_iter)
        s = run_split(z, nm, master, mpos, d, chars, split, ra)
        # 重命名输出：ipca_full_*_{tag} → ipca_recent{label}_*_{tag}
        tag = split.replace("-", "")
        for f in RESULTS.glob(f"ipca_full_*_{tag}.*"):
            new = f.with_name(f.name.replace("ipca_full_", f"ipca_recent{label}_", 1))
            f.replace(new)          # 覆盖旧结果（Windows rename 目标存在会报错）
        if s is not None:
            s["window"] = label
            s["start"] = start
            summaries.append(s)
        del d, fwd, chars, z, master, mpos; gc.collect()

    print("\n========== 近年窗跨窗总结（对比全样本 ipca_full 2015/2010 切分）==========",
          flush=True)
    rows = []
    for s in summaries:
        cdf = s["choice"]
        ipca_cols = [i for i in cdf.index if str(i).startswith("IPCA_K")]
        best_ipca = cdf.loc[ipca_cols, "净_sharpe"].idxmax() if ipca_cols else "无"
        best_net = cdf.loc[best_ipca, "净_sharpe"] if ipca_cols else np.nan
        ols_net = cdf.loc["OLS期望+IPCA协方差", "净_sharpe"] if "OLS期望+IPCA协方差" in cdf.index else np.nan
        vw = cdf.loc["市值权", "净_sharpe"] if "市值权" in cdf.index else np.nan
        mom = cdf.loc["动量多空", "净_sharpe"] if "动量多空" in cdf.index else np.nan
        r2min, r2max = s["r2_test"]
        print(f"  {s['window']}（{s['start']} 起，split {s['split']}）：K*={s['Kstar']} / "
              f"K*_R²={s['Kstar_r2']}；测试R²范围 [{r2min:.4f}, {r2max:.4f}]", flush=True)
        print(f"    测试净夏普@10bp：IPCA最佳({best_ipca}) {best_net:.3f} / "
              f"OLS期望+IPCA协方差 {ols_net:.3f} / 市值权 {vw:.3f} / 动量多空 {mom:.3f}",
              flush=True)
        rows.append(dict(窗口=s["window"], 样本起=s["start"], 切分=s["split"],
                         K星=s["Kstar"], IPCA最佳净夏普=best_net,
                         OLS加IPCA协方差净夏普=ols_net, 市值权净夏普=vw,
                         动量多空净夏普=mom, 测试R2最小=r2min, 测试R2最大=r2max))
    pd.DataFrame(rows).set_index("窗口").to_csv(RESULTS / "ipca_recent_summary.csv")
    print("  提醒：K 网格=多重检验，K* 测试夏普须过 deflated Sharpe；近年窗 test 月数少"
          "（36–48月），夏普估计误差大，结论作方向性参考。", flush=True)
    print(f"\n全部完成，总用时 {time.time()-t_all:.0f}s", flush=True)


if __name__ == "__main__":
    main()