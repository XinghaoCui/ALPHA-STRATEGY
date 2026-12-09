"""改进版 vs 原版：把今天检验过的改进逐步叠加，在两种成本口径下比较（2010+，191 月）。

口径：
  (i)   单边 10bp（同学原口径；动量和小盘按实际交易量计）
  (iii) 动量组合、小盘隔夜反转、WQ40 用现实成本：1000 万美元冲击成本 + 中档借券费（capacity/buffer_core 的结果）；
        IPCA、IntanBM 没有现实成本序列，仍按 10bp，所以 (iii) 对含这两部分的版本偏乐观。
熊市减半规则（Daniel-Moskowitz V2）：动量组合的仓位乘以 w_V2/w_V0（momentum_crash 的权重），
  另收仓位变化成本 2*10bp*|Δ倍数|，这是近似做法。
比较时把每个版本缩放到与原版 (i) 相同的年化波动；夏普和 t 值不受缩放影响。
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
A = Path("/path/to/quant_lab/class/analysis"); sys.path.insert(0, str(A))
from ff6_alpha import forward_monthly_factors, regress, FACTORS
FF5 = "/path/to/quant_lab/class/data_views/full/Compustat/raw/ff_fivefactors.parquet"
d = pd.read_parquet(FF5, columns=["date"])["date"]
F = forward_monthly_factors(Path(FF5), pd.DatetimeIndex(d.groupby(d.dt.to_period("M")).max().values))

comp = pd.read_csv("/path/to/quant_lab/class/work_legacy/results/new_baseline_components.csv", index_col=0, parse_dates=True)
buf = pd.read_csv(A / "buffer_core/buffer_monthly.csv", index_col=0, parse_dates=True)
mc = pd.read_csv(A / "momentum_crash/monthly_series.csv", index_col=0, parse_dates=True)
ns = pd.read_csv(A / "new_signals/monthly_returns.csv", index_col=0, parse_dates=True)
idx = comp["total_new"].dropna().index
for nm, x in [("buffer", buf), ("crash", mc), ("newsig", ns)]:
    miss = idx.difference(x.index)
    assert len(miss) == 0, (nm, miss[:3])

# 对齐检查：buffer 的不加缓冲 10bp 动量序列应与官方 core_net 高度一致（口径差：实际交易量 vs 名单换手）
print("core_nobuf_i vs core_net corr", round(buf["core_nobuf__net_i"].reindex(idx).corr(comp["core_net"].reindex(idx)), 4))

ratio = (mc["w_core_V2"] / mc["w_core_V0"]).reindex(idx)
dm_cost = 2 * 0.001 * ratio.diff().abs().fillna(0)

def core(cost, dm):
    s = buf[f"core_nobuf__net_{cost}"].reindex(idx)
    return s * ratio - dm_cost if dm else s

def sc(cost, b):
    return buf[f"sc_{'buf' if b else 'nobuf'}__net_{cost}"].reindex(idx)

cap = pd.read_csv(A / "capacity/cap_net_10m_monthly.csv", index_col=0, parse_dates=True)
bor = pd.read_csv(A / "capacity/borrow_fee_monthly.csv", index_col=0, parse_dates=True)
WQ = {"i": comp["wq40_net"].reindex(idx),
      "iii": (cap["wq40_ew|主口径Y=0.5|1e7"] - bor["wq40_ew|中：大0.35%/中1%/小2%"]).reindex(idx)}
ip = comp["ipca_olsmu_net"].reindex(idx)
intan = ns["scaled_IntanBM"].reindex(idx)  # new_signals 已按 total_new 波动缩放（10bp 口径）

def build(cost, drop_wq, dm, scbuf, add_intan):
    if drop_wq:
        w = {"c": .448, "s": .192, "i": .20}; tot = sum(w.values()); w = {k: v / tot for k, v in w.items()}
        r = w["c"] * core(cost, dm) + w["s"] * sc(cost, scbuf) + w["i"] * ip
    else:
        r = .448 * core(cost, dm) + .192 * sc(cost, scbuf) + .16 * WQ[cost] + .20 * ip
    if add_intan:
        r = 0.9 * r + 0.1 * intan
    return r

V = [("A 原版（四部分）", dict(drop_wq=False, dm=False, scbuf=False, add_intan=False)),
     ("B 去掉 WQ40", dict(drop_wq=True, dm=False, scbuf=False, add_intan=False)),
     ("C B + 熊市动量减半", dict(drop_wq=True, dm=True, scbuf=False, add_intan=False)),
     ("D C + 小盘缓冲", dict(drop_wq=True, dm=True, scbuf=True, add_intan=False)),
     ("E D + IntanBM 10%", dict(drop_wq=True, dm=True, scbuf=True, add_intan=True))]
target = build("i", **V[0][1]).std()
rows = []
for cost in ["i", "iii"]:
    for nm, kw in V:
        r = build(cost, **kw); r = r * target / r.std()
        c = (1 + r).cumprod(); f6 = regress(r, F[FACTORS], 4)
        sub = {lab: r.loc[a:b].mean() / r.loc[a:b].std() * np.sqrt(12) for lab, a, b in
               [("夏普10-15", "2010", "2015"), ("夏普16-20", "2016", "2020"), ("夏普21-25", "2021", "2025")]}
        rows.append({"成本口径": cost, "版本": nm, "夏普": r.mean() / r.std() * np.sqrt(12), "年化%": r.mean() * 1200,
                     "最大回撤%": ((c / c.cummax()) - 1).min() * 100, "FF6_alpha%": f6["alpha年化%"], "t": f6["t(alpha)"], **sub})
out = pd.DataFrame(rows)
out.to_csv(Path(__file__).resolve().parent / "improved_vs_original_2010.csv", index=False)
pd.set_option("display.width", 220)
print(out.round(2).to_string(index=False))
