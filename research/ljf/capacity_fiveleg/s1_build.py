"""第 1 步：只读调用五部分生产实现，缓存各部分逐月持仓与外层权重，并复现他的 PB 资本账本结果。

在 work_five（上游 main）中运行：  ./run.sh ../analysis/capacity_fiveleg/s1_build.py
输出：
  /tmp/ljf/fiveleg_cache/books.pkl     holdings（各部分 Month 字典）、W、legs
  s1_repro.csv                         复现的 PB 口径主指标 vs 他的 p03_pb/p03_stats.csv
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import pandas as pd

WORK = Path.cwd()
sys.path.insert(0, str(WORK))
sys.path.insert(0, str(WORK / "results" / "fiveleg_improvement_20261201"))
HERE = Path(__file__).resolve().parent
CACHE = Path("/tmp/ljf/fiveleg_cache"); CACHE.mkdir(parents=True, exist_ok=True)

import p01_baseline as p01  # noqa: E402
import p03_capital_ledger as p03  # noqa: E402
from exp_combo_methods import build_legs, rolling_alloc  # noqa: E402

print("[1/3] build_legs(books=True) ...", flush=True)
legs_all, cand, holdings = build_legs(books=True)
l5 = legs_all[p01.LEGS].loc[p01.LEG_START:].dropna()
W = rolling_alloc(l5, "iv", warmup=p01.WARMUP, reest=p01.REEST)
with open(CACHE / "books.pkl", "wb") as f:
    pickle.dump({"holdings": {k: holdings[k] for k in p01.LEGS}, "W": W, "legs": l5}, f)

print("[2/3] PB 资本账本复现 ...", flush=True)
exp = p03.exposure_from_books(holdings, W, cost=p03.COST)
cfg = p03.CapitalConfig()
pb = p03.json.loads((WORK / "results/fiveleg_improvement_20261201/p03_config_pb.json").read_text())
for k, v in pb.items():
    setattr(cfg, k, v)
cfg.validate()
rf_m = p01.rf_monthly(p01.load_rf_daily())
monthly, recon = p03.build_ledger(exp, rf_m, cfg)
rp = monthly["realized_month"].dt.to_period("M")
win = monthly.loc[(rp >= pd.Period("2015-02", "M")) & (rp <= pd.Period("2025-12", "M"))]
assert len(win) == 131, len(win)
mine = {r["metric"]: r["value"] for r in p01.stats_block(win["total_net"], win["rf"], "pb")}
ref = pd.read_csv(WORK / "results/fiveleg_improvement_20261201/p03_pb/p03_stats.csv").set_index("metric")["total_capital"]
out = pd.DataFrame({"复现": pd.Series(mine), "他的p03_pb": ref}).dropna()
out["差"] = out["复现"] - out["他的p03_pb"]
out.to_csv(HERE / "s1_repro.csv")
print(out.to_string())
print("[3/3] done", flush=True)
