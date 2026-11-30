"""Pairwise OAP correlations, labelled by the calendar month of realized portfolio returns."""
from pathlib import Path
from hashlib import sha256
import json
import sys
import time

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
RESULTS = ROOT / "results"
ASSETS = ("core", "small", "wq40Q", "neissQ", "ipca")
INPUTS = {"exp_combo_methods": "combo_legs.csv", "rerun_riskparity_baseline": "riskparity_baseline_series.csv"}
WINDOWS = {"全期": (None, None), "2010–2020": ("2010-01", "2020-12"), "2021以后": ("2021-01", None)}


def ready():
    state = {}
    for line in (HERE / "jobs.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["task"] in INPUTS:
            state[row["task"]] = row
    return all(state.get(task, {}).get("status") == "ok" and "results/" + name in state[task]["outputs"]
               for task, name in INPUTS.items())


def calculate():
    if not ready():
        raise ValueError("Current run has not completed both upstream portfolio series.")
    sys.path.insert(0, str(ROOT))
    from exp_ff_exposure import realized_month
    def read(name):
        return pd.read_csv(RESULTS / name, index_col=0, parse_dates=True)
    legs = read(INPUTS["exp_combo_methods"])
    flagship = read(INPUTS["rerun_riskparity_baseline"])
    returns = realized_month(pd.concat([legs[list(ASSETS)], flagship["风险平价iv"]], axis=1)).replace(
        [np.inf, -np.inf], np.nan)
    oap_path = ROOT / "DAta.updated" / "OpenAssetPricing" / "PredictorLSretWide.parquet"
    oap = pd.read_parquet(oap_path)
    oap.index = pd.to_datetime(oap.pop("date")).dt.to_period("M")
    oap = oap.replace([np.inf, -np.inf], np.nan)
    assert oap.index.is_unique and oap.columns.is_unique and oap.index.is_monotonic_increasing
    rows = []
    for label, (a, b) in WINDOWS.items():
        sl = returns.loc[a:b]
        for asset in returns.columns:
            local = sl[asset].dropna()
            for fac in oap.columns:
                pair = pd.concat([local.rename("local"), oap[fac].rename("oap")], axis=1, join="inner").dropna()
                n = len(pair)
                r = pair.local.corr(pair.oap) if n > 1 and pair.nunique().min() > 1 else np.nan
                rows.append(dict(窗口=label, 组合或策略腿=asset, 外部因子=fac, Pearson相关=r,
                                 重叠月数=n, 首个实现月=str(pair.index.min()) if n else "",
                                 最后实现月=str(pair.index.max()) if n else "",
                                 全期至少120月=(n >= 120) if label == "全期" else None))
    corr = pd.DataFrame(rows)
    assert len(corr) == len(returns.columns) * len(oap.columns) * len(WINDOWS)
    corr.to_csv(HERE/"oap_correlations_all.csv", index=False, encoding="utf-8-sig")
    with (HERE/"oap_correlations_method.md").open("w", encoding="utf-8") as out:
        out.write("# OAP 与 AlphaLab 组合月收益相关\n\n按收益实现月配对，使用供应方原始 LS 方向和各组合实际扣费收益。每一行单独删去任一侧缺失的月份，列出 Pearson 相关、重叠月数和实际起止月份。全期按各组合可用历史计算；2010–2020 和 2021 年以后为自然年月切片。120 个月覆盖标记只用于全期，短窗口保留观察。\n\n")
        out.write("小盘隔夜腿使用单腿开盘到开盘收益，末次退出可能在下月首个开盘。与 OAP 自然月收益按月匹配时存在这段隔夜差。实际逆波动旗舰使用统一账本已发布收益，跨月隔夜损益记入实际实现月份。五腿全期窗口长短各异，旗舰窗口从滚动权重热身结束后开始。\n\n")
        for src in [oap_path, *(RESULTS/f for f in INPUTS.values())]:
            out.write(f"- {src.name}，SHA-256 `{sha256(src.read_bytes()).hexdigest()}`\n")
    rank = corr[corr["窗口"].eq("全期") & corr["重叠月数"].ge(120)].copy()
    rank["abs_r"] = rank["Pearson相关"].abs()
    print(rank.sort_values("abs_r",ascending=False).groupby("组合或策略腿",sort=False).head(2)
              [["组合或策略腿","外部因子","Pearson相关","重叠月数","首个实现月","最后实现月"]].to_string(index=False))
    print("rows",len(corr),"factors",oap.shape[1])


if __name__ == "__main__":
    if "--wait" in sys.argv:
        while not ready():
            time.sleep(30)
    calculate()
