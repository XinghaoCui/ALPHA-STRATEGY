"""对照：2010+ 节点组合对'只有根节点(股票池价值加权市场)'的 alpha 均方根，与 sdf_summary 里对 SDF 的数字比较。"""
from pathlib import Path
import numpy as np, pandas as pd
H = Path(__file__).resolve().parent
R = pd.read_parquet(H / "cache/node_ret_d4.parquet"); meta = pd.read_csv(H / "out/node_meta_d4.csv")
G = {"MOM": ["size/bm/mom", "size/mom/rev", "size/gp/mom"], "NOMOM": ["size/bm/gp", "size/gp/ag", "size/bm/rev"],
     "NOMOMREV": ["size/bm/gp", "size/gp/ag"]}
G["ALL"] = G["MOM"] + G["NOMOM"]
rows = []
for d in (3, 4):
    for g, tr in G.items():
        keys = meta[(meta.depth <= d) & meta.triplets.fillna("").apply(lambda s: bool(set(s.split(";")) & set(tr)))].key
        X = R.loc["2010":, keys]; m = X["root"]
        A = np.array([np.polyfit(m, X[k], 1)[1] for k in keys]) * 1200
        rows.append(dict(depth=d, group=g, n=len(keys), rms_alpha_vs_market_2010plus=np.sqrt((A ** 2).mean())))
out = pd.DataFrame(rows).round(3); out.to_csv(H / "out/rms_alpha_vs_market.csv", index=False); print(out)

# 再对照：节点对 (市场 + SDF) 两因子的 alpha 均方根；策略对 (市场 + SDF) 的 alpha（滞后 4）
import statsmodels.api as sm
S = pd.read_csv(H / "out/sdf_returns_d3_scaled.csv", index_col=0, parse_dates=True)
st = pd.read_csv("/path/to/quant_lab/class/work_legacy/results/new_baseline_components.csv", index_col=0, parse_dates=True)
rows = []
for col in S.columns:
    cfg, g, v = col.split("|")
    keys = meta[(meta.depth <= 3) & meta.triplets.fillna("").apply(lambda s: bool(set(s.split(";")) & set(G[g])))].key
    X = R.loc["2010":, keys]
    F = pd.concat([R.loc["2010":, "root"].rename("mkt"), S.loc["2010":, col].rename("sdf")], axis=1)
    Z = sm.add_constant(F.to_numpy())
    A = np.linalg.lstsq(Z, X.to_numpy(), rcond=None)[0][0] * 1200
    row = dict(config=cfg, group=g, version=v, rms_alpha_vs_mkt_plus_sdf=np.sqrt((A ** 2).mean()))
    for ser in ["total_new", "core_net"]:
        df = pd.concat([st[ser].rename("y"), F], axis=1).loc["2010":].dropna()
        f = sm.OLS(df["y"], sm.add_constant(df[["mkt", "sdf"]])).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
        row[f"{ser}_alpha_pct"] = f.params["const"] * 1200; row[f"{ser}_t"] = f.tvalues["const"]; row[f"{ser}_R2"] = f.rsquared
    rows.append(row)
o2 = pd.DataFrame(rows).round(3); o2.to_csv(H / "out/mkt_plus_sdf_check.csv", index=False); print(o2.to_string())
