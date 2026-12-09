"""事后构造核对（不参与判定）：我们的 5 个信号毛多空收益与 OAP 同名信号多空收益的相关系数。
我们的 index 是建仓月 t（收益 t→t+1），OAP 的日期是收益所在月，所以把我们的月份 +1 对齐。"""
import hashlib
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent
OAP = "/path/to/quant_lab/class/AlphaLabWS_extract/AlphaLabWS/Data/OpenAssetPricing/PredictorLSretWide.parquet"
ph = hashlib.sha256((HERE / "PROTOCOL.md").read_bytes()).hexdigest()
m = pd.read_csv(HERE / "monthly_returns.csv", index_col=0, parse_dates=True)
o = pd.read_parquet(OAP)
if "date" in o.columns:
    o = o.set_index("date")
o.index = pd.to_datetime(o.index).to_period("M")
rows = []
for k in ["VolumeTrend", "VolMkt", "ExchSwitch", "AnnouncementReturn", "IntanBM"]:
    ours = m[f"{k}_gross"].dropna()
    ours.index = ours.index.to_period("M") + 1
    j = pd.concat([ours.rename("ours"), o[k].rename("oap")], axis=1).dropna()
    j10 = j.loc["2010-02":]
    rows.append(dict(信号=k, 共同月数=len(j), 相关_全部=j.ours.corr(j.oap), 共同月数_2010后=len(j10),
                     相关_2010后=j10.ours.corr(j10.oap), OAP年化_2010后=j10.oap.mean() * 12 / 100 if j10.oap.abs().mean() > 0.5 else j10.oap.mean() * 12,
                     我们毛年化_2010后=j10.ours.mean() * 12, protocol_sha256=ph))
out = pd.DataFrame(rows)
out.to_csv(HERE / "posthoc_oap_check.csv", index=False, encoding="utf-8-sig")
print(o.index.min(), o.index.max()); print(o[["IntanBM"]].describe().T)
print(out.drop(columns="protocol_sha256").round(3).to_string(index=False))
