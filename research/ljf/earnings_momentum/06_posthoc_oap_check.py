"""事后（不参与判定）：本文 CAR3、SUE 单独的毛多空收益与 OAP 同类信号多空收益对照。
OAP：AnnouncementReturn（Chan-Jegadeesh-Lakonishok，公告期收益）与 EarningsSurprise（SUE 类）。
本文 index 为建仓月 t（收益 t→t+1），OAP 日期为收益所在月，故本文月份 +1 对齐。OAP 收益单位为 %。
"""
from pathlib import Path
import hashlib
import pandas as pd

HERE = Path(__file__).resolve().parent
OAP = "/path/to/quant_lab/class/AlphaLabWS_extract/AlphaLabWS/Data/OpenAssetPricing/PredictorLSretWide.parquet"
ph = hashlib.sha256((HERE / "PROTOCOL.md").read_bytes()).hexdigest()
o = pd.read_parquet(OAP)
if "date" in o.columns:
    o = o.set_index("date")
o.index = pd.to_datetime(o.index).to_period("M")
rows = []
for f, lo, hi in [("oos_monthly_series.csv", "1973-01", "1999-12"), ("monthly_series.csv", "2001-02", "2025-12")]:
    m = pd.read_csv(HERE / f, index_col=0, parse_dates=True)
    for ours, theirs in [("x_car3", "AnnouncementReturn"), ("x_sue", "EarningsSurprise"), ("a", "AnnouncementReturn"),
                         ("a", "EarningsSurprise"), ("p", "Mom12m")]:
        s = m[f"{ours}__gross_ls"].dropna()
        s.index = s.index.to_period("M") + 1
        j = pd.concat([s.rename("ours"), o[theirs].rename("oap")], axis=1).dropna().loc[lo:hi]
        rows.append(dict(时段=f"{j.index.min()}..{j.index.max()}", 本文=ours, OAP=theirs, 月数=len(j),
                         相关=j["ours"].corr(j["oap"]), 本文年化pct=j["ours"].mean() * 1200, OAP年化pct=j["oap"].mean() * 12,
                         本文夏普=j["ours"].mean() / j["ours"].std() * 12 ** 0.5, OAP夏普=j["oap"].mean() / j["oap"].std() * 12 ** 0.5))
out = pd.DataFrame(rows); out["protocol_sha256"] = ph
out.to_csv(HERE / "posthoc_oap_check.csv", index=False)
pd.set_option("display.width", 220)
print(out.drop(columns="protocol_sha256").round(3).to_string(index=False))
