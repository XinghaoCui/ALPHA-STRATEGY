"""事后补充（非事先指定）：把 (a) 拆成 对冲 与 缩放 两步，看各自贡献；并查实际波动是否达到 12% 目标。
只读 out/series_full.csv，不重新构造任何序列。"""
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
S = pd.read_csv(HERE / "out/series_full.csv", index_col=0, parse_dates=True)
S.index = S.index.to_period("M") + 1        # 持有月
bh, b, mk, lev, sig = S["two_gross_unhedged"], S["two_beta"], S["mkt_fwd"], S["two_lev"], S["two_sigma"]
X = pd.DataFrame({"(c) 毛多空": bh, "只缩放 bh×lev": bh * lev, "只对冲 bh−β·mk": bh - b * mk,
                  "对冲+缩放 (a')": (bh - b * mk) * lev, "β": b, "杠杆": lev, "事前σ估计": sig, "市场超额": mk}).dropna()
SEGS = [("1963–1979", 1963, 1979), ("1980–1999", 1980, 1999), ("1963–1999", 1963, 1999),
        ("2000–2009", 2000, 2009), ("2010–2025", 2010, 2025), ("2000–2025", 2000, 2025)]
rows = []
for lab, y0, y1 in SEGS:
    x = X[(X.index.year >= y0) & (X.index.year <= y1)]
    r = {"时段": lab}
    for c in ["(c) 毛多空", "只缩放 bh×lev", "只对冲 bh−β·mk", "对冲+缩放 (a')"]:
        r[c + " 夏普"] = x[c].mean() / x[c].std() * np.sqrt(12)
        r[c + " 实际年化波动%"] = x[c].std() * np.sqrt(12) * 100
    r["平均β"] = x["β"].mean(); r["平均杠杆"] = x["杠杆"].mean(); r["杠杆=1.5 月份占比"] = (x["杠杆"] >= 1.5 - 1e-9).mean()
    r["平均事前σ%"] = x["事前σ估计"].mean() * 100
    rows.append(r)
T = pd.DataFrame(rows)
(HERE / "tables").mkdir(exist_ok=True)
T.to_csv(HERE / "tables/overlay_decomposition.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print(T.round(3).T.to_string())
months = ["1967-01", "1970-09", "1974-10", "1975-01", "1982-08", "1987-10", "2000-03", "2001-01", "2009-04"]
M = (X.loc[[pd.Period(m, "M") for m in months]] * pd.Series({c: 100 for c in X.columns}).where(
    ~pd.Index(X.columns).isin(["β", "杠杆"]), 1)).round(2)
M.index = M.index.astype(str)
M.to_csv(HERE / "tables/overlay_crash_months.csv")
print(M.to_string())
