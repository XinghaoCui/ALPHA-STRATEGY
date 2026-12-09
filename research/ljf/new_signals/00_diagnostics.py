"""开跑前的数据可行性检查（不碰任何未来收益）。
输出：diag_coverage.txt。只统计覆盖面、事件个数、拆股调整方向，用于把协议里的构造细节定下来。"""
import sys
sys.path.insert(0, "/path/to/quant_lab/class/work_legacy")
import numpy as np, pandas as pd
from data_loader import load_crsp, load_comp
from factors import prepare

out = []
def p(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); out.append(s)

d = prepare(None, None, top_univ=3000)
p("rebal:", d.rebal[0].date(), "..", d.rebal[-1].date(), len(d.rebal))
p("universe size per month (min/median/max):", d.univ.sum(1).min(), d.univ.sum(1).median(), d.univ.sum(1).max())

# ExchSwitch 事件个数：在 universe 内、过去 12 个月有升级转板的股票数
df = load_crsp(columns=["permno", "date", "exchcd"])
df = df.sort_values(["permno", "date"])
df["prev"] = df.groupby("permno")["exchcd"].shift()
up = df[df.prev.notna() & (((df.prev == 2) | (df.prev == 3)) & (df.exchcd == 1) | ((df.prev == 3) & (df.exchcd == 2)))]
p("upgrade events total:", len(up), " by type:", up.groupby(["prev", "exchcd"]).size().to_dict())
# 事件前后日期间隔（检查是否跨越数据缺口）
df["prevdate"] = df.groupby("permno")["date"].shift()
upg = df.loc[up.index]
gap = (upg["date"] - upg["prevdate"]).dt.days
p("gap days between last old-exch row and first new-exch row: median", gap.median(), " >10 days:", int((gap > 10).sum()))
cnt = []
for t in d.rebal:
    ev = up[(up.date <= t) & (up.date > t - pd.DateOffset(months=12))].permno.unique()
    cols = d.univ.columns
    u = d.univ.loc[t]
    cnt.append(int(u.reindex(ev).fillna(False).sum()))
cnt = pd.Series(cnt, index=d.rebal)
p("flagged-in-universe count per month (2001+): min/median/max", cnt.loc["2001":].min(), cnt.loc["2001":].median(), cnt.loc["2001":].max())
p("months (2001+) with <5 flagged:", int((cnt.loc["2001":] < 5).sum()), " <10:", int((cnt.loc["2001":] < 10).sum()), " of", len(cnt.loc["2001":]))
p("by year median:", cnt.loc["2001":].groupby(cnt.loc["2001":].index.year).median().to_dict())
del df

# cfacshr 方向：找一只已知拆股（AAPL 2020-08-31 4:1）
a = load_crsp(columns=["permno", "date", "ticker", "vol", "cfacshr", "shrout"], tickers=["AAPL"], start="2020-08-20", end="2020-09-10")
p(a.to_string())

# rdq 覆盖与公告滞后
q = load_comp("q", columns=["gvkey", "datadate", "rdq"])
p("fundq rows", len(q), " rdq missing frac", round(q.rdq.isna().mean(), 4))
lag = (pd.to_datetime(q.rdq) - q.datadate).dt.days
p("rdq-datadate days quantiles", lag.quantile([.01, .5, .9, .99]).to_dict())

# IntanBM vs IntanEP 的可用性（不看收益）：取对数要求 ceq>0 或 ib>0
f = load_comp("a", columns=["gvkey", "datadate", "ceq", "ib"])
f = f[f.datadate >= "2000-01-01"]
p("funda rows", len(f), " ceq>0 frac", round((f.ceq > 0).mean(), 3), " ib>0 frac", round((f.ib > 0).mean(), 3))
open("/path/to/quant_lab/class/analysis/new_signals/diag_coverage.txt", "w").write("\n".join(out) + "\n")
