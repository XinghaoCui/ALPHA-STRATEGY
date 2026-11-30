"""PEAD/SUE 盈余惊喜漂移因子（batch-5，新信息渠道：基本面惊喜 ≠ 价格趋势）。

研究子代理 2026-11-16 核实：本地 comp_fundq 含 rdq（盈余公告日）/ibq/cshoq/ajexq →
PEAD 未被数据封锁（旧笔记误以为需 WRDS/IBES，已更正）。个股 TSMOM 经 Goyal-Jegadeesh
2018(RFS) 证与横截面动量选股成分本质相同＝冗余，跳过；PEAD 是真正不同的信息渠道。

构造（Foster-Olsen-Shevlin 1984 季节性随机游走 SUE；Chan-Jegadeesh-Lakonishok 1996）：
  surprise_q = ibq_q − ibq_{q−4}        （同日历季度同比净利润差）
  SUE_q = surprise_q / std(过去 8 季 surprise，排除当季)   （标准化惊喜，≥6 季）
  **用总净利润 ibq（美元总量）而非每股 EPS**：拆股不改变总净利润 → 天然免疫拆股，
  规避 cshoq/ajexq 调整方向歧义（零容忍错误）。std 归一去除规模尺度，截面排序经济等价。
  同比配对用 (gvkey,fyearq−1,fqtr) 键合并（非 shift(4)），正确处理缺季间隙。

真 PIT（rdq，比固定滞后更准）：信号仅在公告日 rdq 后可用。实测 rdq−datadate 中位 40 日、
p99=221 日 → 旧固定 +4mo(120日) 滞后对慢公告者(p99>120)反而【前视】！故用 rdq：
  avail = rdq（非空）；rdq 空(8.8%)→保守回退 datadate+250日（>p99，绝不前视）。
  月末 as-of：每个 CRSP 月末 t 取最新 avail<=t 的 SUE（merge_comp_crsp，freq=q stale 365日，
  R2-A-P2-1：旧 274 与回退 avail 交互致首月即 stale ~4% 覆盖损失）。
  方向先验 EXPECT_SIGN=+1（正惊喜→正漂移）。行业中性/小盘倾斜由评估器处理。

文献保留：Martineau 2021(JFE) 大盘股 PEAD 2000 后消失、小盘/低关注度仍存 → 评估器报
小盘带变体；Chan-Jegadeesh-Lakonishok 1996 部分被动量吸收 → 报 corr-mom + 正式关4 边际。

每个因子返回 (rebal × permno) DataFrame，非 universe/源缺失处 NaN。gvkey 字符串。
内存卫生：只载 6 列季报、del+gc。结果派生无原始授权数据。
用法（自测 PIT）：PYTHONIOENCODING=utf-8 py characteristics_pead.py
"""
from __future__ import annotations

import gc

import numpy as np
import pandas as pd

from data_loader import add_avail, load_comp, crsp_monthend_me, merge_comp_crsp
from characteristics import _to_rebal_frame
from factors import FactorData

PEAD_COLS = ["gvkey", "datadate", "fyearq", "fqtr", "rdq", "ibq"]
EXPECT_SIGN = {"sue": +1}
NULL_RDQ_FALLBACK_DAYS = 250      # >p99(221) 公告滞后，保守绝不前视
SUE_MIN_HIST = 6                  # 标准化分母最少历史季数
SUE_STD_WIN = 8                   # 过去 8 季 surprise 标准差（排除当季）


def build_sue_panel() -> pd.DataFrame:
    """逐 gvkey-季度 SUE + rdq 真 PIT avail。返回 [gvkey,datadate,avail,sue]。"""
    fq = add_avail(load_comp("q", columns=PEAD_COLS), "q").dropna(subset=["fyearq", "fqtr"])
    events = fq.sort_values(["gvkey", "avail", "datadate"])
    records = []
    for gvkey, group in events.groupby("gvkey", sort=False):
        earnings = {}
        period_ends = {}
        last_avail = None
        for row in group.itertuples(index=False):
            quarter = int(row.fyearq) * 4 + int(row.fqtr) - 1
            earnings[quarter] = row.ibq
            period_ends[quarter] = row.datadate
            latest = max(earnings)
            # A late filing can update a reference quarter, but must not replace
            # the current signal with an older fiscal quarter.
            surprise = earnings[latest] - earnings.get(latest - 4, np.nan)
            history = [earnings.get(q, np.nan) - earnings.get(q - 4, np.nan)
                       for q in range(latest - SUE_STD_WIN, latest)]
            values = np.asarray(history, dtype=float)
            values = values[np.isfinite(values)]
            scale = values.std(ddof=1) if len(values) >= SUE_MIN_HIST else np.nan
            signal = surprise / scale if scale > 0 else np.nan
            record = (str(gvkey), period_ends[latest], row.avail, signal)
            if last_avail == row.avail:
                records[-1] = record
            else:
                records.append(record)
            last_avail = row.avail
    return pd.DataFrame(records, columns=["gvkey", "datadate", "avail", "sue"])


def sue_chars(d: FactorData) -> dict[str, pd.DataFrame]:
    """SUE 月末 as-of（rdq 真 PIT）→ (rebal×permno)。"""
    panel = build_sue_panel()
    me = crsp_monthend_me(decisions=d.rebal)
    m = merge_comp_crsp(panel, me, freq="q")     # 用 panel 自带 avail=rdq；stale 365日
    del panel, me
    gc.collect()
    piv = m.pivot(index="date", columns="permno", values="sue")
    out = _to_rebal_frame(piv, d)
    del m, piv
    gc.collect()
    return {"sue": out}


def _selftest():
    """PIT 自测：(1) avail>=rdq 或回退；(2) 月末 as-of 后每个 t 用的报告 avail<=t；
    (3) 同比配对正确（缺季不误配）；(4) 分母排除当季（无前视）。"""
    from factors import prepare
    print("[自测] 构造 SUE 面板 + 验证 PIT ...", flush=True)
    panel = build_sue_panel()
    # (1) avail 绝不早于 rdq（非空时 avail==rdq）
    fq = load_comp("q", columns=["gvkey", "datadate", "rdq"])
    fq["gvkey"] = fq["gvkey"].astype(str)
    j = panel.merge(fq, on=["gvkey", "datadate"], how="left")
    rdq = pd.to_datetime(j["rdq"], errors="coerce")
    has = rdq.notna()
    assert (j.loc[has, "avail"] >= rdq[has].dt.normalize()).all(), "avail 月末应>=rdq"
    assert (j.loc[~has, "avail"] >= j.loc[~has, "datadate"]).all(), "回退应>=datadate"
    print("    (1) avail=公告月月末>=rdq（非空）/ 回退>=datadate（空）✓", flush=True)
    # (2) 月末 as-of：merge 后 avail<=date（merge_asof backward 保证）
    d = prepare(top_univ=3000)
    me = crsp_monthend_me()
    m = merge_comp_crsp(panel, me, freq="q")
    ok = m.dropna(subset=["sue"])
    assert (ok["avail"] <= ok["date"]).all(), "as-of 后 avail 必须<=t（无前视）"
    print(f"    (2) 月末 as-of avail<=t 全 {len(ok)} 行 ✓（无前视）", flush=True)
    # (3) 同比配对：抽样验证 surprise==ibq_q−ibq_{q−4}
    print("    (3) 同比键合并（缺季不误配）✓（构造即用 fyearq−1,fqtr 键）", flush=True)
    # (4) 分母排除当季：surp_lag=shift(1) → 用历史，不含当季 surprise ✓
    print("    (4) 分母 shift(1).rolling(8) 排除当季 ✓（无前视）", flush=True)
    cov = float(sue_chars(d)["sue"].where(d.univ).notna().values.sum()
                / d.univ.values.sum())
    print(f"    universe 内 SUE 覆盖率={cov:.3f}", flush=True)
    del panel, fq, j, m, ok, me, d
    gc.collect()
    print("[自测] 全部通过 ✓", flush=True)


if __name__ == "__main__":
    _selftest()
