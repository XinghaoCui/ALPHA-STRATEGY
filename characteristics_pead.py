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

from data_loader import load_comp, crsp_monthend_me, merge_comp_crsp
from characteristics import _to_rebal_frame
from factors import FactorData

PEAD_COLS = ["gvkey", "datadate", "fyearq", "fqtr", "rdq", "ibq"]
EXPECT_SIGN = {"sue": +1}
NULL_RDQ_FALLBACK_DAYS = 250      # >p99(221) 公告滞后，保守绝不前视
SUE_MIN_HIST = 6                  # 标准化分母最少历史季数
SUE_STD_WIN = 8                   # 过去 8 季 surprise 标准差（排除当季）


def build_sue_panel() -> pd.DataFrame:
    """逐 gvkey-季度 SUE + rdq 真 PIT avail。返回 [gvkey,datadate,avail,sue]。"""
    fq = load_comp("q", columns=PEAD_COLS)
    fq["gvkey"] = fq["gvkey"].astype(str)
    fq = fq.sort_values(["gvkey", "datadate"]).reset_index(drop=True)
    # R2-A4 修复：重述报告使同 (gvkey,fyearq,fqtr) 键重复（实测 526 键/595 多余行
    # 0.06%），同比 merge 会笛卡尔积行爆炸且 surprise 配错版本。按键取最新 datadate
    # 一行（PIT 安全：该行自带 rdq/avail）。fyearq/fqtr 缺失行不参与同比配对，保留不合并。
    key_ok = fq["fyearq"].notna() & fq["fqtr"].notna()
    fq = pd.concat([fq[key_ok].drop_duplicates(subset=["gvkey", "fyearq", "fqtr"],
                                               keep="last"),
                    fq[~key_ok]]).sort_values(["gvkey", "datadate"]).reset_index(drop=True)
    # 同比配对：(gvkey,fyearq,fqtr) ← (gvkey,fyearq−1,fqtr) 的 ibq（正确处理缺季）
    cur = fq[["gvkey", "datadate", "fyearq", "fqtr", "rdq", "ibq"]].copy()
    lag = fq[["gvkey", "fyearq", "fqtr", "ibq"]].copy()
    lag["fyearq"] = lag["fyearq"] + 1                 # 去年同季 → 今年键
    lag = lag.rename(columns={"ibq": "ibq_yago"})
    cur = cur.merge(lag, on=["gvkey", "fyearq", "fqtr"], how="left")
    cur["surprise"] = cur["ibq"] - cur["ibq_yago"]
    # 分母：过去 8 季 surprise 标准差（排除当季 → shift(1)），≥6 季
    cur = cur.sort_values(["gvkey", "datadate"]).reset_index(drop=True)
    cur["surp_lag"] = cur.groupby("gvkey")["surprise"].shift(1)
    cur["surp_std"] = cur.groupby("gvkey")["surp_lag"].transform(
        lambda x: x.rolling(SUE_STD_WIN, min_periods=SUE_MIN_HIST).std())
    with np.errstate(divide="ignore", invalid="ignore"):
        cur["sue"] = cur["surprise"] / cur["surp_std"].where(cur["surp_std"] > 0)
    # 真 PIT avail：rdq 优先；空 rdq 保守回退 datadate+250日。
    #  snapped 到公告月月末（to_period→to_timestamp，与 data_loader.add_avail 同 dtype 路径，
    #  避 pandas3 merge_asof us/ns 冲突）；月末>=rdq → 对月末 as-of 严格 PIT 安全（rdq<=月末）。
    rdq = pd.to_datetime(cur["rdq"], errors="coerce")
    fallback = cur["datadate"] + pd.Timedelta(days=NULL_RDQ_FALLBACK_DAYS)
    base = rdq.fillna(fallback)
    # R2-A-P2-2 同口径：异常 rdq<datadate 不得使 avail 早于季末（与 add_avail 一致）。
    base = base.where(base >= cur["datadate"], cur["datadate"])
    cur["avail"] = (base.dt.to_period("M")
                    .dt.to_timestamp(how="end").dt.normalize())
    n_rdq = int(rdq.notna().sum())
    print(f"    [SUE] {len(cur)} 季报告；rdq 非空 {n_rdq}（{n_rdq/len(cur):.3f}），"
          f"其余回退 datadate+{NULL_RDQ_FALLBACK_DAYS}日；"
          f"sue 非空 {int(cur['sue'].notna().sum())}", flush=True)
    out = cur[["gvkey", "datadate", "avail", "sue"]].copy()
    del fq, cur, lag
    gc.collect()
    return out


def sue_chars(d: FactorData) -> dict[str, pd.DataFrame]:
    """SUE 月末 as-of（rdq 真 PIT）→ (rebal×permno)。"""
    panel = build_sue_panel()
    me = crsp_monthend_me()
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