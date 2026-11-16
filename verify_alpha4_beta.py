"""轻量核验（只读 FF，不重载 CRSP）：batch-4 正式关4 的大 Δ 是否来自对冲/beta 渠道？
假设：低波动族未缩放 LS 结构性做空市场（long 低 beta / short 高 beta），
对冲=减去 beta×mk → 对负 beta 组合等于做多市场，收割股权溢价；
故 Δ 在 +对冲 overlay 才暴涨，而非选股 alpha。用真实数据验证。

batch-4 改进（修 batch-3 脆性）：复合名单 comps 从 stats CSV 的「复合」列派生
（stats["复合"].unique()），绝不硬编码 → 保证显著性正交/跳跃度等低波族复合若在场
必被核验，不会被静默跳过。低波族（salience_orth/jumpiness）单因子复合额外打标判读。

注：series 的「_未缩放」列是未缩放【净】LS（已扣 15bp 成本，见 portfolio_gate4_alpha4
series_store=net），非毛收益；beta 回归用此列＝组合真实市场 beta（成本为近常数小额
拖累，不改 beta 符号/量级）。结论（对冲渠道占比）由 stats 的 Δ 差分得到，与此标签无关。

协方差渠道教训第 4 次复现核验（IPCA / 多因子合成 / batch-3 / batch-4）：大 Δ 先问
「是选股 alpha 还是 beta/对冲渠道」，再问「与既有腿是否冗余」。
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from pathlib import Path
from data_loader import load_ff
from characteristics_alpha4 import LOW_VOL_FAMILY
from factor_alpha4 import ZH_A4

R = Path("results")
stats_path = R / "portfolio_gate4_alpha4_stats_u3000.csv"
series_path = R / "portfolio_gate4_alpha4_series_u3000.csv"
if not stats_path.exists() or not series_path.exists():
    raise SystemExit("缺 portfolio_gate4_alpha4_{stats,series}_u3000.csv，请先跑 portfolio_gate4_alpha4.py")

ser = pd.read_csv(series_path, parse_dates=["date"]).set_index("date")
st = pd.read_csv(stats_path)

# 月频复利 mktrf，对齐 series 的月末日期
ff = load_ff().set_index("date").sort_index()
mk_daily = ff["mktrf"].astype(float)
dates = ser.index
mk_month = []
prev = None
for t in dates:
    lo = (prev if prev is not None else dates[0] - pd.offsets.MonthBegin(1))
    seg = mk_daily.loc[(mk_daily.index > lo) & (mk_daily.index <= t)]
    mk_month.append(np.prod(1.0 + seg.values) - 1.0 if len(seg) else np.nan)
    prev = t
mk_month = pd.Series(mk_month, index=dates)
mk_align = mk_month.shift(-1)   # 与 hedge_series 同口径：组合[t] 持有期 [t,t+1] 的市场

# 复合名单从 stats 派生（修 batch-3 硬编码脆性）→ 在场复合一个不漏
comps = list(st["复合"].unique())
lowvol_labels = {ZH_A4[nm] for nm in LOW_VOL_FAMILY if nm in ZH_A4}

rows = []
for c in comps:
    unscaled = ser[f"{c}_未缩放"]          # 未缩放净 LS（含成本），非毛收益
    tv = ser[f"{c}_+目标波动"]
    hd = ser[f"{c}_+目标波动+对冲"]
    m = unscaled.notna() & mk_align.notna()
    x = mk_align[m].values
    y = unscaled[m].values
    X = np.column_stack([np.ones(len(x)), x])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    beta = b[1]
    resid = y - X @ b
    r2 = 1.0 - resid.var() / y.var()
    # 对冲贡献 = 对冲后 − 仅目标波动（= −beta_roll×mk 的实现）
    hedge_pnl = (hd - tv).dropna()
    is_lowvol = any(lab in c for lab in lowvol_labels)
    rows.append({
        "复合": c,
        "低波族": "是" if is_lowvol else "",
        "未缩放LS_beta": round(beta, 3),
        "未缩放LS_R2": round(r2, 3),
        "未缩放LS_ann": round(unscaled.mean() * 12, 4),
        "对冲贡献_ann": round(hedge_pnl.mean() * 12, 4),
        "对冲贡献_corr_mk": round(hedge_pnl.corr(mk_align.reindex(hedge_pnl.index)), 3),
    })

df = pd.DataFrame(rows).set_index("复合")

# Δ 分解：大 Δ 中有多少来自对冲交互（beta 渠道），多少来自信号本身
tv = st[st["overlay"] == "+目标波动"].set_index("复合")["Δ净夏普"]
hd = st[st["overlay"] == "+目标波动+对冲"].set_index("复合")["Δ净夏普"]
df["Δ_仅目标波动"] = tv.reindex(df.index).round(3)
df["Δ_加对冲"] = hd.reindex(df.index).round(3)
with np.errstate(divide="ignore", invalid="ignore"):
    share = (df["Δ_加对冲"] - df["Δ_仅目标波动"]) / df["Δ_加对冲"]
df["对冲渠道占比"] = share.where(df["Δ_加对冲"] > 0).round(3)

pd.set_option("display.width", 240, "display.unicode.east_asian_width", True)
print("===== batch-4 正式关4：beta 渠道核验（未缩放净 LS 对市场回归 + 对冲贡献分解）=====")
print(df.to_string())

lowvol_present = [c for c in comps if any(lab in c for lab in lowvol_labels)]
print("\n判读：")
print("· 未缩放LS_beta 越负 = 组合越结构性做空市场；对冲(−beta×mk)对负beta组合=做多市场。")
print("· batch-3 基准：低波动族 未缩放LS_beta≈−0.7~−1.0、对冲贡献_ann≈+5.2~7.0%、")
print("  corr_mk≈0.71~0.74、对冲渠道占比 71~90% → Δ 主要来自市场beta渠道，非选股alpha。")
print("· 对照：纯动量 未缩放LS_beta≈−0.587（核心本身已净做空beta，对冲贡献≈+3.7%）。")
if lowvol_present:
    print(f"· batch-4 低波族复合在场：{lowvol_present} → 逐一对照上述基准判读 beta 渠道。")
    for c in lowvol_present:
        b = df.loc[c, "未缩放LS_beta"]
        sh = df.loc[c, "对冲渠道占比"]
        verdict = ("beta渠道主导(证伪为选股alpha)" if (b < -0.5 and pd.notna(sh) and sh > 0.6)
                   else "需结合Δ与冗余相关综合判")
        print(f"    {c}: beta={b:+.3f}, 对冲渠道占比={sh} → {verdict}")
else:
    print("· batch-4 低波族（显著性正交/跳跃度）未进复合（未过粗筛★）→ 无低波族 beta 证伪对象；")
    print("  仍核验所有在场复合的对冲渠道占比，防任何大Δ被误读为选股alpha。")
print("· 协方差渠道教训第4次复现（IPCA/合成/batch-3/batch-4）：大Δ先拆 beta 渠道，再查冗余相关。")
print("· 冗余相关簇请核 portfolio_gate4_alpha4_corr_u3000.csv（成分月LS两两corr）。")
df.to_csv(R / "alpha4_beta_verify.csv", encoding="utf-8-sig")
print("\n已存 results/alpha4_beta_verify.csv")