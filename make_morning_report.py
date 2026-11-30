"""晨间汇报生成器（夜任务收尾，负责人「明天早上看汇报」）。

数字全部动态读 results/*.csv（模式7：禁手抄/硬编码判定词），生成 Markdown 汇报。
含：口径基线 / 全因子×频次表 / 各因子最优频次 / 多配比法对比(IS锚点vs滚动OOS) /
     新腿并入增量 / 近年强势高频清单(晨审) / 一页判断(占位，分析后填)。
用法：py make_morning_report.py
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd
from report_status import report_status, risk_window

R = Path(__file__).resolve().parent / "results"
OUT = R / "晨间汇报_2026-11-24.md"


def rd(name):
    p = R / name
    return pd.read_csv(p) if p.exists() else None


def md_table(df, cols=None, floatfmt="{:.3f}"):
    if df is None or df.empty:
        return "_（缺结果）_\n"
    if cols:
        df = df[[c for c in cols if c in df.columns]]
    head = "| " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "| " + " | ".join("---" for _ in df.columns) + " |"
    rows = []
    for _, r in df.iterrows():
        cells = []
        for c in df.columns:
            v = r[c]
            if isinstance(v, float):
                cells.append(floatfmt.format(v) if pd.notna(v) else "—")
            else:
                cells.append(str(v))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([head, sep] + rows) + "\n"


def main():
    L = []
    L.append("# ALPHA STRATEGY 夜间研究汇报（2026-11-24 晨）\n")
    L.append("> 口径：CRSP 日频数据 · top3000 · 月频调仓为主 · flat10bp 单边成本 · 信号每个调仓日刷新。")
    L.append(report_status(R, ["exp_combo_methods", "merge_allfreq"], ["exp_combo_methods.csv", "exp_allfreq_best.csv"]))
    L.append("> 所有数字动态读 results/ CSV；配对区块自助 CI（block=6mo, B=800）。\n")

    # 1. 全因子×频次
    L.append("## 1. 全因子 × 频次（刷新版，信号逐调仓日重算）\n")
    best = rd("exp_allfreq_best.csv")
    L.append("各因子最优频次（按全样本净夏普排序）：\n")
    L.append(md_table(best, ["因子", "最优频次", "全样本", "近年", "弱段", "全样本_M", "全样本_SM", "全样本_W"]))
    merged = rd("exp_allfreq_refresh_merged.csv")
    if merged is not None:
        L.append(f"\n共 {merged['因子'].nunique()} 因子 × {merged['频率'].nunique()} 频次。"
                 "详见上表。\n")

    # 2. 多配比法
    L.append("## 2. 多种配比方法对比（夜任务3）\n")
    if (R / "riskparity_baseline_stats.csv").is_file():
        risk, _, period = risk_window(R)
        L.append(period + "\n")
        L.append(md_table(risk, ["策略", "窗", "月数", "净夏普", "年化净", "波动", "MDD", "ES5"]))
    L.append("**IS 锚点**（等权/全样本逆波动/网格最优）含前视或选择偏差，仅参照；"
             "**滚动 OOS**（逆波动/ERC风险平价/均值方差/随机森林/回归树AP代理）按历史窗口估计配权。"
             "共同窗＝所有 OOS 方法都有效的月份，公平对比。\n")
    combo = rd("exp_combo_methods.csv")
    if combo is not None and "CI同腿_lo" in combo.columns:
        L.append(md_table(combo, ["方法", "全样本", "近年", "弱段", "共同窗", "CI同腿_lo", "CI同腿_hi", "CI采纳_lo", "CI采纳_hi", "月数"]))
        L.append("\nCI同腿=vs同腿等权（隔离Q/M频率混淆，纯配比效应，采纳判据以此为准）；CI采纳=vs已采纳基线（含频率差总效应）。"
                 "区间按当前输入表逐行解读。\n")
    else:
        L.append(md_table(combo, ["方法", "全样本", "近年", "弱段", "共同窗", "CI_lo", "CI_hi", "月数"]))
    L.append("\n判据：OOS 净夏普>基线 且 CI同腿排除 0 且 弱段不恶化 才可采纳；IS 锚点不参与采纳。\n")

    # 3. 新腿增量
    L.append("## 3. 近年强势/稳健新腿并入基线增量（夜任务1）\n")
    add = rd("exp_combo_addleg.csv")
    if add is not None and "类型" in add.columns:
        L.append(md_table(add, ["新腿", "类型", "全样本2010", "近年", "弱段", "与基线相关", "CI_lo", "CI_hi"]))
    else:
        L.append(md_table(add, ["新腿", "单独全样本", "单独近年", "单独弱段", "与基线相关", "CI_lo", "CI_hi"]))
    L.append("\n+10%/+20% 行＝(1−w)·基线 + w·新腿（组合序列，2010+窗）；CI 为 vs 基线的净夏普差区间。\n")

    # 4. 逐一移除
    L.append("## 4. 逐一移除（网格锚点上量各腿边际）\n")
    loo = rd("exp_combo_loo.csv")
    L.append(md_table(loo, ["移除", "全样本", "Δvs含该腿"]))

    # 5. 近年强势清单（晨审）
    L.append("## 5. 近年强势高频/曾淘汰因子清单（晨审，夜任务4）\n")
    strong = rd("exp_recent_strong.csv")
    L.append("筛选：近年净夏普≥0.6 且 全样本≥0.2（非纯近年噪声）。负责人据此决定是否并入主策略。\n")
    L.append(md_table(strong, ["因子", "频率", "全样本", "近年", "弱段"]))

    # 6. 一页判断（占位）
    L.append("## 6. 一页判断（分析后填写）\n")
    L.append("_待结果齐全后填写：频次规律 / 最优配比法 / 新腿取舍 / 全局-近年平衡 / 下一项最有区分力实验。_\n")

    OUT.write_text("\n".join(L), encoding="utf-8")
    print(f"已生成 {OUT}")


if __name__ == "__main__":
    main()
