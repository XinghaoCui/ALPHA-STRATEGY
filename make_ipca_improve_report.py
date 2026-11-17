"""汇总 IPCA P0–P3 实验结果，生成中文 Markdown 与对比图。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

R = Path(__file__).resolve().parent / "results"
LABELS = ["long2015", "recent15y", "recent10y"]
COLS = ["total_r2", "pred_r2", "total_cs_r2", "pred_cs_r2", "ic", "net_sharpe", "net_mdd", "turnover", "n_iter", "train_status"]


def load(label):
    m = pd.read_csv(R / f"ipca_improve_metrics_{label}.csv")
    if "train_status" not in m:
        m["train_status"] = "未记录"
    if "iteration_cap" not in m:
        m["iteration_cap"] = False
    s = pd.read_csv(R / f"ipca_improve_selected_{label}.csv")
    d = pd.read_csv(R / f"ipca_improve_dsr_{label}.csv")
    st = pd.read_csv(R / f"ipca_improve_stability_{label}.csv")
    return m, s, d, st


def tbl(df, cols=COLS):
    if df.empty:
        return "（无）\n"
    x = df.copy()
    for c in x.columns:
        if c in {"total_r2", "pred_r2", "total_cs_r2", "pred_cs_r2", "net_mdd",
                 "test_pred_r2", "test_total_r2", "test_net_mdd"}:
            x[c] = x[c].map(lambda v: "" if pd.isna(v) else f"{v:.2%}")
        elif c == "ic":
            x[c] = x[c].map(lambda v: "" if pd.isna(v) else f"{v:.4f}")
        elif c in {"net_sharpe", "turnover", "test_ic", "test_net_sharpe"}:
            x[c] = x[c].map(lambda v: "" if pd.isna(v) else f"{v:.3f}")
    return x.to_markdown(index=False) + "\n"


def main():
    lines = ["# IPCA 改进实验（P0–P3）\n",
             "实验协议：22 个预登记变体；只用训练窗拟合、验证窗选参、测试窗评价。total R²使用测试月因子实现，predictive R²使用训练窗风险价格。净组合按逐名 FIM 成本。所有变体计入 DSR。\n",
             "收敛纪律：`train_status=达到迭代上限` 的结果只作未收敛诊断，不作采纳；固定 epoch 的 BetaNet 仅表示完成预定训练轮数，不声称达到全局最优。\n"]
    all_selected, all_dsr = [], []
    for label in LABELS:
        path = R / f"ipca_improve_metrics_{label}.csv"
        if not path.exists():
            continue
        m, s, d, st = load(label)
        test = m[m["window"] == "test"].set_index("variant")
        lines.append(f"## {label}\n")
        show = [v for v in ["P0_legacy", "P0_complete_K4", "P0_complete_alpha_K4",
                            "P0_missing_alpha0_K4", "P0_missing_alpha1_K4", "P0_fullrank"] if v in test.index]
        lines.append("### P0：旧口径、论文口径、alpha 与缺失机制\n")
        lines.append(tbl(test.loc[show].reset_index()[["variant"] + COLS]))
        if "P0_legacy" in test.index and "P0_complete_K4" in test.index:
            dt = test.loc["P0_complete_K4", "total_r2"] - test.loc["P0_legacy", "total_r2"]
            dp = test.loc["P0_complete_K4", "pred_r2"] - test.loc["P0_legacy", "pred_r2"]
            lines.append(f"论文工具变量相对旧口径：total R²变化 {dt:+.2%}，predictive R²变化 {dp:+.2%}。\n")
        lines.append("### 事前选择及测试表现\n")
        lines.append(tbl(s, ["stage", "variant", "reason", "test_pred_r2", "test_total_r2",
                             "test_ic", "test_net_sharpe", "test_net_mdd"]))
        lines.append("### P2 子空间稳定性\n")
        lines.append(tbl(st, ["K", "stability"]))
        if not d.empty:
            lines.append("### DSR（多重检验折扣）\n")
            lines.append(tbl(d, ["stage", "variant", "N试验", "月夏普", "年化夏普", "DSR_p"]))
        if (s["stage"] == "P2_stableK").sum() == 0:
            lines.append("**P2_stableK：本窗口没有同时满足子空间稳定性与收敛要求的候选。**\n")
        all_selected.append(s.assign(split=label))
        if not d.empty:
            all_dsr.append(d)

    if all_selected:
        sel = pd.concat(all_selected, ignore_index=True)
        lines.append("## 跨窗口判定\n")
        for stage in ["P1_tau", "P2_stableK", "P3_nonlinear", "overall"]:
            sub = sel[sel["stage"] == stage]
            if not sub.empty:
                lines.append(f"- **{stage}**：" + "；".join(
                    f"{r.split}:{r.variant}（pred {r.test_pred_r2:.2%}，净 {r.test_net_sharpe:.3f}）"
                    for r in sub.itertuples()) + "。")
        positive = sel.groupby("stage")["test_pred_r2"].agg(["min", "max", "mean"])
        lines.append("\n" + tbl(positive.reset_index(), ["stage", "min", "max", "mean"]))
        best = sel[sel["stage"] == "overall"]
        if not best.empty:
            win_rate = float((best["test_pred_r2"] > 0).mean())
            lines.append(f"\n总体最优规则在 {win_rate:.0%} 窗口 predictive R² 为正。"
                         "若该比例低或 DSR 不显著，则不支持把 IPCA 用作预期收益引擎；"
                         "total R²与协方差用途须另行保留。")

    out = R / "ipca_improve_report.md"
    out.write_text("\n".join(lines), encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    frames = []
    for label in LABELS:
        path = R / f"ipca_improve_metrics_{label}.csv"
        if path.exists():
            m = pd.read_csv(path)
            t = m[m["window"] == "test"].copy()
            t["split"] = label
            frames.append(t)
    if frames:
        df = pd.concat(frames)
        focus = ["P0_complete_K4", "P1_dynamic_tau0", "P1_tau1", "P2_missing_huber_K4",
                 "P2_paper_huber_K4", "P3_spline", "P3_betanet"]
        df = df[df["variant"].isin(focus)]
        for variant, sub in df.groupby("variant"):
            axes[0].plot(sub["split"], sub["pred_r2"], "o-", label=variant)
        axes[0].axhline(0, color="black", lw=0.8)
        axes[0].set_title("测试 predictive R²（论文口径）")
        axes[0].legend(fontsize=7)
        for variant, sub in df.groupby("variant"):
            axes[1].plot(sub["split"], sub["net_sharpe"], "o-", label=variant)
        axes[1].set_title("测试 FIM 净夏普")
        axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(R / "ipca_improve_summary.png", dpi=120)
    plt.close(fig)
    print(f"已生成 {out} 与 ipca_improve_summary.png")


if __name__ == "__main__":
    main()
