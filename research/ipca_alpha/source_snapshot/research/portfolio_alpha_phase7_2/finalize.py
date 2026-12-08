"""Verify outputs and publish Phase 7.2 reports."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from run import ROOT, RUNS, load, save, sha, verify


def main(out):
    assert Path.cwd().resolve()==ROOT and out.parent==RUNS
    inv=load(out/"input_manifest.json")["frozen_sha256"]
    verify(inv)
    r=pd.read_csv(out/"monthly_reconciliation.csv")
    n=int(r.B_and_C_factor_month.sum())
    assert len(r)==131 and n==130
    assert r.loc[~r.B_and_C_factor_month,"month"].tolist()==["2025-12"]
    np.testing.assert_allclose(r.excess_total,r.total_net-r.rf,rtol=0,atol=1e-12)
    np.testing.assert_allclose(r[["trading_difference","net_capital_difference"]],0,rtol=0,atol=1e-10)
    spec=load(out/"ipca_model_specification.json")
    assert spec["training_through"]=="2015-01" and spec["common_eval"]==n
    lab=pd.read_parquet(out/"natural_month_label_audit.parquet")
    assert (lab.loc[lab.natural_excess.notna(),"total_return"]>=-1).all()
    counts=lab.status.value_counts().to_dict()
    assert not (lab.status.eq("FULL_SESSION_PATH") & lab.event_date.notna()).any()
    b=pd.read_csv(out/"portfolio_alpha_B.csv")
    c=pd.read_csv(out/"trading_pnl_C_sensitivity.csv")
    alphas=pd.concat([b,c]).query("term=='alpha'").sort_values(["branch","K","lag"])
    assert len(alphas)==12 and (alphas.n==130).all()
    a0=alphas.query("branch=='B_net_capital' and K==5 and lag==4").iloc[0]
    statement=("在 5% 双侧水平显著为正" if a0.estimate>0 and a0.p<.05 else
               "在 5% 双侧水平显著为负" if a0.estimate<0 and a0.p<.05 else
               "在 5% 双侧水平未拒绝零 Alpha")
    table=["| 口径 | K | HAC | 月度 Alpha（bp） | 算术年化 Alpha | 月度 HAC SE（bp） | t | p | 年化 95% 区间 | R² |",
           "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |"]
    for a in alphas.itertuples():
        label="B 资本净超额" if a.branch.startswith("B") else "C 纯交易"
        table.append(f"| {label} | {a.K} | {a.lag} | {a.estimate*10000:.2f} | {a.annualized_alpha:.3%} | "
                     f"{a.se*10000:.2f} | {a.t:.3f} | {a.p:.5f} | [{a.annualized_ci_low:.3%}, {a.annualized_ci_high:.3%}] | {a.r2:.3f} |")
    stat="\n".join(table)
    d=pd.read_csv(out/"portfolio_alpha_B_diagnostics.csv")
    fit=pd.read_csv(out/"ipca_training_diagnostics.csv")
    assert set(fit.loc[fit.accepted,"K"])=={5,6}
    coverage="，".join(f"{key} {val:,}" for key,val in counts.items())
    diagnostic=d.query("branch=='B_net_capital' and K==5").iloc[0]
    gap=max(r.trading_difference.abs().max(),r.net_capital_difference.abs().max())
    (out/"PHASE7_2_FINAL_REPORT.md").write_text(f"""# Phase 7.2 自然月组合 Alpha

**主检验 B 的 L18 K5 Restricted Alpha 为 {a0.estimate*10000:.2f} bp/月，算术年化 {a0.annualized_alpha:.3%}。HAC(4) p={a0.p:.5f}，{statement}。**

{stat}

## 收益口径与样本

P03 PB 的 131 个自然月全部通过账本对账，最大绝对差 {gap:.3g}。B 使用已扣同月 RF 的 P03 excess_total，PB 与 reg-T 分开。C 是按 P03 每 1 元期初资本计量的纯交易贡献，含股票、合成对冲、已有 carry 及订单费用，现金、卖空所得、保证金与资金成本列在资本账。carry 已包含在股票和对冲中，C 无第二次 RF 扣除。

共同样本 {n} 月，从 {spec['evaluation_from']} 至 {spec['evaluation_through']}。2025-12 缺冻结的 2025-11 月末形成特征，未纳入。Phase 3 因子保持冻结，B 与 C 共用本轮新自然月因子。

## 风险基准及限制

{spec['training_from']} 至 {spec['training_through']} 共 {spec['training_months']} 个月、{spec['training_stock_months']:,} 个可核验股票月进入训练。使用无惩罚、Float64、19 instruments、K5/K6 Restricted。各自 Gamma 训练完成后冻结，每个评价自然月仅按该月实现股票收益求当期因子。实现因子在月末后才能得知，主检验为风险调整研究，HAC 未计入首次估计载荷的不确定性。

使用上月末 Panel A 特征和新自然月日收益复合。标签核验分类为 {coverage}。完整交易日或已核验终止使用含退市分量的 tot_ret 一次。上游对于活跃资格及缺失的过滤仍影响标签可证明范围，非随机缺失可能影响因子。无法认证的标签留缺。冻结 RESTATED 特征和原 Gate D FAIL 继续保留。

主模型残差 RMSE {diagnostic.rmse:.5f}，一阶相关 {diagnostic.resid_acf1:.3f}，Ljung–Box(12) p={diagnostic.ljungbox12_p:.4f}。因子载荷、截距、标准误、双侧区间和其他残差见表。独立复算涵盖日收益复合、RF、因子实现、OLS、HAC 及交易对账。市场联合 Gamma_alpha 推断与组合 Alpha 分开。

[资本净超额 Alpha](portfolio_alpha_B.csv) · [交易敏感性](trading_pnl_C_sensitivity.csv) · [样本核验](natural_month_panel_summary.csv) · [对账](monthly_reconciliation.csv) · [复现清单](reproducibility_manifest.json)
""",encoding="utf8")
    (out/"PHASE7_3_HANDOFF.md").write_text("""# Phase 7.2 交接

保留两条估计口径、冻结后的训练载荷及自然月标签审计。后续可在批准后评价首阶段参数不确定性、自然月标签筛选影响或真正事前的风险估计，并独立登记第五腿归因。本轮没有解决原持有窗口的资本会话计提，也未填补 2025-12 特征。K5 仍为主，K6 为稳健性。Phase 7.3 未启动。

[主报告](PHASE7_2_FINAL_REPORT.md) · [模型配置](ipca_model_specification.json)
""",encoding="utf8")
    verify(inv)
    save(out/"reproducibility_manifest.json",dict(stage="7.2",primary="B/K5/HAC4",history_gate_D="FAIL",
         protected_hashes_before_and_after=len(inv),source_manifest_sha256=sha(out/"input_manifest.json"),
         repository_root=str(ROOT), common_months=n, bootstrap=False,
         prior_attempts={"run_001":"Log-domain error in independent check on -100% return.",
                         "run_002":"Interrupted to correct monthly index sorting before any estimation."},
         scripts={p.name:sha(p) for p in Path(__file__).parent.glob("*.py")},
         outputs=[{"path":p.name,"sha256":sha(p)} for p in sorted(out.iterdir())
                  if p.is_file() and p.name!="reproducibility_manifest.json"]))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    main(ap.parse_args().out.resolve())
