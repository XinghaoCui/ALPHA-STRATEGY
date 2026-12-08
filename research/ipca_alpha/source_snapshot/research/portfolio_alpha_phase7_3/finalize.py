"""Summarize verified Phase 7.3 evidence and seal all output hashes."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from run import OLD,P71,P72,P62,RES,ROOT,RUNS,load,save,sha,verify


def main(out):
    assert out.parent==RUNS and Path.cwd().resolve()==ROOT
    hashes=load(out/"input_hashes.json")
    verify(hashes)
    b=pd.read_csv(out/"phase73_baseline_reproduction.csv")
    r=pd.read_csv(out/"phase73_accounting_bridge.csv")
    means=pd.read_csv(out/"phase73_accounting_means.csv",index_col=0).iloc[:,0]
    p=pd.read_csv(out/"phase73_bootstrap_pilot.csv")
    pilot=load(out/"pilot_runtime.json")
    diag=pd.read_csv(out/"phase73_monthly_factor_differences.csv")
    assert len(r)==131 and r.regression_sample.sum()==130 and r.difference.abs().max()<1e-12
    assert len(diag)==390 and (diag.eligible_after>=0).all()
    assert len(p)==50 and p.replication.nunique()==50
    assert p.groupby("block").size().to_dict()=={6:17,12:17,24:16}
    def write(name,body):
        with (out/name).open("x",encoding="utf8") as f:
            f.write(body.strip()+"\n")
    k9files=[ROOT/"ipca_full.py",ROOT/"ipca_kselect.py",ROOT/"ipca_portfolio.py",ROOT/"characteristics.py",
             ROOT/"exp_combo_methods.py",RES/"ipca_full_ols_holdings_20100101.csv",
             RES/"ipca_full_meta_20100101.csv",RES/"ipca_full_gamma_20100101.csv",
             RES/"ipca_full_factorstats_20100101.csv",OLD/"p02_config.json",P71/"02_ipca_strategy_leg_dependency_audit.md"]
    risk=[P72/"natural_month_K5_restricted_training_fit.npz",P72/"ipca_model_specification.json",
          P72/"ipca_factor_returns.csv",P72/"natural_month_label_audit.parquet"]
    dep=[(kind,str(f),sha(f),"source file") for kind,paths in (("K9_strategy",k9files),("K5_evaluation",risk)) for f in paths]
    dep+=[
        ("K9_strategy","training_and_validation","", "65 training and 35 validation months; nominal 2007–2009 validation; pre-2010 settled labels"),
        ("K9_strategy","positions","", "191 decision dates 2010-01-29 through 2025-11-28; next trading close"),
        ("K9_strategy","expected_returns_and_risk","", "Fama–MacBeth OLS z'b; historical loadings and factor covariance plus idiosyncratic variance; no Gamma_alpha"),
        ("K9_strategy","availability","", "Historical b and covariance matrix bytes not separately archived; row-key training overlap not verifiable"),
        ("K5_evaluation","time","", "162 natural-month training returns through 2015-01; realized factors in 2015-02 through 2025-11"),
        ("K5_evaluation","features","", "Frozen Panel A L18 plus constant, 19 instruments; Restricted, no Gamma_alpha"),
    ]
    pd.DataFrame(dep,columns=["lineage","evidence","sha256","interpretation"]).to_csv(out/"phase73_ipca_leg_independence.csv",index=False)
    get=lambda f:f.query("term=='alpha' and lag==4").iloc[0]
    base=get(b.query("kind=='B_net_capital' and K==5"))
    c=get(b.query("kind=='C_trading_only' and K==5"))
    write("phase73_reproduction_audit.md",f"""# Phase 7.3A 独立复现与资本桥

130 个共同自然月、K5/K6 实现因子、OLS 系数、Bartlett HAC(4/6/12) 完整协方差、置信区间、R² 和残差均已复现。以独立的逐月个股最小二乘重建因子，最大绝对差 {b.max_factor_difference.max():.3g}。手工 HAC 与 Statsmodels 协方差相符，协方差及逐期残差另存。主 B 年化为算术乘 12。

共同样本原始平均 B−C 为 **{means['B_minus_C']:.4f} bp/月**，K5 截距差为 **{(base.estimate-c.estimate)*10000:.4f} bp/月**。原始平均差是现金利息 {means['cash_interest']:+.4f}、卖空所得利息 {means['proceeds_interest']:+.4f}、空头保证金 {means['short_margin_interest']:+.4f}、期货保证金 {means['futures_margin_interest']:+.4f}、贷款融资 {means['financing_cost']:+.4f}、借券 {means['borrow_fee']:+.4f}、不可借费用 {means['unborrowable_cost']:+.4f}、展期 {means['futures_basis_roll_cost']:+.4f} 及 B 一次扣 RF {means['subtract_RF_B_once']:+.4f} 共同作用，单位 bp/月。截距差还扣除了该差额在相同风险因子上的载荷均值。

C 的已恢复 carry 包含于股票和对冲，只加一次。C 无额外 RF 扣除。资本桥核对 131 个自然月无缺失分项，最大差 {r.difference.abs().max():.3g}。

[原始资本桥](phase73_accounting_bridge.csv) · [基准复现](phase73_baseline_reproduction.csv) · [HAC 协方差](phase73_hac_covariance.csv)
""")
    counts={}
    for name in ("leave_ipca_out","leave_all_holdings_out","sample_eligibility_sensitivity"):
        d=diag[diag.kind.eq(name)]
        counts[name]=(int(d.removed_observations.sum()),int(d.eligible_after.min()),int(d.identified_without_eligible_key.sum()),
                      float(d.filter(regex="^delta_F").abs().max().max()),int(d.factor_status.eq("IDENTIFIED").sum()),
                      int(d.eligible_after.max()))
    cov=load(out/"coverage.json")
    mapped=cov["matched_abs_weight"]/cov["candidate_abs_weight"]
    last=cov["candidate_abs_weight"]-cov["matched_abs_weight"]
    fo=counts["leave_ipca_out"]
    fa=counts["leave_all_holdings_out"]
    write("phase73_factor_independence_report.md",f"""# Phase 7.3B 生产依赖与实际持仓留出

历史生产 K9 基于 L18 的训练窗口，65 个训练月截至 2007-01 名义分界以前，并用已结算标签限制训练可得性。35 个验证月于 2010 测试决策前完成，验证净夏普选择 K9。冻结目标覆盖 2010-01-29 至 2025-11-28，交易为下一交易日收盘。预期收益由 Fama–MacBeth 的历月截面 OLS 系数平均形成。风险为特征映射后的历史 K9 载荷、其潜在因子协方差及个股残差方差。历史 Γ 存档，完整的协方差和 OLS 系数字节未独立存档。不能逐键认证原训练面板与评价样本的重叠。

按原代码，评价期实现标签用于当期已发生 P&L 及后续持仓对账，并未用于对应第五腿目标的预测公式。生产策略的后续滚动配置使用过去已实现的腿收益。无法证明 RESTATED 数据是当时发布版本，也不能把独立的参数文件视为统计独立。新 K5 训练截止 2015-01，评价因子按实际自然月收益实现，不进入第五腿信号。

持仓排除依据 Phase 6.2 的非零模拟估值和在跨月首个会话仍携带的旧仓，不使用形成目标。为避免机械自包含，按整月剔除曾经持有的证券。合成对冲不具有股票 PERMNO，不参与剔除。两项均冻结 K5 Gamma，以原加权截面方程重求 F，并逐月用直接最小二乘交叉检查。

- 仅剔第五腿。排除 {fo[0]:,} 个合格股票月，另有 {fo[2]:,} 个已识别持有键本来就不在合格截面。每月剩余 {fo[1]}–{fo[5]} 只，{fo[4]}/130 个月通过秩及数值验收。已识别月份的因子最大绝对差 {fo[3]:.6g}。
- 剔除全部可识别腿持仓。排除 {fa[0]:,} 个合格股票月，另有 {fa[2]:,} 个已识别持有键本来就不在合格截面。每月剩余 {fa[1]}–{fa[5]} 只，{fa[4]}/130 个月通过秩及数值验收。已识别月份因子最大绝对差 {fa[3]:.6g}。
- 原五腿日度股票腿账绝对权重有 **{mapped:.2%}** 映射至 Panel A，剩余 **{1-mapped:.2%}**（累积 {last:.4f} 单位），两者为 Phase 6.2 整个冻结账的腿级观察。持仓排除仍保留不匹配的 PERMNO 和日期。测试覆盖可识别实际股票，无法认证完整组合所有敞口、合成资产间接成分及不可证执行分段。

冻结 K5 在其余月份无法识别。两项完整时钟回归均阻断，不使用伪逆、改变 K、近邻因子或基于稀疏可用月份另做 Alpha。可用月份的因子只用于识别诊断。

[生产与评价哈希](phase73_ipca_leg_independence.csv) · [持有键](phase73_actual_held_security_month_keys.csv) · [月度因子差](phase73_monthly_factor_differences.csv)
""")
    s=counts["sample_eligibility_sensitivity"]
    write("phase73_sample_selection_report.md",f"""# 自然月标签资格敏感性

主规格使用完整交易路径和已验证同月终止。一项独立敏感性保留原训练 K5 Gamma 以及冻结 L18 特征，只在 130 个评价月排除同月核验终止标签，删除 {s[0]:,} 个股票月，最少剩余 {s[1]:,} 个截面观察。对应最大月度因子绝对改变量为 {s[3]:.6g}。每月终止观察数和因子差均列示。无日收益补值、邻价替代和新终止回填。该比较度量实现因子的留出影响，训练阶段样本政策保持固定。完整交易路径筛选可能引入非随机样本选择。

[严格无终止回归](phase73_sample_eligibility_sensitivity.csv) · [逐月归因](phase73_monthly_factor_differences.csv)
""")
    write("phase73_bootstrap_design.md","""# 双阶段时间块 Bootstrap 预设

训练 162 月与评价 130 月不混用，各自在原月序列上独立抽循环连续块，长度 6、12、24 月，均匀抽起点、拼接并将最后一块截至原长度。保持整个月的 x、y、N、Q、W 等充分统计量，重复月份作为独立时间列参与无惩罚 ALS。重新估计每个复制样本的 Restricted Gamma，使用 0/101/202 三起点和冻结数值门，从通过的解选最小训练 SSE。记录全部起点和每次失败，不补抽取代失败。

将每次 Gamma 应用于原 130 月的截面，使用相同风险因子方程，再按另一个同期时间块序列同时重抽当月五腿 B 收益和相应因子，估计截距。固定了形成变换、donor、样本标签资格和组合权重。含两阶段不确定性，仍条件于数据版本、样本资格及原权重。可识别旋转只用于稳定性诊断，截距用原拟合因子。

50 次试点按预定循环顺序分配 17/17/16 次，种子由 20261208、命名空间 73、块长和复制号确定。保留训练及评价抽样索引。分位数仅作探索性数值报告。拟议正式阶段每块长 2,000 次，12 月为参考、6/24 月为预设敏感性。每种独立报告失败率及选择风险，禁止按结果挑块长。首选同时报告估计量百分位区间，并在事先确定推断规则后使用围绕观察估计量的中心化抽样误差检验。正式抽样待批准。
""")
    pilot_lines=[]
    for block,g in p.groupby("block"):
        a=g[g.accepted]
        summary=a.alpha.quantile([.025,.5,.975])*10000
        pilot_lines.append(f"| {block} | {len(a)}/{len(g)} | {g.converged_starts.sum()}/{3*len(g)} | "
                           f"{g.identified_starts.sum()}/{3*len(g)} | {summary.loc[.025]:.2f} / {summary.loc[.5]:.2f} / {summary.loc[.975]:.2f} | "
                           f"{a.gamma_max_angle_deg.median():.2f} | {a.factor_rotation_aligned_rms.median():.5f} |")
    pilot_summary="\n".join(pilot_lines)
    write("phase73_bootstrap_pilot_report.md",f"""# 两阶段抽样试点

完成 50 次预设复制，接受 {p.accepted.sum()} 次。{pilot['workers']} 个单 BLAS 线程工作进程，墙钟 {pilot['seconds']:.1f} 秒。试点表逐次保留 Gamma 子空间角、旋转对齐因子变化及不依赖旋转的拟合系数 RMS。

| 块长 | 接受 | 收敛起点 | 识别通过起点 | 截距探索性分位数（bp/月，2.5/50/97.5） | Gamma 最大角中位数（度） | 因子 RMS 中位数 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{pilot_summary}

各块样本只有 16–17 次，探索性分位数不足以形成正式推断。若获批 6,000 次，按试点吞吐线性估计约 {pilot['seconds']*120/60:.1f} 分钟，实际取决于收敛、硬件和 I/O。峰值内存未采样。尚未运行正式抽样或以试点更改主检验。

[逐次试点](phase73_bootstrap_pilot.csv) · [完整设计](phase73_bootstrap_design.md)
""")
    write("phase73_economic_stability_design.md","""# 经济稳定性待批设计

以相同 130 月样本的已实现 K5 因子与 PB 净超额为主，描述 2015-02 至 2019-12（59 月）、2020–2022（36 月）、2023-01 至 2025-11（35 月）。各期拟合含截距和同五个因子，报告月度 Alpha、算术年化、HAC 条件区间、残差诊断及设计矩阵秩。短样本结果仅报告描述和区间，不替代主检验，不事后挑窗。36 月滚动只用截至窗口末月数据，逐月输出样本日期、截距和区间。重叠区间、短窗自由度和多重比较均披露。

分腿归因使用原模拟持仓和同一期初资本，将风险、股票及非股票损益、共同成本和资金单列，对回完整五腿账。直接腿贡献与 P02 重分配后的四腿反事实增量分开。仅在分腿资本和时间窗均可认证后，对完整组合和单腿做配对比较。未执行子期、滚动或单腿 Alpha。
""")
    table=[]
    selectors=[("主 K5／B",base),("K6／B",get(b.query("kind=='B_net_capital' and K==6")))]
    selectors.append(("只保留完整交易路径",get(pd.read_csv(out/"phase73_sample_eligibility_sensitivity.csv"))))
    for label,a in selectors:
        ok="是" if a.estimate>0 and a.p<.05 else "否"
        table.append(f"| {label} | {a.estimate*1e4:.2f} | {a.annualized_alpha:.3%} | {a.se*1e4:.2f} | {a.p:.4e} | {ok} |")
    table.extend([f"| 排除第五腿持股 | — | — | — | — | 阻断，{fo[4]}/130 月通过 |",
                  f"| 排除全部可识别持股 | — | — | — | — | 阻断，{fa[4]}/130 月通过 |"])
    summary="\n".join(table)
    write("PHASE7_3_FINAL_REPORT.md",f"""# Phase 7.3 五腿组合 Alpha 独立复现与稳健性

130 月主 K5／B 的月度 Alpha **{base.estimate*1e4:.2f} bp**，算术年化 **{base.annualized_alpha:.3%}**，HAC(4) p={base.p:.4e}，t={base.t:.3f}，R²={base.r2:.3f}。样本为 2015-02 至 2025-11。2025-12 缺先期冻结特征。参数训练止于 2015-01。

| 规格 | Alpha bp/月 | 算术年化 | HAC(4) SE bp/月 | 双侧 p | 5% 水平显著为正 |
| --- | ---: | ---: | ---: | ---: | --- |
{summary}

**完成**：冻结基准、完整 HAC 矩阵及残差独立复算，B/C 资本桥，K9 和评价 K5 参数来源核验，以及评价截面资格敏感性。HAC(6/12) 和各月因子差均另表。

**阻断**：留出持股后剩余截面过小，冻结模型无法形成完整 130 月因子序列。两项机械自包含检验尚未提供组合 Alpha 推断。

**部分完成**：双阶段 Bootstrap 仅完成 50 次试点，正式区间及纳入首阶段误差的显著性判定仍待批准。历史 K9 原训练逐键样本和完整协方差/OLS 系数档缺失，无法认证两条研究线的统计独立。经济稳定性为设计阶段。

事前组合依原有历史参数与形成特征交易。评价因子使用事后当月已实现股票收益，用于事后风险调整。全样本显著性不能证明因子事前可预测或组合 Alpha 可交易。历史 Gate D FAIL，独立条件研究放行，保留原数据局限。未改动原策略或历史产物。

[独立基准与资本桥](phase73_reproduction_audit.md) · [持仓独立性](phase73_factor_independence_report.md) · [样本资格](phase73_sample_selection_report.md) · [双阶段试点](phase73_bootstrap_pilot_report.md) · [经济稳定性设计](phase73_economic_stability_design.md)
""")
    verify(hashes)
    source=Path(__file__).parent
    scripts={str(p):sha(p) for p in sorted(source.glob("*.py"))}
    outputs={p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file()}
    save(out/"phase73_reproducibility_manifest.json",dict(stage="7.3",primary="K5 Restricted, B (net capital)",
        historical_gate_D="FAIL",conditional_research_release=True,input_hashes_verified_before_and_after=len(hashes),
        common_months=130,pilot_replications=50,formal_bootstrap=False,
        prior_attempt="run_001 stopped at the independent parity check on a rank-deficient leave-out month",
        scripts=scripts,outputs=outputs))
    manifest=out/"phase73_reproducibility_manifest.json"
    outputs[manifest.name]=sha(manifest)
    write("SHA256SUMS.txt","\n".join(f"{h}  {p}" for p,h in outputs.items())+
          "\n"+"\n".join(f"{h}  {p}" for p,h in scripts.items()))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    main(ap.parse_args().out.resolve())
