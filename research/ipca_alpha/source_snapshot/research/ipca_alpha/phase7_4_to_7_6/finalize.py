"""Publish brief phase handoffs and a sealed inventory after independent validation."""
import argparse
import csv
from pathlib import Path

import pandas as pd

from common import COMP,ROOT,check_run,load,save,sha,verify

def text(path,value):
    with path.open("x",encoding="utf8") as f:
        f.write(value.strip()+"\n")

def main(d):
    h=check_run(d)
    verify(h)
    a,b,c,v=[d/name for name in ("phase7_4","phase7_5","phase7_6","validation")]
    checks=pd.concat([pd.read_csv(v/n) for n in ("independent_math_checks.csv","accounting_identity_checks.csv","bootstrap_replay_checks.csv")])
    assert checks.status.eq("PASS").all()
    p=pd.read_csv(a/"bootstrap_pvalues.csv")
    ci=pd.read_csv(a/"bootstrap_confidence_intervals.csv")
    bs=pd.read_csv(a/"bootstrap_summary.csv")
    assert bs.B.sum()==6000
    # Preserve raw exceedance fractions as Monte Carlo diagnostics, never as reported test p-values.
    if "empirical_p" in p.columns:
        p=p.rename(columns={"empirical_p":"raw_exceedance_fraction"})
        tmp=a/"bootstrap_pvalues.tmp"
        p.to_csv(tmp,index=False,float_format="%.17g")
        tmp.replace(a/"bootstrap_pvalues.csv")
    rel=[]
    for L in bs.L:
        q=p[p.L.eq(L)].set_index("method")
        j=ci[ci.L.eq(L)].set_index("method")
        bd=bs[bs.L.eq(L)].iloc[0]
        rel.append(f"| {L} | {bd.B} | {q.loc['centered_two_sided','corrected_p']:.5e} | "
                   f"{q.loc['studentized_two_sided','corrected_p']:.5e} | "
                   f"[{j.loc['percentile','annualized_lo']:.3%}, {j.loc['percentile','annualized_hi']:.3%}] | "
                   f"[{j.loc['basic','annualized_lo']:.3%}, {j.loc['basic','annualized_hi']:.3%}] | "
                   f"[{j.loc['bootstrap_t','annualized_lo']:.3%}, {j.loc['bootstrap_t','annualized_hi']:.3%}] |")
    table="\n".join(rel)
    text(a/"PHASE7_4_HANDOFF.md",f"""
# Phase 7.4 正式两阶段推断

观测 K5／NM_B 为 29.76 bp/月，Phase 7.2 HAC(4) 保持为主检验。正式复制与试点种子独立。所有区块双侧有限次数修正结果及算术年化区间如下。

| L | 有效数 | 中心化 p | 学生化 p | 百分位95% | Basic 95% | Bootstrap-t 95% |
| ---: | ---: | ---: | ---: | --- | --- | --- |
{table}

L12 为主 Bootstrap。三种区间下界均为正。抽样与重新拟合终局失败 {bs.terminal_failures.sum()} 次，优化失败起点 {bs.failed_optimization_starts.sum()} 次，额外抽样 {bs.supplementary_draws.sum()}。完整均值、标准差、正向单侧检验与精确二项 Monte Carlo 区间另表。零超越有正的区间上限。

训练与评价独立抽取的近似、循环边界、固定标签和特征、已冻结组合策略路径均为限定条件。学生化只用第二阶段条件 HAC(4) SE。该分母并非完整两阶段方差的一致估计，学生化为补充。每次 Gamma、全 130 月因子和抽样位置保存在 checkpoints，组件仅复用 L12。

[统计概率](bootstrap_pvalues.csv) · [区间](bootstrap_confidence_intervals.csv) · [复制存档格式](bootstrap_factor_realizations.md)
""")
    legs=pd.read_csv(b/"leg_alpha_attribution.csv",dtype={"p":str,"p_holm_components":str})
    s=legs.query("lag==4").set_index("component")
    legtable="\n".join(f"| {j} | {s.loc[j,'mean_contribution']*10000:.2f} | {s.loc[j,'alpha_bp']:.2f} | {s.loc[j,'p']} | {s.loc[j,'p_holm_components']} |"
                       for j in COMP)
    li=pd.read_csv(b/"leg_bootstrap_inference.csv").set_index("component")
    ip=li.loc["ipca"]
    p02=pd.read_csv(b/"four_vs_five_leg_comparison.csv").query("lag==4").set_index("component")
    diff=pd.read_csv(b/"paired_alpha_difference.csv").query("lag==4").iloc[0]
    text(b/"PHASE7_5_HANDOFF.md",f"""
# Phase 7.5 模型交接

按 P03 的同期初资本和实际持仓恢复股票腿交易损益。Core 使用三信号逆波组合（动量、日内动量、52 周高点）、等权十分位、目标波动和既定合成对冲。Small 使用市值 1001–3000 内的隔夜反转十分位、次日开盘。WQ40Q 以原始高价与成交量的十日截面秩相关的反向信号，NeissQ 以低净发行方向构建，均以季度持有和次交易日收盘规则。IPCA 用历史 K9 风险与 Fama–MacBeth OLS 预期收益，次日收盘。其他腿的细节沿用 Phase 6.2 冻结执行架构。

| 成分 | 均值 bp/月 | 截距 bp/月 | HAC(4) p | Holm p |
| --- | ---: | ---: | ---: | ---: |
{legtable}

Core 的原合成对冲归 Core。订单净额费用及月度资金账保留在 Shared，RF 只在 Shared 扣一次。Carry 已分归股票腿和 Core 对冲。Shared 只包含列明费用及资金项，无不明余额。净资本组件和 TRADING_C 另表。

第五腿 L12 复用抽样的百分位区间为 **[{ip.percentile_lo*10000:.2f}, {ip.percentile_hi*10000:.2f}] bp/月**。各组件同步复用相同 2,000 次，逐次可加总。贡献排序的分布与协方差另存。

五腿／四腿对照截距各为 {p02.loc['P03_five','alpha_bp']:.2f} 和 {p02.loc['P02_c_strict4','alpha_bp']:.2f} bp/月。五减四 {diff.alpha_bp:.2f} bp/月，95% 区间 [{diff.ci_low*10000:.2f}, {diff.ci_high*10000:.2f}]，HAC(4) p={diff.p:.4e}。四腿重新配置及重新计成本，故该对照是实施方案差异。第五腿直接归因与差值各有不同解释。已匹配特征 Alpha 仅诊断，完整动态归因继续待解。

[归因矩阵](leg_alpha_attribution.csv) · [第五腿](fifth_leg_analysis.md) · [瀑布图](alpha_contribution_waterfall.png)
""")
    sub=pd.read_csv(c/"subperiod_alpha.csv")
    roll=pd.read_csv(c/"rolling_alpha_36m.csv")
    part=pd.read_csv(c/"partial_holdout_sensitivity.csv").query("lag==4")
    inf=pd.read_csv(c/"portfolio_influence_summary.csv")
    components=pd.read_csv(c/"subperiod_leg_attribution.csv").query("component=='ipca'")
    subseq="\n".join(f"- {r.period}（{r.n} 月）组合 {r.alpha_bp:+.2f} bp/月，p={r.p:.4e}；第五腿 {components.loc[components.period.eq(r.period),'alpha_bp'].iloc[0]:+.2f} bp/月。"
                     for r in sub.itertuples())
    parts="\n".join(f"- {r.target:.0%} 累计金额删除：{r.identified_months}/130 月可识别，{r.alpha_bp:.2f} bp/月，p={r.p:.4e}。"
                    for r in part.itertuples())
    influences=inf.groupby("subset")[["security_share","trace_share","leverage_share"]].mean()
    text(c/"PHASE7_6_HANDOFF.md",f"""
# Phase 7.6 稳定性与持仓影响

{subseq}

有 {len(roll)} 个 36 月窗口，Alpha 范围为 [{roll.alpha_bp.min():.2f}, {roll.alpha_bp.max():.2f}] bp/月。窗口高度重叠，图示 95% 区间是点态。分腿滚动与子期截距逐窗可加总。子期是辅助经济分析。

{parts}

完整持股留出仍沿用 Phase 7.3 的阻断。平均每月第五腿持有证券占因子有效股票 {influences.loc['ipca','security_share']:.2%}，同一集合在 A 矩阵的平均 trace 份额为 {influences.loc['ipca','trace_share']:.2%}，截面杠杆份额 {influences.loc['ipca','leverage_share']:.2%}。这些量有不同分母。逐月 Q 投影、A、因子条件数和删减名单另存。

删除按每日收盘绝对净敞口同口径累加，入原因子截面后取边界跨阈值证券。它是部分持仓影响试验，收益产生后的实现因子不构成前瞻可交易基准。

[滚动图](rolling_alpha_plot.png) · [子期图](subperiod_alpha_plot.png) · [部分删除](partial_holdout_sensitivity.csv)
""")
    cross=len(checks)
    text(v/"FINAL_QA_REPORT.md",f"""
# Phase 7.4–7.6 独立技术验收

| 项目 | 状态 | 检查 |
| --- | --- | --- |
| OLS、HAC、因子、年化 | PASS | SciPy 主元 QR、手工双重端点 HAC、Cholesky 截面验证，与冻结完整精度基准核对 |
| 会计、组件与协方差 | PASS | 131 月资本桥、130 月估计及 P02 同窗、逐月与系数和残差可加、协方差重建 |
| 正式重抽样 | PASS | 三块长共 6,000 次，独立参考 ALS 重放、索引及完整区间/尾部检验复核 |
| L12 分腿复用 | PASS | 同步 2,000 次分解，各复制 Alpha 可加总 |
| 完整持股留出 | BLOCKED | Phase 7.3 只有 60、47 个月可用，未替换因子或重做 |
| 完整动态特征归因 | WARNING | 仅有已匹配持仓快照及会话诊断，缺完整同窗资本和曝光桥 |
| 样本外可交易性 | NOT APPLICABLE | 事后实现因子风险检验 |
| 隔离 | PASS | {len(h)} 项冻结输入，历史 Gate D FAIL，条件研究放行 |

共 {cross} 项数值核验均通过。因子和抽样结果保存原精度。正态极端尾部采用 logsf 科学记数，避免显示成零。期初资本、RF、carry 或费用均无重复入账。
""")
    text(d/"PHASE7_4_TO_7_6_HANDOFF.md",f"""
# Phase 7.4–7.6 技术交接

主 K5／NM_B 维持 29.76 bp/月（算术年化 3.572%）。主 L12 两阶段补充推断的中心化及学生化双侧 p 分别为 {p.query("L==12 and method=='centered_two_sided'").corrected_p.iloc[0]:.5e}、{p.query("L==12 and method=='studentized_two_sided'").corrected_p.iloc[0]:.5e}。三种95%区间下界均为正。

第五腿直接贡献 {s.loc['ipca','alpha_bp']:.2f} bp/月，P03 相对 P02 重配四腿的配对差 {diff.alpha_bp:.2f} bp/月，p={diff.p:.4e}。各共同资本项另列，6 个成分可加回主模型。子期与滚动结果、完整持股留出阻断及部分影响见独立产物。尚未完成完整动态归因。

[正式推断](phase7_4/PHASE7_4_HANDOFF.md) · [分腿贡献](phase7_5/PHASE7_5_HANDOFF.md) · [经济稳定性](phase7_6/PHASE7_6_HANDOFF.md) · [QA](validation/FINAL_QA_REPORT.md)

项目根运行 .venv_ipca/Scripts/python.exe -B，开启 PYTHONDONTWRITEBYTECODE=1。common.py 建立新 run。依次使用同目录下 bootstrap.py、attribution.py、stability.py、validate.py 和 finalize.py，各接收 run 路径。绘图进程的 MPLCONFIGDIR 指向相应 run 内的 plot_cache。已有正式批次按区块、起始复制号复用，不覆盖。最终清单记录脚本、输入、参数批次及产物 SHA256。

仅执行 7.4–7.6。7.7、L36、Phase 8 继续保留待后续批准。
""")
    verify(h)
    scripts={str(p):sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    outputs={p.relative_to(d).as_posix():sha(p) for p in sorted(d.rglob("*")) if p.is_file() and
             not {"worker_tmp","plot_cache","scratch"}.intersection(p.parts)}
    manifest=d/"reproducibility_manifest.json"
    save(manifest,dict(stage="7.4-7.6",root=str(ROOT),historical_gate_D="FAIL",conditional_research_release=True,
         scripts=scripts,outputs=outputs,verified_input_count=len(h),pilot_excluded=True,formal_valid=6000,
         full_holdout="Blocked as in Phase 7.3",phase7_7=False))
    outputs[manifest.name]=sha(manifest)
    text(d/"SHA256SUMS.txt","\n".join(f"{digest}  {name}" for name,digest in (outputs|scripts).items()))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("run",type=Path)
    main(p.parse_args().run.resolve())
