"""Finalize the Phase 3 research report from verified estimates."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd
from run_independent_replication import PROJECT, RESULTS, HISTORICAL

sys.stdout.reconfigure(encoding='utf-8')


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |',
                      '| '+' | '.join(['---']*len(headers))+' |',
                      *['| '+' | '.join(map(str,row))+' |' for row in rows]])


def main(out):
    assert out.parent==RESULTS and Path.cwd().resolve()==PROJECT
    release=json.loads((out/'conditional_research_release.json').read_text(encoding='utf-8'))
    assert release['gate_d_original_status']=='FAIL'
    def read(n):return pd.read_csv(out/f'{n}.csv')
    def write(n,s):(out/n).write_text(s,encoding='utf-8')
    fits=read('model_fit_summary')
    starts=read('convergence_diagnostics')
    econ=read('alpha_economic_magnitude')
    moment=read('moment_diagnostics')
    ident=read('identification_diagnostics')
    comparison=read('cross_workspace_replication_check')
    ab=read('A_B_alpha_comparison')
    dim=read('K5_K6_comparison')
    delta=read('incremental_fit')
    residual=read('residual_dependence_diagnostics')
    marginal=read('characteristic_alpha_contribution')
    covariance=read('alpha_covariance_decomposition')
    decile=read('alpha_decile_diagnostics')
    assert len(fits)==8 and len(starts)==24 and starts.groupby(['panel','K','model']).selected.sum().eq(1).all()
    assert moment['rank'].eq(19).all()
    for path,digest in release['fingerprints'].items():assert sha(Path(path))==digest,path
    for p in release['panels'].values():assert sha(Path(p['path']))==p['sha256']
    if not comparison.passes.all():
        raise RuntimeError(f'{(~comparison.passes).sum()} historical checks require investigation')
    # Monthly spreads are computed within each sample before averaging across months.
    spread=decile.pivot(index=['panel','K','sample','date'],columns='decile',values='alpha_mean_bps')
    spread['top_minus_bottom_bps']=spread[10]-spread[1]
    spread['top_minus_bottom_decimal']=spread.top_minus_bottom_bps/10000
    spread['top_minus_bottom_pct']=spread.top_minus_bottom_bps/100
    spread.to_csv(out/'monthly_alpha_decile_spread.csv')
    spread_mean=spread.groupby(['panel','K','sample']).top_minus_bottom_bps.mean()
    fit_table=fits.pivot(index=['panel','K'],columns='model',values=['total_R2','predictive_R2_in_sample'])
    d_econ=econ.query("sample=='estimation' & weighting=='stock_month'").set_index(['panel','K'])
    t_fit=[]
    for r in delta.itertuples():
        key=(r.panel,r.K)
        row=fit_table.loc[key]
        a=d_econ.loc[key]
        t_fit.append((f'{r.panel}-K{r.K}',f"{row[('total_R2','restricted')]:.8f}",f"{row[('total_R2','unrestricted')]:.8f}",
                      f'{r.R2_U_minus_R*100:.5f}',f"{row[('predictive_R2_in_sample','restricted')]:.8f}",
                      f"{row[('predictive_R2_in_sample','unrestricted')]:.8f}",f'{a.W_alpha:.10g}',
                      f'{a.mean_bps:.3f}',f'{a.rms_bps:.3f}',f"{spread_mean.loc[r.panel,r.K,'estimation']:.3f}"))
    def comp_table(t):
        return table(['对照','Pearson','Spearman','Alpha差RMS bp/月','同十分位','Beta空间最大主角','因子时间空间最大主角'],
            [(f'{r.left} → {r.right}',f'{r.pearson:.6f}',f'{r.spearman:.6f}',f'{r.alpha_difference_rms_bps:.4f}',
              f'{r.same_decile:.2%}',f'{r.beta_max_principal_angle_deg:.3f}°',f'{r.factor_max_principal_angle_deg:.3f}°') for r in t.itertuples()])
    a=d_econ.loc['A',5]
    ae=econ.query("panel=='A' & K==5 & sample=='estimation' & weighting=='equal_month'").iloc[0]
    af=econ.query("panel=='A' & K==5 & sample=='formation' & weighting=='stock_month'").iloc[0]
    traits=marginal.query("panel=='A' & K==5 & sample=='estimation' & instrument!='constant'").nlargest(5,'rms_bps')
    cov=covariance.query("panel=='A' & K==5 & sample=='estimation'").iloc[0]
    error=float(ident[['beta_orth_error','alpha_orth_error','factor_offdiag','ident_fitted_error']].max().max())
    winners=starts[starts.selected]
    same_sample=[]
    for r in ab.itertuples():
        same_sample.append((r.left,r.right,f'{r.left_unrestricted_common_R2:.9f}',f'{r.right_unrestricted_common_R2:.9f}',
            f'{r.right_unrestricted_common_R2-r.left_unrestricted_common_R2:+.3g}',
            f'{r.right_restricted_common_R2-r.left_restricted_common_R2:+.3g}'))
    a_res=residual.query("panel=='A' & K==5 and lag==1").set_index('series')
    volatility=read('residual_monthly_volatility').query("panel=='A' & K==5 & kind=='D'")
    maxgap=float(winners.gap.max())
    accepted=int(starts.accepted.sum())
    write('mathematical_implementation_audit.md',f"""# L18 IPCA 数学实现审查

在 {PROJECT} 独立运行。解释器为 {release['runtime']['python']}，实际包为 {release['runtime']['ipca']}。迁移脚本仅复用了只读面板核验；历史拟合文件在四组新估计全部保存后才读取。数学基准为 [Kelly–Pruitt–Su 工作论文](https://www.nber.org/papers/w24540)，项目的 L18 输入和 audited-l18 约束继续沿用原数学定义。

## 模型与时钟

Restricted 用 Z′BF。Unrestricted 用 Z′BF + Z′a，a 随特征变化。Z内一个常数与18个特征构成19列。独立的固定值1因子只在Unrestricted中承载a，因此K5和K6分别另有5和6个潜在因子。Restricted仍允许常数instrument加载潜在因子。真实面板所有形成特征有限，时钟满足形成早于执行、执行早于计划实现。原有月度decimal股票收益扣同窗日RF复利一次，形成时钟未重排。292个月的RF窗口逐月独立复算。缺失标签由布尔资格筛除，A原872条和B新增257条均保持NaN。没有年化。

## 矩与目标

每月按对应有效标签生成 N、Q=Z′r/N、W=Z′Z/N，对其逐月独立用einsum重算。ALS目标是逐股残差平方和，等价于 sum(r²) + Σ N(c′Wc−2c′Q)，其中 c=Bf 或 Bf+a。因子方程借实际安装包的portfolio solve，给定固定因子时先扣 W a。Gamma方程以N加权，惩罚为零。股级与矩SSE已对账，最大绝对差 {abs(fits.individual_SSE-fits.moment_SSE).max():.3g}。

## 识别、初始化与误差

QR令 B′B=I，并相应变换因子。以 B′a 把平行于B的Alpha部分吸收到因子时间序列均值中，余下a满足 B′a=0。随后按未中心化 FF′ 的特征值排序，因子平均值取非负符号。变换保存 Bf+a，独立随机输入验证误差 {release['identification_preservation_error']:.3g}。正交约束决定风险与Alpha的分解，可能改变a的大小，同时保持拟合收益。现有核验未发现归一化或投影数值错误。中心化协方差可有非零交叉项，与未中心化二阶矩对角条件并存。

seed 0的Restricted初始化为Q的SVD，seed 101/202为随机QR。Unrestricted的seed 0由本轮同组Restricted选择的解加零Alpha起步，另两组用随机QR。沿用 tol=1e-8、max_iter=2000，安装包循环使用 iter<=max_iter，实际额外ALS复查的接受线为2e-8。Unrestricted以Gamma固定点差为标准，Restricted同时检查Gamma与F。24次起点中{accepted}个通过，选中8个，固定点差最大{maxgap:.3g}，识别检查最大误差{error:.3g}。详细目标差异与选择见收敛表。
""")
    report=f"""# L18 IPCA 独立 Phase 3 复现与 Alpha 诊断

在 ALPHA-STRATEGY 根目录完成四组、八个模型和24次初始化。本轮使用两份指定冻结面板，在历史 Gate D=FAIL 下独立条件放行。A-K5为唯一主规格。共{len(comparison)}项旧结果对账通过预设容差，读取的是迁移后的完整精度文件。新估计的矩、SSE、R²、W_alpha、个股和管理组合拟合收益以及个股Alpha均完成复核。

## 模型与拟合

{table(['规格','Restricted R²','Unrestricted R²','增量 R² 百分点','Restricted Predictive R²','Unrestricted Predictive R²','W_alpha','Alpha均值 bp/月','Alpha RMS bp/月','十−一十分位 bp/月'],t_fit)}

Total R²使用未中心化分母 Σr²。Predictive R²用同一估计样本的全期因子均值替代每月潜在因子并保留Unrestricted Alpha，是样本内拟合指标。增量来自同规格同样本的Restricted与Unrestricted嵌套比较，不能解释为未来回报。两个版本的样本内R²绝对值使用各自样本，257条标签的影响应看共同样本对账。

{table(['左规格','右规格','左 U R²','右 U R²','U R²右减左','R R²右减左'],same_sample)}

全部月矩秩19，最大条件数 {moment.condition.max():.2f}。{accepted}/24 个起点通过既定收敛与识别，获选解最大固定点差 {maxgap:.3g}，识别最大误差 {error:.3g}。

## 个股Alpha的经济量级

A-K5有效标签样本的拟合个股Alpha均值 {a.mean_bps:.3f} bp/月，中位数 {a.median_bps:.3f}，平均绝对值 {a.mean_abs_bps:.3f}，RMS **{a.rms_bps:.3f} bp/月**，P5与P95分别为 {a.p05_bps:.3f} 与 {a.p95_bps:.3f}。全形成样本RMS {af.rms_bps:.3f}，等月份权重估计样本RMS {ae.rms_bps:.3f}。均值的正值贡献为 {a.positive_mass_bps:.3f}，负值贡献为 {a.negative_mass_bps:.3f} bp/月，两者相加为总均值，故均值小于典型绝对量级。主规格 constant 系数 {a.constant_bps:.3f} bp/月，其对应每个股票月的相同加项。

Gamma_alpha欧氏范数的bp换算为 {a.coefficient_norm_bps:.3f}，不含常数为 {a.nonconstant_norm_bps:.3f}。个股RMS由实际 Z 的二阶矩计算，所有样本与权重均核对 RMS²=a′E[ZZ′]a。系数范数没有个股或组合收益解释。系数平方占比衡量欧氏范数构成；交叉协方差也会改变总Alpha方差。

{table(['贡献项','贡献RMS bp/月','Cov(该项,总Alpha)/Var(总Alpha)'],[(x.instrument,f'{x.rms_bps:.3f}',f'{x.signed_variance_share:.2%}') for x in traits.itertuples()])}

以上按 A-K5 非常数贡献RMS排序。交叉协方差合计占总Alpha方差 {cov.off_diagonal_covariance_sum/cov.total_variance:.2%}，因此各项规模不能直接独立相加。相关性分摊为带符号的协方差口径。大系数或经济贡献不代表单项显著。十分位按月各自排序，报告等月份平均的第十组减第一组拟合Alpha。这是由全样本估计生成的截面量级诊断，未进行策略回测。

## A/B标签与因子维数敏感性

{comp_table(ab)}

{comp_table(dim)}

同K A/B用B的782,971个股票月比较，报告系数差、个股Alpha差、排名、分组和共同样本SSE/R²。K5/K6比较同一共同样本上的个股Alpha及载荷/因子时间子空间，未用不同K的系数范数作稳健性结论。额外因子可重新分配风险与Alpha，本轮未据此更换主规格。

## Phase 4 依据与数据限制

A-K5 的第一残差主方向一阶ACF为 {a_res.loc['residual_PC1','acf']:.3f}，其平方序列为 {a_res.loc['residual_PC_squared1','acf']:.3f}，残差向量范数序列为 {a_res.loc['D:norm','acf']:.3f}。D的月度L2范数中位数 {volatility.L2_norm.median():.4g}，最小至最大 {volatility.L2_norm.min():.4g}–{volatility.L2_norm.max():.4g}。D、N×D、主要方向、波动与因子的滞后1–24 ACF及Ljung–Box Q见残差诊断表；该表提供Q统计量。全截面月向量已保存。

审批风险继续包括90507跨期归属、257条标签资格政策、2,724个终止候选的原始路径限制，以及RESTATED Compustat、历史复权与链接版本。研究放行未改变历史Gate D。本轮未执行Bootstrap及统计显著性判断，后续见交接。
"""
    write('PHASE3_INDEPENDENT_REPLICATION_REPORT.md',report)
    write('PHASE4_HANDOFF.md',f"""# Phase 4 推断准备与审批边界

本轮独立估计目录为 {out}。A-K5主规格，A-K6及B两规格仅作预定敏感性。每组保存 unrestricted Gamma、因子、Q/W/N 及 D=Q−W(B_U F_U+a_U) 和 N×D。真实Gate D继续为FAIL，Phase 3条件研究批准范围到本轮截止。

待单独批准的原独立月份设计使用同一规格的 B_U/F_U/a_U；零假设均值用 W B_U F_U，按完整月向量抽样，将源扰动以 N_s/N_t 缩放，复用原Student-t机制、识别、非受限重估及W_alpha。只使用本轮拟合。按原计划确定性种子、收敛、重试、checkpoint和有效抽样数均需在正式配置中锁定。以 [原独立设计](../phase3a_inference_validation/alternative_bootstrap_methodology.md) 与 [依赖设计更新](../phase2_5_missing_data/source_reconciliation_20261204/inference_design/bootstrap_methodology_revision.md) 为历史方法证据。

Ljung–Box Q与ACF是描述性诊断。额外block敏感性应预设6、12、24个月并确认保留的依赖种类。独立月t乘子会消除从连续源块获得的线性协方差；若需要保留线性依赖，centered circular MBB或block共享t权重属于待审批的变体。既有合成验证可以复用。restricted-fit DGP独立待批。禁止通过Alpha大小、拟合改善或最终p值挑选块长与面板。
""")
    historical_paths=sorted(HISTORICAL.glob('*-K*/*.npz'))
    manifest=dict(inputs=release['fingerprints'],panels=release['panels'],runtime=release['runtime'],
        report_code={str(Path(__file__)):sha(Path(__file__)),str(Path(__file__).with_name('diagnose_independent_replication.py')):sha(Path(__file__).with_name('diagnose_independent_replication.py'))},
        history_used_after_independent_estimation={str(p):sha(p) for p in historical_paths},
        historical_tolerances=release['historical_comparison_tolerances'],bootstrap_executed=False,
        files=[dict(path=str(p.relative_to(out)),sha256=sha(p),bytes=p.stat().st_size)
               for p in sorted(out.rglob('*')) if p.is_file() and p.name!='reproducibility_manifest.json'])
    write('reproducibility_manifest.json',json.dumps(manifest,indent=2,ensure_ascii=False))
    print('VERIFY',len(manifest['files']),'outputs;',len(comparison),'historical checks;',accepted,'accepted starts.')
    print(report)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    main(parser.parse_args().output.resolve())
