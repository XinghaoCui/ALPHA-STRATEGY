"""Aggregate and verify the completed Phase 4.1 checkpoints."""
import argparse
import hashlib
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import beta
from run_phase41_kps import BASE, PH3, PROJECT, SPECS, load, sha, save

sys.stdout.reconfigure(encoding='utf-8')


def table(columns,rows):
    return '\n'.join(['| '+' | '.join(columns)+' |','| '+' | '.join(['---']*len(columns))+' |',
                      *['| '+' | '.join(map(str,r))+' |' for r in rows]])


def main(out):
    assert out.parent==BASE and Path.cwd().resolve()==PROJECT
    def write(name,text):
        (out/name).write_text(text,encoding='utf-8')
    config=load(out/'phase41_config.json')
    assert load(out/'formal_complete.json')['valid_formal_draws']==4000
    assert sha(PH3/'reproducibility_manifest.json')==config['phase3_manifest']
    assert all(sha(PH3/r['path'])==r['sha256'] for r in load(PH3/'reproducibility_manifest.json')['files'])
    assert sha(config['gate_path'])==config['gate_sha256'] and load(Path(config['gate_path']))['Gate_D']=='FAIL'
    pilot=load(out/'pilot_validation.json')
    assert all(r['passed'] and r['valid']==50 for r in pilot.values()) and len(pilot)==4
    attempts=[];starts=[]
    for p,k in SPECS:
        for stage,n in [('pilot',50),('formal',1000)]:
            folder=out/'checkpoints'/stage/f'{p}-K{k}'
            records=[r for f in sorted(folder.glob('*.json')) for r in load(f)]
            assert sorted(r['draw'] for r in records if r['valid'])==list(range(n))
            for r in records:
                assert (r['panel'],r['K'],r['stage'])==(p,k,stage) and len(r['starts'])==2
                assert sum(s['selected'] for s in r['starts'])==int(r['valid'])
                key=[config['master_seed'],config['namespace'],ord(p),k,int(stage=='formal'),r['draw'],r['attempt']]
                assert r['seed_entropy']==key
                rng=np.random.default_rng(np.random.SeedSequence(key))
                source=rng.integers(292,size=292)
                xi=rng.standard_t(5,292)*np.sqrt(3/5)
                assert hashlib.sha256(source.tobytes()+xi.tobytes()).hexdigest()==r['draw_sha256']
                meta={name:value for name,value in r.items() if name!='starts'}
                attempts.append(meta)
                starts.extend({key:v for key,v in meta.items() if key not in ['objective','W_alpha']}|s for s in r['starts'])
    draws=pd.DataFrame(attempts)
    conv=pd.DataFrame(starts)
    assert draws.draw_sha256.is_unique and len(conv)==2*len(draws)
    assert not draws.duplicated(['panel','K','stage','draw','attempt']).any()
    formal=draws[draws.stage.eq('formal')&draws.valid].copy()
    formal['observed_W_alpha']=[config['observed'][f'{p}-K{k}'] for p,k in zip(formal.panel,formal.K)]
    formal['exceeds_observed']=formal.W_alpha>formal.observed_W_alpha
    formal['equals_observed']=formal.W_alpha==formal.observed_W_alpha
    assert len(formal)==4000
    formal.to_parquet(out/'bootstrap_statistics.parquet',index=False)
    draws[draws.stage.eq('pilot')].to_parquet(out/'pilot_statistics.parquet',index=False)
    conv.to_csv(out/'bootstrap_convergence.csv',index=False)
    rows=[]
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    for axis,(p,k) in zip(axes.flat,SPECS):
        g=formal[formal.panel.eq(p)&formal.K.eq(k)]
        all_rows=draws[draws.stage.eq('formal')&draws.panel.eq(p)&draws.K.eq(k)]
        n=len(g);obs=float(g.observed_W_alpha.iloc[0]);c=int(g.exceeds_observed.sum());tie=int(g.equals_observed.sum())
        emp=c/n
        low=float(beta.ppf(.025,c,n-c+1)) if c else 0.
        high=float(beta.ppf(.975,c+1,n-c)) if c<n else 1.
        adjusted=(1+c+tie)/(n+1)
        stabilized=(c+.5)/(n+1)
        q90,q95,q99=g.W_alpha.quantile([.90,.95,.99])
        failures=len(all_rows)-n
        selected=conv[conv.stage.eq('formal')&conv.panel.eq(p)&conv.K.eq(k)&conv.selected]
        rows.append(dict(panel=p,K=k,observed_W_alpha=obs,B=n,exceedance_count=c,tie_count=tie,
                         p_empirical=emp,p_plus_one=adjusted,mc_se_plugin=np.sqrt(emp*(1-emp)/n),
                         mc_se_boundary_stabilized=np.sqrt(stabilized*(1-stabilized)/n),
                         mc_exact_95_lower=low,mc_exact_95_upper=high,cv90=q90,cv95=q95,cv99=q99,
                         null_max=g.W_alpha.max(),formal_attempts=len(all_rows),formal_failed_attempts=failures,
                         retried_slots=int(g.attempt.gt(0).sum()),max_selected_gap=selected.gap.max(),
                         max_selected_ident_error=selected.ident_fitted_error.max(),
                         all_failed_attempts_exceed_upper=(c+tie+failures)/len(all_rows)))
        axis.hist(g.W_alpha*1e6,bins=32,color='#376b8e',edgecolor='white',linewidth=.45)
        axis.axvline(obs*1e6,color='#a52316',lw=2,label='Observed')
        axis.axvline(q95*1e6,color='#303030',lw=1.25,ls='--',label='95% null quantile')
        axis.set_title(f'{p}-K{k}'+('  |  Primary' if (p,k)==('A',5) else ''))
        axis.set_xlabel('W alpha × 10⁶');axis.set_ylabel('Draw count')
        axis.legend(frameon=False,fontsize=8,loc='upper center',bbox_to_anchor=(.65,1))
        axis.text(.88,.65,f'{c:,}/{n:,} exceed\nAdjusted p = {adjusted:.6f}',transform=axis.transAxes,ha='right',va='top',fontsize=9)
        axis.spines[['top','right']].set_visible(False)
    fig.suptitle('Phase 4.1  |  Independent-month KPS bootstrap',fontsize=15)
    for ext in ('png','pdf'):fig.savefig(out/f'bootstrap_null_distribution.{ext}',dpi=220)
    plt.close(fig)
    summary=pd.DataFrame(rows)
    summary.to_csv(out/'bootstrap_inference_summary.csv',index=False)
    diag=pd.read_csv(PH3/'residual_dependence_diagnostics.csv')
    dependence=[]
    for p,k in SPECS:
        spec=diag[diag.panel.eq(p)&diag.K.eq(k)]
        for name in ['residual_PC1','residual_PC_squared1','D:norm','N_times_D:norm','factor1']:
            g=spec[spec.series.eq(name)].set_index('lag')
            assert list(g.index)==list(range(1,25))
            j=int(g.acf.abs().idxmax())
            dependence.append((f'{p}-K{k}',name,f'{g.loc[1,"acf"]:.3f}',j,f'{g.loc[j,"acf"]:.3f}',f'{g.loc[24,"ljung_box_Q"]:.2f}'))
    write('residual_dependence_summary.md',f"""# 冻结残差的时间依赖

复用 Phase 3 的292个月、四个非受限规格。PC1 基于中心化 D 的第一主方向，另列平方序列、原始 D 与 N×D 的月度向量范数及第一因子。Ljung–Box Q 为描述统计。方向与幅度反映不同的依赖形式。

{table(['规格','序列','ACF(1)','绝对ACF最大滞后','该滞后ACF','Ljung–Box Q(24)'],dependence)}

独立月份抽样保留单月19维联合结构，打断相邻月份关系。联合Alpha检验结论仅对应这一零分布。后续可用区块检验评估依赖敏感性。单个滞后与Q诊断不用于事后选择区块长度。
""")
    write('BLOCK_BOOTSTRAP_HANDOFF.md',"""# Circular Moving Block Bootstrap 交接

本轮完成独立月份检验。以下是待批准的依赖敏感性方案。复用 block_bootstrap_design.py 对整月向量、源目标 N 缩放及可重复排程的结构验证。旧脚本采用非循环边界及逐月独立 t 乘子。循环中心化及每块共享乘子的方案可复用后续既有合成验证。

1. 从各冻结非受限规格构造 E_t=N_tD_t。在 E 的19个分量上按292个月等权中心化，保留目标 W、N、F 及原 beta-only 生成均值。中心化属于区块方案。
2. 预设 L=6、12、24，完整报告三个长度，12为设计参照。每块独立均匀抽取起点，连续取 L 月并按 T 循环。拼接后截至292个月。末月接首月为明确的边界假设。从源月搬运的整月 E 除以目标 N。
3. 首选纯 centered circular MBB。另批的 t5 版本可以采用块内共享一个零均值、单位方差乘子，保留块内二阶依赖。逐月独立零均值乘子会消去线性自协方差。独立块之间仍截断依赖，滞后 h<L 的原协方差贡献随块边界约按 (1−h/L) 衰减。
4. 每次重估 Unrestricted，沿用原权重、识别和 W_alpha。正式运行须另行批准，预先锁定随机种子空间和失败规则。A-K5仍为主规格。区块方法与长度不按p值选择。
""")
    patterns={(r.panel,r.K):r.p_plus_one<=.05 for r in summary.itertuples()}
    pk=summary.set_index(['panel','K']).p_plus_one
    failed=int(summary.formal_failed_attempts.sum())
    reasons=conv.loc[conv.stage.eq('formal')&~conv.accepted,'error'].value_counts().to_dict() if 'error' in conv else {}
    speeds=conv[conv.stage.eq('formal')&conv.selected]
    accepted_obj_spread=float(formal.objective_spread.max())
    reject='拒绝' if patterns['A',5] else '无法拒绝'
    stable_k=all(patterns[p,5]==patterns[p,6] for p in 'AB')
    stable_ab=all(patterns['A',k]==patterns['B',k] for k in (5,6))
    same_floor = ('四组均达到同一个1,000次模拟的p值分辨率下限，无法用本轮结果给四个真实零尾概率排序。'
                  if summary.exceedance_count.eq(0).all() and summary.tie_count.eq(0).all() else '')
    at_one_percent = ', '.join(f'{r.panel}-K{r.K}' for r in summary.itertuples() if r.p_plus_one < .01) or '无'
    srows=[(f'{r.panel}-K{r.K}',f'{r.observed_W_alpha:.8e}',f'{r.exceedance_count}/{r.B}',
          f'{r.p_empirical:.6f}',f'{r.p_plus_one:.6f}',f'{r.mc_se_boundary_stabilized:.6f}',
          f'[{r.mc_exact_95_lower:.6f}, {r.mc_exact_95_upper:.6f}]',
          f'{r.cv90:.6e} / {r.cv95:.6e} / {r.cv99:.6e}',r.formal_failed_attempts) for r in summary.itertuples()]
    write('PHASE4_KPS_BOOTSTRAP_REPORT.md',f"""# Phase 4.1 KPS 联合 Alpha 推断

四组各完成50次独立 pilot 及1,000次正式有效抽样。唯一主规格 **A-K5 在5%水平{reject} Γα=0**，修正 p={pk.loc['A',5]:.6f}。5%判定在 K5/K6 之间{'一致' if stable_k else '有变化'}，在 A/B 标签政策之间{'一致' if stable_ab else '有变化'}。历史 Gate D 保持 FAIL，研究范围沿用条件放行。

{table(['规格','观察Wα','严格超越/有效次数','经验p','修正p','稳定化MCSE','95% MC精确区间','临界值 90% / 95% / 99%','正式失败尝试'],srows)}

按修正p在1%水平拒绝的规格为 {at_one_percent}。{same_floor}

经验p用严格超越，修正p用 (1+大于或等于观察值次数)/(B+1)，平局另存。精确区间为严格超越概率的95% Clopper–Pearson 区间，只反映有限模拟误差。稳定化 MCSE 使用 (c+0.5)/(B+1) 代入二项标准误，经验 plug-in MCSE 同时保存在CSV。零次超越仍有正的区间上限。临界值用线性插值的经验分位数。

## 方法与复核

KPS §3.1 以 x=Z′r、Z′Z 及完整月残差为单位。本轮按用户指定期刊版式(13)执行。可核读的 NBER 工作稿中相应式为(12)，支持均匀抽源月、单位方差 t(5)、非受限重估及严格超越比例。工作区未找到期刊全文PDF，出版社公开页用于核对文献身份。代数与冻结的项目方法共同核对。 [KPS期刊版](https://doi.org/10.1016/j.jfineco.2019.05.001) · [NBER工作稿第3.1节](https://www.nber.org/system/files/working_papers/w24540/w24540.pdf#page=20)

原尺度生成式逐目标月除以 N_t 得 Q*_t = W_t B_U F_U,t + xi_t E_s/N_t，其中 E_s=N_s D_s。每次保持目标 W_t、N_t 和载荷估计中的 N_t 权重。D 由同规格非受限 Phase 3 参数构造，生成均值去掉固定 Alpha 分量。每个目标月抽取整月19维残差并乘独立 t5×sqrt(3/5)。两种尺度写法逐次交叉核对，独立月份方案未额外中心化。

沿用已有 ALS。观测非受限起点和 SVD 起点均须通过收敛与识别，取目标最小者。原 tol=1e-8，max_iter=2000。安装包循环边界包含 iter=2000，因而可能记录2001步。额外 ALS 固定点门为2e-8，正式获选最大差为 {speeds.gap.max():.3g}，双起点目标最大差 {accepted_obj_spread:.3g}。失败按预设种子对同一抽样位置重新尝试，最多3次。批次检查时，累计至少20次尝试且失败率超过10%则停止。正式失败尝试共{failed}次，失败起点原因 {reasons}。所有起点、接受标记、异常、重试和目标差别均留档。若出现失败，经验分布条件于通过数值门的样本。另列把失败尝试全部视为超越的压力上界。四组 pilot 通过种子重放、尺度及乘子均值和方差检查，其抽样未并入正式分布。

## 推断边界

A-K5是唯一主判断。各规格的 Wα 和零分布均对应自身因子空间，跨K的p值差异不代表个股Alpha量级变化。相同5%判定不证明两种标签政策等价。联合检验也不提供单项特征显著性。

独立月份构造不保留残差时间依赖，区间也不纳入数据定义及版本不确定性。90507、257条资格、2,724个终止路径及 RESTATED 和历史复权限制继续适用。后续建议以预设6、12、24个月的循环区块方案作敏感性检验。区块方案在本轮只交接。
""")
    files=[dict(path=str(p.relative_to(out)),sha256=sha(p),bytes=p.stat().st_size)
           for p in sorted(out.rglob('*')) if p.is_file() and p.name!='reproducibility_manifest.json']
    methods=[Path(__file__),PROJECT/'research/ipca_alpha/bootstrap_l18_alpha.py',
             PROJECT/'research/ipca_alpha/missing_data/block_bootstrap_design.py',
             PH3/'PHASE4_HANDOFF.md',PH3/'residual_dependence_diagnostics.csv']
    save(out/'reproducibility_manifest.json',dict(config=config,files=files,phase3_inputs_verified=True,
         pilot=pilot,formal_draws=4000,formal_failed_attempts=failed,block_bootstrap_run=False,
         method_sources={str(p):sha(p) for p in methods},runtime={'python':sys.version,'numpy':np.__version__,
         'pandas':pd.__version__,'matplotlib':matplotlib.__version__}))
    assert all(sha(out/r['path'])==r['sha256'] for r in files)
    print(summary.to_string(index=False))
    print(f'PASS: {len(files)} verified output and checkpoint hashes')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    main(p.parse_args().output.resolve())
