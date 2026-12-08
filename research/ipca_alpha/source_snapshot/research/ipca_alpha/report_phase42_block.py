"""Report verified centered circular-block inference and isolation."""
import argparse
import hashlib
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

from report_phase41_kps import table
from run_phase42_block import BASE, CODE, LENGTHS, PH41, PROJECT, SPECS, load, save, schedule, sha, verify

sys.stdout.reconfigure(encoding='utf-8')


def main(out):
    assert Path.cwd().resolve()==PROJECT and out.parent==BASE and sys.dont_write_bytecode
    config=load(out/'phase42_config.json')
    complete=load(out/'formal_complete.json')
    pilot=load(out/'pilot_validation.json')
    assert complete['draws']==12000 and complete['specifications']==12 and len(pilot)==12
    assert sha(CODE/'run_phase42_block.py')==config['script_sha256']
    verify(config['protected_files'])
    assert complete['gate_D']==config['historical_gate_D']=='FAIL'
    attempts=[];starts=[]
    for p,k in SPECS:
        for L in LENGTHS:
            for stage,n in [('pilot',50),('formal',1000)]:
                folder=out/'checkpoints'/stage/f'{p}-K{k}-L{L}'
                records=[x for batch in sorted(folder.glob('*.json')) for x in load(batch)]
                assert sorted(x['draw'] for x in records if x['valid'])==list(range(n))
                for row in records:
                    assert (row['panel'],row['K'],row['L'],row['stage'])==(p,k,L,stage)
                    seed,offsets,src=schedule(p,k,L,stage,row['draw'],row['attempt'],292)
                    assert row['seed_entropy']==seed and offsets.tolist()==row['source_block_starts']
                    assert hashlib.sha256(src.tobytes()).hexdigest()==row['source_sha256']
                    assert sum(x['selected'] for x in row['starts'])==int(row['valid'])
                    meta={key:value for key,value in row.items() if key!='starts'}
                    attempts.append(meta)
                    starts.extend({key:v for key,v in meta.items() if key not in ['W_alpha','objective']}|s for s in row['starts'])
    all_attempts=pd.DataFrame(attempts)
    conv=pd.DataFrame(starts)
    assert len(conv)==2*len(all_attempts) and not all_attempts.duplicated(['panel','K','L','stage','draw','attempt']).any()
    conv.to_csv(out/'block_bootstrap_convergence.csv',index=False)
    formal=all_attempts[all_attempts.stage.eq('formal')&all_attempts.valid].copy()
    assert len(formal)==12000
    formal['observed_W_alpha']=[config['observed'][f'{p}-K{k}'] for p,k in zip(formal.panel,formal.K)]
    formal['strict_exceed']=formal.W_alpha>formal.observed_W_alpha
    formal['tie']=formal.W_alpha==formal.observed_W_alpha
    formal.to_parquet(out/'block_bootstrap_statistics.parquet',index=False)
    all_attempts[all_attempts.stage.eq('pilot')].to_parquet(out/'block_bootstrap_pilot.parquet',index=False)
    rows=[]
    for (p,k,L),g in formal.groupby(['panel','K','L'],sort=True):
        n=len(g);c=int(g.strict_exceed.sum());tie=int(g.tie.sum())
        ci=binomtest(c,n).proportion_ci(method='exact')
        q90,q95,q99=g.W_alpha.quantile([.9,.95,.99])
        failures=int((all_attempts.stage.eq('formal')&all_attempts.panel.eq(p)&all_attempts.K.eq(k)&all_attempts.L.eq(L)&~all_attempts.valid).sum())
        rows.append(dict(panel=p,K=k,L=L,B=n,observed_W_alpha=g.observed_W_alpha.iloc[0],exceedance_count=c,
                         ties=tie,p_empirical=c/n,p_plus_one=(1+c+tie)/(n+1),mc_95_low=ci.low,mc_95_high=ci.high,
                         mc_se_stabilized=np.sqrt(((c+.5)/(n+1))*(1-(c+.5)/(n+1))/n),
                         cv90=q90,cv95=q95,cv99=q99,null_max=g.W_alpha.max(),failed_attempts=failures,
                         worst_case_failed_attempt_exceed=(c+tie+failures)/(n+failures)))
    result=pd.DataFrame(rows)
    result.to_csv(out/'block_bootstrap_inference_summary.csv',index=False)
    iid=pd.read_csv(PH41/'bootstrap_inference_summary.csv')[['panel','K','p_plus_one','exceedance_count']]
    combined=result.merge(iid,on=['panel','K'],suffixes=('_block','_iid'),validate='m:1')
    combined.to_csv(out/'iid_block_comparison.csv',index=False)
    fig,ax=plt.subplots(figsize=(8.4,4.7),layout='constrained')
    for j,(p,k) in enumerate(SPECS):
        x=result[result.panel.eq(p)&result.K.eq(k)].sort_values('L')
        offset=np.array([0,1,2])+(j-1.5)*.11
        ax.scatter(offset,x.p_plus_one,label=f'{p}-K{k}',s=35,zorder=3)
        ax.vlines(offset,x.mc_95_low,x.mc_95_high,lw=1.3,alpha=.6)
    ax.axhline(.05,c='#444444',ls='--',lw=1,label='5% cutoff')
    ax.axhline(.01,c='#777777',ls=':',lw=1,label='1% cutoff')
    ax.set_xticks([0,1,2],list(LENGTHS))
    ax.set(xlabel='Circular block length (months)',ylabel='Adjusted p / exact MC interval',
           title='Phase 4.2 | Joint Alpha sensitivity to block length')
    ax.legend(frameon=False,ncol=3,fontsize=8)
    ax.spines[['top','right']].set_visible(False)
    fig.savefig(out/'block_bootstrap_sensitivity.png',dpi=180)
    plt.close(fig)
    parity=load(out/'solver_parity.json')
    start_errors=conv[conv.stage.eq('formal')&conv.selected]
    fails=int(result.failed_attempts.sum())
    r5=result[result.panel.eq('A')&result.K.eq(5)]
    r5_status='三个长度均拒绝' if r5.p_plus_one.lt(.05).all() else (
        '三个长度均未拒绝' if r5.p_plus_one.ge(.05).all() else '不同块长的拒绝判定有差异')
    all5=int(result.p_plus_one.lt(.05).sum())
    all1=int(result.p_plus_one.lt(.01).sum())
    flags=result.assign(reject=result.p_plus_one.lt(.05))
    ab_pair=flags.pivot(index=['K','L'],columns='panel',values='reject')
    k_pair=flags.pivot(index=['panel','L'],columns='K',values='reject')
    ab_agree=int(ab_pair['A'].eq(ab_pair['B']).sum())
    k_agree=int(k_pair[5].eq(k_pair[6]).sum())
    beyond_mc='部分组合达到模拟分辨率下限，不能据相同修正p排序。' if result.exceedance_count.eq(0).any() else ''
    near_one=result[result.mc_95_low.lt(.01)&result.mc_95_high.ge(.01)]
    near_one_note='、'.join(f'{r.panel}-K{r.K}/L{r.L}' for r in near_one.itertuples())
    srows=[(f'{r.panel}-K{r.K}',r.L,f'{r.observed_W_alpha:.8g}',f'{r.exceedance_count}/1000',
            f'{r.p_plus_one:.6f}',f'[{r.mc_95_low:.6f}, {r.mc_95_high:.6f}]',
            f'{r.cv90:.4g} / {r.cv95:.4g} / {r.cv99:.4g}',r.failed_attempts) for r in result.itertuples()]
    report=f"""# Phase 4.2 循环区块 Bootstrap 与研究隔离检查

唯一主规格 **A-K5 在5%水平{r5_status}联合零Alpha假设**。共12个组合完成各50次pilot及1,000次正式有效抽样，5%与1%下分别有 {all5}/12 及 {all1}/12 个组合拒绝。12个月是预先设定的参照，6及24个月并列。Phase 4.1独立月份检验的四组加一修正p均为0.000999。

{table(['规格','L','观察 Wα','严格超越','修正p','95%精确MC区间','90/95/99%临界值','失败尝试'],srows)}

经验p为严格超越数除以1,000，修正p为含相等次数加一再除以1,001。区间是严格超越概率的精确二项区间，只反映模拟误差。零超越有正的区间上限。{beyond_mc} 在5%水平，同K同块长的A/B有 {ab_agree}/6 个配对判定一致，同面板同块长的K5/K6有 {k_agree}/6 个一致。95%模拟区间跨1%的组合为 {near_one_note or '无'}，这些组合在更严格阈值的结论受模拟精度限制。联合检验不提供单项特征显著性或可交易收益推断。

## 重抽样与求解核验

预先固定纯中心化循环区块方案。以各自冻结的非受限 E_t=N_tD_t 为单位先作分量等权中心化，再以独立均匀块起点循环抽取连续整月向量，拼接截到292个月。目标扰动为 E_centered,s/N_t，生成均值为 W_t B_U F_U,t。目标 W_t、N_t、权重和识别保持不变。本轮不用乘子。首尾相接是循环边界假设，独立块之间仍会截断较长滞后的依赖。6、12、24月分别使用49、25、13个源块，最后一个截尾。较长块更少，长依赖与尾部推断仍有有限样本限制。采用现有合成验证的循环中心化设计，未另跑块级 t5 版本。

求解使用研究目录内的等价批量因子方程适配器，保留现有Gamma方程、识别及安装包ALS循环。正式抽样前在12个组合的首个pilot上对照现有逐月实现，最大拟合系数差为 {max(r['coefficient_error'] for r in parity.values()):.3g}，最大 Wα 差为 {max(r['delta_W_alpha'] for r in parity.values()):.3g}。每个抽样均检查整向量源索引、两个起点及数值收敛。正式共 {fails} 次失败尝试，全部保留并按预定新种子重试。获选解最大固定点差 {start_errors.gap.max():.3g}。CSV列出将失败全部计作超越的压力上界，避免忽视数值选择。

## 隔离检查

当前根目录 {PROJECT}，研究身份为 Independent KPS-IPCA Characteristic-Dependent Alpha Test。结果仅写入本轮独立结果目录，代码和持续协议位于独立研究目录。检查前后验证 {complete['protected_files_checked']} 项哈希，涵盖冻结 Phase 3、4.1、A/B、运行共享数学实现和原策略保护清单。原策略七个保护文件全部一致。共享解释器以禁写字节码方式运行。未调用生产策略、面板构建、数据库写入或迁移项目。没有重做数据审计。历史 Gate D 保持 FAIL，条件研究放行仅适用本研究。

本轮完成区块敏感性后停止。若将研究发现应用于原策略，须按持续协议另行批准和设计实验。
"""
    (out/'PHASE42_BLOCK_BOOTSTRAP_REPORT.md').write_text(report,encoding='utf-8')
    save(out/'research_isolation_verification.json',dict(project=str(PROJECT),before_after_verified=True,
        protected_file_count=complete['protected_files_checked'],production_files=complete['production_hashes_verified'],
        protocol=str(CODE/'RESEARCH_ISOLATION_PROTOCOL.md'),protocol_sha256=sha(CODE/'RESEARCH_ISOLATION_PROTOCOL.md'),
        research_writes=[str(CODE/name) for name in ['AGENTS.md','RESEARCH_ISOLATION_PROTOCOL.md','run_phase42_block.py','report_phase42_block.py']],
        research_only=True,shared_source_write=False,gate_D='FAIL',outputs=str(out)))
    files=[dict(path=str(p.relative_to(out)),sha256=sha(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*'))
           if p.is_file() and p.name!='reproducibility_manifest.json']
    save(out/'reproducibility_manifest.json',dict(config=config,outputs=files,files_verified=True,
        finalizer_sha256=sha(__file__),pilot=pilot,formal_draws=12000,formal_failed_attempts=fails))
    assert all(sha(out/r['path'])==r['sha256'] for r in files)
    print(result.to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    main(parser.parse_args().output.resolve())
