"""Verify Phase 5 checkpoints and report missing-data and common-key effects."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest, rankdata
from threadpoolctl import threadpool_limits

from l18_core import coefficients
from run_phase5_robustness import BASE, CODE, MODES, PH41, PH42, PROJECT, get_frame, name_list, npz, source_draw, load, save, sha, verify

sys.stdout.reconfigure(encoding='utf-8')


def table(columns,rows):
    return '\n'.join(['| '+' | '.join(columns)+' |','| '+' | '.join(['---']*len(columns))+' |',
                      *['| '+' | '.join(map(str,r))+' |' for r in rows]])


def economic(a):
    result=dict(mean=a.mean(),mean_abs=np.abs(a).mean(),rms=np.sqrt(np.mean(a*a)),sd=a.std())
    result.update({f'p{p:02}':v for p,v in zip([1,5,10,25,50,75,90,95,99],np.percentile(a,[1,5,10,25,50,75,90,95,99]))})
    return result|{f'{k}_bps':v*10000 for k,v in result.items()}


def rank_group(a):
    rank=a.groupby(level=0).rank(method='first')
    size=a.groupby(level=0).transform('size')
    return np.floor(10*(rank-1)/size).astype(int)+1


def compare(left,right,contrast,series,datasets,params):
    a,b=series[left].align(series[right],join='inner')
    y=datasets[left].loc[a.index,'excess_return'].to_numpy(float)
    np.testing.assert_array_equal(y,datasets[right].loc[a.index,'excess_return'].to_numpy(float))
    yy=y@y
    aa,bb=rank_group(a),rank_group(b)
    row=dict(left=left,right=right,contrast=contrast,n=len(a),months=a.index.get_level_values(0).nunique(),
             alpha_Pearson=np.corrcoef(a,b)[0,1],alpha_Spearman=np.corrcoef(rankdata(a),rankdata(b))[0,1],
             alpha_difference_RMS=np.sqrt(np.mean((a-b)**2)),alpha_difference_RMS_bps=10000*np.sqrt(np.mean((a-b)**2)),
             same_month_decile=(aa==bb).mean(),top_decile_retention=(bb[aa==10]==10).mean(),
             bottom_decile_retention=(bb[aa==1]==1).mean())
    for side,label in [('left',left),('right',right)]:
        names,fit_dates,model=params[label]
        x=datasets[label].loc[a.index,names].to_numpy(float)
        ti=np.searchsorted(fit_dates,a.index.get_level_values(0).to_numpy())
        for kind,r in model.items():
            prediction=np.einsum('ij,ij->i',x,coefficients(r).T[ti])
            loss=float(np.square(y-prediction).sum())
            row[f'{side}_{kind}_SSE']=loss
            row[f'{side}_{kind}_R2']=1-loss/yy
    return row


def summarize_bootstrap(out,config,observed):
    attempts=[];start_rows=[]
    for name,stream in config['streams'].items():
        if name=='M1':continue
        for method in MODES:
            for stage,n in [('pilot',50),('formal',1000)]:
                folder=out/'checkpoints'/name/method/stage
                rows=[r for p in sorted(folder.glob('*.json')) for r in load(p)]
                assert sorted(r['draw'] for r in rows if r['valid'])==list(range(n))
                for row in rows:
                    assert (row['panel'],row['stream'],row['method'],row['stage'])==(name,stream,method,stage)
                    key,_,_,digest=source_draw(stream,method,stage,row['draw'],row['attempt'],292)
                    assert row['seed_entropy']==key and row['draw_sha256']==digest
                    assert len(row['starts'])==2 and sum(x['selected'] for x in row['starts'])==int(row['valid'])
                    meta={k:v for k,v in row.items() if k!='starts'}
                    attempts.append(meta)
                    start_rows.extend({k:v for k,v in meta.items() if k not in ('W_alpha','objective')}|s for s in row['starts'])
    d=pd.DataFrame(attempts)
    assert d.draw_sha256.is_unique
    pd.DataFrame(start_rows).to_csv(out/'bootstrap_convergence.csv',index=False)
    formal=d[d.stage.eq('formal')&d.valid].copy()
    for method,folder,file in [('iid',PH41,'bootstrap_statistics.parquet'),('block12',PH42,'block_bootstrap_statistics.parquet')]:
        x=pd.read_parquet(folder/file)
        g=x[x.panel.eq('A')&x.K.eq(5)]
        if method=='block12':g=g[g.L.eq(12)]
        assert len(g)==1000
        np.testing.assert_allclose(g.observed_W_alpha,observed['M1'],rtol=0,atol=1e-15)
        frozen=g[['draw','W_alpha']].assign(panel='M1',method=method,stage='frozen_formal_reuse',valid=True)
        formal=pd.concat([formal,frozen],ignore_index=True)
    formal['observed_W_alpha']=formal.panel.map(observed)
    formal.to_parquet(out/'bootstrap_statistics.parquet',index=False)
    d[d.stage.eq('pilot')].to_parquet(out/'bootstrap_pilot_statistics.parquet',index=False)
    rows=[]
    for (name,method),g in formal.groupby(['panel','method']):
        obs=observed[name]
        c=int(g.W_alpha.gt(obs).sum());tie=int(g.W_alpha.eq(obs).sum())
        n=len(g);assert n==1000
        ci=binomtest(c,n).proportion_ci(method='exact')
        cv=g.W_alpha.quantile([.9,.95,.99]).to_numpy()
        if name=='M1':
            path=PH41/'bootstrap_inference_summary.csv' if method=='iid' else PH42/'block_bootstrap_inference_summary.csv'
            s=pd.read_csv(path)
            s=s[s.panel.eq('A')&s.K.eq(5)]
            if method=='block12':s=s[s.L.eq(12)]
            failed=int(s['formal_failed_attempts' if method=='iid' else 'failed_attempts'].iloc[0])
            assert c==s.exceedance_count.iloc[0]
        else:
            failed=int((d.panel.eq(name)&d.stage.eq('formal')&d.method.eq(method)&~d.valid).sum())
        tilde=(c+.5)/(n+1)
        rows.append(dict(panel=name,method=method,B=n,observed_W_alpha=obs,exceedances=c,ties=tie,p_empirical=c/n,
                         p_adjusted=(1+c+tie)/(n+1),mc_95_low=ci.low,mc_95_high=ci.high,mc_se_stabilized=np.sqrt(tilde*(1-tilde)/n),
                         cv90=cv[0],cv95=cv[1],cv99=cv[2],failed_attempts=failed,
                         worst_case_all_failures_exceed=(c+tie+failed)/(n+failed),
                         source='Phase 4 frozen A-K5' if name=='M1' else 'Phase 5 new'))
    stats=pd.DataFrame(rows)
    for alias,source in config['aliases'].items():
        stats=pd.concat([stats,stats[stats.panel.eq(source)].assign(panel=alias,source=f'Exact input alias of {source}')],ignore_index=True)
    stats.to_csv(out/'bootstrap_inference_summary.csv',index=False)
    return stats,len(start_rows)


def main(out):
    assert Path.cwd().resolve()==PROJECT and sys.dont_write_bytecode and out.parent==BASE
    config=load(out/'phase5_config.json')
    finish=load(out/'formal_complete.json')
    observed=load(out/'observed_statistics.json')
    assert sha(CODE/'run_phase5_robustness.py')==config['runner_sha256'] and config['gate_D']==finish['gate_D']=='FAIL'
    verify(config['protected_files'])
    assert all(sha(r['path'])==r['sha256'] for r in config['panels'].values())
    native=pd.read_csv(out/'model_fit_summary.csv')
    # Resume-safe aggregation, with no second alias expansion.
    native=native[~native.panel.isin(config['aliases'])]
    frozen_m0=pd.read_csv(Path(config['reuse']['M0_fit'])/'identification_diagnostics.csv')
    for match in frozen_m0[frozen_m0.K.eq(5)].itertuples():
        native.loc[native.panel.eq('M0')&native.model.eq(match.model),'ident_fitted_error']=match.ident_fitted_error
    fit_starts=[]
    for name,group in native.groupby('panel'):
        directory=Path(group.fit_path.iloc[0]).parent
        path=directory/('convergence_diagnostics.csv' if name=='M0' else 'convergence.csv')
        t=pd.read_csv(path)
        if 'K' in t:
            t=t[t.K.eq(5)]
        fit_starts.append(t.assign(panel=name,source_path=str(path)))
    pd.concat(fit_starts,ignore_index=True).to_csv(out/'model_convergence_diagnostics.csv',index=False)
    fits=native.copy()
    for alias,source in config['aliases'].items():
        fits=pd.concat([fits,native[native.panel.eq(source)].assign(panel=alias,reused=True)],ignore_index=True)
    fits.to_csv(out/'model_fit_summary.csv',index=False)
    datasets={};params={};series={};econ=[]
    for name,info in config['panels'].items():
        names=name_list(name)
        f=get_frame(info['path'],names)
        datasets[name]=f
        run=fits[fits.panel.eq(name)]
        models={r.model:npz(r.fit_path) for r in run.itertuples()}
        dates=npz(run.moments_path.iloc[0])['dates']
        params[name]=(names,dates,models)
        v=pd.Series(f[names].to_numpy(float)@models['unrestricted']['G'][:,-1],index=f.index)
        series[name]=v[f.label_available]
        for sample,a in [('formation',v),('estimation',series[name])]:
            econ.append(dict(panel=name,sample=sample,n=len(a),**economic(a.to_numpy())))
    economics=pd.DataFrame(econ)
    economics.to_csv(out/'alpha_economic_magnitude.csv',index=False)
    contrasts=[('M1','M0','historical_identity_plus_processing'),('M1','M2','industry_month_imputation'),('M1','M4','exclude_accr_bs')]
    for m in ('M3_A','M3_B'):
        contrasts+=[('M1',f'M1_common_{m}','selection_refit'),(f'M1_common_{m}',m+'_fixed_M1','same_input_verification'),
                    (m+'_fixed_M1',m+'_restandardized','restandardization'),
                    ('M1',m+'_restandardized','selection_and_restandardization')]
    contrasts += [('M1','M1_common_M5','selection_refit'),('M1_common_M5','M5','rd_at_missing_policy'),
                  ('M1','M5','selection_and_rd_at_missing_policy')]
    compared=pd.DataFrame([compare(*contrast,series,datasets,params) for contrast in contrasts])
    compared.to_csv(out/'common_sample_comparison.csv',index=False)
    infer,nstarts=summarize_bootstrap(out,config,observed)
    for alias,source in config['aliases'].items():observed[alias]=observed[source]
    ip=fits.pivot(index='panel',columns='model',values=['SSE','R2'])
    ip.columns=['_'.join(c) for c in ip.columns]
    ip['incremental_SSE']=ip.SSE_restricted-ip.SSE_unrestricted
    ip['incremental_R2']=ip.R2_unrestricted-ip.R2_restricted
    ip['W_alpha']=pd.Series(observed)
    ip=ip.join(economics[economics['sample'].eq('estimation')].set_index('panel')[['n','mean_bps','mean_abs_bps','rms_bps','p05_bps','p95_bps']])
    for method in MODES:
        s=infer[infer.method.eq(method)].set_index('panel')
        ip=ip.join(s[['p_adjusted','mc_95_low','mc_95_high','exceedances','failed_attempts']].add_prefix(method+'_'))
    ip.to_csv(out/'missing_data_sensitivity.csv')
    inventory=pd.read_csv(out/'panel_comparison.csv')
    parity=load(out/'pilot_solver_parity.json')
    rtable=[]
    for name,r in ip.iterrows():
        rtable.append((name,int(r.n),f'{r.R2_restricted:.6f}',f'{r.R2_unrestricted:.6f}',f'{r.incremental_R2:.6g}',
                       f'{r.W_alpha:.6g}',f'{r.mean_bps:.2f}',f'{r.mean_abs_bps:.2f}',f'{r.rms_bps:.2f}',
                       f'{r.iid_p_adjusted:.6f}',f'{r.block12_p_adjusted:.6f}'))
    ctable=[(r.left,r.right,r.n,f'{r.alpha_Pearson:.5f}',f'{r.alpha_Spearman:.5f}',f'{r.alpha_difference_RMS_bps:.3f}',
             f'{r.same_month_decile:.2%}',f'{r.right_unrestricted_R2-r.left_unrestricted_R2:+.6g}') for r in compared.itertuples()]
    def status(name):
        r=ip.loc[name]
        return f"IID p={r.iid_p_adjusted:.6f}，Block12 p={r.block12_p_adjusted:.6f}"
    not5=ip.index[(ip.iid_p_adjusted>=.05)|(ip.block12_p_adjusted>=.05)].tolist()
    thresholds=infer[infer.mc_95_low.lt(.05)&infer.mc_95_high.ge(.05)]
    uncertain='、'.join(f'{r.panel}/{r.method}' for r in thresholds.itertuples()) or '无'
    cidx=compared.set_index(['left','right'])
    effects=[]
    for m in ('M3_A','M3_B'):
        s=cidx.loc[('M1',f'M1_common_{m}')]
        t=cidx.loc[(m+'_fixed_M1',m+'_restandardized')]
        effects.append(f'{m}的同键样本重估差为 {s.alpha_difference_RMS_bps:.2f} bp/月，重标准化差为 {t.alpha_difference_RMS_bps:.2f} bp/月。')
    m5=cidx.loc[('M1_common_M5','M5')]
    report=f"""# Phase 5 K5 缺失数据稳健性

主规格为冻结 M1／Panel A，{status('M1')}。全套比较使用A的有效收益资格，B只保留为此前独立敏感性证据。5%水平下，至少一种方法未拒绝的规格为 {', '.join(not5) or '无'}。95%模拟区间跨过5%的组合为 {uncertain}。

{table(['面板','有标签数','Restricted R²','Unrestricted R²','增量R²','观察Wα','平均 bp/月','平均绝对 bp/月','RMS bp/月','IID修正p','Block12修正p'],rtable)}

## 共同样本分解

{table(['左','右','共同键','Pearson','Spearman','Alpha差RMS bp/月','同月同十分位','非受限R²右减左'],ctable)}

- M2 与M1共享783,228个估计键，对照保持收益与研发口径，改变缺失基本面中位数插补池。{status('M2')}。
- M3-A/B的Fixed-M1与各自的M1共同样本具有完全相同的估计输入，复用同一估计与零分布。将M1全样本估计带到共同键与同键重估对照，量化样本选择与重新拟合；Fixed-M1与Restandardized在同一键上量化重做截面变换的影响。{''.join(effects)} 严格完整案例的两版本 {status('M3_A_fixed_M1')}；{status('M3_A_restandardized')}。允许BM原回退的两版本 {status('M3_B_fixed_M1')}；{status('M3_B_restandardized')}。完整案例可能存在非随机选择。
- M4 与M1共享估计键，只删除 accr_bs。{status('M4')}。由于特征维度改变，经济Alpha比较以共同键拟合个股Alpha为准。
- M5 与其冻结变换的M1共同样本区分样本作用与研发缺失处理。只有一项形成特征 rd_at 可变，同键Alpha差异 RMS 为 {m5.alpha_difference_RMS_bps:.2f} bp/月。M5 {status('M5')}，控制 {status('M1_common_M5')}。
- M0为历史原始面板，{status('M0')}。它与M1还存在公司身份修复等差异，不能把对照全部归因于插补。

## 数值方法与隔离

K5，原N_t权重，无惩罚。观测估计三起点为0、101、202，M0及M1复用已验证版本的拟合与已锁定矩，独立BLAS重算允差为1e-12。样本键、年月和标签值精确核对。其余观测模型均取通过数值门的最小SSE解。Bootstrap双起点、tol=1e-8、max_iter=2000，按现行三尝试及失败率上限执行。用于抽样的独立批量求解适配器在18列及19列pilot的对照中最大拟合系数差 {max(v['max_fitted_coefficient_error'] for v in parity.values()):.3g}。IID采用各自 E_s/N_t 与标准化t5，Block12用各自中心化整月E循环抽取，不加乘子。Phase 4严格匹配的M1分布原样复用。M0的旧IID起点诊断门不同，本轮按统一门重跑。精确区间针对严格超越概率；加一修正用大于等于的次数。压力上界把未通过尝试计为超越。正式新抽样 {finish['new_draws']:,} 次，冻结A-K5复用 {finish['reused_draws']:,} 次。完整案例控制别名不计入新增模拟。

联合p值比较反映模型条件下的统计证据。跨M3标准化或M4维度不直接比较Wα作为经济量级，也不据p值选择插补政策。R²分母是未中心化Σr²。个股Alpha为样本内月度拟合，既无单项显著性含义，也无可交易绩效含义。

重新核验 {finish['protected_count']} 项受保护哈希，包括Phase 4.2继承的253项、Phase 4.2完整结果、M0–M5和原策略七个文件；历史Gate D为FAIL，独立条件研究放行。生产策略、原数据、APtree和冻结结果未改动。
"""
    (out/'PHASE5_MISSING_DATA_ROBUSTNESS_REPORT.md').write_text(report,encoding='utf-8')
    (out/'NEXT_STAGE_HANDOFF.md').write_text("""# 后续阶段交接

Phase 5 K5稳健性完成。固定 M1／A-K5 为主结果，保留各完整案例与再标准化面板结果。K6跨面板及K4/K8为预设扩展，需按下一轮授权范围执行，不据本轮显著性挑选。L36、OOS回测及组合优化尚未进入本研究步骤。原策略的潜在应用须按独立研究隔离协议另行批准。历史Gate D保持FAIL。
""",encoding='utf-8')
    save(out/'research_isolation_check.json',dict(project=str(PROJECT),gate_D='FAIL',conditional_research_release=True,
         before_after_hashes_verified=finish['protected_count'],production_hashes=finish['production'],
         output=str(out),protocol=str(CODE/'RESEARCH_ISOLATION_PROTOCOL.md'),
         runner_writes=config['write_scope'],shared_code_modified=False))
    files=[dict(path=str(p.relative_to(out)),sha256=sha(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*'))
           if p.is_file() and p.name!='reproducibility_manifest.json']
    save(out/'reproducibility_manifest.json',dict(config=config,files=files,unique_draws=finish['new_draws']+finish['reused_draws'],
         regenerated_start_logs=nstarts,report_sha256=sha(__file__),protected_verified=True))
    assert all(sha(out/r['path'])==r['sha256'] for r in files)
    print(ip[['iid_p_adjusted','block12_p_adjusted','rms_bps']].to_string())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    with threadpool_limits(limits=1):
        main(parser.parse_args().output.resolve())
