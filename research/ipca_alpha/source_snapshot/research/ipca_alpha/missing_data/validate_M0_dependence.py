"""Read-only M0 reproduction and descriptive dependence diagnostics; no fitting."""
import sys,os,json,hashlib
from pathlib import Path
R=Path(__file__).resolve().parents[3];sys.path.insert(0,str(R/'research/ipca_alpha'))
from config import ROOT
import numpy as np,pandas as pd
from scipy.stats import beta
from statsmodels.tsa.stattools import acf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.multitest import multipletests
from threadpoolctl import threadpool_limits
B=R/'results/independent_ipca_alpha/l18_alpha_test';O=R/'results/independent_ipca_alpha/phase3a_inference_validation'
os.environ['MPLCONFIGDIR']=str(O/'mplconfig')
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif']=['Microsoft YaHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False

def main():
 frozen=json.loads((O/'M0_frozen_inventory.json').read_text());old=json.loads((B/'reproducibility_manifest.json').read_text())
 integrity=[]
 for name,meta in old['output_fingerprints'].items():
  h=hashlib.sha256((B/name).read_bytes()).hexdigest();integrity.append(dict(item=name,kind='M0_output',match=h==meta['sha256']));assert h==meta['sha256'],name
 for name,h in old['research_code_hashes'].items():assert hashlib.sha256((R/name).read_bytes()).hexdigest()==h,name
 panel=R/'results/independent_ipca_alpha/phase2/l18_panel.parquet';expected=pd.read_csv(panel.parent/'l18_panel_summary.csv').sha256.iloc[0];assert hashlib.sha256(panel.read_bytes()).hexdigest()==expected
 pd.DataFrame(integrity).to_csv(O/'M0_integrity_checks.csv',index=False)
 d=pd.read_parquet(panel);d=d[d.label_available].sort_values(['formation_date','permno']);names=json.loads((B/'model_specification.json').read_text())['instruments'];X=d[names].to_numpy(float);y=d.excess_return.to_numpy(float);dates=pd.DatetimeIndex(sorted(d.formation_date.unique()));ti=dates.get_indexer(d.formation_date)
 moments=np.load(B/'moments.npz');Q,W,N=[moments[k] for k in ['Q','W','N']];assert int(N.sum())==len(y)
 nrows=[];acfrows=[];lbrows=[];econ=[];resids={};factorrows=[]
 for K in [5,6,4,8]:
  for kind in ['restricted','unrestricted']:
   m=np.load(B/f'fit_K{K}_{kind}.npz');G,F=m['G'],m['F'];a=G[:,K] if kind=='unrestricted' else np.zeros(19);C=G[:,:K]@F+a[:,None]
   pred=np.sum((X@G[:,:K])*F[:,ti].T,axis=1)+X@a;pre=X@(G[:,:K]@F.mean(1)+a);res=y-pred
   sse=np.sum(res**2);r2=1-sse/np.sum(y**2);pr2=1-np.sum((y-pre)**2)/np.sum(y**2)
   managed=W.transpose(2,0,1)@C.T[:,:,None];managed=managed[:,:,0].T;mp=W.transpose(2,0,1)@(G[:,:K]@F.mean(1)+a)[:,None];mp=mp[:,:,0].T
   nrows.append(dict(K=K,model=kind,SSE=sse,stock_Total_R2=r2,stock_Predictive_R2=pr2,managed_Total_R2=1-np.sum((Q-managed)**2)/np.sum(Q**2),managed_Predictive_R2=1-np.sum((Q-mp)**2)/np.sum(Q**2)))
   if kind=='unrestricted':
    alpha=X@a;v=pd.read_csv(B/'bootstrap_distribution.csv');v=v[v.K==K];obs=float(a@a);gt=int((v.W_alpha>obs).sum());ge=int((v.W_alpha>=obs).sum());nn=len(v);assert nn==1000 and v.draw.nunique()==1000
    econ.append(dict(K=K,W_alpha=obs,p_empirical=gt/nn,p_corrected=(1+ge)/(nn+1),exact95_low=0 if gt==0 else beta.ppf(.025,gt,nn-gt+1),exact95_high=1 if gt==nn else beta.ppf(.975,gt+1,nn-gt),B=nn,gt=gt,ge=ge,alpha_RMS=np.sqrt(np.mean(alpha**2))))
    if K in [5,6]:
     D=Q-managed;resids[K]=D;np.savez_compressed(O/f'M0_residual_vectors_K{K}.npz',D=D,N=N,dates=dates.to_numpy(),D_unnormalized=D*N,null_Q=np.einsum('ijt,jt->it',W,G[:,:K]@F))
     series=[('managed_residual',names[j],D[j]) for j in range(19)]+[('factor',f'F{j+1}',F[j]) for j in range(K)]
     am=pd.DataFrame({'t':ti,'alpha':alpha}).groupby('t').alpha.agg(['mean','std']);rms=pd.DataFrame({'t':ti,'a2':alpha**2}).groupby('t').a2.mean()**.5
     series += [('fitted_alpha','mean',am['mean'].to_numpy()),('fitted_alpha','cs_std',am['std'].to_numpy()),('fitted_alpha','rms',rms.to_numpy())]
     for family,name,z in series:
      for squared in [False,True]:
       z0=z*z if squared else z;ac=acf(z0,nlags=24,fft=False)
       for lag in range(1,25):acfrows.append(dict(K=K,family=family,series=name,squared=squared,lag=lag,acf=ac[lag]))
       lb=acorr_ljungbox(z0,lags=[6,12,24],model_df=0,return_df=True)
       for lag,row in lb.iterrows():lbrows.append(dict(K=K,family=family,series=name,squared=squared,lag=lag,LB=row.lb_stat,p_value=row.lb_pvalue))
     # Persistent securities only; descriptive survivor-selected pairwise correlations.
     rr=pd.DataFrame({'date':d.formation_date.to_numpy(),'permno':d.permno.to_numpy(),'residual':res})
     ids=rr.groupby('permno').size().sort_values(ascending=False).head(100).index;wide=rr[rr.permno.isin(ids)].pivot(index='date',columns='permno',values='residual');corr=wide.corr(min_periods=60)
     pair=corr.to_numpy()[np.triu_indices(len(corr),1)];pair=pair[np.isfinite(pair)]
     pd.DataFrame({'pairwise_correlation':pair}).to_csv(O/f'stock_residual_pair_correlations_K{K}.csv',index=False)
     eig=np.linalg.eigvalsh(np.cov(D));factorrows.append(dict(K=K,n_persistent_stocks=len(ids),n_pairs=len(pair),mean_pair_corr=pair.mean(),mean_abs_pair_corr=np.abs(pair).mean(),positive_fraction=(pair>0).mean(),moment_pc1_variance_share=eig[-1]/eig.sum()))
     pd.DataFrame(np.corrcoef(D),index=names,columns=names).to_csv(O/f'managed_residual_cross_correlation_K{K}.csv')
 prior=pd.read_csv(B/'alpha_test_summary.csv');prior_econ=pd.read_csv(B/'alpha_economic_magnitude.csv')
 for row in econ:
  ref=prior[prior.K==row['K']].iloc[0]
  for new,oldcol in [('W_alpha','W_observed'),('p_empirical','p_paper'),('p_corrected','p_adjusted'),('exact95_low','mc_ci95_lower'),('exact95_high','mc_ci95_upper')]:assert abs(row[new]-ref[oldcol])<1e-12
  assert abs(row['alpha_RMS']-prior_econ[prior_econ.K==row['K']].rms.iloc[0])<1e-12
 bs=pd.read_csv(B/'bootstrap_distribution.csv');logs=pd.read_csv(B/'bootstrap_diagnostics.csv');assert bs.valid.all() and len(bs)==4000 and not bs.duplicated(['K','draw']).any()
 for row in logs.itertuples():
  seed=int(np.random.SeedSequence([20261203,int(row.K),int(row.draw),int(row.attempt),0]).generate_state(1)[0]);assert seed==row.seed
 (O/'M0_seed_checkpoint_checks.json').write_text(json.dumps(dict(valid_draws=4000,attempts=len(logs),failed_attempts=int((~logs.valid).sum()),seeds_reconstructed=True,all_4K_metrics_reproduced=True),indent=2),encoding='utf-8')
 pd.DataFrame(nrows).to_csv(O/'M0_R2_SSE_reproduction.csv',index=False);pd.DataFrame(econ).to_csv(O/'M0_alpha_test_reproduction.csv',index=False)
 refs=pd.read_csv(B/'model_fit_summary.csv').merge(pd.DataFrame(nrows),on=['K','model'],suffixes=('_old','_new'))
 for col in ['SSE','stock_Total_R2','stock_Predictive_R2','managed_Total_R2','managed_Predictive_R2']:assert np.max(abs(refs[col+'_old']-refs[col+'_new']))<1e-7
 pd.DataFrame(factorrows).to_csv(O/'cross_sectional_dependence.csv',index=False)
 aa=pd.DataFrame(acfrows);aa.to_csv(O/'dependence_acf.csv',index=False);ll=pd.DataFrame(lbrows)
 ll['q_BH_descriptive']=np.nan
 for _,idx in ll.groupby(['K','family']).groups.items():ll.loc[idx,'q_BH_descriptive']=multipletests(ll.loc[idx,'p_value'],method='fdr_bh')[1]
 ll.to_csv(O/'ljung_box_diagnostics.csv',index=False)
 fig,axes=plt.subplots(2,2,figsize=(12,8))
 for j,K in enumerate([5,6]):
  for z,squared in enumerate([False,True]):
   ax=axes[j,z];a=aa[(aa.K==K)&(aa.family=='managed_residual')&(aa.squared==squared)].pivot(index='series',columns='lag',values='acf');im=ax.imshow(a,aspect='auto',vmin=-.6,vmax=.6,cmap='RdBu_r');ax.set_title(f'K={K} D'+('平方' if squared else '')+' ACF');ax.set_yticks(range(len(a)));ax.set_yticklabels(a.index,fontsize=8);ax.set_xticks([0,5,11,23]);ax.set_xticklabels([1,6,12,24]);ax.set_xlabel('滞后月数');fig.colorbar(im,ax=ax,shrink=.7)
 fig.tight_layout();fig.savefig(O/'residual_acf_heatmap.png',dpi=170);plt.close(fig)
 report='# M0 冻结复核与时间依赖报告\n\nPASS：原面板SHA、原结果清单及原研究代码hash匹配。所有复核输出仅写新目录。\n\n经验p=0表示1000个观测中没有bootstrap统计量超过W观测值；修正p=1/1001=0.000999；95%Clopper–Pearson区间[0,0.003682]。插件式标准误sqrt(p(1-p)/B)=0不能解释为零Monte Carlo不确定性。\n\n'
 report+=pd.DataFrame(econ).to_csv(index=False)+'\n\nK5/K6完整D_t及未归一化N_tD_t已保存，不按股票单独抽样。ACF与平方ACF、LB(6/12/24)以及BH描述性q值见csv；LB参考分布未对估计载荷或跨序列依赖作精确校正，只是诊断，不能当独立性证明。因子依赖或慢特征导致的alpha持续性不能直接等同残差依赖。\n\n'
 report+='| K | D原值LB24 p<.05项 | D平方LB24 p<.05项 |\n|---|---|---|\n'
 for K in [5,6]:
  tt=ll[(ll.K==K)&(ll.family=='managed_residual')&(ll.lag==24)];report+=f'| {K} | {int(((~tt.squared)&(tt.p_value<.05)).sum())}/19 | {int((tt.squared&(tt.p_value<.05)).sum())}/19 |\n'
 report+='\n横截面诊断另包含最长存续100只证券的pairwise残差相关，存在幸存者选择，仅为描述；不据此重构或独立重抽样股票残差。M0均值DGP实际为W B_U F_U（非受限拟合去alpha），不是受限拟合参数；后者仅列未批准敏感性。\n'
 (O/'residual_temporal_dependence_report.md').write_text(report,encoding='utf-8')
 print(pd.DataFrame(econ).to_string(index=False));print('M0 FREEZE / DIRECT REPRODUCTION / DEPENDENCE DONE')
if __name__=='__main__':
 with threadpool_limits(limits=1):main()
