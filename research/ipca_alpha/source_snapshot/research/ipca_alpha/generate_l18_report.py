from l18_core import *
from pathlib import Path
import pandas as pd,json,hashlib,platform,importlib.metadata,subprocess,sys
from scipy.stats import beta
from statsmodels.stats.multitest import multipletests
import os
os.environ.setdefault('MPLCONFIGDIR',str(OUT/'mplconfig'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif']=['Microsoft YaHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False

def main():
 fitdata=pd.read_csv(OUT/'model_fit_summary.csv');b=pd.read_csv(OUT/'bootstrap_distribution.csv');logs=pd.read_csv(OUT/'bootstrap_diagnostics.csv');rows=[]
 for K in [5,6,4,8]:
  x=b[b.K==K];assert len(x)==1000 and x.draw.nunique()==1000 and x.valid.all()
  obs=float(fitdata[(fitdata.K==K)&(fitdata.model=='unrestricted')].W_alpha.iloc[0]);v=x.W_alpha.to_numpy();gt=int((v>obs).sum());ge=int((v>=obs).sum());B=len(v);p=gt/B
  lo=0. if gt==0 else beta.ppf(.025,gt,B-gt+1);hi=1. if gt==B else beta.ppf(.975,gt+1,B-gt)
  rows.append(dict(K=K,primary=K==5,B=B,W_observed=obs,count_gt=gt,count_ge=ge,p_paper=p,p_adjusted=(1+ge)/(B+1),critical90=np.quantile(v,.9),critical95=np.quantile(v,.95),critical99=np.quantile(v,.99),mc_standard_error=np.sqrt(p*(1-p)/B),mc_ci95_lower=lo,mc_ci95_upper=hi,failed_attempts=int(((logs.K==K)&(~logs.valid)).sum())))
 test=pd.DataFrame(rows);test['failure_worstcase_p_low']=test.count_gt/(test.B+test.failed_attempts);test['failure_worstcase_p_high']=(test.count_gt+test.failed_attempts)/(test.B+test.failed_attempts);test['holm_across_K_secondary_only']=multipletests(test.p_adjusted,method='holm')[1];test.to_csv(OUT/'alpha_test_summary.csv',index=False)
 # Unnormalized managed R2 supplement makes the N_t convention explicit.
 mom=np.load(OUT/'moments.npz');Q,W,N=[mom[x] for x in ['Q','W','N']];supp=[]
 for K in [5,6,4,8]:
  for kind in ['restricted','unrestricted']:
   f=np.load(OUT/f'fit_K{K}_{kind}.npz');G,F=f['G'],f['F'];C=G[:,:K]@F+(G[:,K,None] if kind=='unrestricted' else 0);P=G[:,:K]@np.repeat(F.mean(1)[:,None],len(N),1)+(G[:,K,None] if kind=='unrestricted' else 0)
   supp.append(dict(K=K,model=kind,managed_unnormalized_Total_R2=1-np.sum(((Q-np.einsum('ijt,jt->it',W,C))*N)**2)/np.sum((Q*N)**2),managed_unnormalized_Predictive_R2=1-np.sum(((Q-np.einsum('ijt,jt->it',W,P))*N)**2)/np.sum((Q*N)**2)))
 pd.DataFrame(supp).to_csv(OUT/'managed_unnormalized_R2_supplement.csv',index=False)
 for metric,title,filename in [('Total_R2','样本内 Total R²','total_r2.png'),('Predictive_R2','样本内 Predictive R²','predictive_r2.png')]:
  fig,axes=plt.subplots(1,2,figsize=(11,4))
  for ax,scope,label in zip(axes,['stock','managed'],['逐股','管理组合（归一化Q）']):
   piv=fitdata.pivot(index='K',columns='model',values=scope+'_'+metric).sort_index()*100;piv.plot.bar(ax=ax,color=['#527da8','#d49342']);ax.set_title(label);ax.set_ylabel('解释比例（%）');ax.get_legend().remove();ax.grid(axis='y',alpha=.2)
  fig.suptitle(title);fig.legend(axes[0].get_legend_handles_labels()[0],['受限','非受限'],loc='upper center',bbox_to_anchor=(.5,.93),ncol=2,frameon=False);fig.tight_layout(rect=[0,0,1,.84]);fig.savefig(OUT/filename,dpi=170);plt.close(fig)
 fig,axes=plt.subplots(2,2,figsize=(11,7))
 for ax,K in zip(axes.flat,[5,6,4,8]):
  row=test[test.K==K].iloc[0];ax.hist(b[b.K==K].W_alpha,bins=40,color='#527da8',alpha=.8);ax.axvline(row.W_observed,color='#b64034',lw=2,label='观测统计量');ax.set_title(f'K={K}'+('（唯一主检验）' if K==5 else ''));ax.set_xlabel('W_alpha');ax.legend()
 fig.tight_layout();fig.savefig(OUT/'bootstrap_null.png',dpi=170);plt.close(fig)
 fig,ax=plt.subplots(figsize=(7,4));t=test.sort_values('K');ax.errorbar(t.K,t.p_paper,yerr=[t.p_paper-t.mc_ci95_lower,t.mc_ci95_upper-t.p_paper],fmt='o',capsize=4);ax.axhline(.05,ls='--',color='gray');ax.set_ylim(0,max(.1,float(t.mc_ci95_upper.max())*1.2));ax.set_xticks([4,5,6,8]);ax.set(xlabel='K（5为主检验）',ylabel='经验p值与Monte Carlo 95%区间');fig.tight_layout();fig.savefig(OUT/'p_values.png',dpi=170);plt.close(fig)
 gam=pd.read_csv(OUT/'gamma_alpha.csv');fig,axes=plt.subplots(2,2,figsize=(13,9))
 for ax,K in zip(axes.flat,[5,6,4,8]):
  g=gam[gam.K==K];ax.barh(g.characteristic,g.coefficient*10000,color='#527da8');ax.set_title(f'K={K}');ax.set_xlabel('截距载荷（bp / instrument单位，描述性）');ax.axvline(0,color='gray',lw=.7)
 fig.tight_layout();fig.savefig(OUT/'gamma_alpha_descriptive.png',dpi=170);plt.close(fig)
 am=pd.read_csv(OUT/'alpha_monthly.csv',parse_dates=['formation_date']);fig,axes=plt.subplots(2,1,figsize=(12,7),sharex=True)
 for ax,K in zip(axes,[5,6]):
  a=am[am.K==K];ax.fill_between(a.formation_date,a.q05*10000,a.q95*10000,alpha=.2,color='#527da8',label='月内截面5–95%');ax.plot(a.formation_date,a['mean']*10000,color='#b64034',label='月内截面均值');ax.axhline(0,color='gray',lw=.7);ax.set_title(f'K={K} 拟合条件alpha（月度bp）');ax.legend()
 fig.tight_layout();fig.savefig(OUT/'monthly_alpha.png',dpi=170);plt.close(fig)
 econ=pd.read_csv(OUT/'alpha_economic_magnitude.csv');table=[]
 incremental=[]
 for k in [5,6,4,8]:
  rr=fitdata[(fitdata.K==k)&(fitdata.model=='restricted')].iloc[0];uu=fitdata[(fitdata.K==k)&(fitdata.model=='unrestricted')].iloc[0]
  incremental.append(dict(K=k,SSE_reduction=rr.SSE-uu.SSE,relative_SSE_reduction=(rr.SSE-uu.SSE)/rr.SSE,stock_Total_R2_gain=uu.stock_Total_R2-rr.stock_Total_R2,stock_Predictive_R2_gain=uu.stock_Predictive_R2-rr.stock_Predictive_R2,managed_Total_R2_gain=uu.managed_Total_R2-rr.managed_Total_R2,managed_Predictive_R2_gain=uu.managed_Predictive_R2-rr.managed_Predictive_R2))
 pd.DataFrame(incremental).to_csv(OUT/'incremental_fit.csv',index=False)
 for K in [5,6,4,8]:
  r=fitdata[(fitdata.K==K)&(fitdata.model=='restricted')].iloc[0];u=fitdata[(fitdata.K==K)&(fitdata.model=='unrestricted')].iloc[0];p=test[test.K==K].iloc[0]
  table.append(f'| {K} | {100*r.stock_Total_R2:.4f}% | {100*u.stock_Total_R2:.4f}% | {100*r.stock_Predictive_R2:.4f}% | {100*u.stock_Predictive_R2:.4f}% | {p.W_observed:.8g} | {p.p_paper:.4f} | {p.p_adjusted:.4f} | [{p.mc_ci95_lower:.4f}, {p.mc_ci95_upper:.4f}] |')
 p5=test[test.K==5].iloc[0];p6=test[test.K==6].iloc[0]
 decision='拒绝' if p5.p_adjusted<.05 else '不能拒绝'
 text='# L18 独立 IPCA 特征相关 alpha 检验\n\n## 主结论\n\nK=5 是唯一事先指定的主检验。1000次有效bootstrap下，经验p='+str(p5.p_paper)+'，有限样本修正p='+str(p5.p_adjusted)+'；在5%水平'+decision+' Gamma_alpha=0。K=6稳健性修正p='+str(p6.p_adjusted)+'。不能据此推断单个系数显著，或声称可交易alpha。其他K仅为敏感性证据，不择优汇报。\n\n## KPS式样本内结果表\n\n| K | 受限Total R² | 非受限Total R² | 受限Predictive R² | 非受限Predictive R² | W_alpha | 经验p | 修正p | MC 95%区间 |\n|---|---|---|---|---|---|---|---|---|\n'+'\n'.join(table)+'\n\n逐股R²分母是未中心化sum(r_excess²)。K5的Total R²增加约0.0402个百分点、Predictive R²增加约0.0514个百分点；K6分别增加约0.0389和0.0493个百分点。统计拒绝与解释力增量大小需要分开判断，完整增量和SSE降幅见incremental_fit.csv。Predictive R²将潜在因子替换为其样本时间均值；均为样本内，绝非OOS。管理组合归一化Q的未中心化R²见model_fit_summary.csv，未归一化Z′r版本另存补充文件，不能混用分母。\n\n'
 managed_table='| K | 受限Total R² | 非受限Total R² | 受限Predictive R² | 非受限Predictive R² |\n|---|---|---|---|---|\n'
 for k in [5,6,4,8]:
  rr=fitdata[(fitdata.K==k)&(fitdata.model=='restricted')].iloc[0];uu=fitdata[(fitdata.K==k)&(fitdata.model=='unrestricted')].iloc[0]
  managed_table+=f'| {k} | {100*rr.managed_Total_R2:.4f}% | {100*uu.managed_Total_R2:.4f}% | {100*rr.managed_Predictive_R2:.4f}% | {100*uu.managed_Predictive_R2:.4f}% |\n'
 text+='## 管理组合样本内结果（归一化Q）\n\n'+managed_table+'\n'
 critical='| K | 90%临界值 | 95%临界值 | 99%临界值 | MC标准误 | 失败尝试 |\n|---|---|---|---|---|---|\n'
 for _,row in test.iterrows():critical+=f'| {int(row.K)} | {row.critical90:.8g} | {row.critical95:.8g} | {row.critical99:.8g} | {row.mc_standard_error:.5f} | {int(row.failed_attempts)} |\n'
 text+='## Bootstrap门限与数值记录\n\n'+critical+'\n当经验p=0时插值标准误为0，但精确二项区间上界仍为正，应结合前表MC区间解释。\n\n'
 text+='## 样本、识别与估计\n\n面板SHA256完全匹配附件：'+json.loads((OUT/'model_specification.json').read_text())['panel_sha256']+'。784100条形成时特征有效记录中仅剔除872条缺标签，783228条股票月、292个月；2001-07-31至2025-10-31形成，最晚2025-12-01实现。未重算特征变换。19列instrument=constant+原生18项zscore特征，float64估计。两模型用同一观测、同一K，非受限额外固定因子为1；正则化alpha=0。\n\n所有8个模型各3个确定性初值，选择收敛且SSE最低解；全部目标、迭代次数、收敛误差和识别误差落盘。逐月矩矩阵满秩情况见moment_diagnostics.csv。stock-month等权目标通过N_t权重构造Gamma正规方程，管理组合目标与直接逐股SSE核验一致。非受限SSE不高于受限。Gamma_beta正交、Gamma_alpha与beta正交、因子二阶矩对角且排序、符号固定，识别变换保持拟合值。\n\n安装包截距投影与均值补偿顺序有缺陷，研究包装层先将投影分量转移到因子均值，再投影alpha；包内迭代和线性求解器继续复用。bootstrap中每次比较两个收敛初值，但非凸问题不保证全局最优。正规方程仅向量化组装，经包原始helper和合成逐股目标交叉验证；未改安装包或生产代码。\n\n'
 text+='## Bootstrap方法与验收\n\n使用非受限拟合残差D_t=Q_t-W_t(BF_t+a)。去除alpha后，Q*_t=W_tBF_t+D_s(N_s/N_t)xi_t；s均匀抽取整个月，xi=Student_t(5)*sqrt(3/5)。此式等价于在未归一化Z′r残差上抽样再除目标N_t。每次重估非受限模型，两初值取较小目标值，不使用包内未标准化t5和无N调整的BS_Walpha。\n\nK5先50次pilot，不将其p值作为最终结果；通过确定性重跑校验后按5、6、4、8顺序正式各1000有效次。master seed=20261203，draw/attempt独立确定性种子，pilot与正式种子空间分离；正式6进程、每进程BLAS/ALS单线程，缓存矩而不复制逐股数据。每10次保存checkpoint；每个draw最多3次尝试，失败率>10%或重试耗尽阻断，全部日志保存。重试使用attempt级确定性新种子，因而为新的残差重抽样，有限的收敛条件筛选仍可能影响尾部推断；失败率和种子均保留，不能声称完全无数值筛选。初始pilot内存探针错误和初值门调整记录见pilot_instrumentation_note.md，不混入正式统计。\n\n经验p用严格大于，修正p用大于等于并加一。MC区间为二项分布精确95%区间，p=0不意味着真实尾概率为0。Holm跨K结果仅作为次要补充，主结论只看K5。另在alpha_test_summary.csv提供失败尝试全部算作非尾部或尾部的最坏情况p界限，作为数值筛选敏感性，不替代正式1000有效次p值。\n\n'
 pilot=json.loads((OUT/'pilot_validation.json').read_text(encoding='utf-8'))
 text+='运行资源：pilot单次平均耗时'+str(round(pilot['mean_seconds'],3))+'秒；正式抽样单次耗时中位数'+str(round(float(logs[logs.valid].seconds.median()),3))+'秒；记录的单worker峰值内存最大约'+str(round(float(logs.peak_worker_memory_mb.max()),1))+'MB。正式使用6个worker，机器逻辑CPU数为'+str(os.cpu_count())+'。失败尝试用iterations=0作为无有效估计结果的标记，收敛失败信息及确定性种子完整保留，不能将其解释为未执行ALS。\n\n'
 text+='## 拟合alpha经济量级\n\n以下是逐股逐月Z Gamma_alpha的描述性统计（已转换月度bp），不是策略收益：\n\n'+('| K | 均值bp | 平均绝对值bp | RMS bp | 标准差bp | 5%分位bp | 95%分位bp |\n|---|---|---|---|---|---|---|\n'+'\n'.join(f"| {int(row.K)} | {row['mean']*10000:.3f} | {row.mean_abs*10000:.3f} | {row.rms*10000:.3f} | {row['std']*10000:.3f} | {row.q05*10000:.3f} | {row.q95*10000:.3f} |" for _,row in econ.iterrows()))+'\n\n## 主要限制\n\nCompustat是RESTATED，有修订型前视；固定发布滞后不能称严格PIT。继承拆股复权价格版本限制；基本面逐月中位数插补和accr_bs插补前28.10%缺失影响解释。本研究使用更新数据版本和策略特定top3000/原始价门槛样本，原生L18 zscore不同于原KPS秩归一化；因此不是严格KPS复现。原始整日期重抽样未保留序列依赖结构，若残差存在时间依赖，显著性解释受到限制。全样本重复使用估计与推断，没有独立未触碰样本外验证。L18来自既有策略研发，p值也未校正历史特征筛选和样本反复观察的影响。联合alpha拒绝不证明单项显著，更不证明可交易盈利。\n\n## 图表\n\n'
 for filename in ['total_r2.png','predictive_r2.png','bootstrap_null.png','p_values.png','gamma_alpha_descriptive.png','monthly_alpha.png']:text+='!['+filename+']('+str((OUT/filename).resolve()).replace('\\','/')+')\n\n'
 text+='## 复现与停止\n\n专用解释器依次运行validate_ipca_estimator.py、estimate_l18_ipca.py、bootstrap_l18_alpha.py --pilot、bootstrap_l18_alpha.py、generate_l18_report.py。正式bootstrap checkpoint可续跑。完整种子、参数、代码/面板/数据校验和见reproducibility_manifest.json。未运行L36、WRDS、优化、五腿回归；无生产/原始数据修改，无上传、commit或push。\n'
 (OUT/'research_report.md').write_text(text,encoding='utf-8')
 # Verify original inputs and record all immutable source fingerprints.
 expected=json.loads((ROOT/'results/independent_ipca_alpha/phase1/production_hashes_before.json').read_text(encoding='utf-8'))
 for name,h in expected.items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h
 raw=json.loads((ROOT/'results/independent_ipca_alpha/phase2/data_version_manifest.json').read_text(encoding='utf-8'))
 for row in raw:
  h=hashlib.sha256()
  with open(row['path'],'rb') as file:
   for chunk in iter(lambda:file.read(8*1024*1024),b''):h.update(chunk)
  assert h.hexdigest()==row['sha256']
 panel=ROOT/'results/independent_ipca_alpha/phase2/l18_panel.parquet';assert hashlib.sha256(panel.read_bytes()).hexdigest()==json.loads((OUT/'model_specification.json').read_text())['panel_sha256']
 sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'research/ipca_alpha').glob('*.py')}
 versions={name:importlib.metadata.version(name) for name in ['numpy','pandas','pyarrow','duckdb','scipy','scikit-learn','joblib','numba','statsmodels','matplotlib','ipca']}
 (OUT/'requirements_lock.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True),encoding='utf-8')
 manifest=dict(python=platform.python_version(),python_executable=sys.executable,platform=platform.platform(),package_versions=versions,panel_unchanged=True,raw_unchanged=True,production_unchanged=True,production_hashes=expected,raw=raw,research_code_hashes=sources,package_source_sha256=hashlib.sha256(Path(pkg.__file__).read_bytes()).hexdigest(),master_seed=20261203,formal_workers=6,logical_cpu_count=os.cpu_count(),formal_valid_draws=4000,source_notes='Bootstrap convention as explicitly specified by user; installed ipca source inspected. Not a strict KPS replication.')
 manifest['output_fingerprints']={p.name:dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in OUT.iterdir() if p.is_file() and p.name!='reproducibility_manifest.json'}
 (OUT/'reproducibility_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
 print(test.to_string(index=False),flush=True);print('REPORT COMPLETE; INPUT HASHES VERIFIED',flush=True)
if __name__=='__main__':main()
