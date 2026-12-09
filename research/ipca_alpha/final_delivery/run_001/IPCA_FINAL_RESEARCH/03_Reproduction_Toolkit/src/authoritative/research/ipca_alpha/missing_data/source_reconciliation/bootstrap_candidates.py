"""Synthetic structural validation only. No IPCA fitting or real bootstrap draws."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import pandas as pd
from reconcile_sources import ROOT,OUT,save,js,csv,sha

def sample_raw(E,N,L,method,draw,master=20261204):
    """E[:,t] = N_t D_t. Return raw managed residual perturbations and schedule."""
    assert E.ndim==2 and E.shape[1]==len(N) and np.all(np.asarray(N)>0)
    T=len(N);codes={'original_iid_t5':1,'contiguous_iid_t5_control':2,'centered_circular_mbb':3,'circular_mbb_block_t5':4}
    rng=np.random.default_rng(np.random.SeedSequence([master,2524,codes[method],L,draw]))
    if method=='original_iid_t5':
        source=rng.integers(0,T,T);block=np.arange(T);xi=rng.standard_t(5,T)*np.sqrt(3/5)
        raw=E[:,source]*xi
    else:
        starts=rng.integers(0,T,int(np.ceil(T/L)))
        source=((starts[:,None]+np.arange(L))%T).ravel()[:T]
        block=np.repeat(np.arange(len(starts)),L)[:T]
        centered=E-E.mean(axis=1,keepdims=True)
        if method=='centered_circular_mbb':xi=np.ones(T)
        elif method=='contiguous_iid_t5_control':xi=rng.standard_t(5,T)*np.sqrt(3/5)
        else:xi=(rng.standard_t(5,len(starts))*np.sqrt(3/5))[block]
        raw=centered[:,source]*xi
    return raw,dict(source=source,block=block,xi=xi,normalized=raw/N[None,:])

def generate_null_Q(Q,W,N,B_U,F_U,a_U,L,method,draw):
    """Future design API only; fixes U nuisance estimates, removes alpha in mean."""
    null=np.einsum('ijt,jt->it',W,B_U@F_U)
    D=Q-np.einsum('ijt,jt->it',W,B_U@F_U+a_U[:,None])
    raw=N[None,:]*D
    noise,schedule=sample_raw(raw,N,L,method,draw)
    return null+noise/N[None,:],schedule

def main():
    target=OUT/'inference_design';target.mkdir(parents=True,exist_ok=True)
    T=2400;B=256;lags=[1,3,6,12];rng=np.random.default_rng(20261204)
    A=np.linalg.cholesky(np.array([[1,.5,.2],[.5,1,.4],[.2,.4,1]]));rho=.7
    values=np.zeros((3,T+600));innov=A@rng.normal(size=values.shape)
    for t in range(1,values.shape[1]):values[:,t]=rho*values[:,t-1]+innov[:,t]
    E=values[:,600:];E-=E.mean(axis=1,keepdims=True)
    N=(1800+700*np.sin(np.arange(T)*2*np.pi/140)+rng.integers(0,80,T)).astype(int)
    covariance=E@E.T/T;lagcov={h:E@np.roll(E,h,axis=1).T/T for h in lags}
    reports=[];structure=[]
    for L in [6,12,24]:
        for method in ['original_iid_t5','contiguous_iid_t5_control','centered_circular_mbb','circular_mbb_block_t5']:
            means=[];covs=[];lagm={h:[] for h in lags}
            for b in range(B):
                y,s=sample_raw(E,N,L,method,b)
                if b==0:
                    y2,s2=sample_raw(E,N,L,method,b)
                    seedok=np.array_equal(y,y2) and np.array_equal(s['source'],s2['source'])
                    scale=np.max(abs((y/N[None,:])*N[None,:]-y))
                    ids=s['source'];rawmean=E.mean(axis=1,keepdims=True)
                    formula=(E[:,ids] if method=='original_iid_t5' else E[:,ids]-rawmean)*s['xi']/N[None,:]
                    formulaerr=float(np.max(abs(formula-s['normalized'])))
                    structure.append(dict(method=method,L=L,seed_reproduced=seedok,scale_roundtrip_error=float(scale),
                        raw_to_normalized_formula_error=formulaerr,whole_vector_source_index=True,IPCA_fits=0,formal_bootstrap_draws=0))
                    assert seedok and scale<1e-12 and formulaerr<1e-12
                means.append(y.mean(axis=1));covs.append(y@y.T/T)
                for h in lags:lagm[h].append(y[:,h:]@y[:,:-h].T/(T-h))
            means=np.asarray(means);covs=np.asarray(covs)
            se=covs.std(axis=0,ddof=1)/np.sqrt(B);meanse=means.std(axis=0,ddof=1)/np.sqrt(B)
            observed=covs.mean(axis=0)
            covariance_ok=bool(np.all(abs(observed-covariance)<=6*se+1e-10))
            centered_ok=bool(np.all(abs(means.mean(axis=0))<=6*meanse+1e-10))
            for h in lags:
                samples=np.asarray(lagm[h]);estimate=samples.mean(axis=0);mcse=samples.std(axis=0,ddof=1)/np.sqrt(B)
                if method in ['original_iid_t5','contiguous_iid_t5_control']:weight=0.
                else:
                    block=np.repeat(np.arange(int(np.ceil(T/L))),L)[:T]
                    weight=float(np.mean(block[h:]==block[:-h]))
                expected=weight*lagcov[h]
                within=bool(np.all(abs(estimate-expected)<=6*mcse+1e-10))
                reports.append(dict(method=method,block_length=L,lag=h,simulation_replications=B,T=T,
                    original_lag_cov_00=float(lagcov[h][0,0]),theoretical_retention_weight=weight,
                    predicted_lag_cov_00=float(expected[0,0]),simulated_lag_cov_00=float(estimate[0,0]),
                    MCSE_lag_cov_00=float(mcse[0,0]),lag_moment_within_6MCSE=within,
                    covariance_relative_frobenius_error=float(np.linalg.norm(observed-covariance)/np.linalg.norm(covariance)),
                    covariance_within_6MCSE=covariance_ok,null_mean_within_6MCSE=centered_ok,
                    max_abs_simulated_null_mean=float(np.max(abs(means.mean(axis=0)))),
                    purpose='synthetic structural validation; no alpha estimation or p-value'))
            print('synthetic design',L,method,flush=True)
    csv(target/'synthetic_moment_validation.csv',pd.DataFrame(reports));csv(target/'synthetic_structural_checks.csv',pd.DataFrame(structure))
    assert all(x['lag_moment_within_6MCSE'] and x['covariance_within_6MCSE'] and x['null_mean_within_6MCSE'] for x in reports)
    old=ROOT/'research/ipca_alpha/missing_data/block_bootstrap_design.py'
    note='''# Phase3A 推断设计修订：仅候选与模拟验证

## 不变的零假设与尺度

沿用非受限估计 B_U、F_U、a_U，D_t=Q_t-W_t(B_U F_U,t+a_U)，raw managed residual vector E_t=N_t D_t。生成均值仍为W_t B_U F_U,t，去掉alpha，不使用受限模型nuisance参数。扰动始终为E*_t/N_t，目标W_t、N_t和时钟不重排；原抽样E_s/N_t等价D_s N_s/N_t。不得逐股票或逐向量分量独立抽残差。

restricted-fit DGP仍是单独未批准敏感性。识别约束、原ALS目标、W_alpha和未来每次非受限重估要求不变。本轮不调用估计器、不生成真实模型分布或p值。

## 基准与三项对照

1. 原KPS独立月份口径：source月独立抽样，完整E_s乘独立单位方差t5乘子，除目标N_t。其逐月独立性设计保留为M0基准，不追溯改动。
2. 旧contiguous+逐月独立t5原型：即使source连续，E[xi_t xi_(t+h)]=0(h>0)，滞后线性协方差会被消除。它不是时间相关保留方案；本轮列为反例控制。旧脚本保留，不再作为可用依赖保留方法。
3. Centered circular moving-block候选：中心化raw向量U_t=E_t-mean(E)，每块起点均匀抽0..T-1，按连续L月并允许源末尾绕回首月，拼接到T，末块截断。不另加wild乘子。每个目标位置源月边际均匀，条件期望U_source=0。保留向量横截面协方差；块内线性协方差以有限块截断的权重保留，不声称精确等于原始ACF。
4. Circular moving-block + block-level t5候选：与3相同source与中心化raw，但同一目标块共享一个单位方差t5乘子。块内乘子乘积期望为1，跨块为0，因此不会像逐月独立乘子那样消灭块内线性协方差。乘子的时间依赖和高阶波动结构改变，属于额外稳健性设计，不是原KPS bootstrap的原样复现。

采用circular边界是本候选的明确新设计：避免非循环MBB端点抽样权重不均使简单全样本中心化不再保证每个目标位置均值为零。代价是历史末月与首月之间的人工连接。不能静默替换成noncircular版本；若将来采用非循环MBB，需以实际source位置分布中心化并重新验证。

对h<L，有限样本理论保留权重为目标位置相隔h仍属同一块的比例，约为1-h/L；h>=L时权重为0。另有circular历史边界的小样本效应。不能把“源块连续”称为完整无衰减的时间依赖保留。

## 长度、中心化与确定性

预设L=6/12/24；12可作为预设中间长度，6/24报告敏感性，不按p值选择。T约292时24个月只有约13个目标块，尾部推断和有限样本方差需谨慎。若依赖持续超过块长，任何这类有限块方案都可能不足；后续应根据拟合后残差诊断预设设计。

raw E而非D先中心化；其后除目标N_t。全局源均值中心化的平移不应被描述为改变nuisance或加入alpha，中心化仅是候选null残差设计的一部分。原基准不追溯改中心化。

合成验证用master20261204、namespace2524、method/L/draw分域SeedSequence；与M0正式种子域隔离。实际估计的种子、重试、checkpoint规则仍需在正式执行前预注册，不能用本结构模拟直接替代原估计器收敛验证。

## 本次实际验证

仅用三维AR(1)合成向量，rho=.7，T2400，跨分量相关，变动N_t；每设计/长度256次结构模拟。检查横截面二阶矩、滞后1/3/6/12协方差、条件均值、E=N D尺度、整向量抽样及种子重现。数值与解析预期比较采用6倍模拟均值MCSE；不是显著性检验或真实数据bootstrap结论。原iid与旧错误原型的非零滞后协方差预期为0；候选预期为上述块权重乘源circular协方差。

## M0诊断复用与M1重算

已有M0残差、平方残差、Ljung–Box、因子时间序列、拟合alpha持续性和横截面诊断全部保留。当前M1已经因公司身份修复而不同于M0；即使本次不再改面板，这些M0数值也不能冒称M1诊断。正式M1 K5/K6拟合之后，必须重算D/E、因子、alpha序列、ACF/平方ACF/LB及横截面依赖，再审批实际推断方案。本轮未拟合M1，也未执行正式或pilot bootstrap。
'''
    save(target/'bootstrap_methodology_revision.md',note)
    js(target/'design_manifest.json',dict(status='SYNTHETIC STRUCTURAL CHECKS PASS; DESIGNS NOT FORMALLY APPROVED',
        old_prototype_path=str(old),old_prototype_sha256=sha(old),candidate_code_sha256=sha(__file__),T=T,simulation_replications=B,block_lengths=[6,12,24],
        IPCA_fits=0,formal_bootstrap_draws=0,real_alpha_statistics=0,results=[dict(path=str(p.relative_to(ROOT)),sha256=sha(p)) for p in sorted(target.iterdir()) if p.is_file() and p.name!='design_manifest.json']))
    print('Synthetic checks PASS; no model fitting or formal bootstrap.',flush=True)

if __name__=='__main__':main()
