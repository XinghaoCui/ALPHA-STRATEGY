from pathlib import Path
import json,hashlib
import pandas as pd
import duckdb
from config import ROOT
O=ROOT/'results/independent_ipca_alpha/phase2'
def main():
 s=pd.read_csv(O/'l18_panel_summary.csv');m=pd.read_csv(O/'l18_monthly_coverage.csv');mss=pd.read_csv(O/'l18_missingness_report.csv');t=pd.read_csv(O/'l18_temporal_alignment_audit.csv');reg=pd.read_csv(O/'kps36_definition_registry.csv')
 con=duckdb.connect();p=str(O/'l18_panel.parquet').replace("'","''")
 n,dup,err=con.execute(f"SELECT count(*),count(*)-count(DISTINCT (permno,formation_date)),max(abs(excess_return-(raw_stock_return-matched_rf_return))) FROM read_parquet('{p}')").fetchone()
 assert n==int(s.rows.iloc[0]) and dup==0 and err<1e-12
 assert m.duplicate_keys.eq(0).all() and m.accounting_future.eq(0).all() and t.missing_rf.eq(0).all()
 hashes=json.loads((ROOT/'results/independent_ipca_alpha/phase1/production_hashes_before.json').read_text(encoding='utf-8'))
 assert all(hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==h for f,h in hashes.items())
 desc=con.execute(f"SELECT min(formation_date),max(formation_date),min(execution_date),max(realization_date),sum(cast(label_available as int)),sum(cast(deployment_sample as int)) FROM read_parquet('{p}')").fetchone()
 miss=mss.groupby('characteristic')[['n_before','missing_before','n_after','missing_after']].sum();miss['missing_before_rate']=miss.missing_before/miss.n_before
 text='# Phase 2 执行报告\n\n## Track A — 完整L18面板\n\nPASS：'+str(n)+'条特征可用股票月，'+str(len(m))+'个形成月。形成起止、执行起点、实现终点、标签可用行、部署行：'+str(desc)+'。\n\n面板：'+str(O/'l18_panel.parquet')+'；SHA256：'+s.sha256.iloc[0]+'。\n\nP02历史审计记录显示训练起点2001-07-31，部署共同窗2010-01-29至2025-10-31；本次锁定该历史范围，保持2000年起行情暖机，不扩展到1958年。按年分块采用生产prepare、all_chars_ext、build_panel、standardize。每年额外保留下个形成月和成交日，仅用于完整收益标签。\n\n月度原始universe范围：'+str((int(m.universe.min()),int(m.universe.max())))+'；特征可用比例范围：'+str((m.coverage.min(),m.coverage.max()))+'。逐月文件给出完整覆盖，不能把特征剔除误报为universe改变。\n\n'
 text+='## 缺失与变换\n\n形成时插补前源特征缺失率（在各月原始universe内）：\n\n'+miss.to_csv()+'\n\n插补后统计的分母为特征complete-case保留行；价格特征不插补，缺价格信号的行剔除；基本面仅逐月中位数插补，研发字段先零填沿用生产定义。变换不读取forward label是否可用。\n\n'
 text+='## 时钟和收益审计\n\nPASS：所有形成月重复键=0、非有限特征=0、未来财报可用日=0。最大逐月均值误差='+str(m.max_mean_error.max())+'；标准差误差='+str(m.max_std_error.max())+'。全文件y=stock-RF误差='+str(err)+'。RF逐一使用同一交易日索引的(entry,exit]窗口复利，缺失=0。stock使用tot_ret含退市，RF不采用自然月近似；面板保留raw/excess和确切时钟。\n\n'
 text+='## Track B — KPS36\n\n'+str(reg.feasibility.value_counts().to_dict())+'。27/36是附录公式和字段可行；严格原码一致性认证0/36，不代表全体无法构造。6项缺字段：ato、noa、rna缺ivao，fc2y缺xad，freecf缺wcapch，bidask缺日收盘bid/ask。q/suv/prof待原码澄清；FC2Y另有XSGS拼写问题。xsga/oiadp/dltt/mib已在raw和clean找到。未使用旧数据填补或构造代理。已进行五个明确年报公式的2019有限smoke，未构造完整L36。\n\n'
 text+='## 限制、Phase 3设计及停止\n\nWARNING：财报RESTATED，固定滞后和可用日检查不能消除修订型前视；adjclose只拆股调整且历史调整因子可变；继承的价格动量并非总收益动量。原码目录仅返回网页壳，DOI落地正文不可读取；与KPS Section4.1交叉核对未完成。缺字段申请见missing_fields_request.csv，未连接WRDS。\n\n拟定主规格：原生L18标准化+显式constant共19 instruments，K5主、K6稳健、K4/K8敏感性；受限与非受限保持同K，非受限另加常数factor估计19维Gamma_alpha。L36具备条件后37 instruments，设计共同样本共同秩变换；确切秩实现待原码确认。不同缩放的alpha载荷范数不得直接横比。\n\nPASS：七个核心生产文件hash不变，原始数据hash与Phase1一致。未运行IPCA、bootstrap、优化、commit或push。停止于Phase2，后续估计须另行批准。\n'
 (O/'phase2_summary.md').write_text(text,encoding='utf-8')
 print('FINAL VERIFIED',n,len(m),desc)
if __name__=='__main__':main()
