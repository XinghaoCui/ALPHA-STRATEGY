"""Summarize only completed evidence and protect production fingerprints."""
import json,hashlib
from config import ROOT,OUTPUT
import pandas as pd

def main():
 checks=json.loads((OUTPUT/'data_checks.json').read_text(encoding='utf-8'))
 inv=pd.read_csv(OUTPUT/'latest_data_inventory.csv')
 sm=pd.read_csv(OUTPUT/'l18_smoke_test_summary.csv')
 chars=pd.read_csv(OUTPUT/'l18_characteristic_audit.csv')
 lag=pd.read_csv(OUTPUT/'l18_lag_checks.csv')
 before=json.loads((OUTPUT/'production_hashes_before.json').read_text())
 unchanged=all(hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==h for f,h in before.items())
 assert unchanged,'Production code unexpectedly changed'
 tables='\n'.join(f"| {r.dataset} | {r.rows:,} | {r.first_date} | {r.last_date} |" for r in inv.itertuples())
 qa='# 最新数据质量报告\n\n| 数据 | 行数 | 最早日期 | 最晚日期 |\n|---|---:|---|---|\n'+tables
 qa+='\n\n所有五个核心 Parquet 已用 PyArrow 分批解码全部列数据页；DuckDB 按年检查 CRSP 重复键，内存上限 1GB。未生成原始数据副本。\n\n'
 qa+='重复键：'+str({k:v['duplicate_keys'] for k,v in checks.items() if isinstance(v,dict) and 'duplicate_keys' in v})+'\n\n'
 qa+='CRSP 收益/单位恒等式：'+str(checks['crsp']['return_units_checks'])+'\n\nRF 对齐：'+str(checks['rf_alignment'])+'\n\n'
 qa+='年报匹配报告数：'+str(checks['annual']['linked_reports'])+'；季报：'+str(checks['quarterly']['linked_reports'])+'。这里以存在任一有效 link 为匹配，不等于 L18 投资池股票月覆盖率。\n\n'
 qa+='WARNING：季报 rdq 早于报告期末的记录数 '+str(checks['quarterly']['rdq_before_datadate'])+'；生产函数会将其公告基日下限设为 datadate，并延后一天。年报固定六个月滞后。RESTATED 数据仍非严格 as-reported PIT。\n\n'
 qa+='WARNING：最新 adjclose 仅拆股调整，现金分红在 ret/tot_ret 中处理。保持生产特征定义，没有将价格动量替换成总收益动量。研发缺失先填零沿用生产定义，可能存在经济偏差。详细字段空值数、schema、SHA256 和发布元数据见 data_checks.json / latest_data_inventory.csv。\n'
 (OUTPUT/'latest_data_quality_report.md').write_text(qa,encoding='utf-8')
 assert chars.finite.all() and chars.max_month_mean.max()<1e-5 and chars.max_month_std_error.max()<1e-5
 assert sm.duplicate_keys.eq(0).all() and sm.rf_missing.eq(0).all()
 assert lag.future_available.eq(0).all() and lag.duplicate_stock_month.eq(0).all()
 env="""# 环境验收报告

PASS：标准 Python 3.11.9 x64 已安装，Python 3.14.0 保留。

PASS：.venv_ipca 专用环境；固定版本依赖导入、pip check、NumPy/SciPy、Numba JIT 均通过。

PASS：ipca 0.6.7 的 InstrumentedPCA 支持 intercept=True，源码通过常数预设因子实现特征相关截距载荷。BS_Walpha 检验 Gamma_alpha=0；正则化 alpha>0 时该检验不可用。仅构造器/API/源码验收，未拟合或执行 bootstrap。

WARNING：沙箱 Launcher 注册视图可能不识别新解释器；正常用户环境已验证 py -3.11。研究统一使用 .venv_ipca/Scripts/python.exe。

证据：environment_checks.json；精确版本：requirements_lock.txt。
"""
 (OUTPUT/'environment_report.md').write_text(env,encoding='utf-8')
 text='# Phase 1 执行报告\n\n'
 text+='| 验收项 | 状态 | 结果 |\n|---|---|---|\n'
 for title,status,detail in [
 ('Python 3.11','PASS','标准 3.11.9 x64；Python 3.14 保留；安装后沙箱 Launcher 注册可见性不同，正常用户环境验证成功'),
 ('虚拟环境','PASS','.venv_ipca；依赖仅安装在此环境'),
 ('包兼容性','PASS','固定版本安装、全部导入、pip check、NumPy/SciPy、Numba JIT 通过；ipca 0.6.7 API/源码检查通过'),
 ('AGENTS.md','PASS','保留原内容，备份后追加权威数据与研究范围规则'),
 ('最新数据路径','PASS','独立适配器在进程中绑定最新 E 盘路径；未更改生产 data_loader.py'),
 ('数据页可读性','PASS','五个核心文件全部列分批解码；非仅 footer 检查'),
 ('L18 有限月份构造','PASS' if sm.characters.eq(18).all() and sm.duplicate_keys.eq(0).all() else 'FAIL',str(sm.to_dict('records'))),
 ('可用日检查','PASS' if lag.future_available.eq(0).all() and lag.annual_lag_mismatch.eq(0).all() else 'FAIL',str(lag.to_dict('records'))),
 ('严格无前视','WARNING','固定滞后不能消除财报修订型前视；复权价格历史版本语义保留'),
 ('L36 原始规格','WARNING','36 项草稿名称可行性表已生成；最终版逐项公式/窗口/可用滞后未核实，未构造或冒称原始 KPS L36'),
 ('生产文件保护','PASS' if unchanged else 'FAIL','七个核心生产代码文件 SHA256 前后一致'),
 ('停止条件','PASS','未运行全量面板、IPCA 估计、bootstrap、优化、commit 或 push')]:
  text+=f'| {title} | {status} | {detail} |\n'
 text+='\n## L18 结果\n\n三个年份各三个形成月，build_panel 按生产规则使用前两个有标签形成月；前一年交易日提供原始252/21日回看，末端保留下一月首个执行日。基本面15项仅逐月中位数插补；1/99 winsorize 后用总体标准差 z-score。完整分布、缺失率和逐月标准化误差见 l18_characteristic_audit.csv。\n\n'
 text+='标准化后非有限列记录：'+str(int((~chars.finite).sum()))+'；最大逐月均值绝对值：'+str(chars.max_month_mean.max())+'；最大逐月标准差偏差：'+str(chars.max_month_std_error.max())+'。\n\n'
 text+='## 剩余阻碍与下一步\n\nL36 最终定义和原始数据构造代码仍需核实，部分候选字段如 xad、ivao、真实 bid/ask 不在已核查核心表中，禁止代理补齐。L18 smoke 通过不等于全历史质量通过，也不证明模型识别或统计推断有效。下一步先解决原始 L36 规格与所缺字段，再单独审批全量面板、IPCA 估计与 bootstrap。\n\n复现顺序（专用解释器）：check_environment.py → audit_data.py → build_l18.py → build_l36.py → finalize_phase1.py。全部位于 research/ipca_alpha。公共资料与限制见 references.md。\n'
 (OUTPUT/'phase1_summary.md').write_text(text,encoding='utf-8')
 print(text)
if __name__=='__main__':main()
