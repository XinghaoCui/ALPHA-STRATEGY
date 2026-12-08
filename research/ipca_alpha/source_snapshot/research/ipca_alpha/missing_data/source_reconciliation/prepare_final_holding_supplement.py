"""Build a bounded final source request. Local metadata only; never connects WRDS."""
from pathlib import Path
import json,hashlib,re,sys
import numpy as np
import pandas as pd
sys.stdout.reconfigure(encoding='utf-8')
ROOT=Path(__file__).resolve().parents[4]
PREV=ROOT/'results/independent_ipca_alpha/phase2_5_missing_data/holding_return_final_validation_20261204'
OUT=ROOT/'research/ipca_alpha/missing_data/final_holding_source_supplement_20261204'
DATA=Path(r'E:\Alpha lab data\Data\Data')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4194304),b''):h.update(b)
 return h.hexdigest()
def write(n,s):
 p=OUT/n;p.parent.mkdir(parents=True,exist_ok=True)
 b=s.encode('utf-8')
 if p.exists():assert p.read_bytes()==b,'Refuse differing existing file '+str(p)
 else:p.write_bytes(b)
def js(n,x):write(n,json.dumps(x,ensure_ascii=False,indent=2,default=str))
def dstr(x):return pd.Timestamp(x).strftime('%Y-%m-%d')
def main():
 m=json.loads((PREV/'reproducibility_manifest.json').read_text(encoding='utf-8'))
 screen=PREV/'full_panel_holding_boundary_screen.csv'
 match=next(x for x in m['files'] if Path(x['path']).name==screen.name)
 assert sha(screen)==match['sha256']
 config=json.loads((PREV/'phase3_execution_config.json').read_text(encoding='utf-8'))
 assert sha(Path(config['current_panel']['path']))==config['current_panel']['sha256']
 cols=['permno','formation_date','execution_date','realization_date','raw_stock_return','structural_flag','terminal_components','economic_class','previous35','missing_sessions','internal_gap_sessions','entry_present','exit_present']
 f=pd.read_csv(screen,usecols=cols,parse_dates=['formation_date','execution_date','realization_date'])
 q=f[f.structural_flag&f.terminal_components.eq(0)].copy().sort_values(['permno','execution_date','formation_date']).reset_index(drop=True)
 assert len(f)==783228 and len(q)==255 and q.permno.nunique()==239 and q.previous35.sum()==35
 assert not q.duplicated(['permno','formation_date']).any()
 old=pd.read_csv(PREV/'holding_return_followup_request_keys.csv',parse_dates=['t','execution_date','realization_date'])
 assert set(zip(old.permno,old.t))<=set(zip(q.permno,q.formation_date))
 cal=pd.DatetimeIndex(pd.read_parquet(DATA/'CRSP/ff_factors_daily.parquet',columns=['date']).date).sort_values().unique()
 a=cal.get_indexer(q.execution_date);b=cal.get_indexer(q.realization_date)
 assert ((a>=10)&(b+10<len(cal))).all()
 q.insert(0,'stock_month_id',[f'{int(r.permno)}_{dstr(r.formation_date)}' for r in q.itertuples()])
 q['query_start']=cal[a-10];q['query_end']=cal[b+10]
 q['padding_before_market_sessions']=10;q['padding_after_market_sessions']=10
 merged=[];membership={}
 for permno,g in q.groupby('permno',sort=True):
  current=None
  for r in g.sort_values('query_start').itertuples():
   if current is None or r.query_start>current['query_end']+pd.Timedelta(days=1):
    if current:merged.append(current)
    current=dict(window_id=f'W{len(merged)+1:04d}',permno=int(permno),query_start=r.query_start,query_end=r.query_end,member_stock_months=1)
   else:
    current['query_end']=max(current['query_end'],r.query_end);current['member_stock_months']+=1
   membership[r.stock_month_id]=current['window_id']
  if current:merged.append(current)
 windows=pd.DataFrame(merged);q['window_id']=q.stock_month_id.map(membership)
 assert windows.member_stock_months.sum()==255 and windows.window_id.is_unique
 for _,g in windows.groupby('permno'):
  assert all(g.query_start.iloc[i]>g.query_end.iloc[i-1]+pd.Timedelta(days=1) for i in range(1,len(g)))
 for r in q.itertuples():
  w=windows[windows.window_id.eq(r.window_id)].iloc[0]
  assert w.permno==r.permno and w.query_start<=r.query_start<=r.execution_date<r.realization_date<=r.query_end<=w.query_end
 write('holding_return_extended_request_keys.csv',q.to_csv(index=False,date_format='%Y-%m-%d'))
 write('holding_return_merged_windows.csv',windows.to_csv(index=False,date_format='%Y-%m-%d'))
 daily=['permno','dlycaldt','dlyret','dlyprc','dlyclose','dlydelflg','dlyprevdt','dlyprevprc','dlyprevprcflg','dlyretdurflg','dlyretmissflg','dlyprcflg','dlycumfacpr']
 hist=['permno','secinfostartdt','secinfoenddt','securitybegdt','securityenddt','tradingstatusflg','primaryexch','conditionaltype','sharetype','securitytype','securitysubtype','usincflg','issuertype']
 event=['permno','delistingdt','delret','delactiontype','delstatustype','delreasontype','delpaymenttype']
 requirements=[('dsf_v2',c) for c in daily]+[('stksecurityinfohist',c) for c in hist]+[('stkdelists',c) for c in event]
 values=',\n'.join(f"('{t}','{c}')" for t,c in requirements)
 discovery=f'''-- RUN FIRST, export EACH result set separately. Read-only metadata; no installs.
-- Existing source queries used crsp.dsf_v2, crsp.stkdelists, crsp.stksecurityinfohist.
-- Names of NEW requested fields below are requirements to test, NOT assertions of availability.
SELECT table_schema,table_name,table_type FROM information_schema.tables
WHERE table_schema='crsp' AND (lower(table_name) IN ('dsf_v2','stkdelists','stksecurityinfohist')
 OR lower(table_name) LIKE '%delist%' OR lower(table_name) LIKE '%securityinfo%')
ORDER BY table_schema,table_name;

SELECT c.table_schema,c.table_name,c.ordinal_position,c.column_name,c.data_type,c.udt_name,c.is_nullable,
 col_description(cl.oid,c.ordinal_position) AS catalog_column_description
FROM information_schema.columns c
LEFT JOIN pg_catalog.pg_namespace ns ON ns.nspname=c.table_schema
LEFT JOIN pg_catalog.pg_class cl ON cl.relnamespace=ns.oid AND cl.relname=c.table_name
WHERE c.table_schema='crsp' AND lower(c.table_name) IN ('dsf_v2','stkdelists','stksecurityinfohist')
ORDER BY c.table_name,c.ordinal_position;

WITH requested(table_name,column_name) AS (VALUES
{values})
SELECT r.table_name,r.column_name AS requested_column,c.column_name AS actual_column,c.data_type,c.udt_name,
 CASE WHEN c.column_name IS NULL THEN 'MISSING_STOP_AND_REVIEW' ELSE 'PRESENT_SEMANTICS_REVIEW_REQUIRED' END AS availability
FROM requested r LEFT JOIN information_schema.columns c
 ON c.table_schema='crsp' AND lower(c.table_name)=r.table_name AND lower(c.column_name)=r.column_name
ORDER BY r.table_name,r.column_name;

-- AFTER confirming stkdelists/delistingdt actual identifiers/types, optional exact event sizing:
-- SELECT count(*) AS rows, count(DISTINCT permno) AS permnos,
-- min(delistingdt) AS first_event, max(delistingdt) AS last_event
-- FROM crsp.stkdelists WHERE delistingdt >= DATE '2000-01-01' AND delistingdt < DATE '2026-01-01';
-- Obtain the WRDS variable/flag value labels too. Empty catalog comments do not establish flag semantics.
'''
 write('schema_discovery.sql',discovery)
 write('crsp_stkdelists_full.sql',"""-- PRECONDITION: schema_discovery.sql confirms the actual table/date column and meaning.
-- All PERMNOs. Preserve every source row/field, duplicates and NULLs. No cleaning/imputation.
SELECT *
FROM crsp.stkdelists
WHERE delistingdt >= DATE '2000-01-01'
  AND delistingdt < DATE '2026-01-01';
""")
 wvalues=',\n'.join(f"('{r.window_id}',{r.permno},DATE '{dstr(r.query_start)}',DATE '{dstr(r.query_end)}')" for r in windows.itertuples())
 ids=','.join(str(x) for x in sorted(q.permno.unique()))
 holding=f'''-- PRECONDITION: run schema_discovery.sql, save schema + flag descriptions, review required fields.
-- SELECT d.* intentionally avoids referencing unverified NEW column names. It DOES NOT waive the schema gate.
-- If any requested field is absent, STOP: do not fabricate aliases, NULL columns or inferred definitions.
-- Export result 1 as holding_daily_unfiltered.csv. No DISTINCT, stock-pool filter or history join.
WITH w(window_id,permno,start_date,end_date) AS (VALUES
{wvalues})
SELECT d.*
FROM crsp.dsf_v2 d
WHERE EXISTS (SELECT 1 FROM w WHERE w.permno=d.permno
 AND d.dlycaldt >= w.start_date AND d.dlycaldt <= w.end_date);

-- Export result 2 as security_history_full.csv. Complete history for all239 requested securities,
-- including intervals with no daily row; no attribute/status/date/pool filtering, no deduplication.
SELECT s.*
FROM crsp.stksecurityinfohist s
WHERE s.permno IN ({ids});
'''
 write('holding_return_extended.sql',holding)
 parsed=re.findall(r"\('(W\d+)',(\d+),DATE '([0-9-]+)',DATE '([0-9-]+)'\)",holding)
 assert set(parsed)=={(r.window_id,str(r.permno),dstr(r.query_start),dstr(r.query_end)) for r in windows.itertuples()}
 assert 'DISTINCT' not in holding.split('WITH w',1)[1].upper()
 assert 'JOIN' not in holding.split('WITH w',1)[1].upper()
 trading_slots=sum(int(((cal>=r.query_start)&(cal<=r.query_end)).sum()) for r in windows.itertuples())
 calendar_slots=sum((r.query_end-r.query_start).days+1 for r in windows.itertuples())
 h=pd.read_parquet(DATA/'Compustat/raw/crsp_secinfo.parquet',columns=['permno'])
 history_reference=int(h.permno.isin(q.permno).sum())
 counts=dict(stock_months=255,unique_permnos=239,original35_included=35,merged_windows=len(windows),query_start=dstr(windows.query_start.min()),query_end=dstr(windows.query_end.max()),market_session_security_slots=trading_slots,calendar_day_security_slots=calendar_slots,local_security_history_reference_rows=history_reference,classes=q.economic_class.value_counts().to_dict())
 spec='''# Phase2.5 最终持有收益验收规范 v1.0

日期：2026-12-04 Asia/Shanghai。本文件只规定补件后的验收方法，不执行源认证、面板修复、IPCA或Bootstrap。仍属于当前Phase2.5。

## 输入和来源门

先执行schema_discovery.sql，保存各结果集及WRDS字段定义/flag代码含义。必须确认真实表、标识、日期类型、previous-price date、return duration/missing flags、价格flag及累计复权因子含义。缺字段或含义不明必须记录证据缺口，不根据列名猜测代码值；没有把空字段补为人工NULL的“兼容”处理。SELECT *自动保留实际存在的新字段与事件附加日期，不代表未存在字段已交付。

每日数据与证券历史分别返回，避免有效区间重叠导致日行复制。原始文件完整归档，事件和日频重复行不在源文件中删除；分析层检测重复、重叠事件/历史区间与多对多匹配，并逐键记录处理依据。时间、数值精度、NULL和原始代码均保留。校对query日期、schema、SQL SHA和文件SHA，与本地同日重叠值/事件逐字段比较，区分版本修订及算法错误。

## 全量事件与全部M1窗口匹配

读取当前M1全部784100形成股票月，既有783228有效标签与原872缺失标签全部保留；读取所有M1证券在相应持有范围的clean嵌入DelRet记录，而非只读取3624标记。按年/证券列裁剪一次读取并缓存，不按股票月反复扫描，不重跑已完成的Momentum/特征审计。以原股票月键和(entry,exit]口径建立事件—嵌入分量—持有区间桥表；同时审查事件落在入场当日、窗口外但可能回挂入窗口的关系，不能只按事件日期inside筛查遗漏跨边界附着。

全量事件按实际事件行身份匹配PERMNO/事件日期/事件属性，保留同证券多事件；不假设每证券唯一退市。复核原365日向后最近合格交易日附着规则，量化事件/附着跨边界，不能把实际付款日自动等同退市日。对所有嵌入DelRet记录检测无源事件、多事件冲突、源NULL与原已批准-30%规则、遗漏、重复，以及(1+Ret)*(1+DelRet)-1的唯一组成。原901可比较、13不可比较状态及997区间已有证据复用；新增全量表若与其发生版本冲突，只重新验证受影响分支，不把旧结论当新版本自动认证。

## 2726终止候选及其他终止记录

明确对2726候选逐键输出：实际事件、附着日期、源DelRet、clean DelRet/imputed标志、入场可用性、入场至终止前缺口、终止组成次数、终止后资金处理适用的原定义、证据范围与结论。原643已认证正常终止保留并做事件版本一致性检查。其余M1窗口也必须执行同一事件/嵌入分量匹配，不能把筛查完整等同没有事件问题。

事件表本身不能证明终止前行情完整。只有事件确实存在、附着与组成符合原定义、入场及到终止路径有充分证据、无未解释缺口或重复时，才认证合理终止；若只有clean结构完整但缺少必要原始日频证据，保留精确的证券/日期/字段缺口，不强制通过，不据此自动扩成无界下载。DelistingDt不等于付款到达日；不新增退市后现金再投资或清算规则。

## 255条完整持有收益

按原255股票月映射使用未筛选日频数据及完整历史，不因持有后转REIT、非美注册、转板、停牌、退出股票池或NULL而删源行。10个市场会话前后缓冲只用于取证，不改变entry/exit、执行时点或收益归属。

对每个缺口追踪缺前最后可用价格、缺后首个有效收益行、dlyprevdt/dlyprevprc/dlyprevprcflg、dlyretdurflg/dlyretmissflg/dlyprcflg及dlycumfacpr。以确认的WRDS定义判定后续收益的真实起止范围，检验是否与已累计收益重叠或跨越计划入/退出。不能假定“下一条有限收益”必然填平所有缺口，也不能把NULL当0；不能靠未经分红/拆股及版本一致性验证的简单价格比强行替换总收益。指针/收益区间超出已交付缓冲则记录准确缺口，不能外推。缓冲后的观测只作证据，不将退出后收益归入计划窗口。

分别判断：正常终止、暂停且后续收益确实覆盖、形成后资格筛除、入场无法成交/验证、真实日收益缺失且无覆盖、确定计算/索引/归属错误、版本差异/证据不足。D类不能简单用邻日建仓，缺退出日不自动认定计算错，E类不自动置0。计算能够唯一确认时，按原生产精度、窗口及同窗口RF复利独立重算并比较原标签；不能认证则不给“正确替代值”。

## 872原缺失标签

复用原归因，不恢复或删除原键。检查全量事件是否提供新解释或合格终止收益，形成旧原因→新证据→可否原定义重构的逐键表；没有入场或完整持有证据不因事件表新增一行而恢复标签。不得把872与255混为新异常数量。

## 修复、不可用候选及最终停止标准

按证据分别标记：已验证原收益正确、合理终止、合法缺失、已确认计算错误、源版本差异、需要新经济假设、尚未解决重大问题。只有充分证据支持原定义下唯一正确值时才输出独立标签修复候选，记录旧/新值、差额、原因、源行与flag依据、RF及样本统计，不覆盖当前M1。

原定义下无法可靠构造收益时，可以提出label_available=false候选清单，但必须等待用户批准。报告候选与保留样本的数量/保留率、年度分布、退市类型、行业、市值、上市年龄及全部18个形成特征暴露差异，并单列无法分类项；比较使用冻结M1值，可报告均值/分位数/标准化均值差作为诊断，不重新变换或回填特征。报告删除与终止/收益尾部相关的选择偏差，不能为获得显著性选择排除规则，也不把“不恢复全部标签”当FAIL。

仅收益标签改变时，形成特征、股票池、插补donor、winsorization及标准化全部冻结；候选获批后仅同步各规格公共键收益、标签资格、共同估计样本和版本清单。M0、当前M1及历史模型结果永久保留。形成输入/样本不变不得重构M2–M5特征。

Gate A–E沿用原名称和PASS/WARNING/FAIL。Gate D的目标是不存在尚未处理的重大收益定义/计算问题：所有已确认重大错误须有可复现处理方案并经适用批准；不能可靠构造的标签须有合法缺失或经批准不可用处理，且披露选择风险；仍需新收益假设或重大未决证据不能强行通过。正常终止、可解释合法缺失或高缺失率本身不致FAIL。RESTATED Compustat、历史复权、本地Link/证券历史/事件版本及原始数据认证范围限制继续披露。当前下载包不改变现有Gate D=FAIL、execute=false；补件到达后只完成数据验收，仍不运行估计或正式Bootstrap，Phase3需另行批准。
'''
 write('final_acceptance_specification.md',spec)
 destination=ROOT/'research_data/ipca_alpha/supplements/20261204_final_holding_source_v1'
 request=dict(date='2026-12-04 Asia/Shanghai',status='WAITING_SCHEMA_AND_SOURCE_DELIVERY',supersedes_scope_only=str(PREV/'remaining_source_data_request.json'),previous_results_preserved=True,no_auto_WRDS_connection=True,execute_models=False,counts=counts,required_requests=[dict(id='A',sql='crsp_stkdelists_full.sql',table='crsp.stkdelists',permno_filter=None,range_inclusive=['2000-01-01','2025-12-31'],fields='*',deduplicate=False,clean=False,impute=False),dict(id='B_daily',sql='holding_return_extended.sql result1',table='crsp.dsf_v2',fields='d.*',required_columns_to_confirm=daily,windows_file='holding_return_merged_windows.csv',stock_month_map='holding_return_extended_request_keys.csv',post_formation_pool_filter=False,include_NULL_and_nonactive_and_Y=True),dict(id='B_history',sql='holding_return_extended.sql result2',table='crsp.stksecurityinfohist',fields='s.*',permnos=sorted(int(x) for x in q.permno.unique()),history_date_filter=None,join_to_daily=False)],schema_gate=dict(sql='schema_discovery.sql',status='NOT_RUN_LOCALLY',required_columns=requirements,missing_policy='STOP affected query; return actual schema and definitions. Do not silently alias/omit/fabricate. Revise only against verified schema.'),archive_destination=str(destination),required_return_files=['schema_tables.csv','schema_columns.csv','schema_required_field_check.csv','WRDS_variable_definitions_and_flag_labels','crsp_stkdelists_full.csv','holding_daily_unfiltered.csv','security_history_full.csv','actual_executed_SQL','query_manifest.json with actual query timestamps/timezone/source version/row counts and SHA256'],no_data_upload_by_agent=True,no_new_economic_rules=True,acceptance_spec='final_acceptance_specification.md',beyond_buffer_policy='Record exact remaining evidence gap; no assumed continuation or automatic broad downloads',scope='Current Phase2.5 only; includes full events for ALL M1 intervals and872 missing labels; not limited to flagged intervals')
 js('remaining_source_data_request.json',request)
 daily_mb=[round(trading_slots*x/1e6,2) for x in [250,1500]]
 instructions=f'''# 最终WRDS补件交付说明

2026-12-04 Asia/Shanghai，当前Phase2.5。只生成查询包；没有连接WRDS、执行查询或改动面板。原35窗口请求由本包统一扩展替代，无需再执行旧35查询。

## 一、准确范围与预计规模

- 255异常股票月、239唯一PERMNO，包含原35条各一次；合并后{len(windows)}个不重叠窗口。准确formation/execution/realization→query/window映射在holding_return_extended_request_keys.csv；合并表在holding_return_merged_windows.csv。
- 每个股票月使用FF交易日历入场前10、计划退出后10个市场会话作证据缓冲，范围{counts['query_start']}至{counts['query_end']}。缓冲不是延期执行规则，也不保证长期暂停后的首条收益已到达；超范围指针只能留下证据缺口。
- 合并日频窗口合计{trading_slots}个证券×市场会话、{calendar_slots}个证券×自然日位置。前者是无缺行且每交易日一行时的行数量级参考，后者是每自然日一行时的宽参考，均非精确行数或含重复源行的上限；须保留非交易日事件、NULL和重复源记录。
- 日频CSV若每行250–1500字节，约{daily_mb[0]}–{daily_mb[1]}MB，仅为情景估算；SELECT *实际宽度/行数待schema与源数据确定，不是压缩后大小承诺。
- 本地证券历史239证券对应{history_reference}行，仅用于远端历史结果量级参考，不能当WRDS最新版本的应有数量。
- 全量StkDelists覆盖所有PERMNO、2000-01-01至2025-12-31，行数与文件大小**本地未知**；schema_discovery.sql附可选精确COUNT查询，执行后在query_manifest填写实际值，不能用旧914条外推全量。字段宽度也必须以SELECT *实际schema为准。

## 二、先schema，后数据（由用户/组员执行）

1. 执行schema_discovery.sql，各结果集分别保存。核对真实CIZ表名、字段类型、可用性及WRDS字段/flag定义。缺少任何必要新增字段或关键含义不清时，停止相应数据查询并提供真实schema，不猜测替代名，不补造NULL列。
2. core表/字段在之前已执行补件中出现，但当前schema仍须核对。新增7字段只是待验证要求：dlyprevdt、dlyprevprc、dlyprevprcflg、dlyretdurflg、dlyretmissflg、dlyprcflg、dlycumfacpr。
3. 核对通过后执行crsp_stkdelists_full.sql，导出crsp_stkdelists_full.csv。SELECT *，只限定退市日期，无PERMNO限制，无清洗/插补/去重；附加事件日期字段若实际存在会原样保留。
4. 执行holding_return_extended.sql的两个SELECT，分别导出holding_daily_unfiltered.csv和security_history_full.csv。日频SELECT d.*保留全部实际字段；证券历史SELECT s.*取239证券完整有效区间和属性记录，独立导出，无股票池条件，无日频连接复制。客户端如果只返回最后结果，请分两次提交，每次保存实际SQL及时间。

## 三、字段要求及真实性

日频最低核对：{', '.join(daily)}。此外SELECT *保留所有原始日频字段；不依赖猜测未知新字段才能执行的显式SELECT列。完整证券历史最低核对：{', '.join(hist)}，所有其他字段原样保留。事件最低核对：{', '.join(event)}，实际全部字段与DelAmtDt/DelNextDt等若存在由schema确认并保留；不猜有无/语义。

此方案静态验证键和SQL窗口，不宣称已对WRDS解析/字段做实测认证。不得因为SQL使用*就绕过新增字段可用性门。flags必须提供值标签；日收益duration/previous price证据必须按实际定义解释，不能只据列名判断跨缺口收益。

## 四、独立版本归档

交付到{destination}，目前仅给出归档路径，未创建或写入远端数据。保存所有原CSV（包括原重复、NULL）、真实执行SQL、schema输出及flag说明；query_manifest.json记录实际查询日期时间/时区、WRDS库/表与版本说明、查询范围、每文件行数/列数/字节及SHA256、实际SQL SHA256。若字段或表变更，保留原包和经真实schema核验的修订SQL，并说明差异，不覆盖现有补件或生产数据。查询期间不要自动连接其他数据库/legacy数据。

## 五、验收和停止

方法以final_acceptance_specification.md为准：全量事件匹配全部M1窗口/嵌入分量，验证2726候选并复用643认证结果，检查原872缺失标签新解释；255窗口利用previous-price和duration/missing flags核验真实收益覆盖。仅有事件不能强制认证完整持有收益。

只修充分证据支持的错误；无法原定义构造的收益提出标签不可用候选，报告年度/退市类型/特征暴露/样本选择风险，等待批准。标签变化冻结形成特征、donor、winsorization与标准化。没有现金再投资、强制清算、延期执行或邻价替代新规则。Gate D追求重大问题得到处理，不追求零缺失率。当前M1 SHA256保持{config['current_panel']['sha256']}，M0及历史模型冻结；不运行IPCA/Bootstrap/L36/组合优化。本轮到查询包和规范完成为止，等待补件。
'''
 write('最终补件交付说明.md',instructions)
 write('generator_snapshot.py.txt',Path(__file__).read_text(encoding='utf-8'))
 files=[dict(path=p.name,bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(OUT.iterdir()) if p.is_file() and p.name!='request_manifest.json']
 js('request_manifest.json',dict(version='1.0',date='2026-12-04 Asia/Shanghai',purpose='Phase2.5 final source supplement; preparation only',counts=counts,padding_market_sessions=dict(before=10,after=10),required_daily_fields=daily,required_history_fields=hist,event_select='*',new_field_availability='PENDING actual WRDS schema; no guesses',schema_discovery_first=True,queries_executed=False,no_auto_WRDS=True,current_M1=config['current_panel'],input_files=[dict(path=str(p),sha256=sha(p)) for p in [screen,PREV/'PHASE3_HANDOFF.md',PREV/'reproducibility_manifest.json',PREV/'holding_return_followup_request_keys.csv',DATA/'CRSP/ff_factors_daily.parquet']],validation=dict(stock_month_key_unique=True,original35_covered_once=True,merged_windows_nonoverlap=True,all_padded_windows_covered=True,SQL_window_literals_match=True,source_rows_not_deduplicated=True,post_formation_pool_filter=False,remote_syntax_and_schema_tested=False),size_estimates=dict(daily_market_slots=trading_slots,daily_calendar_slots=calendar_slots,daily_CSV_MB_scenario=daily_mb,bytes_per_row_scenario=[250,1500],event_rows='UNKNOWN until source COUNT/export',history_local_reference=history_reference),files=files,acceptance_spec='final_acceptance_specification.md',Gate_D_unchanged='FAIL',phase3_ready=False))
 print(json.dumps(dict(package=str(OUT),counts=counts,daily_CSV_MB_scenario=daily_mb,files=len(files)+1),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
