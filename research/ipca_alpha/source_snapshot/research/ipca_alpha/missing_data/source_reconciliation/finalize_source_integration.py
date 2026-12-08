"""Write adjudication, provenance, readiness and handoff from the local audit."""
import json
import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.csv as csv
import pyarrow.compute as pc
from integrate_final_inventory import ROOT, DATA, OUT, save_json, sha
from integrate_final_returns import PREV, BASE, CFG, KEY

sys.stdout.reconfigure(encoding='utf-8')
RESULTS = BASE.parent
M1 = Path(CFG['current_panel']['path'])
RESEARCH = ROOT/'research/ipca_alpha'


def write(name, content):
    (OUT/name).write_text(content,encoding='utf-8')


def l36(registry, panel):
    inputs = DATA/'L36_supplement'
    funda = pd.read_csv(inputs/'comp_funda_l36_supplement.csv',dtype={'gvkey':'string'},parse_dates=['datadate'])
    base = pd.read_parquet(DATA/'Compustat/clean/comp_funda.parquet',columns=['gvkey','datadate','curcd','at','sale'])
    keys=['gvkey','datadate','curcd']
    for f in (base,funda):
        f.gvkey=f.gvkey.astype('string').str.zfill(6)
    eligible=funda[~funda.duplicated(keys,False)]
    overlaps=eligible.merge(base.drop_duplicates(keys,keep=False),on=keys,suffixes=('','_clean'),validate='1:1')
    agrees=np.isclose(overlaps['at'],overlaps.at_clean,rtol=0,atol=1e-8,equal_nan=True)&np.isclose(overlaps.sale,overlaps.sale_clean,rtol=0,atol=1e-8,equal_nan=True)
    fields=['xad','ivao','wcapch']
    counts={f:dict(nonnull=int(funda[f].notna().sum()),nonzero=int(funda[f].dropna().ne(0).sum()),
                   anchor_equal_overlap=int(overlaps.loc[agrees,f].notna().sum()),
                   first=str(funda.loc[funda[f].notna(),'datadate'].min().date()),
                   last=str(funda.loc[funda[f].notna(),'datadate'].max().date())) for f in fields}
    quotes=inputs/'crsp_daily_quotes_l36_supplement.csv'
    # The full prior inventory already decoded the CSV. Project only the date, ID and quote fields here.
    reader=csv.open_csv(quotes,convert_options=csv.ConvertOptions(include_columns=['permno','DlyCalDt','DlyBid','DlyAsk']),read_options=csv.ReadOptions(block_size=2**23))
    both=valid=0; valid_ids=set(); yearly={}; m1_ids=set(panel.permno)
    for b in reader:
        bid,ask=b['DlyBid'],b['DlyAsk']
        both+=int(pc.sum(pc.and_(pc.is_valid(bid),pc.is_valid(ask))).as_py() or 0)
        mask=pc.fill_null(pc.and_(pc.greater(bid,0),pc.greater_equal(ask,bid)),False)
        valid+=int(pc.sum(mask).as_py() or 0)
        selected=b.filter(mask)
        valid_ids.update(pc.unique(selected['permno']).to_pylist())
        years, ns=np.unique(pc.year(selected['DlyCalDt']).to_numpy(),return_counts=True)
        for year,n in zip(years, ns):
            yearly[int(year)]=yearly.get(int(year),0)+int(n)
    table=pd.read_csv(RESULTS/'phase2/kps36_definition_registry.csv').fillna('')
    additions={'ato':'ivao','noa':'ivao','rna':'ivao','fc2y':'xad','freecf':'wcapch','bidask':'dlybid dlyask'}
    issues={'q':'Appendix prose conflicts with CEQ mnemonic; final construction and ME timing need original code.',
            'suv':'Regression estimation and monthly aggregation windows, units and minimum observations unresolved.',
            'prof':'Exact GP source, numerator availability and BE fallback require KPS construction verification.',
            'fc2y':'Appendix XSGS versus XSGA and missing expense treatment unresolved.',
            'bidask':'Exact normalized spread, quote eligibility and monthly aggregation unresolved.',
            'freecf':'WCAPCH almost entirely NULL; same-version overlap and historical availability insufficient.'}
    table['current_source_fields_delivered']=table.characteristic.map(additions).fillna('')
    table['current_construction_status']=table.characteristic.map(lambda n: 'FORMULA_OR_IMPLEMENTATION_UNRESOLVED' if n in issues and n!='freecf' else ('FORMULA_AVAILABLE_DATA_INSUFFICIENT' if n=='freecf' else ('APPENDIX_FORMULA_SOURCE_MERGE_PENDING' if n in additions else 'APPENDIX_FORMULA_AND_FIELDS_FEASIBLE')))
    table['remaining_exact_definition_gap']=table.characteristic.map(issues).fillna('Final KPS construction code and all domain, missing and transform conventions not verified')
    table['calculation_frequency']=np.where(table.historical_window.str.startswith('annual'),'annual fundamental input mapped monthly','monthly characteristic; source frequency per appendix window')
    table['minimum_observations']=table.characteristic.map({'beta':'750 correlation; 120 volatility','idiovol':'15'}).fillna('No separate explicit minimum verified; preserve required lags and windows')
    table['denominator_contract']='Use named formula denominator; final sign, zero, fallback and clipping conventions unverified'
    table['cross_section_transform']='Final KPS rank normalization parameters and ties/missing convention pending original code; no L18 z-score substitution'
    table['exact_replication_certified']=False
    assert len(table)==36 and table.characteristic.is_unique
    table.to_csv(OUT/'L36_characteristic_feasibility.csv',index=False)
    stats=dict(funda_rows=len(funda),funda_duplicate_key_rows=int(funda.duplicated(keys,False).sum()),overlap_unique_keys=len(overlaps),
               overlap_matching_at_sale=int(agrees.sum()),fields=counts,quotes_both_nonnull=both,quotes_positive_noncrossed=valid,
               quote_valid_permnos=len(valid_ids),M1_permnos=panel.permno.nunique(),valid_quote_M1_overlap=len(valid_ids&m1_ids),
               quote_valid_by_year=yearly,strict_ready=0,readiness=table.current_construction_status.value_counts().to_dict())
    save_json('L36_execution_config.json',dict(execute_construct=False,independent_of_L18_gate=True,stats=stats,
              next_steps=['Verify final KPS original definitions and rank/lag/missing policy','Verify quote extraction SQL/version and PERMNO×date key uniqueness','Resolve accounting vintages and near-absent WCAPCH','Approve independent construction spec before execution']))
    write('L36_DATA_READINESS_REPORT.md',f"""# L36 数据准备

严格构造认证 **0/36**。既有 FNW 附录第64–67页的逐项合同可用于准备，其中状态分布为 {stats['readiness']}。这些是准备状态，正式KPS原码及最终养成规则仍待核实。未构造代理特征。L36不构成L18的Gate D条件。

Compustat 补件 {len(funda):,} 行，带币种的公司财报键有 {stats['funda_duplicate_key_rows']:,} 行处在重复键中。与本地clean的唯一键交集 {len(overlaps):,} 个，AT和SALE同时一致 {int(agrees.sum()):,} 个。字段非空、非零、时间与锚定匹配见配置，汇总为 {counts}。WCAPCH仅 {counts['wcapch']['nonnull']} 条非空，不能把缺失当零或借别的口径补齐。该表为带条件的Compustat导出，版本时间及完整历史PIT仍待证实。

日频独立报价字段存在。双边非空 {both:,} 行，bid正且ask不低于bid {valid:,} 行，涉及 {len(valid_ids):,} 只证券，其中与M1证券交集 {len(valid_ids&m1_ids):,}。行级检查未认证每个证券月的所需连续窗口或源键唯一性。数据导出SQL未交付，真实报价定义可核对CRSP公开CIZ映射，仍需来源与原KPS标准化确认。

q 的 CEQ符号与附录文字冲突，suv 的估计窗口与月度聚合待核实，prof 的GP来源及BE回退须查构造代码。fc2y的XSGS/XSGA及bidask的归一化也不能凭习惯选择。逐项来源、回看、最小观察数、分母、滞后、缺失及变换记录于 L36_characteristic_feasibility.csv。

来源：本地 FNW 附录和既有定义注册表、[KPS论文入口](https://www.nber.org/papers/w24540)、[CRSP CIZ映射](https://www.crsp.org/wp-content/uploads/guides/CRSP_Cross_Reference_Guide_1.0_to_2.0.pdf)。KPS最终构造代码尚不可核实，2018公开工作稿与2019正式版本区分。
""")
    return stats


def main():
    panel=pd.read_parquet(M1)
    registry=json.loads((OUT/'data_registry.partial.json').read_text(encoding='utf-8'))
    version=[]
    last_manifest=BASE/'source_reconciliation_20261204/reproducibility_manifest.json'
    prior=json.loads(last_manifest.read_text(encoding='utf-8'))
    published=ROOT/'research_data/ipca_alpha/supplements/20261204_crsp'
    def classify(name):
        if name=='crsp_stkdelists_allpermno_2000_2025.csv':
            return 'PARTIAL_CIZ_EVENT_EVIDENCE','crsp_a_stock.stkdelists + header','five action types; ends Dec30; no SELECT *; use matching only'
        if name.startswith('crsp_daily_239'):
            return 'PARTIAL_CIZ_DAILY_EVIDENCE','WRDS style CIZ daily fields','daily export SQL/release unavailable; fields absent; no official replacement'
        if name.startswith('crsp_names_history_239') and name.endswith('.csv'):
            return 'PARTIAL_CIZ_HISTORY_EVIDENCE','crsp_a_stock.wrds_names_query','conditionaltype absent; delivered universe 239, SQL text has no explicit PERMNO predicate'
        if name=='fyy1n5kspyskvcqk.csv':
            return 'UNKNOWN_KEYS_ONLY',None,'identifiers and dates only; never treat these rows as usable returns'
        if name=='comp_funda_l36_supplement.csv' or name.startswith('crsp_daily_quotes'):
            return 'L36_READINESS_ONLY', ('comp_na_daily_all.funda' if name.startswith('comp') else 'CIZ-shaped daily quotes'), 'separate research, no panel use'
        return 'HISTORICAL_REPRODUCTION_OR_METADATA',None,'historic comparison or query metadata; no automatic substitution'
    for r in registry:
        p=Path(r['source']);state,table,note=classify(p.name)
        duplicate=next((str(x) for x in published.rglob(p.name) if x.is_file() and sha(x)==r['sha256']),None)
        if p.suffix=='.rar':
            original=DATA.parent/p.name
            if original.is_file() and sha(original)==r['sha256']:
                duplicate=str(original)
        r.update(formal_status=state,source_table=table or r.get('source_table'),duplicate_sha256_path=duplicate,selection_note=note)
        version.append(dict(file=p.name,sha256=r['sha256'],status=state,duplicate_of=duplicate,rows=r.get('rows'),source_table=table,note=note))
    pd.DataFrame(version).to_csv(OUT/'source_version_reconciliation.csv',index=False)
    sources=[]
    for path in [DATA/'CRSP/crsp_clean_daily.parquet',DATA/'CRSP/ff_factors_daily.parquet',DATA/'Compustat/clean/comp_funda.parquet',DATA/'Compustat/clean/comp_fundq.parquet',DATA/'Compustat/link.parquet']:
        import pyarrow.parquet as pq
        pf=pq.ParquetFile(path)
        sources.append(dict(path=str(path),via_junction=str(ROOT/'Data'/path.relative_to(DATA)),bytes=path.stat().st_size,
                            sha256=sha(path),rows=pf.metadata.num_rows,schema=str(pf.schema_arrow),formal_status='FROZEN_L18_LINEAGE_REFERENCE'))
    save_json('data_registry.json',dict(date='2026-12-04 Asia/Shanghai',junction=str(ROOT/'Data'),target=str(DATA),
              delivered=registry,formal_lineage=sources,archive_member_inventory=str(RESEARCH/'phase2_5c/archive_inventory.csv'),source_versions_not_blended=True))
    # Preserve earlier interval attribution as received and keep all 872 labels missing.
    audit=pd.read_parquet(OUT/'holding_return_final_reconciliation.parquet')
    old=pd.read_parquet(BASE/'source_reconciliation_20261204/delisting_interval_reconciliation.parquet',
                       columns=['permno','t','assessment_final','entry_raw_price_valid','execution_feasibility_note'])
    audit=audit.drop(columns=['assessment_final','entry_raw_price_valid','execution_feasibility_note'],errors='ignore')
    audit=audit.merge(old.rename(columns={'t':'formation_date'}),on=KEY,how='left',validate='1:1')
    audit['needs_unavailable_policy_review']=audit.label_available & (~audit.audit_status.eq('EVENT_AND_CLEAN_PATH_AGREE_RAW_UNVERIFIED'))
    audit.to_parquet(OUT/'holding_return_final_reconciliation.parquet',index=False)
    candidates=audit[audit.needs_unavailable_policy_review].copy()
    candidates['decision']='REVIEW_ONLY_NOT_APPROVED'
    candidates['proposed_policy']='If source and economic boundary remain unresolved after reconciliation, evaluate unavailable label on this exact key'
    candidates[KEY+['audit_group','audit_status','event_types','diagnostic_raw_compounded_return','diagnostic_delta','decision','proposed_policy']].to_csv(OUT/'label_unavailable_review_candidates.csv',index=False)
    events=pd.read_parquet(OUT/'delisting_full_reconciliation.parquet')
    crossing=events[events.crosses_holding_boundary&events.component_agrees]
    no_component=events[events.event_formation_date.notna()&events.expected_delret.isna()&events.embedded_delret.isna()]
    issue=[]
    for e in crossing.itertuples():
        p=audit[audit.permno.eq(e.permno)&audit.formation_date.eq(e.proxy_formation_date)].iloc[0]
        return_without_component=(1+p.raw_stock_return)/(1+e.embedded_delret)-1 if e.embedded_delret!=-1 else np.nan
        issue.append(dict(permno=e.permno,formation_date=e.proxy_formation_date,issue='CROSS_WINDOW_TERMINAL_UNDER_EXISTING_365D_RULE',
                          event_date=e.delistingdt,attachment=e.clean_proxy_date,old_stock_return=p.raw_stock_return,
                          diagnostic_without_component=return_without_component,diagnostic_delta=return_without_component-p.raw_stock_return,
                          status='METHOD_APPROVAL_REQUIRED',authorized_label_change=False))
    g=audit[audit.audit_group.eq('other_anomaly')]
    checks=g[g.diagnostic_delta.notna()&g.raw_clean_differences.eq(0)&g.delivered_related_events.eq(0)&g.entry_trade_flag.eq('TR')&
             g.exit_trade_flag.eq('TR')&g.finite_raw_return_without_clean.gt(0)]
    for r in checks.itertuples():
        issue.append(dict(permno=r.permno,formation_date=r.formation_date,issue='OMITTED_NONTERMINAL_FINITE_ROWS_IN_DELIVERED_CIZ',
                          old_stock_return=r.raw_stock_return,diagnostic_without_component=r.diagnostic_raw_compounded_return,
                          diagnostic_delta=r.diagnostic_delta,status='NUMERIC_DIAGNOSTIC_PENDING_SOURCE_VERSION_AND_COVERAGE',authorized_label_change=False))
    rem=pd.DataFrame(issue)
    rem=pd.concat([rem,candidates[KEY+['audit_status']].rename(columns={'audit_status':'issue'}).assign(status='UNAVAILABLE_POLICY_REVIEW_ONLY',authorized_label_change=False)],ignore_index=True)
    rem.to_csv(OUT/'remediation_register.csv',index=False)
    panel['review_candidate']=pd.MultiIndex.from_frame(panel[KEY]).isin(pd.MultiIndex.from_frame(candidates[KEY]))
    labels=panel[panel.label_available].copy()
    selection=labels.groupby([labels.formation_date.dt.year.rename('year'),'review_candidate']).size().rename('stock_months').reset_index()
    selection.to_csv(OUT/'label_selection_yearly.csv',index=False)
    cols='size mom rev bm gp ag accr lev ep roe roa cfo_at ato pm capx_at issuance accr_bs rd_at'.split()
    exposure=labels.groupby('review_candidate')[cols].mean().T.rename(columns={False:'retained_mean',True:'candidate_mean'})
    exposure['std_mean_difference']=(exposure.candidate_mean-exposure.retained_mean)/labels[cols].std()
    exposure.to_csv(OUT/'label_selection_feature_exposures.csv',index_label='characteristic')
    candidates.groupby(['audit_group','event_types'],dropna=False).size().rename('stock_months').reset_index().to_csv(OUT/'label_selection_event_types.csv',index=False)
    l36_config=OUT/'L36_execution_config.json'
    lstat=(json.loads(l36_config.read_text(encoding='utf-8'))['stats']
           if '--reuse-verified-l36' in sys.argv and l36_config.exists()
           else l36(registry,panel))
    panel_manifest=json.loads((BASE/'final_completion_20261204/06_panels/robustness_panel_lineage_manifest.json').read_text(encoding='utf-8'))
    for r in panel_manifest['panels']:
        assert sha(r['path'])==r['sha256'],r['path']
    frozen=json.loads((RESULTS/'phase3a_inference_validation/M0_frozen_inventory.json').read_text())
    for name,r in frozen.items():
        assert sha(RESULTS/'l18_alpha_test'/name)==r['sha256'],name
    for name,h in prior['production_hashes_verified'].items():
        assert sha(ROOT/name)==h,name
    panel_manifest.update(all_versions_verified=True,no_label_change=True,frozen_historical_files_verified=len(frozen))
    save_json('panel_version_manifest.json',panel_manifest)
    gates=[dict(gate='A Baseline and Data Integrity',status='PASS',reason='Frozen panel/model/production hashes and read-only source registry verified'),
           dict(gate='B Attribution and Processing Lineage',status='WARNING',reason='New daily/quote provenance incomplete; event export is action/date filtered and not full'),
           dict(gate='C Data Remediation',status='WARNING',reason='Original fixes preserved; new version/holding attribution and unavailable policy unresolved'),
           dict(gate='D Panel Integrity and Specification',status='FAIL',reason='Incomplete event export and exact return-span provenance; 90507 material timing issue; no approved unavailable treatment'),
           dict(gate='E Reproducibility',status='WARNING',reason='Local audit and synthetic fit reproducible; missing full source provenance and no raw cold-start certification')]
    save_json('final_quality_gate_summary.json',dict(gates=gates,Gate_D='FAIL',phase3_ready=False,execute=False,verified_same_definition_label_corrections=0,
              confirmed_cross_window_attachment_cases=len(crossing),M1_changed=False,L36_strict_ready=lstat['strict_ready']))
    command=f'.venv_ipca\\Scripts\\python.exe research/ipca_alpha/estimate_panel_ipca.py --panel "{M1}" --panel-sha256 {CFG["current_panel"]["sha256"]} --K 5'
    config=CFG.copy();config.update(gate_D_status_file=str(OUT/'final_quality_gate_summary.json'),status='BLOCKED_DATA_ACCEPTANCE',
                                    explicit_user_execution_approval=False,execute=False,approved_K=[],read_only_preflight_command=command,
                                    required_future_runner=str(RESEARCH/'estimate_panel_ipca.py'))
    save_json('phase3_execution_config.json',config)
    st=json.loads((OUT/'return_integration_statistics.json').read_text())
    write('DATA_INVENTORY.md',f"""# 补件同步与清点

Data Junction 解析到 {DATA}。两处目录共 {len(registry)} 个文件。小型CSV、SQL和manifest按SHA256复制至各自本地归档，大RAR及1.8GB报价文件从E盘读取。旧RAR复用原成员清单，旧914事件和Momentum补件作为历史复现证据，不与新的导出合并成正式源。

正式L18沿用已冻结M1及其当前CIZ clean、FF、Compustat和Link谱系。新增补件仅作审计或L36准备。fyy1n5kspyskvcqk.csv仅含标识及日期且来源未确认。按实际来源与SQL分类，完整清单及重复证据在 data_registry.json 和 source_version_reconciliation.csv。
""")
    write('supplement_coverage_report.md',f"""# 补件与持有窗口覆盖

退市导出 {st['event_rows']:,} 行，SQL只查五种action且截至2025-12-30，不能作为全量事件的反证。与旧914事件同键比较，字段差异 {st['prior_version_difference']}。239证券日频文件有892,414行，但没有DlyPrevDt、DlyPrevPrcFlg、DlyRetMissFlg、DlyCumFacPr及DlyClose，历史属性缺ConditionalType。实际逐日覆盖含期前期后缓冲、日行重复、NULL、Y、状态区间重叠，分别记录于 security_date_holding_coverage.parquet 和 holding_return_final_reconciliation.parquet。

| 分组 | 股票月 | 入/退出及每日行齐备 | 有窗口内原始收益 | 全部会话均有唯一历史属性行 | 有补件相关事件 |
| --- | ---: | ---: | ---: | ---: | ---: |
""" + '\n'.join(f"| {k} | {v['rows']} | {v['all_entry_exit_and_session_rows']} | {v['raw_any_holding_return']} | {v['all_history_days']} | {v['related_events']} |" for k,v in st['all_groups'].items()) + f"""

2,726终止候选均有相关补件事件。2,724条同日分量和clean至终止的会话路径一致，保留原始路径证据不足状态。10564有路径缺口，90507有跨窗口附着。补件日频只有41个终止候选具备任一持有日收益。872原缺失标签中31个有新日频观测，本次没有相交事件新解释，既有归因与缺失保留。原归因是836条入场不早于终止、30条入场不符合原股票池、6条入场后无观测。明细保留原查验字段。

255条中有 {st['all_groups']['other_anomaly']['finite_raw_missing_from_clean']} 条窗口内非Y有限原始日收益没有clean行，{st['all_groups']['other_anomaly']['raw_clean_differences']} 条同日收益差异超出5e-7，分属80个股票月。对应行存在不等于可作为同版本完整收益。使用CRSP [duration旗标定义](https://www.crsp.org/wp-content/uploads/appendix/FlagType_RD.html)，仅将单交易日、正常非Y且完整路径的66个组合用于数值诊断。不可由单一有值收益推断跨缺口起点，也不可由数值相近推断数据版本。
""")
    case=issue[0] if len(crossing) else {}
    write('FINAL_DATA_ACCEPTANCE_REPORT.md',f"""# 最终数据验收结果

**Gate D 为 FAIL，Phase 3 当前不可执行。** 新交付退市表有可用事件证据，SQL范围仍狭于全量验收要求。239证券日频和历史已纳入定向审计，实际字段及版本, 尤其是跨期收益和成交证据仍有缺口。L36准备独立进行。

全样本已将交付事件和clean嵌入分量与全部784,100个M1持有区间匹配。源事件落入M1窗口 {st['delivered_event_in_M1']:,} 条，嵌入退市分量落入M1窗口 {st['clean_embedded_in_M1']:,} 条，均各有一个交付事件与之匹配。另有{len(no_component)}个窗口内事件原DelRet是NULL且不符合现有-30%规则，clean无终止分量符合该规则，合法缺失的分量不能直接置零。10,090条clean嵌入分量的复利组成均可复核，9,177个交付事件同365日内clean日期代理上的分量一致，其中318条为符合条件的-30%插补。附着代理基于最后clean行，生产用删除缺失收益前的合格原始行，两者边界仅在逐键证据充分时视为等价。旧901事件和997区间只复用；新源缺少的事件不能标记成没有事件。源SQL的2000起始足够覆盖M1起始期的向前检查，但不能认证1958起的完整生产原始清洗。

已确认 **1例跨月持有归属异常**。90507的2022-07-20事件（付款金额日期2022-07-21）附着到2021-09-22，进入2021-08-31形成的窗口，距离301天。按原365日回挂规则可以复现，仍存在实际事件在窗口外的重大收益定义问题。该标签原值 {case.get('old_stock_return',float('nan')):.8f}，仅移除该分量的反事实 {case.get('diagnostic_without_component',float('nan')):.8f}，差 {case.get('diagnostic_delta',float('nan')):.8f}。反事实不是可替换收益，不能证明此前可按计划退出或重定义资金处理。

确认可直接更新、符合现有同版本收益定义的标签 **0条**。{len(checks)}个股票月有非Y原始有限收益落在clean缺行，且满足同日重叠收益相符、入退出交易flag、完整逐日候选及无交付事件提示。逐键诊断值已保存，因源SQL/版本和全量事件覆盖不足，属于优先验证的截断候选。255组旧标签在本地clean重算最大误差 {g.clean_reproduction_delta.abs().max():.3g}，待审计有标签样本RF最大误差 {audit.rf_reproduction_delta.abs().max():.3g}。同版本核验须先于正式修复。

给出 **{len(candidates)}条待评估标签不可用键**，若全部获批，783,228个标签剩 {len(labels)-len(candidates):,} 个（{100*(len(labels)-len(candidates))/len(labels):.4f}%）；这是选择风险情景。按年、事件类型和冻结18项特征暴露输出对照。均值差最大的特征为 {', '.join(exposure.std_mean_difference.abs().nlargest(3).index)}。退出资格改变、非活跃、收益缺失及终止异常可能与收益尾部和特征暴露有关。先核实来源和可回补口径，剩余无法构造者再提交批准。保留原872条缺失，不增加新经济收益规则。形成股票池、入场执行和持有路径保留各自的判定职责。

M1保持784,100/783,228和原哈希，M0及47个旧估计/Bootstrap文件、各M2–M5变体经核验。未生成正式数值修复，未触发特征、donor、winsorization、标准化或样本重构。未来仅标签修复时只同步公共键的收益及资格。

Gate A PASS、B WARNING、C WARNING、D FAIL、E WARNING。RESTATED Compustat、历史复权、Link与事件版本限制保留。结论基于定向源验收及全M1事件匹配，不宣称全量原始数据冷启动。L36严格可构造认证 {lstat['strict_ready']}/36，详见独立报告。真实面板估计、正式Bootstrap及优化均未执行。
""")
    write('PHASE3_HANDOFF.md',f"""# Phase 3 交接

当前验收路径 {OUT}。Gate D FAIL，正式估计等待补齐全量事件、关键日频证据和重大归属问题处理，以及用户批准。M1 {M1}，SHA256 {CFG['current_panel']['sha256']}。现有工作未切换面板。

只读预检（在仓库根目录运行）

```powershell
{command}
.venv_ipca\\Scripts\\python.exe research/ipca_alpha/estimate_panel_ipca.py --synthetic
```

补件最小范围：沿用最终下载包全市场StkDelists SQL，只限2000–2025日期，保留所有action和事件字段。索取239证券实际已执行日频SQL及schema，使用原253窗口补齐六个缺字段中的日频五项及历史ConditionalType。对2,726候选只在核验需要时以入场至终止的未覆盖键及必要字段提出定向请求，既有证据先复用。优先查10564缺口及90507终止区间与原回挂证据。不得用后续资格条件删持仓日频。保留WRDS查询时间、版本、SQL与SHA。

未来执行由新版config的Gate D、execute、批准面板SHA和K共同控制。批准后选择全新输出目录，使用上述命令加 --model both --output-root <新目录> --acceptance <获批配置> --execute，K5和K6各运行一次。K4/K8另列敏感性；现有M0参数和p值不可当M1结果。Phase 4限批准的原始Bootstrap与M1残差诊断，额外block方法独立审批。Phase 5使用审计后同版本共同样本。L36路径独立。
""")
    state=RESEARCH/'missing_data/source_reconciliation/RESEARCH_STATUS.md'
    old=OUT/'previous_research_status.md'
    if not old.exists(): old.write_bytes(state.read_bytes())
    state.write_text(f'# 独立IPCA研究状态\n\n2026-12-04。Phase2.5最终补件已同步并审计，Gate D FAIL。\n\n当前交接：{OUT/"PHASE3_HANDOFF.md"}\n\nM1保持原SHA，90507跨窗归属待裁定。L36字段准备完成，严格构造待核实。下一步按新交接补证并审批。\n',encoding='utf-8')
    files=[dict(path=str(p.relative_to(ROOT)),sha256=sha(p),bytes=p.stat().st_size) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='reproducibility_manifest.json']
    code=[Path(__file__),Path(__file__).with_name('integrate_final_inventory.py'),Path(__file__).with_name('integrate_final_returns.py'),RESEARCH/'estimate_panel_ipca.py',RESEARCH/'l18_core.py']
    save_json('reproducibility_manifest.json',dict(files=files,code=[dict(path=str(p),sha256=sha(p)) for p in code],
              previous_manifest_sha256=sha(last_manifest),no_source_writes=True,real_fit_executed=False,formal_bootstrap_executed=False,
              M1_sha256=sha(M1),source_registry='data_registry.json'))
    print('FINALIZED',len(files), 'candidate keys',len(candidates),'truncation diagnostics',len(checks),'output',OUT)


if __name__=='__main__':
    main()
