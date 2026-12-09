"""2017 appendix registry; no proxy or full L36 construction."""
import json,csv
from pathlib import Path
from config import ROOT
O=ROOT/'results/independent_ipca_alpha/phase2'
# Formula transcription from supplied 2017 appendix PDF pages 64-67.
D={
'beta':(64,'corr(3-day log excess stock,market;5y)*sd(daily log excess stock;1y)/sd(market;1y)','ret rf mktrf','5y correlation min750;1y volatility min120'),
'a2me':(64,'AT/ME_Dec(t-1)','at prc shrout','annual'),
'assets':(64,'AT','at','annual'),
'ato':(64,'SALE/NOA_lag; NOA=(AT-CHE-IVAO)-(AT-DLC-DLTT-MIB-PSTK-CEQ)','sale at che ivao dlc dltt mib pstk ceq','annual plus lag'),
'bm':(64,'BE/ME_Dec(t-1); BE=SH+TXDITC-PS; SH=SEQ else CEQ+PS else AT-LT; PS=PSTKRV else PSTKL else PSTK','seq ceq at lt txditc pstkrv pstkl pstk prc shrout','annual'),
'c':(65,'CHE/AT','che at','annual'),
'cto':(65,'SALE/AT_lag','sale at','annual plus lag'),
'd2a':(65,'DP/AT','dp at','annual'),
'dpi2a':(65,'(delta PPEGT+delta INVT)/AT_lag','ppegt invt at','annual plus lag'),
'e2p':(65,'IB/ME_Dec(t-1)','ib prc shrout','annual'),
'fc2y':(65,'(XSGS+XRD+XAD)/SALE; XSGS text differs from XSGA item','xsga xrd xad sale','annual'),
'freecf':(65,'(NI+DP-WCAPCH-CAPX)/BE','ni dp wcapch capx seq ceq at lt txditc pstkrv pstkl pstk','annual'),
'idiovol':(65,'sd(residual daily excess stock return on FF3)','ret rf mktrf smb hml','previous month min15'),
'invest':(65,'AT/AT_lag-1','at','annual plus lag'),
'lev':(65,'(DLTT+DLC)/(DLTT+DLC+SEQ)','dltt dlc seq','annual'),
'mktcap':(65,'PRC*SHROUT previous month','prc shrout','previous month'),
'turn':(65,'previous month VOL/SHROUT','vol shrout','previous month'),
'noa':(66,'[(AT-CHE-IVAO)-(AT-DLC-DLTT-MIB-PSTK-CEQ)]/AT_lag','at che ivao dlc dltt mib pstk ceq','annual plus lag'),
'oa':(66,'[delta(ACT-CHE)-delta(LCT-DLC-TXP)-DP]/AT_lag','act che lct dlc txp dp at','annual plus lag'),
'ol':(66,'(COGS+XSGA)/AT','cogs xsga at','annual'),
'pcm':(66,'(SALE-COGS)/SALE','sale cogs','annual'),
'pm':(66,'OIADP/SALE','oiadp sale','annual'),
'prof':(66,'GP/BE; GP accounting gross profit identity SALE-COGS requires code confirmation','sale cogs seq ceq at lt txditc pstkrv pstkl pstk','annual'),
'q':(66,'(AT+ME-CEQ-TXDB)/AT; prose labels CEQ as cash, an inconsistency','at prc shrout ceq txdb','annual'),
'w52h':(66,'previous month-end PRC / previous52-week high price','prc','52 weeks'),
'rna':(66,'OIADP/NOA_lag','oiadp at che ivao dlc dltt mib pstk ceq','annual plus lag'),
'roa':(66,'IB/AT_lag','ib at','annual plus lag'),
'roe':(67,'IB/BE_lag','ib seq ceq at lt txditc pstkrv pstkl pstk','annual plus lag'),
'mom':(67,'compound return months12 through2 before predicted return','ret','12..2 months'),
'intmom':(67,'compound return months12 through7 before predicted return','ret','12..7 months'),
'strev':(67,'lagged one-month return; appendix label r2-1','ret','1 month'),
'ltrev':(67,'compound return months36 through13 before predicted return','ret','36..13 months'),
's2p':(67,'SALE/December market capitalization','sale prc shrout','annual'),
'sga2s':(67,'XSGA/SALE','xsga sale','annual'),
'bidask':(67,'average daily quoted bid-ask spread in previous month; exact normalization requires cited paper/code','bid ask','previous month'),
'suv':(67,'(VOL-predicted VOL)/sd(regression residual); daily VOL regressed on intercept and positive/negative absolute returns','vol ret','regression estimation window/aggregation not stated')}
def main():
 O.mkdir(parents=True,exist_ok=True)
 schemas=json.loads((ROOT/'research/ipca_alpha/references/latest_schema_search.json').read_text())
 # OAP portfolio signals cannot substitute raw financial source fields.
 available=set().union(*(set(x['fields']) for x in schemas if '/Compustat/' in x['path'].replace('\\','/') or '/CRSP/' in x['path'].replace('\\','/')))
 rows=[]
 for name,(page,formula,fields,window) in D.items():
  absent=sorted(set(fields.split())-available)
  ambiguous=name in ('q','suv','prof','fc2y','bidask')
  status='MISSING_FIELDS' if absent else ('DEFINITION_AMBIGUITY' if ambiguous else 'FORMULA_AND_FIELDS_FEASIBLE')
  rows.append(dict(characteristic=name,source='FNW NBER WP23227 March2017 Online Appendix I',pdf_page=page,definition=formula,required_fields=fields,missing_fields=' '.join(absent),units='AT and accounting USD millions; ME=abs(PRC)*SHROUT/1000 USD millions; ratios dimensionless except assets/size/volume residual',historical_window=window,accounting_timing='fiscal year t-1 applied July t to June t+1 unless otherwise specified (PDF64); not L18 fixed6mo',missing_value_treatment='NOT SPECIFIED fully in appendix; original construction code inaccessible',local_fields=' '.join(sorted(set(fields.split())&available)),feasibility=status,exact_replication_certified=False,ambiguity='Original code/license not accessible in public directory HTML; cannot certify denominator fallback, missing conventions, split/volume handling or final paper consistency'))
 with (O/'kps36_definition_registry.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 req=[dict(wrds_table='comp.funda',fields='xad ivao wcapch',date_range='1998-01-01..2025-12-31 (annual lag/warmup; extend if final protocol requires)',identifiers='gvkey datadate; preserve indfmt datafmt popsrc consol curcd and release metadata',affected='fc2y ato noa rna freecf',reason='absent in latest raw AND clean schema'),dict(wrds_table='CRSP CIZ StkDlySecurityData / WRDS crsp.dsf_v2 (catalog name to confirm at approved connection)',fields='DlyBid DlyAsk DlyCalDt PERMNO; legacy dsf bid ask only if same current release mapping is verified',date_range='2000-01-01..2025-12-31',identifiers='PERMNO DlyCalDt',affected='bidask',reason='daily closing quote fields absent; not intraday TAQ, do not use high/low')]
 with (O/'missing_fields_request.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(req[0]));w.writeheader();w.writerows(req)
 counts={s:sum(x['feasibility']==s for x in rows) for s in set(x['feasibility'] for x in rows)}
 report='# KPS36 可行性核实\n\n已读2017 NBER原始PDF第64–67页（本地公开参考文件）；未使用2020扩展列表。\n\n'+str(counts)+'\n\n严格原码一致性认证：0/36。此数字表示尚未认证，不表示36项都缺数据。公式与字段可行项仅指附录层面可构造，不等于原码精确复现。六项因缺字段受阻；另外 q/suv/prof 有文字或执行细节待核对。\n\n缺失 xad、ivao、wcapch、bid、ask。xsga、oiadp、dltt、mib 均在最新年报raw及clean中，不能宣称缺失。q将CEQ称为现金有文字冲突；fc2y将XSGA写作XSGS；prof的GP需要核对原码如何取得；SUV未明示回归估计窗口与月内聚合。bidask引用日收盘报价，不证明需要TAQ。\n\n作者Code and Data链接可定位，但返回HTML没有文件清单和原始构造代码；没有下载整包潜在授权数据，也未声称已审查其许可。DOI落地页未提供可读取正文，故Section4.1与原码的交叉核对仍受阻。已保存网页证据与2017PDF。\n\n有限smoke：未对含歧义或缺字段的L36构造代理；只对明确会计比率做有限检查，见 kps36_smoke.csv。下一步按missing_fields_request.csv申请批准后才可连接WRDS，并先取得原始构造代码。\n'
 (O/'kps36_feasibility_report.md').write_text(report,encoding='utf-8')
 import pandas as pd
 from data_adapter import bind
 dl=bind();a=dl.load_comp('a',columns=['gvkey','datadate','at','che','dp','oiadp','sale','xsga','dlc','dltt','seq'],start='2019-01-01',end='2019-12-31')
 smoke=[]
 for nm,x in {'c':a.che/a["at"].where(a["at"]>0),'d2a':a.dp/a["at"].where(a["at"]>0),'pm':a.oiadp/a.sale.where(a.sale>0),'sga2s':a.xsga/a.sale.where(a.sale>0),'lev':(a.dlc+a.dltt)/(a.dlc+a.dltt+a.seq)}.items():
  smoke.append(dict(characteristic=nm,rows=len(x),finite=int(__import__('numpy').isfinite(x).sum()),missing=int(x.isna().sum()),scope='2019 annual source formula only; no full L36 timing panel'))
 pd.DataFrame(smoke).to_csv(O/'kps36_smoke.csv',index=False)
 print(counts)
if __name__=='__main__':main()
