"""Feasibility manifest only; original final definitions remain unverified."""
from config import OUTPUT
import csv
NAMES = "size mom_12_2 mom_1_0 mom_12_7 beta rel_high ol at cto idio_vol turnover spread_mean a2me s2p pcm fc2y roe roa sga2m suv mom_36_13 pm beme ato e2p c d2a dpi2a q free_cf rna investment prof lev oa noa".split()
FIELDS = {
 'size':'prc,shrout', 'mom_12_2':'ret,adjclose','mom_1_0':'ret,adjclose','mom_12_7':'ret','beta':'ret,mktrf,rf','rel_high':'prc,adjclose','ol':'cogs,xsga,at','at':'at','cto':'sale,at','idio_vol':'ret,mktrf,rf','turnover':'vol,shrout','spread_mean':'bid,ask (not available; high/low are not substitutes)','a2me':'at,prc,shrout','s2p':'sale,prc,shrout','pcm':'sale,cogs','fc2y':'xrd,xsga,xad,sale (xad unavailable)','roe':'ib,ceq','roa':'ib,at','sga2m':'xsga,prc,shrout','suv':'ret,vol','mom_36_13':'ret','pm':'operating income,sale (exact item unverified)','beme':'ceq,seq,txditc,pstk,prc,shrout','ato':'sale,net operating assets','e2p':'ib,prc,shrout','c':'che,at (exact denominator unverified)','d2a':'dp,at (exact definition unverified)','dpi2a':'ppegt,invt,at','q':'at,ceq,txdb,prc,shrout','free_cf':'oancf,capx (exact definition unverified)','rna':'operating income,net operating assets','investment':'at','prof':'sale,cogs,book equity','lev':'dlc,dltt,book equity','oa':'act,che,lct,dlc,txp,dp,at','noa':'at,che,ivao,dlc,dltt,mib,pstk,ceq (ivao unavailable)'}
def main():
 OUTPUT.mkdir(parents=True,exist_ok=True)
 with (OUTPUT/'l36_feasibility.csv').open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=['characteristic','exact_original_definition','required_fields_candidates','source','lookback','availability_lag','coverage','missingness','exact_feasibility','potential_deviation','reference']);w.writeheader()
  for name in NAMES:
   w.writerow(dict(characteristic=name,exact_original_definition='UNVERIFIED: final 2019 replication definitions unavailable',required_fields_candidates=FIELDS[name],source='Latest CRSP / Compustat only; candidate mapping, not implementation',lookback='UNVERIFIED',availability_lag='UNVERIFIED original KPS; L18 timing must not silently substitute',coverage='NOT COMPUTED: exact definition unresolved',missingness='Source-field null counts in data_checks.json; characteristic not computed',exact_feasibility='BLOCKED',potential_deviation='2018 draft names only; final 2019 list/formulas, windows, quarterly/annual choice, lag and rank transforms require verification; no proxies constructed',reference='https://marriott.byu.edu/upload/event/event_566/_doc/2018-kelly.pdf ; https://sethpruitt.net/research'))
def build_l36(*args,**kwargs):
 raise NotImplementedError('Verified final KPS L36 specification required; no proxy panel permitted')
if __name__=='__main__':main()
