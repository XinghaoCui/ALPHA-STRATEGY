"""Trace 90507 to realized books and compute additive capital variance contributions."""
import duckdb
import numpy as np
import pandas as pd
from inventory import OUT, DATA, HIST
from exclusion import allocations
from common import MONTHS, P62, P72, ledger

def main():
    con=duckdb.connect(config={"threads":2})
    marks=str(P62/"marked_positions_component_books.parquet")
    w=allocations()
    con.register("alloc",w)
    m=con.execute("""SELECT p.*, a.scale FROM read_parquet(?) p
      JOIN alloc a ON a.formation_date=p.book_formation_date AND p.leg=a.leg
      WHERE permno=90507 AND (session_start=DATE '2021-09-22' OR session_end=DATE '2021-09-22')
      ORDER BY p.leg,p.session_start,p.book_formation_date""",[marks]).df()
    m["on_proxy_open_to_close"]=(m.close_mark_dollars-m.opening_dollars)*m.scale
    m["on_proxy_prev_close_to_next"]=(m.end_mark_dollars-m.close_mark_dollars)*m.scale
    m.to_csv(OUT/"P03_90507_BOOK_TRACE.csv",index=False)
    nat=pd.read_parquet(P72/"natural_month_label_audit.parquet")
    nat[nat.permno.eq(90507)&nat.formation_date.between("2021-07-01","2022-08-01")].to_csv(
        OUT/"NATURAL_MONTH_90507_TRACE.csv",index=False)
    daily=con.execute("""SELECT date,ret,delret,tot_ret,adjusted_return.delret_imputed,prcflg
      FROM read_parquet(?) adjusted_return WHERE permno=90507 AND date BETWEEN DATE '2021-09-20' AND DATE '2022-07-25'
      ORDER BY date""",[str(DATA/"CRSP/crsp_clean_daily.parquet")]).df()
    daily.to_csv(OUT/"CLEAN_DAILY_90507_TRACE.csv",index=False)
    comp=pd.read_parquet(HIST/"phase7_4_to_7_6_20261208/run_001/phase7_5/five_leg_monthly_contribution_ledger.parquet").loc[
        MONTHS.astype(str)]
    cols=["core","small","wq40Q","neissQ","ipca","shared"]
    np.testing.assert_allclose(comp[cols].sum(axis=1),ledger().loc[MONTHS].excess_total,atol=1e-10,rtol=0)
    n=comp.nm_b
    risk=pd.DataFrame([dict(component=c,annual_variance_contribution=12*comp[c].cov(n),
                            variance_share=comp[c].cov(n)/n.var(),corr_with_net_excess=comp[c].corr(n),
                            avg_contribution_bp=comp[c].mean()*1e4) for c in cols])
    np.testing.assert_allclose(risk.variance_share.sum(),1,atol=1e-12,rtol=0)
    risk.to_csv(OUT/"P03_CAPITAL_VARIANCE_CONTRIBUTION.csv",index=False)

if __name__=="__main__":
    main()

