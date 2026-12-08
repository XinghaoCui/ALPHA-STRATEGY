"""Check saved results independently without refitting a strategy or factor model."""
import json
from pathlib import Path
from math import fsum, prod, isclose
import sys
import runpy
import csv

ROOT = Path(__file__).resolve().parent
m = runpy.run_path(str(ROOT/"audit.py"))
pd = m["pd"]
np = m["np"]
ar = ROOT/"stage1_attribution"
br = ROOT/"phase3_readiness"
read = lambda directory, name: pd.read_csv(directory/(name+".csv"))
if "--refresh-own-inventory" in sys.argv:
    source = m["sources"]()
    source.to_csv(ar/"01_SOURCE_INVENTORY.csv",index=False)
    source[["role","path","bytes","sha256","historical_hash_match"]].to_csv(ROOT/"reports/05_SOURCE_HASH_MANIFEST.csv",index=False)
source = read(ar,"01_SOURCE_INVENTORY")
for row in source.itertuples():
    assert m["sha"](Path(row.path)) == row.sha256
for row in read(br,"01_POST2025_DATA_INVENTORY").dropna(subset="sha256").itertuples():
    assert m["sha"](Path(row.path)) == row.sha256 and pd.Timestamp(row.last).year <= 2025
target = source[source.role.eq("published frozen IPCA sleeve formation targets")]
assert target.sha256.nunique()==1 and target.duplicate_key_rows.eq(0).all()
leg = read(ar,"02_LEG_MONTHLY_PNL")
assert len(leg)==655 and not leg.duplicated(["realized_month","leg"]).any() and leg.isna().sum().sum()==0
order = read(ar,"04_SHARED_ORDER_RECONCILIATION")
assert not order.duplicated(["realized_month","clock"]).any()
assert order[["direct_parent","shared_parent"]].sum().sum()==418093
for row in order.itertuples():
    assert isclose(row.direct_cost+row.shared_cost,row.modeled_order_cost,abs_tol=1e-12)
    assert isclose(row.counterfactual_no_netting_cost-row.modeled_order_cost,row.netting_benefit,abs_tol=1e-12)
for cap in ("pb","regt"):
    sub = read(ar,"07_PB_REGT_RECONCILIATION").query("capital==@cap")
    costs = read(ar,"05_PORTFOLIO_COST_ATTRIBUTION").query("capital==@cap").set_index("realized_month")
    frozen = pd.read_csv(m["P03"]/f"p03_{cap}/p03_ledger_monthly.csv")
    nav_factors = []
    for row,orig in zip(sub.itertuples(),frozen.itertuples(),strict=True):
        assert row.realized_month == str(orig.realized_month)[:7]
        sleeve_pnl = leg.loc[leg.realized_month.eq(row.realized_month),"trade_net_before_shared_costs"].tolist()
        other = costs.loc[row.realized_month]
        total = fsum([*sleeve_pnl, -row.shared_modeled_cost,
                      other.identified_core_modeled_basis_roll,other.unallocated_capital_net])
        nav_factors.append(1+total)
        assert isclose(total,orig.total_net,rel_tol=0,abs_tol=1e-10)
        assert isclose(total-orig.rf,orig.excess_total,rel_tol=0,abs_tol=1e-10)
        assert isclose(prod(nav_factors),orig.nav_total,rel_tol=0,abs_tol=1e-10)
power = read(br,"08_POWER_AND_PRECISION")
assert power.loc[power.hac_lag_planning.eq(4),"months_two_sided_95_halfwidth_1pct"].eq(262).all()
assert power.loc[power.hac_lag_planning.eq(4),"months_80pct_power_true_historical_over_1pct"].eq(68).all()
print("Validated end-of-run hashes, 655 distinct leg-months, fitted-source target equality, 418,093 net parents, both 131-month accounting chains and the power thresholds.")
