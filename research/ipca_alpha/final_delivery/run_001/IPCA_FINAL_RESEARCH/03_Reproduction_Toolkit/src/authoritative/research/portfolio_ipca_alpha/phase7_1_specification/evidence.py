"""Small diagnostics on frozen Phase 6.2, without estimation."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd


ROOT = Path(r"C:\Users\Han\Projects\ALPHA-STRATEGY")
RES = ROOT/"results"
BASE = RES/"independent_ipca_alpha"
P3 = BASE/"phase3_replication_20261204"
P62 = RES/"portfolio_ipca_alpha/phase6_2_replay_20261208/run_002"
OLD = RES/"fiveleg_improvement_20261201"
RUNS = RES/"portfolio_ipca_alpha/phase7_1_specification_20261208"


def load(p):
    return json.loads(p.read_text(encoding="utf8"))


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def verify(hashes):
    for path, expected in hashes.items():
        if sha(path)!=expected:
            raise RuntimeError(f"Frozen hash mismatch: {path}")


def main():
    assert Path.cwd().resolve()==ROOT and sys.dont_write_bytecode
    m = load(P62/"reproducibility_manifest.json")
    protected = load(P62/"protected_inputs.json")
    protected.update({str(P62/r["path"]):r["sha256"] for r in m["outputs"]})
    protected[str(P62/"reproducibility_manifest.json")] = sha(P62/"reproducibility_manifest.json")
    sources = [ROOT/name for name in ("ipca_full.py","ipca_kselect.py","ipca_portfolio.py","characteristics.py","exp_combo_methods.py")]
    sources += [RES/f"ipca_full_{s}_20100101.csv" for s in ("meta","gamma","grid","ols_holdings")]
    sources += [OLD/n for n in ("p02_ipca_reconnect.py","p02_config.json","p02_variant_returns.csv","p02_variant_summary.csv")]
    for path in sources:
        protected.setdefault(str(path),sha(path))
    verify(protected)
    RUNS.mkdir(exist_ok=True)
    for i in range(1,1000):
        out=RUNS/f"run_{i:03}"
        try:
            out.mkdir()
            break
        except FileExistsError:
            continue
    (out/"protected_inputs.json").write_text(json.dumps(protected,indent=2),encoding="utf8")
    rel=load(P3/"conditional_research_release.json")
    panel=Path(rel["panels"]["A"]["path"])
    assert sha(panel)==rel["panels"]["A"]["sha256"] and rel["gate_d_original_status"]=="FAIL"
    schema=["formation_date","permno","execution_date","realization_date","accounting_available_at","accounting_matched"]
    a=pd.read_parquet(panel,columns=schema)
    assert not a.duplicated(schema[:2]).any()
    dates=a[["formation_date","execution_date","realization_date"]].drop_duplicates().sort_values("formation_date")
    assert dates.formation_date.is_unique
    dates.to_csv(out/"factor_calendar.csv",index=False)
    release_paths=[]
    for model,label in (("restricted","R"),("unrestricted","U")):
        p=P3/f"A-K5/fit_K5_{model}.npz"
        with np.load(p,allow_pickle=False) as f:
            assert f["F"].shape==(5,292) and f["G"].shape==(19,5+(label=="U"))
            release_paths.append(dict(model=model,path=str(p),sha256=sha(p),G=list(f["G"].shape),F=list(f["F"].shape)))
    p=P3/"A-K5/moments.npz"
    with np.load(p,allow_pickle=False) as f:
        np.testing.assert_array_equal(f["dates"],dates.formation_date.to_numpy())
    release_paths.extend([dict(model="moments",path=str(p),sha256=sha(p)),dict(model="Panel A",path=str(panel),sha256=sha(panel))])

    opening=pd.read_parquet(P62/"executed_leg_opening_capital_weights.parquet")
    net=pd.read_parquet(P62/"combined_session_orders.parquet")
    key=["formation_date","execution_date","clock","security_id"]
    combined=opening.groupby(key,as_index=False).capital_share.sum()
    both=combined.merge(net[key+["after_capital_weight"]],on=key,how="outer",validate="one_to_one")
    delta=both.capital_share.fillna(0)-both.after_capital_weight.fillna(0)
    assert delta.abs().max()<=1e-10
    x=net.loc[net.after_capital_weight.ne(0)].copy()
    x["permno"]=pd.to_numeric(x.security_id,errors="coerce").astype("Int64")
    x=x.merge(a,on=["formation_date","permno"],how="left",suffixes=("_actual","_panel"),validate="many_to_one",indicator=True)
    x["abs_exposure"]=x.after_capital_weight.abs()
    x["asset_class"]=np.where(x.permno.isna(),"synthetic_hedge","stock")
    x["side"]=np.where(x.after_capital_weight.gt(0),"long","short")
    x["map_reason"]=np.select([
        x.permno.isna(),~x.formation_date.isin(dates.formation_date),x["_merge"].ne("both"),
        x.accounting_available_at.gt(x.formation_date),x.execution_date_actual.ne(x.execution_date_panel),
        x.clock.eq("next_open")],[
        "synthetic_hedge","no_panel_formation","permno_absent_at_formation","accounting_date_violation",
        "execution_date_mismatch","key_and_date_match_next_open"],default="key_and_date_match_next_close")
    x.to_parquet(out/"net_session_mapping_diagnostic.parquet",index=False)
    x["key_matched"]=x["_merge"].eq("both")
    x["matched_abs"]=x.abs_exposure.where(x.key_matched,0.)
    x["matched_signed"]=x.after_capital_weight.where(x.key_matched,0.)
    x.groupby(["formation_date","clock","asset_class","side","map_reason"]).agg(
        positions=("security_id","size"),gross=("abs_exposure","sum"),signed=("after_capital_weight","sum"),
        mapped_gross=("matched_abs","sum"),mapped_signed=("matched_signed","sum")).to_csv(out/"net_session_coverage.csv")
    leg=pd.read_csv(P62/"mapping_coverage.csv").groupby("leg")[[
        "position_rows","matched","abs_weight","matched_abs","stock_signed_weight","matched_signed"]].sum()
    leg["record_coverage"]=leg.matched/leg.position_rows
    leg["absolute_coverage"]=leg.matched_abs/leg.abs_weight
    leg.to_csv(out/"leg_daily_coverage.csv")
    capital=pd.read_csv(P62/"monthly_replayed_capital.csv")
    e=pd.read_csv(RES/"ipca_portfolio_evaluation/frozen_mapping_20261208/p02_ex_ipca_return_control.csv")
    for ledger in (capital,e):
        ledger["realized_month"]=pd.to_datetime(ledger.realized_month,format="mixed").dt.to_period("M")
    p02=pd.read_csv(OLD/"p02_variant_returns.csv")
    pair=capital.merge(e,on=["formation_date","realized_month"],suffixes=("_5","_4"),validate="one_to_one")
    assert len(pair)==130
    np.testing.assert_allclose(p02.a_hist_ipca5,pair.total_net_5,atol=1e-10,rtol=0)
    np.testing.assert_allclose(p02.c_strict4,pair.total_net_4,atol=1e-10,rtol=0)
    np.testing.assert_allclose(pair.rf_4,pair.rf_5,atol=1e-10,rtol=0)
    eq=x[x.asset_class.eq("stock")]
    hedge=x[x.asset_class.eq("synthetic_hedge")]
    window=pd.read_parquet(P62/"07_common_window_returns.parquet")
    stat=dict(protected_count=len(protected),parameter_files=release_paths,factor_months=len(dates),
              first_factor=dates.iloc[0].astype(str).to_dict(),last_factor=dates.iloc[-1].astype(str).to_dict(),
              portfolio_months=len(capital),p02_common_natural_months=len(pair),
              same_window_valid=int(window.window_validity.sum()),rf_anchors=int(window.rf.notna().sum()),
              netting_max_abs=float(delta.abs().max()),net_stock_orders=len(eq),mapped_net_stock_orders=int(eq.key_matched.sum()),
              net_absolute_coverage=float(eq.matched_abs.sum()/eq.abs_exposure.sum()),
              net_stock_signed=float(eq.after_capital_weight.sum()),mapped_net_stock_signed=float(eq.matched_signed.sum()),
              missing_component_by_reason=eq.groupby("map_reason").size().to_dict(),
              unmatched_absolute_capital=float((eq.abs_exposure-eq.matched_abs).sum()),
              hedge_rows=len(hedge),hedge_signed_mean=float(hedge.after_capital_weight.mean()),
              cash_month_start_min=float(capital.free_cash.min()),cash_month_start_max=float(capital.free_cash.max()),
              borrowing_nonzero_months=int(capital.borrowing.ne(0).sum()),
              borrow_fee_nonzero_months=int(capital.borrow_fee.ne(0).sum()))
    (out/"diagnostics.json").write_text(json.dumps(stat,indent=2),encoding="utf8")
    verify(protected)
    print(out)


if __name__=="__main__":
    main()
