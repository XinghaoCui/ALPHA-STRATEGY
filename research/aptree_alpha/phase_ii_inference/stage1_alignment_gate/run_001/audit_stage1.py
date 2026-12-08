"""Read-only source audit. Only the already-published PB/AP10_B/M3 is refit."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm

ROOT=Path.cwd()
OUT=Path(__file__).resolve().parent
BASE=ROOT/"results/aptree_alpha_20261204"
P03=ROOT/"results/fiveleg_improvement_20261201"
RUN=BASE/"phase_04_10_l10/run_002"
REF=BASE/"phase_01_04/run_001"
PEER=Path("C:/Users/Han/Projects/ALPHA-STRATEGY/results/portfolio_ipca_alpha/phase6_2_replay_20261208/run_002")
MONTHS=pd.period_range("2015-02","2025-12",freq="M")
FACTORS=["MKT-RF","SMB","HML","RMW","CMA","MOM"]
LEGS=["core","small","wq40Q","neissQ","ipca"]
NAMES=["Core Momentum","Small Overnight Reversal","WQ40Q","NeissQ","IPCA"]
FIXED="42d175e7dc770757a8b438bfe18b740fe5bb4612e0fc75352a110e9bbab44107"
HISTORY=json.loads((BASE/"DATA_VERSION_MANIFEST.json").read_text(encoding="utf-8"))
FILES=json.loads((RUN/"REPRODUCIBILITY_HASHES.json").read_text(encoding="utf-8"))
COMPAT=json.loads((RUN/"INDEPENDENT_FORMAL_CHECK.json").read_text(encoding="utf-8"))
PEER_HASH=json.loads((PEER/"reproducibility_manifest.json").read_text(encoding="utf-8"))
PEER_EXPECTED={v["path"]:v["sha256"] for v in PEER_HASH["outputs"]}
AUDITED=[]

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()

def track(path,expected=None,group="Frozen aggregate"):
    actual=digest(path)
    AUDITED.append(dict(group=group,path=str(path.resolve()),bytes=path.stat().st_size,
                       expected=expected,sha256=actual,status="MATCH" if expected==actual else
                       "OBSERVED_NO_PRIOR_HASH" if expected is None else "FAILED"))
    if expected is not None and expected!=actual:
        raise ValueError(f"Input fingerprint mismatch: {path}")

def as_months(data,label="realized_month"):
    raw=data[label].astype(str)
    periods=pd.PeriodIndex(raw.str[:7],freq="M")
    if not periods.is_unique or not periods.equals(MONTHS):
        raise ValueError(f"Unexpected realized calendar: {label}")
    return data.set_index(periods)

def maxerr(a,b):
    return float(np.max(np.abs(np.asarray(a,float)-np.asarray(b,float))))

def primary():
    assert FILES["BENCHMARK_FREEZE_MANIFEST.json"]==FIXED
    for name in ("BENCHMARK_FREEZE_MANIFEST.json","FROZEN_AP_TEST_SERIES.csv","FORMAL_ALPHA.csv"):
        track(RUN/name,FILES[name])
    track(RUN/"FORMAL_BETAS.csv")
    track(RUN/"HELD_OUT_SCORING_MANIFEST.json")
    scoring=json.loads((RUN/"HELD_OUT_SCORING_MANIFEST.json").read_text(encoding="utf-8"))
    assert scoring==dict(months=131,freeze_sha256=FIXED,factor_sha256=FILES["FROZEN_AP_TEST_SERIES.csv"])
    for name,sha in COMPAT["historical_inputs"].items():
        track(REF/name,sha)
    prov=json.loads((REF/"official_ff6_provenance.json").read_text(encoding="utf-8"))
    for name, key in [("F-F_Research_Data_5_Factors_2x3_CSV.zip","ff5_sha256"),
                      ("F-F_Momentum_Factor_CSV.zip","mom_sha256")]:
        track(ROOT/"references/aptree"/name,prov[key])
    track(REF/"official_ff6_provenance.json")
    frozen=as_months(pd.read_csv(REF/"frozen_strategy_monthly.csv"))
    ap=as_months(pd.read_csv(RUN/"FROZEN_AP_TEST_SERIES.csv"))
    ff=as_months(pd.read_csv(REF/"ff6_monthly.csv"))
    ledger={}
    audit=[]
    for name,source in [("AP10_B",ap[["AP10_B"]]),("FF6 and official RF",ff[FACTORS+["RF"]])]:
        missing=int(source.isna().sum().sum())
        assert np.isfinite(source).all().all()
        audit.append(dict(input=name,months=len(source),duplicates=0,missing=missing,
                          from_month=str(MONTHS[0]),to_month=str(MONTHS[-1]),units="decimal"))
    for cap,info in HISTORY["p03"].items():
        for rel,sha in info["files"].items():
            path=ROOT/rel
            track(path,sha)
            if path.suffix==".csv":
                ledger[cap]=as_months(pd.read_csv(path))
        d=ledger[cap]
        check=d[["total_net","rf","excess_total"]]
        assert np.isfinite(check).all().all()
        assert (pd.DatetimeIndex(pd.to_datetime(d.formation_date)).to_period("M")+1).equals(MONTHS)
        error=maxerr(d.total_net-d.rf,d.excess_total)
        same=maxerr(d.excess_total,frozen[f"{cap}_excess_total"])
        assert max(error,same)<1e-12
        audit.append(dict(input=cap,months=len(d),duplicates=0,missing=0,from_month=str(MONTHS[0]),
                          to_month=str(MONTHS[-1]),units="decimal already net excess",
                          max_excess_identity_error=error,max_archived_excess_error=same,
                          max_official_vs_ledger_rf_difference=maxerr(d.rf,ff.RF)))
    assert maxerr(ledger["pb"].rf,ledger["regt"].rf)<1e-12
    x=sm.add_constant(ff[FACTORS].join(ap[["AP10_B"]].rename(columns={"AP10_B":"AP_MVE"})),has_constant="add")
    y=ledger["pb"].excess_total
    check=sm.OLS(y,x).fit(cov_type="HAC",cov_kwds={"maxlags":4,"use_correction":False})
    a=check.params["const"]
    se=check.bse["const"]
    original=pd.read_csv(RUN/"FORMAL_ALPHA.csv").query(
        "benchmark=='AP10_B' and capital=='PB' and model=='FF6_plus_AP' and lag==4").iloc[0]
    reproduced=dict(alpha_monthly=float(a),alpha_annual=float(12*a),nw_se_monthly=float(se),nw_se_annual=float(12*se),
        t=float(check.tvalues["const"]),p_one_sided_positive=float(norm.sf(check.tvalues["const"])),
        p_two_sided=float(check.pvalues["const"]),ci95_annual_low=float(12*check.conf_int().loc["const",0]),
        ci95_annual_high=float(12*check.conf_int().loc["const",1]),r_squared=float(check.rsquared))
    for key,value in reproduced.items():
        np.testing.assert_allclose(value,float(original[key]),atol=1e-12,rtol=1e-10)
        audit.append(dict(input="PB/AP10_B/M3 HAC4 reproduction",metric=key,
                          frozen=float(original[key]),reproduced=value,abs_difference=abs(value-original[key]),months=131))
    archived_betas=pd.read_csv(RUN/"FORMAL_BETAS.csv").query(
         "benchmark=='AP10_B' and capital=='PB' and model=='FF6_plus_AP' and lag==4")
    beta=archived_betas.set_index("factor").beta.reindex(x.columns[1:])
    np.testing.assert_allclose(beta,check.params.iloc[1:],atol=1e-12,rtol=1e-10)
    pd.DataFrame(audit).to_csv(OUT/"02_PORTFOLIO_ALIGNMENT_AUDIT.csv",index=False)
    return ledger,reproduced

def legacy_bridge(ledger):
    for name in ("reconciliation.csv","long_short_attr.csv","a2_weights.csv","p03_capital_ledger.py","p01_baseline.py",
                 "p04_config.json","ipca_fixed_returns.csv"):
        track(P03/name,group="Historical formation and trade evidence")
    for name in ("exp_combo_methods.py","holdings_ledger.py","results/ipca_full_ols_holdings_20100101.csv"):
        track(ROOT/name,group="Production source")
    for name in ("replayed_leg_returns.csv","replayed_capital_weights.csv","core_scaling_and_hedge.csv",
                 "monthly_replayed_capital.csv","06_monthly_reconciliation.csv","mapping_coverage.csv",
                 "07_common_window_returns.parquet","monthly_replay_status.json","PHASE6_2_FINAL_REPORT.md"):
        track(PEER/name,PEER_EXPECTED.get(name),group="Prior IPCA endpoint audit (read-only)")
    ref=pd.read_csv(P03/"reconciliation.csv",parse_dates=["date"])
    combined=ref.loc[ref.level.eq("combined")].set_index("date",verify_integrity=True)
    legs=ref.loc[ref.level.eq("leg")].pivot(index="date",columns="leg",values="natural_net")
    replay=pd.read_csv(PEER/"replayed_leg_returns.csv",index_col=0,parse_dates=True)
    weights=pd.read_csv(PEER/"replayed_capital_weights.csv",index_col=0,parse_dates=True)
    a2=pd.read_csv(P03/"a2_weights.csv",parse_dates=["formation_date"]).query("cell_id=='IV_ROLL'").set_index("formation_date",verify_integrity=True)
    scaling=pd.read_csv(PEER/"core_scaling_and_hedge.csv",index_col=0,parse_dates=True)
    dates=pd.DatetimeIndex(pd.to_datetime(ledger["pb"].formation_date))
    assert dates.is_unique and all(f.index.is_unique for f in (legs,replay,weights,scaling))
    for name in LEGS:
        assert np.isfinite(legs.reindex(dates)[name]).all() and np.isfinite(replay.reindex(dates)[name]).all()
    assert maxerr(replay.reindex(dates)[LEGS],legs.reindex(dates)[LEGS])<1e-10
    assert maxerr(weights.reindex(dates)[LEGS],a2.reindex(dates)[LEGS])<1e-10
    assert maxerr(weights.reindex(dates)[LEGS].sum(axis=1),np.ones(len(dates)))<1e-12
    windows=pd.read_parquet(PEER/"07_common_window_returns.parquet")
    assert pd.PeriodIndex(windows.month,freq="M").equals(MONTHS) and windows.month.is_unique
    mapping=pd.read_csv(PEER/"mapping_coverage.csv",parse_dates=["formation_date"])
    holdings=pd.read_csv(ROOT/"results/ipca_full_ols_holdings_20100101.csv",usecols=["date","permno"],parse_dates=["date"])
    assert not holdings.duplicated().any()
    assert set(dates)<=set(holdings.date)
    exposures=mapping.groupby(["formation_date","leg"])[["position_rows","matched","abs_weight","matched_abs"]].sum()
    fixed=pd.read_csv(P03/"ipca_fixed_returns.csv",parse_dates=["formation_date"]).set_index("formation_date",verify_integrity=True)
    diagnostics=[]; inventory=[]
    builders=["build_leg_variants:232–245 composite, scaled_core","build_leg_variants:247–252, next_open",
              "build_leg_variants:211 quarterly WQ40 targets","build_leg_variants:212 quarterly reversal net issuance",
              "build_leg_variants:187–193 published ipca_full_ols_holdings_20100101.csv"]
    for leg,name,builder in zip(LEGS,NAMES,builders):
        block=exposures.xs(leg,level="leg").reindex(dates)
        target_dates=int(holdings.date.nunique()) if leg=="ipca" else None
        series=legs[leg].dropna()
        inventory.append(dict(leg=leg,name=name,production_path=str(ROOT/"exp_combo_methods.py"),builder=builder,
             historical_returns=str(P03/"reconciliation.csv")+" [level=leg, natural_net]",
             verified_replay=str(PEER/"replayed_leg_returns.csv"),index="formation date; P03 ledger maps realized month",
             available_rows=len(series),first_formation=str(series.index.min().date()),
             last_formation=str(series.index.max().date()),window_rows=131,window_missing=0,
             return_type="Standalone natural-month trade net; before capital accounting",
             capital_weights=str(PEER/"replayed_capital_weights.csv"),
             leverage_source=str(PEER/"core_scaling_and_hedge.csv") if leg=="core" else "Target notionals; no separate scalar in leg-return CSV",
             target_formation_dates=target_dates,covered_position_weight=float(block.matched_abs.sum()/block.abs_weight.sum())))
        for i,date in enumerate(dates):
            coverage=block.loc[date]
            diagnostics.append(dict(leg=leg,formation_date=date,realized_month=str(MONTHS[i]),
               execution="next trading open" if leg=="small" else "next trading close",
               standalone_net=legs.at[date,leg],replay_net=replay.at[date,leg],
               difference=replay.at[date,leg]-legs.at[date,leg],allocated_weight=weights.at[date,leg],
               core_leverage=scaling.at[date,"leverage"] if leg=="core" else np.nan,
               known_ipca_target_names=int(holdings.date.eq(date).sum()) if leg=="ipca" else None,
               l18_absolute_position_weight_coverage=coverage.matched_abs/coverage.abs_weight if coverage.abs_weight>0 else None,
               separate_endpoint_window_status=windows.reason.iloc[i]))
    pd.DataFrame(inventory).to_csv(OUT/"03_FIVE_LEG_DATA_INVENTORY.csv",index=False)
    pd.DataFrame(diagnostics).to_csv(OUT/"04_FIVE_LEG_ALIGNMENT_DIAGNOSTICS.csv",index=False)
    replay_pb=as_months(pd.read_csv(PEER/"monthly_replayed_capital.csv"))
    reconciliation=[]
    natural=(weights.reindex(dates)[LEGS]*legs.reindex(dates)[LEGS]).sum(axis=1).to_numpy()
    archive=combined.reindex(dates)
    assert maxerr(natural,archive.naive_weighted_sum)<1e-10
    plus=["cash_interest","proceeds_interest","short_margin_interest","futures_margin_interest"]
    minus=["financing_cost","borrow_fee","unborrowable_cost","futures_basis_roll_cost"]
    alternative=fixed.reindex(dates).port_net
    paired=alternative.notna()
    stats=dict(primary_leg_replay_error=maxerr(legs.reindex(dates)[LEGS],replay.reindex(dates)[LEGS]),
               weight_error=maxerr(weights.reindex(dates)[LEGS],a2.reindex(dates)[LEGS]),
               naive_gap_max=maxerr(natural,archive.recon_net),
               naive_gap_count=int((abs(natural-archive.recon_net.to_numpy())>1e-10).sum()),
               core_leverage_min=float(scaling.loc[dates,"leverage"].min()),
               core_leverage_max=float(scaling.loc[dates,"leverage"].max()),
               ipca_alt_common_months=int(paired.sum()),
               ipca_alt_difference=maxerr(alternative[paired],legs.reindex(dates).ipca[paired]),
               endpoint_reasons=windows.reason.value_counts().to_dict(), certified=int(windows.window_validity.sum()),
               monthly_trade_replay_max=maxerr(ledger["pb"].ls_net,replay_pb.ls_net),
               pb_external_net_error=maxerr(ledger["pb"].total_net,replay_pb.total_net))
    for cap,d in ledger.items():
        assert pd.DatetimeIndex(pd.to_datetime(d.formation_date)).equals(dates)
        finance=d[plus].sum(axis=1)-d[minus].sum(axis=1)
        if "violation_spread_cost" in d.columns:
            finance-=d.violation_spread_cost
        trade=archive.recon_net.to_numpy()
        total=trade+finance.to_numpy()
        excess=total-d.rf.to_numpy()
        nav=np.cumprod(1+total)
        stats[f"{cap}_combined_trade_error"]=maxerr(trade,d.ls_net)
        stats[f"{cap}_recombined_total_error"]=maxerr(total,d.total_net)
        stats[f"{cap}_recombined_excess_error"]=maxerr(excess,d.excess_total)
        stats[f"{cap}_nav_error"]=maxerr(nav,d.nav_total)
        assert max(stats[f"{cap}_{k}"] for k in ("combined_trade_error","recombined_total_error",
                    "recombined_excess_error","nav_error"))<1e-10
        reconciliation.append(pd.DataFrame(dict(capital=cap,formation_date=dates,realized_month=MONTHS.astype(str),
          naive_weighted_standalone=natural,stored_trade_bridge=trade,trade_gap=trade-natural,
          frozen_ls_net=d.ls_net.to_numpy(),capital_adjustment=finance.to_numpy(),
          frozen_rf=d.rf.to_numpy(),frozen_total=d.total_net.to_numpy(),bridge_total=total,
          total_difference=total-d.total_net.to_numpy(),frozen_excess=d.excess_total.to_numpy(),
          bridge_excess=excess,excess_difference=excess-d.excess_total.to_numpy(),
          frozen_nav=d.nav_total.to_numpy(),bridge_nav=nav)))
    pd.concat(reconciliation,ignore_index=True).to_csv(OUT/"05_PORTFOLIO_RECONCILIATION.csv",index=False)
    return stats,inventory

def main():
    assert ROOT.name=="ALPHA-APTREE"
    try:
        ledger,result=primary()
        stats,_=legacy_bridge(ledger)
        output=dict(gate="PARTIAL PASS",reproduced=result,leg_bridge=stats,
                    python=sys.executable,only_regression="PB AP10_B M3 HAC4 exact reproduction")
        (OUT/"AUDIT_SUMMARY.json").write_text(json.dumps(output,indent=2,allow_nan=False),encoding="utf-8")
        print(json.dumps(output,indent=2,allow_nan=False))
    finally:
        pd.DataFrame(AUDITED).to_csv(OUT/"01_INPUT_HASH_AUDIT.csv",index=False)

if __name__=="__main__":
    main()


