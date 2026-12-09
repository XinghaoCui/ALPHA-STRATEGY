"""Inspect raw historical paths and retain evidence without changing any labels."""
import hashlib
import json
from pathlib import Path
import subprocess
import duckdb
import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits
from inventory import OUT, DATA, HIST, sha
from exclusion import stats, alpha, draws
from common import P72, P73, MONTHS, ledger, samples, frozen, load

def gate():
    s=DATA/"Supplement_data_IPCA"
    source=s/"crsp_daily_raw.rar"
    meta=subprocess.check_output(["tar.exe","-xOf",str(source),"_manifest.json"])
    (OUT/"CRSP_RAW_RELEASE_MANIFEST.json").write_bytes(meta)
    raw=OUT/"raw_daily_cache"
    parts=sorted(raw.glob("*.parquet"))
    assert len(parts)==300
    pd.DataFrame([dict(member=p.name,bytes=p.stat().st_size,sha256=sha(p)) for p in parts]).to_csv(
        OUT/"RAW_DAILY_MEMBER_MANIFEST.csv",index=False)
    h=HIST/"phase2_5_missing_data/final_return_eligibility_20261204"
    r=pd.read_parquet(h/"final_return_eligibility_registry.parquet")
    missed=~r.label_available
    suspect=r.candidate_B_unavailable
    terminal=r.audit_status.eq("EVENT_AND_CLEAN_PATH_AGREE_RAW_UNVERIFIED")
    assert (missed.sum(),suspect.sum(),terminal.sum())==(872,257,2724)
    marked=missed|suspect|terminal|r.truncation_candidate.eq(True)|r.method_issue.eq(True)
    keys=r.loc[marked,["permno","formation_date","execution_date","realization_date",
                      "audit_status","assessment_final","candidate_B_unavailable","truncation_candidate",
                      "label_available","terminal_raw_path_complete","remaining_evidence","raw_stock_return"]].copy()
    keys["row_id"]=np.arange(len(keys))
    ff=pd.read_parquet(DATA/"CRSP/ff_factors_daily.parquet")
    event=pd.read_csv(s/"crsp_stkdelists_allpermno_2000_2025.csv",parse_dates=["delistingdt","delamtdt","deldlydt"])
    tier=pd.read_csv(s/"crsp_stkdelists.csv",parse_dates=["delistingdt"])
    con=duckdb.connect(config={"threads":3,"memory_limit":"3GB"})
    con.register("keys",keys)
    con.register("cal",ff[["date"]])
    con.register("events",event[["permno","delistingdt","delret"]].drop_duplicates())
    con.register("targeted_events",tier[["permno","delistingdt","delret"]].drop_duplicates())
    clean=str(DATA/"CRSP/crsp_clean_daily.parquet")
    con.execute("""CREATE TEMP TABLE clean_path AS
          SELECT k.row_id,c.permno,c.date,c.prc,c.ret,c.delret,c.tot_ret FROM read_parquet(?) c JOIN keys k
          ON c.permno=k.permno AND c.date BETWEEN k.execution_date AND k.realization_date""",[clean])
    p=con.execute("""WITH terminal AS (
       SELECT row_id, min(date) FILTER(WHERE delret IS NOT NULL) AS attachment FROM clean_path GROUP BY row_id
    ), required AS (
       SELECT k.row_id,k.permno,c.date,k.execution_date,k.realization_date,t.attachment
       FROM keys k JOIN cal c ON c.date BETWEEN k.execution_date AND k.realization_date
       LEFT JOIN terminal t USING(row_id) WHERE t.attachment IS NULL OR c.date<=t.attachment
    ), all_pn AS (
       SELECT DISTINCT rr.permno,rr.date FROM read_parquet(?) rr JOIN keys k
       ON rr.permno=k.permno AND rr.date BETWEEN k.execution_date AND k.realization_date
    ), raw_source AS (
       SELECT rr.permno,rr.date,count(*) AS n,count(rr.ret) AS finite_ret,max(rr.ret) AS ret,
              max(rr.prc) AS prc,max(rr.prcflg) AS prcflg,max(rr.delflg) AS delflg
       FROM read_parquet(?) rr SEMI JOIN all_pn p ON p.permno=rr.permno AND p.date=rr.date GROUP BY 1,2
    )
    SELECT d.row_id,count(*) AS required_sessions,
       count(*) FILTER(WHERE rr.n=1) AS unique_raw_sessions,
       count(*) FILTER(WHERE rr.n>1) AS duplicate_raw_sessions,
       count(*) FILTER(WHERE isfinite(rr.ret) AND rr.ret>=-1 AND d.date>d.execution_date) AS finite_post_entry,
       count(*) FILTER(WHERE abs(rr.ret-c.ret)>1e-12 AND d.date>d.execution_date) AS raw_clean_ret_disagreements,
       count(*) FILTER(WHERE c.date IS NULL AND rr.n=1) AS raw_sessions_without_clean,
       max(rr.prcflg) FILTER(WHERE d.date=d.execution_date) AS raw_entry_flag,
       max(rr.prc) FILTER(WHERE d.date=d.execution_date) AS raw_entry_price,
       max(rr.prcflg) FILTER(WHERE d.date=d.realization_date) AS raw_exit_flag,
       max(rr.prc) FILTER(WHERE d.date=d.realization_date) AS raw_exit_price,
       max(d.attachment) AS clean_attachment,
       max(rr.delflg) FILTER(WHERE d.date=d.attachment) AS raw_attachment_flag,
       product(1+rr.ret ORDER BY d.date) FILTER(WHERE d.date>d.execution_date)-1 AS observed_raw_product
    FROM required d LEFT JOIN raw_source rr USING(permno,date)
       LEFT JOIN clean_path c ON c.row_id=d.row_id AND c.date=d.date
    GROUP BY 1""",[str(raw/"*.parquet"),str(raw/"*.parquet")]).df()
    evidence=con.execute("""SELECT k.row_id,
       (SELECT count(*) FROM events e WHERE k.permno=e.permno AND e.delistingdt BETWEEN k.execution_date AND k.realization_date) AS selected_action_event_count,
       (SELECT count(*) FROM targeted_events e WHERE k.permno=e.permno AND e.delistingdt BETWEEN k.execution_date AND k.realization_date) AS targeted_event_count
       FROM keys k""").df()
    out=keys.merge(p,on="row_id",how="left",validate="one_to_one").merge(evidence,on="row_id",validate="one_to_one")
    out["raw_sessions_complete"]=out.required_sessions.eq(out.unique_raw_sessions)&out.required_sessions.notna()
    out["raw_post_entry_complete"]=out.finite_post_entry.eq(out.required_sessions-1)&out.required_sessions.notna()
    out["version_certified_label"]=False
    out.to_csv(OUT/"RETURN_ELIGIBILITY_AUDIT.csv",index=False)
    focal=out[out.permno.eq(90507)&out.formation_date.eq("2021-08-31")]
    assert len(focal)==1
    focal=focal.merge(event[event.permno.eq(90507)],on="permno",validate="one_to_many")
    historical=pd.read_csv(h/"cross_window_delisting_audit.csv")
    focal=focal.merge(historical[["permno","clean_proxy_date","original_stock_return","counterfactual_without_delret"]],
                      on="permno",validate="one_to_one")
    focal["timing_gap_days"]=(focal.delistingdt-pd.to_datetime(focal.clean_proxy_date)).dt.days
    assert focal.timing_gap_days.iloc[0]==301
    focal["event_inside_old_window"]=focal.delistingdt.le(focal.realization_date)
    focal.to_csv(OUT/"DELISTING_RECONCILIATION.csv",index=False)
    print("checked raw candidate paths",len(out),flush=True)

def materiality():
    lab=pd.read_parquet(P72/"natural_month_label_audit.parquet",columns=["formation_date","permno","status","return_month_end"])
    legacy=pd.read_csv(OUT/"RETURN_ELIGIBILITY_AUDIT.csv",parse_dates=["formation_date"])
    affected=lab.merge(legacy[["formation_date","permno","audit_status","label_available","candidate_B_unavailable"]],
                       on=["formation_date","permno"],how="left",validate="one_to_one")
    affected["m"]=affected.return_month_end.dt.to_period("M")
    by={m:q.set_index("permno") for m,q in affected.groupby("m")}
    ys,f5,g5=frozen()
    full=samples()
    f6=pd.read_csv(P72/"ipca_factor_returns.csv").query("K==6").pivot(index="month",columns="factor",values="return_decimal").to_numpy()
    g6=np.load(P72/"natural_month_K6_restricted_training_fit.npz",allow_pickle=False)["G"]
    old=load(P72/"ipca_model_specification.json")
    comp=(HIST/"phase7_4_to_7_6_20261208/run_001/phase7_5/five_leg_monthly_contribution_ledger.parquet")
    contrib=pd.read_parquet(comp).loc[MONTHS.astype(str)]
    names=["core","small","wq40Q","neissQ","ipca","shared"]
    masks=[]
    factor_rows=[]
    results=[]
    for k,f,g in [(5,f5,g5),(6,f6,g6)]:
        for spec in ("frozen","full_session_only","exclude_flagged_legacy_formation_keys","combined"):
            reformed=[]
            for i,m in enumerate(MONTHS):
                z,r,ids=full[m]
                q=by[m].reindex(ids)
                keep=np.ones(len(ids),dtype=bool)
                if spec in {"full_session_only","combined"}:
                    keep &= q.status.eq("FULL_SESSION_PATH").to_numpy()
                if spec in {"exclude_flagged_legacy_formation_keys","combined"}:
                    keep &= q.audit_status.isna().to_numpy()
                b=z[keep]@g
                assert np.linalg.matrix_rank(b)==k
                ff=np.linalg.lstsq(b,r[keep],rcond=None)[0]
                reformed.append(ff)
                masks.append(dict(K=k,spec=spec,month=str(m),before=len(ids),after=keep.sum()))
                factor_rows.append(dict(K=k,spec=spec,month=str(m),**{f"F{j+1}":x for j,x in enumerate(ff)}))
            x=np.array(reformed)
            if spec=="frozen":
                np.testing.assert_allclose(x,f,atol=1e-12,rtol=1e-10)
            if k==5 and spec=="full_session_only":
                ref=pd.read_csv(P73/"phase73_sample_eligibility_sensitivity.csv").query("lag==4 and term=='alpha'").estimate.iloc[0]
                np.testing.assert_allclose(alpha(ys,x),ref,atol=1e-12,rtol=0)
            for nm in ["NM_B",*names]:
                y=ys if nm=="NM_B" else contrib[nm].to_numpy()
                row=stats(y,x,spec)
                baseline=stats(y,f,"frozen")
                diff=row["alpha"]-baseline["alpha"]
                pair={}
                if spec!="frozen":
                    bt=np.array([alpha(y[i],x[i])-alpha(y[i],f[i]) for i in draws(len(y))])
                    lo,hi=np.quantile(bt,[.025,.975])
                    pair=dict(delta_lo=lo,delta_hi=hi,delta_p=(1+np.sum(abs(bt-diff)>=abs(diff)))/(1+len(bt)))
                results.append(dict(K=k,component=nm,delta_bp=diff*1e4,baseline_p=baseline["p"],
                    factor_delta_rms=np.sqrt(np.mean((x-f)**2)),**row,**pair))
    pd.DataFrame(results).to_csv(OUT/"BEFORE_AFTER_MODEL_COMPARISON.csv",index=False)
    pd.DataFrame(masks).to_csv(OUT/"GATE_D_NATURAL_MONTH_COVERAGE.csv",index=False)
    pd.DataFrame(factor_rows).to_csv(OUT/"GATE_D_FACTOR_SENSITIVITY.csv",index=False)

if __name__=="__main__":
    with threadpool_limits(limits=1):
        gate()
        materiality()
