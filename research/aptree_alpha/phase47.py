"""Phase 4.7 bounded supplementary audit; production return convention stays pending."""
import hashlib
import itertools
import json
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from phase45 import formation_panel
from phase46b_keys import ROOT, resources
from pilot import membership, portfolio

OUT=Path("results/aptree_alpha_20261204/phase_04_07/run_001")
CACHE=Path("cache/aptree_alpha/phase_04_07/run_001")
R47=CACHE/"crsp_daily_raw"
RESULTS=OUT.parents[1]
OLD=RESULTS/"phase_04_05/run_001"
AUDIT=RESULTS/"phase_04_06b/run_001"
ARCHIVE=ROOT/"Supplememt_data_APT/CRSP_RAW.rar"

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()

def inspect():
    prior=json.loads((RESULTS/"DATA_VERSION_MANIFEST.json").read_text(encoding="utf-8"))
    p03={}
    for specification in prior["p03"].values():
        for path, expected in specification["files"].items():
            actual=sha(Path(path))
            if actual!=expected:
                raise ValueError(f"Frozen P03 changed: {path}")
            p03[path]=actual
    release=json.loads((R47/"_manifest.json").read_text(encoding="utf-8"))
    members=(OUT/"ARCHIVE_MEMBERS.txt").read_text(encoding="utf-8-sig").splitlines()
    rows=[]
    for name in members:
        path=CACHE/name
        is_daily=name.startswith("crsp_daily_raw/") and Path(name).stem[:1].isdigit()
        role=("daily holding evidence" if is_daily else
              "delisting events" if name.endswith("_delist.parquet") else
              "limited identity history" if name.endswith("_secinfo.parquet") else
              "adjustment-factor cache" if name.startswith("cumfac_cache/") else
              "risk-free and market factors" if name.startswith("ff_") else "provenance")
        record=dict(path=f"{ARCHIVE}!{name}",role=role,
            edition="CIZ per local pipeline" if is_daily or name.endswith(("_secinfo.parquet","_delist.parquet")) else "see source audit",
            archive_sha256=None,sha256=None)
        if path.is_file() and "old_comparison" not in name:
            record.update(size_bytes=path.stat().st_size,sha256=sha(path))
            if path.suffix==".parquet":
                pf=pq.ParquetFile(path)
                record.update(rows=pf.metadata.num_rows,schema=str(pf.schema_arrow.remove_metadata()),
                              row_groups=pf.metadata.num_row_groups)
                key=(["permno","date"] if is_daily else ["permno","delistingdt"] if role=="delisting events"
                     else ["permno","secinfostartdt"] if role=="limited identity history" else ["date"])
                if set(key)<=set(pf.schema_arrow.names):
                    values=pf.read(columns=key,use_threads=False).to_pandas()
                    record.update(key="+".join(key),duplicate_excess=int(values.duplicated().sum()),
                        null_keys=int(values.isna().any(axis=1).sum()),
                        date_min=str(values[key[-1]].min()),date_max=str(values[key[-1]].max()),
                        securities=int(values.permno.nunique()) if "permno" in values else None)
        rows.append(record)
    archive=dict(path=str(ARCHIVE),size_bytes=ARCHIVE.stat().st_size,sha256=sha(ARCHIVE),role="read-only archive")
    pd.DataFrame([archive,*rows]).to_csv(OUT/"SUPPLEMENTARY_DATA_INVENTORY.csv",index=False)
    old_cache=CACHE/"old_comparison"
    compare={p.name:sha(p)==sha(R47/p.name) for p in old_cache.glob("*") if (R47/p.name).is_file()}
    compare["ff_factors_daily.parquet"]=sha(CACHE/"ff_factors_daily.parquet")==sha(ROOT/"CRSP/ff_factors_daily.parquet")
    manifest=dict(archive=archive,archive_members=len(members),metadata=release,
        exact_old_file_matches=compare,p03_verified=p03,return_specification="PENDING_VALIDATION",
        members_inspected=[r for r in rows if r["sha256"]],
        prior_manifest=sha(AUDIT/"DATA_SOURCE_MANIFEST_V2.json"))
    (OUT/"DATA_SOURCE_MANIFEST_V3.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")

def replay():
    started=time.perf_counter()
    available,_=resources()
    nodes=pd.read_csv(OLD/"NODE_RETURN_RECONCILIATION.csv")
    months=pd.read_csv(OLD/"MONTHLY_DATA_COVERAGE.csv")
    failures=pd.read_csv(AUDIT/"NODE_FAILURE_CLASSIFICATION.csv")
    events=pd.read_parquet(R47/"_delist.parquet")
    events["delistingdt"]=pd.to_datetime(events.delistingdt)
    prior_events=pd.read_csv(ROOT/"Supplement_data_IPCA/crsp_stkdelists_allpermno_2000_2025.csv",
                             parse_dates=["delistingdt"])
    coverage=[]
    for name,frame in (("new_archive_delist",events),("previous_wide_delist",prior_events)):
        coverage.append(dict(source=name,rows=len(frame),securities=frame.permno.nunique(),
            from_date=frame.delistingdt.min(),through_date=frame.delistingdt.max(),
            missing_dlret=frame.delret.isna().sum(),
            pre_2000_events=frame.delistingdt.lt("2000-01-01").sum()))
    pd.DataFrame(coverage).to_csv(OUT/"DATA_COVERAGE_COMPARISON.csv",index=False)
    secinfo=pd.read_parquet(R47/"_secinfo.parquet")
    secinfo["secinfostartdt"]=pd.to_datetime(secinfo.secinfostartdt)
    overlap=events.merge(prior_events,on=["permno","delistingdt"],suffixes=("_archive","_prior"))
    overlap["same_delret"]=(overlap.delret_archive.eq(overlap.delret_prior) |
                            (overlap.delret_archive.isna()&overlap.delret_prior.isna()))
    overlap.to_csv(OUT/"DELIST_EVENT_VERSION_OVERLAP.csv",index=False)
    previous_months=[]
    cases=[]
    results=[]
    from ast import literal_eval
    for meta in months.itertuples():
        month, formation=meta.month,pd.Timestamp(meta.formation)
        end=pd.Period(month).end_time.normalize()
        panel, features,_=formation_panel(ROOT,formation,end)
        raw=pd.read_parquet(R47/f"{month}.parquet",columns=["permno","date","ret","delflg"])
        if raw.duplicated(["permno","date"]).any():
            raise ValueError(f"Conflicting daily key needs review: {month}")
        cap=panel.LME.to_numpy()
        ret=panel.realized.to_numpy()
        month_cases={}
        for permno in panel.index[~np.isfinite(ret)]:
            obs=raw.loc[raw.permno.eq(permno)]
            matches=events.loc[events.permno.eq(permno)&events.delistingdt.between(formation,end)]
            old_matches=prior_events.loc[prior_events.permno.eq(permno)&prior_events.delistingdt.between(formation,end)]
            status=secinfo.loc[secinfo.permno.eq(permno)&secinfo.secinfostartdt.le(formation)]
            finite=int(np.isfinite(obs.ret).sum())
            primary="E" if len(matches) or len(old_matches) else "H" if finite else "G"
            evidence=dict(month=month,formation=str(formation.date()),permno=int(permno),
                  formation_cap=float(panel.loc[permno,"LME"]),primary=primary,
                  secondary="new_historical_event_evidence" if len(matches) and not len(old_matches)
                            else "no_native_stock_month",
                  raw_daily_rows=len(obs),raw_finite_returns=finite,
                  standalone_terminal_rows=int(obs.delflg.eq("Y").sum()),
                  new_archive_events=len(matches),prior_wide_events=len(old_matches),
                  exact_event_dates=" ".join(matches.delistingdt.dt.strftime("%Y-%m-%d")),
                  archive_event_dlret=" ".join(matches.delret.astype(str)),
                  archive_prior_identity_rows=len(status),resolved=False)
            cases.append(evidence)
            month_cases[permno]=evidence
        subset=nodes[nodes.month.eq(month)]
        start_nodes=len(results)
        for node in subset.itertuples():
            mask=membership(features,literal_eval(node.path))
            assert mask.sum()==node.stocks
            missing=mask&~np.isfinite(ret)
            total=cap[mask].sum()
            weights=cap/total if total else np.zeros_like(cap)
            has_return=mask&np.isfinite(ret)
            contribution=float(weights[has_return]@ret[has_return])
            missing_weight=float(weights[missing].sum())
            ids=list(panel.index[missing])
            failed=bool(ids) or not mask.any()
            value=None
            error=None
            if not failed:
                value=portfolio(mask,cap,ret)
                error=abs(value-node.gross)
                assert error<1e-12 and abs(value-contribution)<1e-12
            else:
                assert pd.isna(node.gross)
            results.append(dict(month=month,node=node.path,depth=node.depth,stocks=node.stocks,
                before_gross=node.gross,after_R3_gross=value,production_return=None,
                cap_share=float(total/cap.sum()),original_weight=float(weights[mask].sum()),
                valid_weight=float(weights[has_return].sum()),unresolved_weight=missing_weight,
                affected_permnos=" ".join(map(str,ids)),
                causes="|".join(sorted({month_cases[i]["primary"] for i in ids})),
                permitted_treatment="hold; scenario only" if failed else "retain R3 diagnostic",
                remaining_uncertainty="terminal timing or absent native return" if failed else "",
                known_return_contribution=contribution if mask.any() else None,
                lower_at_minus_100pct=contribution-missing_weight if mask.any() else None,
                upper_scenario_at_plus_100pct=contribution+missing_weight if mask.any() else None,
                replay_error=error, resolved=not failed))
        current=results[start_nodes:]
        bad=[v for v in current if not v["resolved"]]
        previous_months.append(dict(month=month,eligible_before=int(meta.eligible),eligible_after=len(panel),
           LME_before=int(meta.LME_count),LME_after=int(np.isfinite(panel.LME).sum()),
           OP_before=int(meta.OP_count),OP_after=int(np.isfinite(panel.OP).sum()),
           Investment_before=int(meta.Investment_count),Investment_after=int(np.isfinite(panel.Investment).sum()),
           cap_before=meta.cap_sum,cap_after=float(cap.sum()),nodes_before=len(subset),nodes_after=len(current),
           calculable_before=subset.gross.count(),calculable_after=len(current)-len(bad),
           unresolved_before=subset.gross.isna().sum(),unresolved_after=len(bad),
           maximum_unresolved_weight=max((x["unresolved_weight"] for x in bad),default=0),
           mean_unresolved_weight=float(np.mean([x["unresolved_weight"] for x in bad])) if bad else 0,
           new_source_matches=sum(bool(x["new_archive_events"]) and not x["prior_wide_events"] for x in month_cases.values()),
           changes_eligibility=0,changes_identity=0,changes_return_convention=0,changes_realized_returns=0))
        print(month,len(month_cases),len(bad),flush=True)
    table=pd.DataFrame(results)
    unresolved=table.loc[~table.resolved]
    keys=["month","node"]
    assert set(map(tuple,unresolved[keys].to_numpy()))==set(map(tuple,failures[keys].to_numpy()))
    pd.DataFrame(cases).to_csv(OUT/"UNRESOLVED_SECURITY_MONTHS.csv",index=False)
    unresolved.merge(failures[keys+["cause"]],on=keys,validate="one_to_one").to_csv(
        OUT/"MISSINGNESS_CLASSIFICATION.csv",index=False)
    unresolved.to_csv(OUT/"MISSINGNESS_MATERIALITY_ANALYSIS.csv",index=False)
    table.to_csv(OUT/"NODE_RETURN_RECONCILIATION.csv",index=False)
    pd.DataFrame(previous_months).to_csv(OUT/"PILOT_BEFORE_AFTER_COMPARISON.csv",index=False)
    return dict(seconds=time.perf_counter()-started,available_bytes=available,peak_bytes=resources()[1],
       cache_bytes=sum(p.stat().st_size for p in CACHE.rglob("*") if p.is_file()),
       disk_free_bytes=shutil.disk_usage(Path.cwd()).free)

def synthetic_depth():
    rng=np.random.default_rng(20261208)
    x=np.round(rng.normal(size=(2048,3)),1)
    x[::37,1]=np.nan
    cap=np.exp(x[:,0])
    ret=rng.normal(0,.1,len(cap))
    metrics=[]
    counts=[]
    for max_depth in (3,4):
        started=time.perf_counter()
        paths=[]
        for depth in range(max_depth+1):
            for columns in itertools.product(range(3),repeat=depth):
                if max_depth==3 and len(set(columns))!=depth:
                    continue
                if depth==4 and len(set(columns))==1:
                    continue
                for sides in itertools.product((False,True),repeat=depth):
                    paths.append(tuple(zip(columns,sides)))
        seen=set()
        masks={():np.ones(len(x),dtype=bool)}
        by_depth={}
        max_error=0.
        for path in paths:
            depth=len(path)
            stat=by_depth.setdefault(depth,dict(labels=0,min_count_rejected=0,duplicate_membership=0,checked=0))
            stat["labels"]+=1
            mask=membership(x,path)
            masks[path]=mask
            if path:
                axis,high=path[-1]
                parent=masks[path[:-1]]&np.isfinite(x[:,axis])
                if parent.any():
                    threshold=np.median(x[parent,axis])
                    np.testing.assert_array_equal(mask,parent & ((x[:,axis]>threshold) if high else (x[:,axis]<=threshold)))
                else:
                    assert not mask.any()
            if mask.sum()<(20 if path else 1):
                stat["min_count_rejected"]+=1
                continue
            # Only duplicate if both the formation membership and depth agree.
            key=(depth,np.packbits(mask).tobytes())
            if key in seen:
                stat["duplicate_membership"]+=1
                continue
            seen.add(key)
            gross=portfolio(mask,cap,ret)
            independent=sum(cap[i]*ret[i] for i in np.flatnonzero(mask))/sum(cap[mask])
            normalized=(gross-.002)/np.sqrt(2**depth)
            err=abs(normalized-(independent-.002)/np.sqrt(2**depth))
            max_error=max(max_error,err)
            assert err<1e-12
            stat["checked"]+=1
        assert len(paths)==(79 if max_depth==3 else 1507)
        counts.extend(dict(engineering_depth_limit=max_depth,depth=d,**row) for d,row in by_depth.items())
        metrics.append(dict(labels=len(paths),stocks=len(x),seconds=time.perf_counter()-started,
                            max_error=max_error,peak_process_bytes=resources()[1]))
    pd.DataFrame(counts).to_csv(OUT/"SYNTHETIC_DEPTH_COUNTS.csv",index=False)
    return metrics

if __name__=="__main__":
    inspect()
    measured={"replay":replay(),"synthetic_depth":synthetic_depth()}
    (OUT/"RESOURCE_MEASUREMENTS.json").write_text(json.dumps(measured,indent=2),encoding="utf-8")
    print(json.dumps(measured,indent=2))

