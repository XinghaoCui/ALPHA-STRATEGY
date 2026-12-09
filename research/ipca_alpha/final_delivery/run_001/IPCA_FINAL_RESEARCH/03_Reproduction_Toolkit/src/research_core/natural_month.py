"""Phase 7.2 natural-month benchmark and trading-only comparison."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import norm
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_ljungbox
from threadpoolctl import threadpool_limits


ROOT = Path(r"C:\Users\Han\Projects\ALPHA-STRATEGY")
RES = ROOT/"results"
BASE = RES/"independent_ipca_alpha"
OLD = RES/"fiveleg_improvement_20261201"
P71 = RES/"portfolio_ipca_alpha/phase7_1_specification_20261208/run_002"
P62 = RES/"portfolio_ipca_alpha/phase6_2_replay_20261208/run_002"
RUNS = RES/"portfolio_alpha_phase7_2_20261208"
CUT = pd.Timestamp("2015-01-31")


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def load(p):
    return json.loads(p.read_text(encoding="utf8"))


def save(p, d):
    with p.open("x",encoding="utf8") as f:
        json.dump(d,f,indent=2,ensure_ascii=False)


def verify(inv):
    for path,digest in inv.items():
        if sha(path)!=digest:
            raise RuntimeError(f"Frozen hash mismatch: {path}")


def observed_capital(out, portfolio):
    daily=pd.read_parquet(P62/"daily_trading_nav_bridge.parquet")
    daily["month"]=daily.value_date.dt.to_period("M")
    def cols():
        return ["stock_pnl","hedge_pnl","carry_after_end","hedge_carry","transaction_cost","net_trading_pnl"]
    c=daily.groupby("month")[cols()].sum()
    c["independent_net_trading_pnl"]=c.stock_pnl+c.hedge_pnl-c.transaction_cost
    np.testing.assert_allclose(c.independent_net_trading_pnl,c.net_trading_pnl,atol=1e-12,rtol=0)
    expected=portfolio.set_index("month")
    assert c.index.equals(expected.index)
    for field in ("cash_interest","proceeds_interest","short_margin_interest","futures_margin_interest",
                  "financing_cost","borrow_fee","unborrowable_cost","futures_basis_roll_cost"):
        c[field]=expected[field]
    c["capital_adjustment"]=expected.total_net-expected.ls_net
    c["unallocated_capital_adjustment"]=c.iloc[:,c.columns.get_indexer([
        "cash_interest","proceeds_interest","short_margin_interest","futures_margin_interest"])].sum(axis=1)-c[[
        "financing_cost","borrow_fee","unborrowable_cost","futures_basis_roll_cost"]].sum(axis=1)
    c["p03_ls_net"]=expected.ls_net
    c["trading_difference"]=c.net_trading_pnl-c.p03_ls_net
    c["net_capital_difference"]=c.net_trading_pnl+c.unallocated_capital_adjustment-expected.total_net
    np.testing.assert_allclose(c[["trading_difference","net_capital_difference"]],0,atol=1e-10,rtol=0)
    c["beginning_capital_per_P03_unit"]=1.
    c["trading_pnl_ratio"]=c.net_trading_pnl
    c.to_csv(out/"trading_pnl_C_monthly.csv")
    return c


def labels(out, a, ff, portfolio, crsp, event_file):
    con=duckdb.connect(config={"threads":2,"memory_limit":"1GB","temp_directory":str(out/"scratch")})
    snap=a[["permno","formation_date"]].copy()
    snap["month"]=snap.formation_date.dt.to_period("M")+1
    cal=ff.copy()
    cal["month"]=cal.date.dt.to_period("M")
    cal["session"]=cal.groupby("month").cumcount()+1
    cal["return_month"]=cal.month.dt.to_timestamp()
    bounds=cal.groupby("month").agg(first=("date","min"),last=("date","max"),sessions=("date","size"))
    rf=cal.groupby("month").rf.agg(lambda r: (1+r).prod()-1)
    rf_check=cal.groupby("month").rf.agg(lambda r: np.expm1(np.log1p(r.to_numpy()).sum()))
    np.testing.assert_allclose(rf,rf_check,atol=1e-13,rtol=0)
    np.testing.assert_allclose(portfolio.rf,rf.loc[portfolio.month],atol=1e-12,rtol=0)
    snap["return_month"]=snap.month.dt.to_timestamp()
    con.register("formation_keys",snap[["permno","formation_date","return_month"]])
    con.register("session_dates",cal[["date","return_month","session"]])
    lo,hi=snap.return_month.min(),bounds.loc[snap.month.max(),"last"]
    g=con.execute("""
      SELECT k.permno,k.formation_date, count(*) rows_seen,count(DISTINCT c.date) distinct_sessions,
        min(s.session) first_session,max(s.session) last_session,min(c.date) first_date,max(c.date) last_date,
        count(c.delret) terminal_count,max(c.date) FILTER (WHERE c.delret IS NOT NULL) attachment,
        max(c.delret) embedded, bool_or(c.delret_imputed AND c.delret IS NOT NULL) embedded_imputed,
        count(*) FILTER(WHERE NOT isfinite(tot_ret) OR tot_ret < -1 OR tot_ret IS NULL) bad_ret,
        max(abs(tot_ret - CASE WHEN delret IS NULL THEN ret
              ELSE (1+coalesce(ret,0))*(1+delret)-1 END)) formula_gap,
        count(*) FILTER(WHERE delret IS NULL AND ret IS NULL AND tot_ret IS NOT NULL) missing_ret_without_terminal,
        product(1+tot_ret ORDER BY c.date)-1 compounded,
        CASE WHEN count(*) FILTER(WHERE tot_ret=-1)>0 THEN -1
          ELSE exp(sum(CASE WHEN tot_ret>-1 THEN ln(1+tot_ret) END))-1 END log_compounded
      FROM read_parquet(?) c JOIN session_dates s ON c.date=s.date
      JOIN formation_keys k ON k.permno=c.permno AND k.return_month=s.return_month
      WHERE c.date BETWEEN ? AND ?
      GROUP BY k.permno,k.formation_date
    """,[str(crsp),lo.to_pydatetime(),hi.to_pydatetime()]).df()
    con.close()
    g.to_parquet(out/"source_daily_compound_evidence.parquet",index=False)
    events=pd.read_csv(event_file,usecols=["permno","delistingdt","delret"],parse_dates=["delistingdt"])
    events=events.drop_duplicates()
    events["delisting_month"]=events.delistingdt.dt.to_period("M")
    ev=events.groupby(["permno","delisting_month"]).agg(event_count=("delistingdt","size"),
        event_date=("delistingdt","first"), event_return=("delret","first"))
    x=(a.merge(g,on=["permno","formation_date"],how="left",validate="one_to_one")
       .assign(month=lambda f:f.formation_date.dt.to_period("M")+1)
       .join(bounds,on="month").join(rf.rename("rf"),on="month")
       .join(ev,on=["permno","month"]))
    assert x.sessions.notna().all()
    normal=x.terminal_count.eq(0) & x.distinct_sessions.eq(x.sessions) & (x.event_count.isna() | x.event_return.isna())
    timing=(x.event_date.ge(x.attachment) & x.attachment.eq(x.last_date) & x.event_date.dt.to_period("M").eq(x.month))
    terminal=(x.terminal_count.eq(1) & x.event_count.eq(1) & timing & ~x.embedded_imputed.fillna(False).astype(bool)
              & np.isclose(x.embedded,x.event_return,rtol=1e-10,atol=1e-12) & x.distinct_sessions.eq(x.last_session))
    good=(x.rows_seen.eq(x.distinct_sessions) & x.first_session.eq(1) & x.bad_ret.eq(0)
          & x.missing_ret_without_terminal.eq(0) & x.formula_gap.le(1e-12))
    x["status"]=np.select([good & normal,good & terminal,x.rows_seen.isna(),~good,
                            x.terminal_count.gt(0),x.event_count.notna()],
                           ["FULL_SESSION_PATH","SAME_MONTH_VERIFIED_TERMINATION","NO_OBSERVATIONS",
                            "INCOMPLETE_START_OR_ARITHMETIC","UNVERIFIED_TERMINAL","EVENT_WITH_INCOMPLETE_PATH"],
                           default="INCOMPLETE_SESSION_PATH")
    accepted=x.status.isin(["FULL_SESSION_PATH","SAME_MONTH_VERIFIED_TERMINATION"])
    np.testing.assert_allclose(x.loc[accepted,"compounded"],x.loc[accepted,"log_compounded"],rtol=1e-10,atol=1e-12)
    x["total_return"]=x.compounded.where(accepted)
    x["return_month_end"]=x["last"]
    x["natural_excess"]=x.total_return-x.rf
    assert not x.accounting_available_at.gt(x.formation_date).any()
    counts=x.groupby(["month","status"]).size().unstack(fill_value=0).sort_index()
    counts["formation_rows"]=counts.sum(axis=1)
    counts["accepted_training_or_factor_rows"]=x.groupby("month").natural_excess.count()
    counts=counts.reindex(counts.index.union(pd.PeriodIndex(portfolio.month)))
    counts["snapshot_exists"]=counts.formation_rows.notna()
    counts.to_csv(out/"natural_month_panel_summary.csv")
    audit=x[["permno","formation_date","return_month_end","total_return","rf","natural_excess","status",
             "distinct_sessions","sessions","attachment","event_date"]]
    audit.to_parquet(out/"natural_month_label_audit.parquet",index=False)
    return x,counts


def regression(series, factors, name):
    y=factors.join(series.rename("y"),how="inner").dropna()
    assert y.index.is_unique and np.all(np.diff(y.index.asi8)==1)
    x=sm.add_constant(y[factors.columns]).to_numpy()
    response=y.y.to_numpy()
    model=sm.OLS(response,x).fit()
    coefficients=np.linalg.lstsq(x,response,rcond=None)[0]
    np.testing.assert_allclose(model.params,coefficients,rtol=1e-11,atol=1e-12)
    assert np.linalg.matrix_rank(x)==x.shape[1]
    u=response-x@coefficients
    scores=x*u[:,None]
    base=scores.T@scores
    inv=np.linalg.inv(x.T@x)
    rows=[]
    for lag in (4,6,12):
        cov=base.copy()
        for h in range(1,lag+1):
            m=scores[h:].T@scores[:-h]
            cov+=(1-h/(lag+1))*(m+m.T)
        se=np.sqrt(np.diag(inv@cov@inv))
        ref=model.get_robustcov_results(cov_type="HAC",maxlags=lag,use_correction=False,use_t=False)
        np.testing.assert_allclose(se,ref.bse,rtol=1e-11,atol=1e-12)
        for term,b,s in zip(["alpha",*factors.columns],coefficients,se):
            rows.append(dict(branch=name,term=term,lag=lag,n=len(y),start=str(y.index.min()),end=str(y.index.max()),
                             estimate=b,se=s,t=b/s,p=2*norm.sf(abs(b/s)),ci_low=b-norm.ppf(.975)*s,
                             ci_high=b+norm.ppf(.975)*s,annualized_alpha=12*b if term=="alpha" else None,
                             annualized_se=12*s if term=="alpha" else None,
                             annualized_ci_low=12*(b-norm.ppf(.975)*s) if term=="alpha" else None,
                             annualized_ci_high=12*(b+norm.ppf(.975)*s) if term=="alpha" else None,r2=model.rsquared))
    diag=dict(branch=name,n=len(y),rmse=np.sqrt(np.mean(u*u)),resid_acf1=np.corrcoef(u[1:],u[:-1])[0,1],
              ljungbox12_p=float(acorr_ljungbox(u,lags=[12],return_df=True).lb_pvalue.iloc[0]),
              design_condition=np.linalg.cond(x),r2=model.rsquared)
    return pd.DataFrame(rows),diag,pd.Series(u,index=y.index)


def main():
    assert Path.cwd().resolve()==ROOT and sys.dont_write_bytecode
    data=(ROOT/"Data").resolve(strict=True)
    assert data==Path(r"E:\Alpha lab data\Data\Data")
    sys.path.insert(0,str(ROOT/"research/ipca_alpha"))
    from l18_core import NAMES, coefficients, diagnostics, fit, sse
    raw={k:data/p for k,p in {"crsp":"CRSP/crsp_clean_daily.parquet","ff":"CRSP/ff_factors_daily.parquet",
        "annual":"Compustat/clean/comp_funda.parquet","quarterly":"Compustat/clean/comp_fundq.parquet",
        "link":"Compustat/link.parquet"}.items()}
    inv=load(P71/"protected_inputs.json")
    inv.update({str(P71/r["path"]):r["sha256"] for r in load(P71/"reproducibility_manifest.json")["outputs"]})
    p03=OLD/"p03_pb/p03_ledger_monthly.csv"
    extractor=data/"Code/_crsp/DataExtraction.py"
    event=data/"Supplement_data_IPCA/crsp_stkdelists_allpermno_2000_2025.csv"
    event_sql=event.with_suffix(".sql")
    panel=Path(load(BASE/"phase3_replication_20261204/conditional_research_release.json")["panels"]["A"]["path"])
    assert inv[str(panel)]=="bf198bdb246b8a612fb1955889f7f606e6b52f20f64954376ad2926da4c04302"
    for p in [*raw.values(),extractor,event,event_sql,ROOT/"research/ipca_alpha/l18_core.py",
              OLD/"p03_capital_ledger.py",p03,P62/"daily_trading_nav_bridge.parquet"]:
        inv.setdefault(str(p),sha(p))
    verify(inv)
    RUNS.mkdir(exist_ok=True)
    for i in range(1,1000):
        out=RUNS/f"run_{i:03}"
        try:
            out.mkdir()
            break
        except FileExistsError:
            continue
    print(out,flush=True)
    meta={}
    for name,path in raw.items():
        f=pq.ParquetFile(path)
        key=next(k for k in ("date","datadate","linkdt") if k in f.schema_arrow.names)
        i=f.schema_arrow.names.index(key)
        stats=[f.metadata.row_group(j).column(i).statistics for j in range(f.num_row_groups)]
        mins=[str(s.min) for s in stats if s and s.has_min_max]
        maxs=[str(s.max) for s in stats if s and s.has_min_max]
        meta[name]=dict(path=str(path),sha256=inv[str(path)],rows=f.metadata.num_rows,bytes=path.stat().st_size,
                        schema=str(f.schema_arrow),date_field=key,minimum=min(mins),maximum=max(maxs),
                        modified_ns=path.stat().st_mtime_ns)
    save(out/"input_manifest.json",dict(project=str(ROOT),data_root=str(data),files=meta,
        panel_a=str(panel),historical_gate_D="FAIL",frozen_sha256=inv))
    p=pd.read_csv(p03,parse_dates=["formation_date"])
    p["month"]=pd.to_datetime(p.realized_month).dt.to_period("M")
    assert p.month.tolist()==pd.period_range("2015-02","2025-12",freq="M").tolist()
    np.testing.assert_allclose(p.excess_total,p.total_net-p.rf,rtol=0,atol=1e-12)
    c=observed_capital(out,p)
    a=pd.read_parquet(panel,columns=["permno","formation_date","accounting_available_at",*NAMES])
    assert len(a)==784100 and not a.duplicated(["permno","formation_date"]).any()
    assert np.isfinite(a[NAMES]).all().all()
    ff=pd.read_parquet(raw["ff"],columns=["date","rf"]).sort_values("date")
    assert ff.date.is_unique and ff.rf.notna().all()
    formations=pd.DatetimeIndex(sorted(a.formation_date.unique()))
    calendar_end=ff.groupby(ff.date.dt.to_period("M")).date.max()
    np.testing.assert_array_equal(formations.to_numpy(),calendar_end.loc[formations.to_period("M")].to_numpy())
    requested=pd.period_range("2015-01","2025-11",freq="M")
    absence=requested.difference(formations.to_period("M"))
    assert absence.astype(str).tolist()==["2025-11"]
    x,counts=labels(out,a,ff,p,raw["crsp"],event)
    message=(
      "# Stage A 自然月输入验收\n\nP03 PB 131 自然月通过净收益减 RF，并与 reg-T 分开。"
      "C 逐日股票、合成对冲、carry 和交易费聚合后与 P03 逐月闭合。单位期初资本为原 P03 的 E=1。\n\n"
      "只把上一自然月末的 Panel A 冻结特征与新构造的自然月标签连接。"
      "已逐日历验证全部形成快照等于 FF 当月最后交易日，2015-01 至 2025-11 的唯一缺失形成月为 2025-11。"
      "没有重算 donor、缩尾、标准化或插补。"
      "日频仅按形成键证券和 FF 实际交易日连接，未再施加形成后的股票池条件。"
      "上游 CRSP 已过滤活跃状态、证券资格和缺失 tot_ret，完整交易日路径或经核验同月终止才能进入回归矩。"
      "终止收益使用 clean tot_ret 已含分量，复核原公式、来源事件月份和唯一性；无法核验的标签保留缺失。"
      "补件事件仅五类动作且 2025-12-30 截止，不作为全量事件无遗漏证明，不使用不确定或原模型 -30% 插补事件进入已核验终止集。"
      "独立用对数累积检算已接受标签。2025-12 缺 2025-11 月末冻结特征，未外推。\n\n"
      f"所有历史键 {len(x):,}，本轮合格标签 {x.natural_excess.notna().sum():,}。"
      "结果条件于可核验自然月路径和冻结 RESTATED 特征，保留原 Gate D FAIL。"
    )
    (out/"stage1_alignment_gate.md").write_text(message,encoding="utf8")
    print("Alignment gate complete",flush=True)
    results_b,results_c,diags,factor_rows,fit_rows,resid_rows=[],[],[],[],[],[]
    g=x[x.natural_excess.notna()]
    monthly={}
    for month,f in g.groupby("month"):
        z,y=f[NAMES].to_numpy(dtype=float),f.natural_excess.to_numpy(dtype=float)
        n=len(y)
        q=z.T@y/n
        w=z.T@z/n
        assert np.linalg.matrix_rank(w)==len(NAMES)
        monthly[month]=(q,w,n,float(y@y))
    train=[m for m in monthly if m.to_timestamp(how="end").normalize()<=CUT]
    valid=[m for m in p.month if m in monthly]
    assert train and valid and max(train)<min(valid)
    q=np.stack([monthly[m][0] for m in train],axis=1)
    w=np.stack([monthly[m][1] for m in train],axis=2)
    n=np.array([monthly[m][2] for m in train],dtype=float)
    yy=sum(monthly[m][3] for m in train)
    for k in (5,6):
        candidates=[]
        for seed in (0,101,202):
            f=fit(q,w,n,k,False,seed=seed,tol=1e-8,max_iter=2000)
            d=diagnostics(f)
            objective=float(sse(q,w,n,coefficients(f),yy))
            ok=bool(f["converged"] and d["factor_ordered"] and d["factor_means_positive"] and
                    max(d["beta_orth_error"],d["factor_offdiag"],d["ident_fitted_error"])<=1e-7)
            fit_rows.append(dict(K=k,seed=seed,accepted=ok,SSE=objective,gap=f["gap"],
                                 iterations=f["iterations"],**d))
            if ok:
                candidates.append((objective,seed,f))
        if not candidates:
            raise RuntimeError(f"K{k}: no valid audited restricted fit")
        _,seed,best=min(candidates,key=lambda p:p[:2])
        G=best["G"]
        np.savez_compressed(out/f"natural_month_K{k}_restricted_training_fit.npz",**best,
                            selected_seed=seed,formation_months=np.array([str(t-1) for t in train]))
        list_f=[]
        for month in valid:
            q_t,w_t,n_t,_=monthly[month]
            den=G.T@w_t@G
            x_t=np.linalg.solve(den,G.T@q_t)
            obs=g[g.month.eq(month)]
            check=np.linalg.lstsq(obs[NAMES].to_numpy()@G,obs.natural_excess.to_numpy(),rcond=None)[0]
            np.testing.assert_allclose(x_t,check,rtol=1e-11,atol=1e-12)
            list_f.append(x_t)
            for j,v in enumerate(x_t,1):
                factor_rows.append(dict(K=k,month=str(month),factor=j,return_decimal=v,n=n_t,condition=float(np.linalg.cond(den))))
        X=pd.DataFrame(list_f,index=pd.PeriodIndex(valid,name="month"),columns=[f"F{i}" for i in range(1,k+1)])
        for name,y,collector in (("B_net_capital",p.set_index("month").excess_total,results_b),
                                 ("C_trading_only",c.trading_pnl_ratio,results_c)):
            r,d,u=regression(y,X,name)
            collector.append(r.assign(K=k))
            diags.append(d|dict(K=k))
            resid_rows.append(u.rename("residual").reset_index().assign(K=k,branch=name))
    pd.DataFrame(factor_rows).to_csv(out/"ipca_factor_returns.csv",index=False)
    pd.DataFrame(fit_rows).to_csv(out/"ipca_training_diagnostics.csv",index=False)
    pd.concat(results_b).to_csv(out/"portfolio_alpha_B.csv",index=False)
    pd.concat(results_c).to_csv(out/"trading_pnl_C_sensitivity.csv",index=False)
    pd.DataFrame(diags).to_csv(out/"portfolio_alpha_B_diagnostics.csv",index=False)
    pd.concat(resid_rows).to_csv(out/"regression_residuals.csv",index=False)
    rec=p.set_index("month")[["formation_date","rf","total_net","excess_total","ls_net"]].join(
        c[["net_trading_pnl","trading_difference","net_capital_difference"]])
    rec["B_and_C_factor_month"]=rec.index.isin(valid)
    rec.to_csv(out/"monthly_reconciliation.csv")
    save(out/"ipca_model_specification.json",dict(K_primary=5,K_secondary=6,restricted=True,
        instruments=NAMES,seeds=[0,101,202],tol=1e-8,max_iter=2000,regularization=0,
        training_from=str(min(train)),training_through=str(max(train)),training_months=len(train),
        training_stock_months=int(n.sum()),formation_through=str(max(train)-1),common_eval=len(valid),
        evaluation_from=str(min(valid)),evaluation_through=str(max(valid)),factor_rule="frozen Gamma per month cross-sectional OLS",
        hac_lags=[4,6,12],small_sample_correction=False,rf_deducted_again=False))
    verify(inv)
    print("All estimates and independent numerical checks completed",flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()

