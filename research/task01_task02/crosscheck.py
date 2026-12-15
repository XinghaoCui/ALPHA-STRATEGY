"""Event key transitions, independent raw validation and same-date path comparisons."""
from audit import *
from t12 import OUT
from inputs import LOCAL

def run():
    dest=OUT/'tables'
    old=OUT/'FINAL-R/full';new=OUT/'S2-R/full'
    e1=read(old,'EVENTS')
    l2=pd.read_parquet(D/'ALPHA-LEDGER-02/artifacts/L2_V10_ACCOUNT_INVENTORY.parquet',filters=[('event','=',True)])
    l2=l2[l2.prev_shares.abs()>1e-12]
    route={'L2':l2}
    for tag in ['R1','R2','R3','B','C','REFINE02']:
        route[tag]=pd.read_parquet(P2/(tag+'_V10_ACCOUNT_EVENTS.parquet'))
    route.update({'FINAL':read(F,'EVENTS'),'S2':read(S/'S2_account','EVENTS'),'FINAL-R':e1,'S2-R':read(new,'EVENTS')})
    results=[]
    for a,b in list(zip(list(route),list(route)[1:]))[:7]+[('L2','FINAL'),('FINAL','FINAL-R'),('S2','S2-R'),('FINAL','S2'),('FINAL-R','S2-R')]:
        x=route[a][K+['claim']].merge(route[b][K+['claim']],on=K,how='outer',validate='1:1',indicator=True)
        x['delta']=x.claim_y.fillna(0)-x.claim_x.fillna(0)
        x.to_parquet(OUT/'private'/('event_'+a+'_'+b+'.parquet'))
        for group,g in x.groupby('_merge',observed=False):
            results.append(dict(source=a,target=b,keys=str(group),n=len(g),changed_over_1e6=(abs(g.delta)>1e-6).sum(),
                         delta=g.delta.sum(),absolute=abs(g.delta).sum(),maximum=abs(g.delta).max()))
    pd.DataFrame(results).rename(columns={'changed_over_1e6':'changed_over_1e_minus6'}).to_csv(dest/'union.csv',index=False)
    # Same event identity and source classification in all four files.
    cols=K+['reason','action','payment','status','ciz_deldlydt','ciz_delamtdt','settled_date','release_date']
    for key in ['FINAL','S2','FINAL-R','S2-R']:
        pd.testing.assert_frame_equal(e1[cols],route[key][cols],check_exact=True)
    panel=pd.read_parquet(OUT/'private/FINAL-R/events.parquet')
    # Direct join to physical CIZ rows, separate ordinary observations and any carry-back.
    raw=DATA/'Raw/crsp_daily_raw'
    hold=[]
    for month,g in panel.groupby(panel.date.dt.to_period('M')):
        z=pd.read_parquet(raw/(str(month)+'.parquet'),columns=K+['ret','delflg'])
        z.date=pd.to_datetime(z.date)
        hold.append(g[K].merge(z,on=K,how='left',validate='1:1'))
    obs=pd.concat(hold).merge(pd.read_parquet(OUT/'private/FINAL-R/exits.parquet'),on=K,suffixes=('_raw',''),validate='1:1')
    x=pd.to_numeric(obs.ret_raw,errors='coerce').where(obs.delflg=='N')
    np.testing.assert_allclose(x,obs.ret,atol=1e-10,rtol=0,equal_nan=True)
    obs.to_parquet(OUT/'private/raw_exits.parquet')
    case=obs[obs.permno==21740].iloc[0]
    assert case.delret==-1 and case.claim==0 and abs(case.stock_pnl+case.prev_shares*case.prior_mark-case.distribution)<1e-6
    # Verify frozen targets rather than inferring model effects from P&L.
    s2=pd.read_parquet(S/'S2_instructions.parquet')
    ref=pd.read_parquet(P2/'REFINE02_V10_TARGET_INSTRUCTIONS.parquet')
    budget=csv(D01/'V10_FROZEN_BUDGET.csv',index_col=0,parse_dates=True)
    weights={}
    for tag in ['S0','S0R','S1','S2','S3']:
        a=pd.read_parquet(S/tag/'pred.parquet',columns=['t','permno','weight'])
        a=a[a.t.isin(budget.index)]
        assert not a.duplicated(['t','permno']).any() and len(a)==341313
        weights[tag]=a.set_index(['t','permno']).weight.sort_index()
    for tag,row in [('S0',ref),('S2',s2)]:
        k=row[row.leg=='K9'].set_index(K).new.sort_index()
        np.testing.assert_allclose(k,weights[tag].to_numpy()*.9*k.index.get_level_values(0).map(budget.ipca),atol=1e-12,rtol=0)
    targets=csv(S/'TARGET_SUMMARY.csv')
    records=[]
    for line in targets[(targets.months==130)&(targets.channel=='refit')].itertuples():
        p,q=weights[line.base],weights[line.path]
        assert p.index.equals(q.index)
        val=abs(q-p).groupby(level=0).sum().mean()
        assert abs(val-line.L1_mean)<1e-12
        records.append(dict(base=line.base,target=line.path,recomputed=val,signed=line.L1_mean,delta=val-line.L1_mean))
    pd.DataFrame(records).to_csv(dest/'model_check.csv',index=False)
    # Locate first difference and compare same-key amounts with explicit union.
    def summary(name,g,metric):
        a=g[metric+'_x'].fillna(0.);b=g[metric+'_y'].fillna(0.)
        v=(a-b).abs();hit=v>1e-10
        row=g.loc[hit].iloc[0] if hit.any() else None
        return dict(level=name,field=metric,keys=len(g),changed=hit.sum(),maximum=v.max(),
                    first=None if row is None else str(row.date),old=None if row is None else row[metric+'_x'],
                    new=None if row is None else row[metric+'_y'],only_old=g._merge.eq('left_only').sum(),only_new=g._merge.eq('right_only').sum())
    records=[]
    for part,field in [('DAILY','net_asset'),('ORDERS','net_filled'),('EVENTS','claim')]:
        key=['date'] if part=='DAILY' else K
        g=read(old,part).merge(read(new,part),on=key,how='outer',validate='1:1',indicator=True).sort_values(key)
        records.append(summary(part,g,field))
        if part=='ORDERS':
            records.append(summary(part,g,'ipca_target_shares'))
            g.loc[abs(g.net_filled_x-g.net_filled_y)>1e-10].head(1).to_csv(OUT/'private/first_fill.csv',index=False)
    frames=[pq.ParquetFile(p/(FINAL+'_INVENTORY.parquet')) for p in [old,new]]
    rows=[];halt=split=None
    for i in range(130):
        a,b=[p.read_row_group(i,columns=K+['end_shares','prev_shares','split','missing_quote','event','mark','prior_mark','net_fill']).to_pandas() for p in frames]
        g=a.merge(b,on=K,how='outer',indicator=True,validate='1:1').sort_values(K)
        rows.append(dict(summary('inventory',g,'end_shares'),month=str(a.date.min().to_period('M'))))
        if split is None:
            sub=a[(a.split!=1)&(a.prev_shares.abs()>1e-8)&~a.event]
            if len(sub):split=sub.iloc[0]
        if halt is None:
            sel=a[a.prev_shares.abs()>1e-8].sort_values(['permno','date'])
            sub=sel[sel.groupby('permno').missing_quote.shift().eq(True)&~sel.missing_quote&~sel.event]
            if len(sub):halt=sub.iloc[0]
    pd.DataFrame(rows).to_csv(dest/'stock_diffs.csv',index=False)
    pd.DataFrame(records).to_csv(dest/'path_diffs.csv',index=False)
    out=dict(raw_matched=int(obs.ret_raw.notna().sum()),events=len(obs),loss_open=case.prev_shares*case.prior_mark,loss_pnl=case.stock_pnl,
             ordinary_distribution=case.distribution,claim=case.claim,split_conservation=abs(split.prev_shares*split.split+split.net_fill-split.end_shares),
             resumed_mark=bool(halt is not None and halt.mark>0),duplicate_vendor_rejected=False)
    pd.DataFrame([split,halt]).to_csv(OUT/'private/real_actions.csv',index=False)
    from unittest.mock import patch
    import final_settlement as fs
    vendor=csv(SOURCE,parse_dates=list(fs.DATES))
    vendor.iloc[-1]=vendor.iloc[0]
    try:
        with patch.object(pd,'read_csv',return_value=vendor):
            fs.vendor_events(pd.DatetimeIndex(np.load(CACHE/'keys.npz')['days']))
    except AssertionError:out['duplicate_vendor_rejected']=True
    assert out['duplicate_vendor_rejected']
    (dest/'raw_checks.json').write_text(json.dumps(out,indent=2))
    print(out)

if __name__=='__main__':run()


