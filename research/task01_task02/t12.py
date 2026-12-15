"""Single command, run from research/task01_task02 with Python -B -m t12."""
import os,sys,time,json,hashlib,platform,datetime,importlib.metadata as md
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
HERE=Path(__file__).resolve().parent
OUT=Path(os.getenv('ALPHA_OUT','t12-local')).resolve()
def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def check():
    import inputs
    for name,h in json.loads((HERE/'required.json').read_bytes()).items():
        root,_,file=name.partition('/')
        path=getattr(inputs,root)/file if file else getattr(inputs,root)
        if not path.is_file() or digest(path)!=h:
            raise ValueError('missing or changed: '+name)
        print('OK',name,h)
def replay():
    import inputs as x
    from engine import account
    market,original,fixed,w,vendor=x.load_inputs()
    s2=x.pd.read_parquet(x.S/'S2_instructions.parquet')
    assert original.drop(columns='new').equals(s2.drop(columns='new'))
    non=original.leg!='K9'
    assert original[non].equals(s2[non]) and (~non).sum()==341313
    lock={p:digest(HERE/p) for p in ['inputs.py','ledger.py','admission.py','engine.py','raw_market.py','events.py','final_settlement.py','required.json','t12.py']}
    for name,data in [('FINAL-R',original),('S2-R',s2)]:
        for task in ['full','static','prefix']:
            root=OUT/name/task
            done=root/'receipt.json'
            if done.exists():
                old=json.loads(done.read_bytes())
                assert old['code']==lock and all(digest(root/p)==h for p,h in old['files'].items())
                print('RESUME',name,task)
                continue
            start=time.monotonic()
            root.mkdir(parents=True,exist_ok=False)
            print('START',name,task,flush=True)
            args={}
            if task=='static':
                args=dict(limit=1,static=True,capital=100_000_000.)
            if task=='prefix':
                # Remove future vendor records and shock all future targets.
                t=market.days[market.days.get_loc(fixed.index[0])+19]
                altered=data.copy()
                altered.loc[altered.date>fixed.index[0],'new']+=17.
                packets={key:v for key,v in vendor.items() if key[0]<=t}
                args=dict(limit=1)
            account('FINAL','V10_ACCOUNT',market,altered if task=='prefix' else data,
                    fixed,w,root,packets if task=='prefix' else vendor,**args)
            files={p.name:digest(p) for p in root.iterdir()}
            daily=x.pd.read_parquet(root/(x.FINAL+'_DAILY.parquet'))
            assert len(daily)==dict(full=2724,prefix=19,static=1)[task]
            if task=='prefix':
                for part in ['DAILY','INVENTORY','ORDERS']:
                    fn=x.FINAL+'_'+part+'.parquet'
                    a=x.pd.read_parquet(root/fn)
                    b=x.pd.read_parquet(root.parent/'full'/fn,filters=[('date','<=',t)])
                    x.pd.testing.assert_frame_equal(a,b.reset_index(drop=True),check_exact=True)
            receipt=dict(account=name,task=task,rows=len(daily),terminal=float(daily.net_asset.iloc[-1]),
                        seconds=time.monotonic()-start,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                        python=platform.python_version(),platform=platform.platform(),threads=1,
                        packages={p:md.version(p) for p in ['numpy','pandas','pyarrow']},files=files,code=lock)
            done.write_text(json.dumps(receipt,indent=2))
            print('DONE',name,task,receipt['seconds'],flush=True)
if __name__=='__main__':
    if not __debug__:raise SystemExit('assertions required')
    cmd=sys.argv[1:]
    if cmd==['smoke']:
        import smoke
        smoke.run()
    elif cmd==['check']:check()
    elif cmd==['replay']:
        check()
        replay()
    elif cmd==['verify']:
        check()
        import audit
        audit.run(OUT)
    elif cmd[:1]==['rebuild']:
        import history
        history.run(cmd[1:])
    else:raise SystemExit('check | smoke | replay | verify | rebuild [stage]')
