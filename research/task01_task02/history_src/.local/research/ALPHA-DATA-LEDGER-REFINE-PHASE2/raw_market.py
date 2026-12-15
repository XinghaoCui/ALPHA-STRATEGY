"""Read the local CIZ ordinary return projection without using backdated DLRET."""
from pathlib import Path
import numpy as np
import pandas as pd
from events import apply_flag,is_loss_proxy


class RawInputs:
    def raw_init(self, root, output, start="2010-01-01", through="2025-11-30"):
        paths=root/"Raw/crsp_daily_raw"
        low=self.days.searchsorted(start)
        end=self.days.searchsorted(pd.Timestamp(through),side="right")
        self.row0=low
        span=self.days[low:end]
        shape=(len(span),len(self.ids))
        returns=output/"CIZ_RET.npy"
        flags=output/"CIZ_FLAG.npy"
        key=output/"CIZ_KEYS.npz"
        if key.exists():
            with np.load(key) as f:
                np.testing.assert_array_equal(f["ids"],self.ids)
                np.testing.assert_array_equal(f["days"],span)
        else:
            r=np.lib.format.open_memmap(returns,"w+",dtype="f8",shape=shape); r[:]=np.nan
            f=np.lib.format.open_memmap(flags,"w+",dtype="u1",shape=shape); f[:]=0
            for month in span.to_period("M").unique():
                data=pd.read_parquet(paths/f"{month}.parquet",columns=["date","permno","ret","delflg"])
                i=span.get_indexer(pd.to_datetime(data.date))
                j=self.ids.get_indexer(data.permno)
                pick=(i>=0)&(j>=0)
                data=data.loc[pick]
                assert not data.duplicated(["date","permno"]).any()
                z=pd.to_numeric(data.ret,errors="coerce").to_numpy(float)
                z[(z < -1)|~np.isfinite(z)]=np.nan
                r[i[pick],j[pick]]=z
                f[i[pick],j[pick]]=np.select([data.delflg.eq("N"),data.delflg.eq("Y")],[1,2],default=3)
            r.flush()
            f.flush()
            np.savez(key,ids=self.ids,days=span)
        self.raw_ret=np.load(returns,mmap_mode="r")
        self.raw_flag=np.load(flags,mmap_mode="r")
        raw=pd.read_parquet(paths/"_delist.parquet").drop_duplicates()
        raw["date"]=pd.to_datetime(raw.delistingdt)
        raw=raw[raw.permno.isin(self.ids)&raw.date.between(start,through)].copy()
        raw["session"]=self.days.searchsorted(raw.date)
        self.events={}
        for (day,permno),group in raw.groupby(["session","permno"]):
            j=self.ids.get_loc(permno)
            def unique(col):
                values=group[col].dropna().unique()
                return str(values[0]) if len(values)==1 else ""
            action,reason,pay,status=[unique(c) for c in
                ["delactiontype","delreasontype","delpaymenttype","delstatustype"]]
            values=group.delret.where(group.delret.ge(-1)&np.isfinite(group.delret)).dropna().unique()
            value=float(values[0]) if len(values)==1 else np.nan
            source="raw_stkdelists" if np.isfinite(value) else "unknown_last_mark"
            if not len(values) and is_loss_proxy(action,reason,pay,status):
                value=-.30
                source="same_day_reference_imputation"
            self.events.setdefault(day,{})[j]=(action,reason,pay,status,source,value)

    def session_components(self,day):
        flags=self.raw_flag[day-self.row0]
        ordinary,embedded=apply_flag(self.raw_ret[day-self.row0],flags)
        event=np.zeros(len(flags),bool)
        returns=np.full(len(flags),np.nan)
        current=dict(self.events.get(day,{}))
        for j in np.flatnonzero(flags==2):
            if j not in current:
                current[j]=("","","","","same_day_ciz_delisting_row",embedded[j])
            elif np.isfinite(embedded[j]):
                a,r,p,s,source,value=current[j]
                if source in {"unknown_last_mark","same_day_reference_imputation"}:
                    current[j]=(a,r,p,s,"same_day_ciz_delisting_row",embedded[j])
                elif not np.isclose(value,embedded[j],atol=1e-6,rtol=0):
                    current[j]=(a,r,p,s,"conflicting_same_session_returns",np.nan)
        for j,item in current.items():
            event[j]=True
            returns[j]=item[-1]
        self.session_metadata=current
        return ordinary,event,returns
