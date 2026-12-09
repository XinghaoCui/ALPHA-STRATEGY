"""Check actual slot serialization, duplicate rejection and exact seed restoration."""
from pathlib import Path
import sys
import numpy as np
from reproduce import SOURCE,emit
sys.path.insert(0,str(SOURCE))
from bootstrap import index,store,read

def main(source,out):
    o=Path(out)
    o.mkdir(exist_ok=False,parents=True)
    data=read(Path(source))
    assert len(data)==100
    for r,g,f,it,ie in data:
        entropy,x,z=index(r["L"],r["draw"])
        np.testing.assert_array_equal(x,it)
        np.testing.assert_array_equal(z,ie)
        assert entropy==r["entropy"] and r["accepted"]
        assert g.shape==(19,5) and f.shape==(130,5)
    p=o/"checkpoint.npz"
    store(p,data)
    resumed=read(p)
    assert len(resumed)==len(data)
    for a,b in zip(data,resumed):
        assert a[0]==b[0]
        for x,y in zip(a[1:],b[1:]):
            np.testing.assert_array_equal(x,y)
    try:
        store(p,data)
    except (AssertionError, FileExistsError):
        pass
    else:
        raise AssertionError("accepted duplicate checkpoint")
    assert not p.with_suffix(".tmp").exists()
    emit(o/"receipt.json",dict(checked_slots=len(data),identical_draws=True,duplicate_writes_rejected=True))
if __name__=="__main__":
    main(*sys.argv[1:])

