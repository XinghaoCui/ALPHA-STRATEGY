import sys, time, resource
sys.path.insert(0, "/path/to/quant_lab/class/work_full")
from factors import prepare
t0=time.time()
d = prepare(None, None, top_univ=3000)
print("shape", d.close.shape, "rebal", len(d.rebal), d.rebal[0], d.rebal[-1], "univ cols", int(d.univ.any(axis=0).sum()))
print("univ per month min/med/max", d.univ.sum(1).min(), d.univ.sum(1).median(), d.univ.sum(1).max())
print("secs", time.time()-t0, "maxrss GB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6)
