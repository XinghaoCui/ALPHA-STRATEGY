"""Phase 3 fixed-window baseline and reusable statistical primitives."""
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile

import numpy as np
import pandas as pd
from scipy.stats import norm

MONTHS = pd.period_range("2015-02", "2025-12", freq="M")
FACTORS = ["MKT-RF", "SMB", "HML", "RMW", "CMA", "MOM"]

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def french(path, columns):
    with zipfile.ZipFile(path) as bundle:
        files = [name for name in bundle.namelist() if name.lower().endswith(".csv")]
        if len(files) != 1:
            raise ValueError(f"Expected one CSV in {path}")
        raw = bundle.read(files[0]).decode("latin-1")
    lines = raw.splitlines()
    first = next(i for i, line in enumerate(lines) if re.match(r"^\s*\d{6},", line))
    rows = []
    for line in lines[first:]:
        if not re.match(r"^\s*\d{6},", line):
            break
        rows.append(line)
    header = [field.strip().upper() for field in next(csv.reader([lines[first-1]]))]
    if header[1:] != columns:
        raise ValueError(f"Unexpected official header {header}")
    frame = pd.read_csv(io.StringIO("\n".join(rows)), names=["month", *columns])
    frame.index = pd.to_datetime(frame.pop("month").astype(str), format="%Y%m").dt.to_period("M")
    if frame.index.has_duplicates:
        raise ValueError("Duplicate official months")
    frame = frame.reindex(MONTHS)
    values = frame.to_numpy(float)
    if not np.isfinite(values).all() or np.isin(values, [-99.99, -999]).any():
        raise ValueError("Missing official factor data")
    return frame / 100, "\n".join(lines[:first])

def regression(y, factors, lag=4):
    y = np.asarray(y, dtype=float)
    x = np.column_stack((np.ones(len(y)), factors))
    n, k = x.shape
    if not 0 <= lag < n or n <= k or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Invalid regression sample")
    coef, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    if rank != k:
        raise ValueError("Rank deficient regression")
    residual = y - x @ coef
    q, r = np.linalg.qr(x)
    score = q * residual[:, None]
    covariance = score.T @ score
    for j in range(1, lag + 1):
        cross = score[j:].T @ score[:-j]
        covariance += (1-j/(lag+1)) * (cross + cross.T)
    transform = np.linalg.solve(r, np.eye(k))
    se = np.sqrt(np.maximum(0, np.diag(transform @ covariance @ transform.T)))
    t = coef / se
    rss = residual @ residual
    r_squared = 1 - rss / np.sum((y-y.mean())**2)
    return {"coef": coef, "se": se, "t": t, "p_one": norm.sf(t),
            "p_two": 2*norm.sf(abs(t)), "residual": residual, "n": n,
            "rank": rank, "r2": r_squared, "adj_r2": 1-(1-r_squared)*(n-1)/(n-k),
            "condition": np.linalg.cond(x)}

def blocks(n, length=12, reps=2000, seed=20261204):
    if not 1 <= length <= n:
        raise ValueError("Invalid block length")
    rng = np.random.default_rng(seed)
    starts = rng.integers(0,n-length+1,size=(reps,(n+length-1)//length))
    return (starts[:,:,None]+np.arange(length)).reshape(reps,-1)[:,:n]

def euler(sdf, y):
    q = np.asarray(sdf)*np.asarray(y)
    return regression(q, np.empty((len(q),0)))

def spanning_diagnostic(y, factors):
    """In-sample unconstrained squared Sharpe gain, in monthly units."""
    fit = regression(y, factors)
    residual_var = np.var(fit["residual"], ddof=1)
    if residual_var <= np.finfo(float).eps * np.var(y, ddof=1):
        raise ValueError("Degenerate spanning residual variance")
    return float(fit["coef"][0]**2 / residual_var)


def main():
    root = Path.cwd()
    base = root/"results/aptree_alpha_20261204"
    out = base/"phase_01_04/run_001"
    manifest = json.loads((base/"DATA_VERSION_MANIFEST.json").read_text(encoding="utf-8"))
    strategy = {}
    for capital, info in manifest["p03"].items():
        for rel, expected in info["files"].items():
            if digest(root/rel) != expected:
                raise ValueError(f"Frozen file changed: {rel}")
            if rel.endswith(".csv"):
                ledger = pd.read_csv(root/rel)
                ledger.index = pd.to_datetime(ledger.realized_month).dt.to_period("M")
                if not ledger.index.equals(MONTHS):
                    raise ValueError("Invalid P03 window")
                selected = ledger[["total_net","rf","excess_total"]]
                if not np.isfinite(selected.to_numpy()).all():
                    raise ValueError("Nonfinite frozen strategy return")
                np.testing.assert_allclose(
                    selected.excess_total, selected.total_net - selected.rf,
                    rtol=0, atol=1e-12,
                )
                strategy[capital] = selected
    frozen = pd.concat(strategy,axis=1)
    frozen.columns = ["_".join(c) for c in frozen.columns]
    frozen.to_csv(out/"frozen_strategy_monthly.csv",index_label="realized_month")
    refs = root/"references/aptree"
    ff_path = refs/"F-F_Research_Data_5_Factors_2x3_CSV.zip"
    mom_path = refs/"F-F_Momentum_Factor_CSV.zip"
    ff, ff_header = french(ff_path, [*FACTORS[:-1],"RF"])
    mom, mom_header = french(mom_path, ["MOM"])
    data = ff.join(mom)
    data.to_csv(out/"ff6_monthly.csv",index_label="realized_month")
    rows, loadings, bootstrap = [], [], []
    for capital, ledger in strategy.items():
        y = ledger.excess_total.to_numpy()
        for name, names in [("M0",FACTORS[:1]),("M1",FACTORS)]:
            x = data[names].to_numpy()
            design = np.column_stack((np.ones(len(x)),x))
            for length in (6,12,18):
                alphas = [np.linalg.lstsq(design[i],y[i],rcond=None)[0][0]
                          for i in blocks(len(y),length)]
                low, high = np.quantile(alphas,[.025,.975])
                bootstrap.append(dict(capital=capital,model=name,block=length,replications=len(alphas),
                                      annual_ci_low=12*low,annual_ci_high=12*high))
            for lag in (3,4,5):
                fit = regression(y,x,lag)
                alpha = fit["coef"][0]
                se = fit["se"][0]
                vol = fit["residual"].std(ddof=1)
                corr = np.corrcoef(x,rowvar=False) if x.shape[1]>1 else np.eye(1)
                vif = np.diag(np.linalg.solve(corr,np.eye(x.shape[1])))
                rows.append(dict(capital=capital,model=name,lag=lag,monthly_alpha=alpha,
                                 annual_alpha=12*alpha,hac_se=se,t=fit["t"][0],
                                 p_one=fit["p_one"][0],p_two=fit["p_two"][0],
                                 annual_ci_low=12*(alpha-norm.ppf(.975)*se),
                                 annual_ci_high=12*(alpha+norm.ppf(.975)*se),
                                 residual_monthly_vol=vol,residual_annual_ir=np.sqrt(12)*alpha/vol,
                                 **{key:fit[key] for key in ("n","rank","r2","adj_r2","condition")}))
                for j, factor in enumerate(names,1):
                    loadings.append(dict(capital=capital,model=name,lag=lag,factor=factor,
                                         beta=fit["coef"][j],hac_se=fit["se"][j],vif=vif[j-1]))
    pd.DataFrame(rows).to_csv(out/"alpha_regressions.csv",index=False)
    pd.DataFrame(loadings).to_csv(out/"factor_loadings.csv",index=False)
    pd.DataFrame(bootstrap).to_csv(out/"bootstrap_inference.csv",index=False)
    rf_difference = {key:float((data.RF-ledger.rf).abs().max()) for key,ledger in strategy.items()}
    provenance = dict(audit_date="2026-12-04", ff5_sha256=digest(ff_path),mom_sha256=digest(mom_path),
                      ff5_header=ff_header,mom_header=mom_header,rf_max_abs_difference=rf_difference)
    (out/"official_ff6_provenance.json").write_text(json.dumps(provenance,indent=2),encoding="utf-8")

if __name__ == "__main__":
    main()



