"""Sensitivity checks for the frozen pre-2015 K decision. No development returns."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "ipca_channels_20261215/out"
PIN = "e1774be0a4abfb56464868af511a97deae7f4834e815d4bb990b01fff44f0f62"
K = [f"k{i:02d}" for i in range(1, 14)]
B = 20000


def need(value, description):
    if not value:
        raise ValueError(description)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def signed():
    need(sha(SRC/"manifest.json") == PIN, "source manifest")
    return json.loads((SRC/"manifest.json").read_bytes())["outputs"]


def source(name):
    need(sha(SRC/name) == signed()[name], name)
    if name.endswith(".csv"):
        return pd.read_csv(SRC/name, float_precision="round_trip")
    return json.loads((SRC/name).read_bytes())


def save(folder, frames, key, info):
    # Publish atomically and make a repeat verification read-only.
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        stage = Path(tmp)/folder
        stage.mkdir()
        for name, df in frames.items():
            df.to_csv(stage/(name+".csv"), index=False, lineterminator="\n")
        info["outputs"] = {p.name:sha(p) for p in sorted(stage.iterdir())}
        (stage/(key+".json")).write_text(json.dumps(info, indent=2, ensure_ascii=False,
            allow_nan=False)+"\n", encoding="utf8", newline="\n")
        final = HERE/folder
        if final.exists():
            need({p.name:sha(p) for p in stage.iterdir()} ==
                 {p.name:sha(p) for p in final.iterdir()}, "archive mismatch: "+folder)
        else:
            stage.rename(final)


def panel(frame, specs, start, length, last):
    x = frame.loc[frame.spec.isin(specs)].copy()
    months = pd.period_range(start, periods=length, freq="M")
    x["month"] = pd.PeriodIndex(x.month, freq="M")
    settled = pd.to_datetime(x.settled)
    need((pd.to_datetime(x.date).dt.to_period("M")+1 == x.month).all()
         and (settled.dt.to_period("M") == x.month+1).all()
         and settled.max() == pd.Timestamp(last) and settled.max() < pd.Timestamp("2015-01-01")
         and x.groupby("month").rf.nunique().eq(1).all(), "calendar or RF")
    x["excess"] = x.v0-x.rf
    tab = x.pivot(index="month", columns="spec", values="excess").loc[:, specs]
    need(tab.index.equals(months) and np.isfinite(tab.values).all(), "incomplete panel")
    return tab


def sharpe(values):
    vol = values.std(axis=-2, ddof=1)
    need(np.isfinite(vol).all() and (vol > 0).all(), "undefined Sharpe")
    return np.sqrt(12)*values.mean(axis=-2)/vol


def rank(scores, col):
    return 1+(scores > scores[..., [col]]).sum(axis=-1) + (
        scores[..., :col] == scores[..., [col]]).sum(axis=-1)


def draws(n, block):
    rng = np.random.default_rng(20261215+block)
    start = rng.integers(n, size=(B, (n+block-1)//block))
    return (start[:, :, None]+np.arange(block)).reshape(B, -1)[:, :n] % n


def bootstrap(tab, sample, new, refs):
    x = tab.to_numpy()
    point = sharpe(x)
    comparisons = [(new, old) for old in refs]
    if sample != "pre":
        comparisons.extend((k,"k09") for k in K if k not in (new,"k09"))
    for block in (3, 6, 12):
        # Identical dates for all models, including the common reference.
        ix = draws(len(x), block)
        scores = np.vstack([sharpe(x[chunk]) for chunk in np.array_split(ix, 20)])
        if sample != "pre":
            base = tab.columns.get_loc("k09")
            centered = scores-scores[:, [base]]-(point-point[base])
            maxima = np.max(np.abs(centered), axis=1)
            critical = np.quantile(maxima, .95)
        for candidate, old in comparisons:
            idx = tab.columns.get_loc(candidate)
            j = tab.columns.get_loc(old)
            d = point[idx]-point[j]
            series = scores[:, idx]-scores[:, j]
            lo, hi = np.quantile(series, [.025, .975])
            row = dict(sample=sample, block=block, new=candidate, old=old, delta=d,
                       lo=lo, hi=hi, positive=(series > 0).mean())
            if sample != "pre":
                ranks = rank(scores, idx)
                row.update(win=(ranks == 1).mean(), top3=(ranks <= 3).mean())
            if old == "k09":
                row.update(sim_lo=d-critical, sim_hi=d+critical,
                           p_family=(1+np.count_nonzero(maxima >= abs(d)))/(B+1))
            yield row


def omit(tab, sample, new, ref):
    i, j = tab.columns.get_loc(new), tab.columns.get_loc(ref)
    for start in range(len(tab)-5):
        values = np.delete(tab.to_numpy(), np.s_[start:start+6], axis=0)
        s = sharpe(values)
        row = dict(sample=sample, first=str(tab.index[start]), last=str(tab.index[start+5]),
                   delta=s[i]-s[j], winner=tab.columns[s.argmax()], rank=rank(s, i))
        if sample == "pre":
            row["vs_legacy"] = s[i]-s[tab.columns.get_loc("four_iv")]
        yield row


def evaluate():
    frozen = source("freeze.json")
    need(frozen.items() <= signed().items() and
         {"fits.csv","tolerance_fits.csv","validation.csv","tolerance.csv","pre.csv",
          "selection.json","financial.json"} <= frozen.keys(), "early inputs")
    selection = source("selection.json")
    need(selection["winner"] == "k06" and selection["validation_sha256"] ==
         frozen["validation.csv"], "prior decision")
    fits = source("fits.csv").set_index("spec", verify_integrity=True)
    extended = source("tolerance_fits.csv").set_index("spec", verify_integrity=True)
    need(fits.loc[K, "error"].isna().all() and fits.loc[K, "months"].eq(65).all()
         and fits.loc[K, "rank_deficient_months"].eq(0).all()
         and fits.loc[[f"k{i}" for i in range(14,19)], "error"].notna().all()
         and set(fits.loc[K].query("last_update > 1e-5").index) == {"k09","k11"}
         and set(extended.index) == {"long_k09","long_k11"}
         and extended.converged.eq(True).all(), "fit set")
    window = ("2007-02", 35, "2010-01-04")
    grid = panel(source("validation.csv"), K, *window)
    converged = grid.copy()
    for name, series in panel(source("tolerance.csv"), list(extended.index), *window).items():
        converged[name.removeprefix("long_")] = series
    early = panel(source("pre.csv"), ["financial","four_iv","selected"],
                  "2010-02", 58, "2014-12-01")
    rows, removed, scores = [], [], {}
    for sample, tab in [("grid", grid), ("converged", converged), ("pre", early)]:
        new, ref, refs = (("selected","financial",["financial","four_iv"]) if sample == "pre"
                          else ("k06","k09",["k05","k07","k08","k09"]))
        scores[sample] = dict(zip(tab.columns, sharpe(tab.values).tolist()))
        rows.extend(bootstrap(tab, sample, new, refs))
        removed.extend(omit(tab, sample, new, ref))
    deleted = pd.DataFrame(removed)
    counts = deleted.delta.gt(0).groupby(deleted["sample"]).sum().to_dict()
    checks = {"k6_converged":bool(fits.at["k06","converged"] == True),
              "early_direction":scores["pre"]["selected"] > scores["pre"]["financial"]}
    for name in ("grid","converged"):
        checks[name+"_winner"] = max(scores[name], key=scores[name].get) == "k06"
        checks[name+"_robust"] = counts[name] > 15
    years = []
    for year in range(2010, 2015):
        keep = (early.index-1).year != year
        a, b, c = sharpe(early.values[keep])
        years.append(dict(omit_formation_year=year, vs_financial=c-a, vs_legacy=c-b))
    info = dict(eligible=all(checks.values()), checks=checks, wins_omit6=counts,
                sharpe=scores, resamples=B, protocol=sha(HERE/"PROTOCOL.md"),
                code=sha(Path(__file__)), manifest_hash=PIN, inputs=frozen)
    save("evidence", dict(bootstrap=pd.DataFrame(rows), omit=deleted,
                          pre_omit_year=pd.DataFrame(years)), "gate", info)
    print(json.dumps({k:info[k] for k in ("eligible","checks","wins_omit6","sharpe")}, indent=2))


def test():
    x = draws(35, 12)
    need(x.shape == (B, 35) and ((x[:,:11]+1)%35 == x[:,1:12]).all(), "circularity")
    need(rank(np.array([1.,2.,2.]), 2) == 2, "ties")
    v = source("validation.csv").query("spec == 'k06'").copy()
    v.loc[v.index[-1], "settled"] = "2015-01-05"
    try:
        panel(v, ["k06"], "2007-02", 35, "2010-01-04")
    except ValueError as error:
        need(str(error) == "calendar or RF", "wrong rejection")
    else:
        raise AssertionError("future settlement accepted")
    print("Circular blocks, tie and settlement controls passed")


if __name__ == "__main__":
    need(sys.argv[1:] in ([], ["--test"]), "usage: gate.py [--test]")
    test() if sys.argv[1:] else evaluate()
