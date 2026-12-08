"""Complete the pre-specified A-K4/A-K8 joint-alpha inference."""
import hashlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, cpu_count, delayed, parallel_config
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits

from l18_core import coefficients, fit, sse
from run_phase41_kps import BASE, MASTER, PH3, PROJECT, load, save, sha
from run_phase42_block import fit_block, verify
from run_phase5_robustness import npz, valid_fit


OBS = BASE / "k4k8_sensitivity_20261208"
OUT = BASE / "k4k8_inference_20261208"
PH5 = BASE / "phase5_missing_data_20261208_r02"
METHODS = ("iid", "block12")
KS = (4, 8)


def snapshot(k):
    moments = npz(OBS / "A/moments.npz")
    observed = npz(OBS / f"A/fit_K{k}_unrestricted.npz")
    w, n, q = (moments[c] for c in ("W", "N", "Q"))
    assert w.shape == (19, 19, 292) and q.shape == (19, 292)
    assert len(n) == 292 and n.sum() == 783228 and (n > 0).all()
    g, f = observed["G"], observed["F"]
    assert g.shape == (19, k + 1) and f.shape == (k, 292)
    reference = npz(PH3 / "A-K5/moments.npz")
    for key in ("dates", "N", "W", "Q", "yy"):
        np.testing.assert_array_equal(moments[key], reference[key])
    w_alpha = float(g[:, k] @ g[:, k])
    np.testing.assert_allclose(w_alpha, observed["W_alpha"], rtol=1e-12, atol=1e-15)
    null = np.einsum("ijt,jt->it", w, g[:, :k] @ f)
    residual = q - np.einsum("ijt,jt->it", w, g[:, :k] @ f + g[:, k, None])
    return w_alpha, (w, n, g, null, residual * n)


def generate(k, method, stage, slot, attempt, data):
    _, n, _, null, e = data
    # Same seed namespaces as Phase 4, with K4 and K8 as disjoint streams.
    entropy = [MASTER, 4101 if method == "iid" else 4201, ord("A"), k]
    if method == "block12":
        entropy.append(12)
    entropy.extend((int(stage == "formal"), slot, attempt))
    rng = np.random.default_rng(np.random.SeedSequence(entropy))
    if method == "iid":
        source = rng.integers(len(n), size=len(n))
        xi = rng.standard_t(5, len(n)) * np.sqrt(3 / 5)
        innovation = e[:, source] * xi
    else:
        starts = rng.integers(len(n), size=(len(n) + 11) // 12)
        source = ((starts[:, None] + np.arange(12)) % len(n)).ravel()[:len(n)]
        assert (np.diff(source) % len(n) == 1)[np.arange(1, len(n)) % 12 != 0].all()
        xi = np.ones(len(n))
        innovation = (e - e.mean(axis=1, keepdims=True))[:, source]
    q = null + innovation / n
    error = float(np.max(np.abs((q - null) * n - innovation)))
    assert error < 1e-9 and np.isfinite(q).all()
    signature = hashlib.sha256(source.tobytes() + xi.tobytes()).hexdigest()
    return q, entropy, signature, error


def draw(k, method, stage, slot, attempt, data):
    q, entropy, signature, scale = generate(k, method, stage, slot, attempt, data)
    w, n, g, _, _ = data
    row = dict(K=k, method=method, stage=stage, draw=slot, attempt=attempt,
               seed_entropy=entropy, draw_sha256=signature, scale_error=scale, starts=[])
    candidates = []
    for name, initial in (("observed_unrestricted", g), ("svd", None)):
        state = dict(start=name, accepted=False, selected=False)
        try:
            result = fit_block(q, w, n, k, initial)
            accepted, diagnostic = valid_fit(result)
            objective = float(sse(q, w, n, coefficients(result)))
            alpha = result["G"][:, k]
            statistic = float(alpha @ alpha)
            state.update(iterations=result["iterations"], gap=result["gap"], objective=objective,
                         W_alpha=statistic, **diagnostic)
            if not accepted or not np.isfinite([objective, statistic]).all():
                raise ValueError("Fixed-point or identification gate")
            candidates.append((objective, len(row["starts"]), statistic))
            state["accepted"] = True
        except Exception as exc:
            state["error"] = repr(exc)
        row["starts"].append({a: None if isinstance(b, (float, np.floating)) and not np.isfinite(b)
                              else b for a, b in state.items()})
    row["valid"] = len(candidates) == 2
    if row["valid"]:
        objective, selected, statistic = min(candidates)
        row.update(W_alpha=statistic, objective=objective,
                   objective_spread=abs(candidates[0][0] - candidates[1][0]))
        row["starts"][selected]["selected"] = True
    return row


def run_stage(pool, k, method, stage, data):
    b = 50 if stage == "pilot" else 1000
    folder = OUT / "checkpoints" / f"A-K{k}" / method / stage
    folder.mkdir(parents=True, exist_ok=True)
    records = []
    for low in range(0, b, 50):
        path = folder / f"{low:04}.json"
        batch = load(path) if path.exists() else []
        ids = set(range(low, min(low + 50, b)))
        seen = set()
        for r in batch:
            _, entropy, signature, _ = generate(k, method, stage, r["draw"], r["attempt"], data)
            assert r["draw"] in ids and 0 <= r["attempt"] < 3 and r["stage"] == stage
            assert r["K"] == k and r["method"] == method and r["draw_sha256"] == signature
            assert r["seed_entropy"] == entropy and (r["draw"], r["attempt"]) not in seen
            seen.add((r["draw"], r["attempt"]))
        for attempt in range(3):
            done = {r["draw"] for r in batch if r["valid"] or r["attempt"] == attempt}
            pending = sorted(ids - done)
            if pending:
                batch.extend(pool(delayed(draw)(k, method, stage, i, attempt, data) for i in pending))
                save(path, batch)
        assert sorted(r["draw"] for r in batch if r["valid"]) == sorted(ids), (k, method, stage, low)
        records.extend(batch)
        valid = min(low + 50, b)
        failures = len(records) - valid
        if failures / len(records) > .10:
            raise RuntimeError(f"A-K{k} {method} {stage}: failed-attempt rate exceeds 10%")
        if valid % 250 == 0 or stage == "pilot":
            print(f"A-K{k} {method} {stage}: {valid}/{b}, failed attempts {failures}", flush=True)
    return records


def summarize(k, method, observed, records, pilot):
    values = np.array([r["W_alpha"] for r in records if r["valid"]])
    b = len(values)
    assert b == 1000
    failures = len(records) - b
    exceed, ties = int(np.sum(values > observed)), int(np.sum(values == observed))
    interval = binomtest(exceed, b).proportion_ci(method="exact")
    q90, q95, q99 = np.quantile(values, [.90, .95, .99])
    return dict(panel="A", K=k, method=method, pilot_valid=50, pilot_failures=len(pilot)-50,
                B=b, observed_W_alpha=observed, exceedances=exceed, ties=ties,
                p_empirical=exceed/b, p_corrected=(1+exceed+ties)/(b+1),
                mc_se_plugin=np.sqrt((exceed/b)*(1-exceed/b)/b), mc_95_low=interval.low,
                mc_95_high=interval.high, critical_90=q90, critical_95=q95, critical_99=q99,
                failed_attempts=failures, failed_attempt_rate=failures/len(records),
                pressure_p_corrected=(1+exceed+ties+failures)/(1+len(records)),
                max_accepted_gap=max(float(s["gap"]) for r in records if r["valid"] for s in r["starts"]))


def main():
    assert sys.dont_write_bytecode and Path.cwd().resolve() == PROJECT
    assert Path(sys.prefix).resolve() == PROJECT / ".venv_ipca"
    old = load(OBS / "reproducibility_manifest.json")
    phase5 = load(PH5 / "phase5_config.json")
    release = load(PH3 / "conditional_research_release.json")
    assert old["gate_D_original_status"] == phase5["gate_D"] == release["gate_d_original_status"] == "FAIL"
    assert old["conditional_research_release"] and release["conditional_research_release"]
    protected = dict(phase5["protected_files"])
    for folder, items in ((PH5, load(PH5 / "reproducibility_manifest.json")["files"]), (OBS, old["outputs"])):
        manifest = folder / "reproducibility_manifest.json"
        protected[str(manifest)] = sha(manifest)
        protected.update({str(folder / item["path"]): item["sha256"] for item in items})
    protected.update({p["path"]: p["sha256"] for p in old["panels"].values()})
    verify(protected)
    OUT.mkdir(exist_ok=True)
    config = dict(gate_D="FAIL", research_only=True, primary="A-K5", panels=["A"], K=list(KS),
                  pilot=50, formal=1000, methods=list(METHODS), master=MASTER, seed_namespaces=[4101, 4201],
                  tol=1e-8, max_iter=2000, retry="Both starting points accepted; at most 3 attempts; cap 10%",
                  protected_files=protected, write_scope=str(OUT), runner_sha256=sha(__file__))
    config_path = OUT / "execution_config.json"
    if config_path.exists():
        assert load(config_path) == config
    else:
        save(config_path, config)
    specs = {(k, method): snapshot(k) for k in KS for method in METHODS}
    parity = {}
    for (k, method), (_, data) in specs.items():
        q, _, _, scale = generate(k, method, "pilot", 0, 0, data)
        w, n, g, _, _ = data
        a = fit(q, w, n, k, True, initial=g.copy())
        b = fit_block(q, w, n, k, g)
        error = float(np.max(np.abs(coefficients(a) - coefficients(b))))
        assert a["converged"] == b["converged"] and error < 1e-6
        parity[f"A-K{k}/{method}"] = dict(scale_error=scale, coefficient_difference=error)
    summary, attempts, starts = [], [], []
    with parallel_config(backend="loky", n_jobs=min(16, cpu_count()), inner_max_num_threads=1,
                         temp_folder=str(OUT / "worker_tmp")):
        with Parallel() as pool:
            pilots = {}
            for (k, method), (_, data) in specs.items():
                pilot = run_stage(pool, k, method, "pilot", data)
                a = next(r for r in pilot if r["valid"])
                replay = pool([delayed(draw)(k, method, "pilot", a["draw"], a["attempt"], data)])[0]
                assert a == replay
                pilots[k, method] = pilot
                parity[f"A-K{k}/{method}"]["replayed_pilot_exactly"] = True
            save(OUT / "pilot_validation.json", parity)
            for (k, method), (observed, data) in specs.items():
                formal = run_stage(pool, k, method, "formal", data)
                pilot = pilots[k, method]
                summary.append(summarize(k, method, observed, formal, pilot))
                for r in pilot + formal:
                    attempts.append({key: value for key, value in r.items() if key != "starts"})
                    ids = {col: r[col] for col in ("K", "method", "stage", "draw", "attempt")}
                    starts.extend(ids | start for start in r["starts"])
    pd.DataFrame(summary).to_csv(OUT / "factor_dimension_inference.csv", index=False)
    pd.DataFrame(attempts).to_parquet(OUT / "bootstrap_attempts.parquet", index=False)
    pd.DataFrame(starts).to_parquet(OUT / "bootstrap_start_diagnostics.parquet", index=False)
    verify(protected)
    save(OUT / "reproducibility_manifest.json", {
        "formal_valid": 4000, "pilot_valid": 200, "historical_gate_D": "FAIL", "primary": "A-K5",
        "protected_files_verified_before_and_after": len(protected),
        "files": [{"path": p.relative_to(OUT).as_posix(), "sha256": sha(p)} for p in sorted(OUT.rglob("*"))
                  if p.is_file() and p.name != "reproducibility_manifest.json" and "worker_tmp" not in p.parts],
    })


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
