"""K4/K8 observed sensitivity on the frozen conditional-release panels."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from run_phase5_robustness import (
    BASE, NAMES, PH3, PROJECT, coefficients, fit, get_frame, load, moments,
    npz, save, sha, sse, valid_fit, verify,
)


def main():
    if Path.cwd().resolve() != PROJECT or Path(sys.prefix).resolve() != PROJECT / ".venv_ipca":
        raise RuntimeError("Run in ALPHA-STRATEGY with .venv_ipca")
    release_path = PH3 / "conditional_research_release.json"
    release = load(release_path)
    phase5 = BASE / "phase5_missing_data_20261208_r02"
    prior = load(phase5 / "phase5_config.json")
    assert release["gate_d_original_status"] == prior["gate_D"] == "FAIL"
    assert release["conditional_research_release"] and prior["conditional_research_release"]
    protected = dict(prior["protected_files"])
    protected.update({str(phase5 / item["path"]): item["sha256"]
                      for item in load(phase5 / "reproducibility_manifest.json")["files"]})
    protected[str(release_path)] = sha(release_path)
    for info in release["panels"].values():
        protected[info["path"]] = info["sha256"]
    verify(protected)
    out = BASE / "k4k8_sensitivity_20261208"
    out.mkdir(exist_ok=False)
    fits, starts = [], []
    for panel, info in release["panels"].items():
        folder = out / panel
        folder.mkdir()
        frame = get_frame(info["path"], NAMES)
        assert len(frame) == info["formation"] and frame.label_available.sum() == info["labeled"]
        m, x, y, t = moments(frame, NAMES)
        frozen = npz(PH3 / f"{panel}-K5" / "moments.npz")
        for key in ("N", "dates"):
            np.testing.assert_array_equal(frozen[key], m[key])
        for key in ("Q", "W", "yy"):
            np.testing.assert_allclose(frozen[key], m[key], rtol=1e-12, atol=1e-12)
        m = frozen
        np.savez_compressed(folder / "moments.npz", **m)
        for k in (4, 8):
            restricted = None
            for mode in ("restricted", "unrestricted"):
                intercept = mode == "unrestricted"
                candidates = []
                for seed in release["seeds"]:
                    init = np.column_stack([restricted["G"], np.zeros(len(NAMES))]) if intercept and seed == 0 else None
                    result = fit(m["Q"], m["W"], m["N"], k, intercept, seed=seed,
                                 initial=init, tol=release["tol"], max_iter=release["max_iter"])
                    objective = float(sse(m["Q"], m["W"], m["N"], coefficients(result), m["yy"]))
                    accepted, diagnostic = valid_fit(result)
                    accepted = accepted and np.isfinite(objective) and float(result["gap"]) <= 2e-8
                    starts.append(dict(panel=panel, K=k, model=mode, seed=seed, accepted=accepted,
                                       SSE=objective, iterations=result["iterations"], gap=result["gap"], **diagnostic))
                    print(panel, k, mode, seed, accepted, result["iterations"], flush=True)
                    if accepted:
                        candidates.append((objective, seed, result))
                pd.DataFrame(starts).to_csv(out / "seed_diagnostics.csv", index=False)
                if not candidates:
                    raise RuntimeError(f"{panel}/K{k}/{mode} has no accepted start")
                objective, seed, result = min(candidates, key=lambda row: row[0])
                c = coefficients(result)
                direct = float(np.square(y - np.einsum("ij,ij->i", x, c.T[t])).sum())
                np.testing.assert_allclose(direct, objective, rtol=1e-10, atol=1e-8)
                if not intercept:
                    restricted = result
                    restricted_sse = direct
                assert direct <= restricted_sse + 1e-8
                alpha = x @ result["G"][:, k] if intercept else np.zeros_like(y)
                w_alpha = float(result["G"][:, k] @ result["G"][:, k]) if intercept else 0.0
                np.savez_compressed(folder / f"fit_K{k}_{mode}.npz", **result,
                                    SSE=objective, selected_seed=seed, W_alpha=w_alpha)
                fits.append(dict(panel=panel, K=k, model=mode, selected_seed=seed, labeled_rows=len(y),
                                 SSE=direct, R2=1-direct/float(m["yy"]), incremental_SSE=restricted_sse-direct,
                                 W_alpha=w_alpha, fitted_alpha_rms=float(np.sqrt(np.mean(alpha**2)))))
    pd.DataFrame(fits).to_csv(out / "model_fit_summary.csv", index=False)
    verify(protected)
    save(out / "reproducibility_manifest.json", {
        "primary_unchanged": "A-K5", "gate_D_original_status": "FAIL", "research_only": True,
        "conditional_research_release": True, "sensitivity_K": [4, 8],
        "authorization": "Master Research Objective, 2026-12-08", "bootstrap_executed": False,
        "frozen_release_sha256": sha(release_path), "panels": release["panels"], "seeds": release["seeds"],
        "tol": release["tol"], "max_iter": release["max_iter"], "instruments": NAMES,
        "protected_files_verified_before_and_after": len(protected),
        "runner_sha256": sha(__file__),
        "outputs": [{"path": str(p.relative_to(out)), "sha256": sha(p)}
                    for p in sorted(out.rglob("*")) if p.is_file()],
    })


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()
