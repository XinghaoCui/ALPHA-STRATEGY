"""Verify the frozen inventories and atomically reserve a new Phase 6 run."""
import hashlib
from importlib.metadata import version
from itertools import count
import json
from pathlib import Path
import sys


ROOT = Path(r"C:\Users\Han\Projects\ALPHA-STRATEGY")
BASE = ROOT / "results/independent_ipca_alpha"
RUNS = BASE / "phase6_five_leg_portfolio_alpha_20261208"
CLOCK = ROOT / "results/ipca_portfolio_evaluation/return_clock_20261208"
OLD = ROOT / "results/fiveleg_improvement_20261201"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def verify(inventory):
    for p, expected in inventory.items():
        if sha(p) != expected:
            raise RuntimeError(f"Frozen SHA256 mismatch: {p}")


def main():
    assert Path.cwd().resolve() == ROOT and Path(sys.prefix).resolve() == ROOT / ".venv_ipca"
    assert sys.version_info[:2] == (3, 11) and sys.dont_write_bytecode
    config = BASE / "k4k8_inference_20261208/execution_config.json"
    clock = CLOCK / "clock_audit.json"
    previous = CLOCK / "research_isolation_check.json"
    assert read(previous)["status"] == "PASS" and read(config)["gate_D"] == "FAIL"
    files = dict(read(config)["protected_files"])

    def add(path, expected=None):
        name = str(Path(path))
        digest = expected or sha(name)
        if name in files and files[name] != digest:
            raise RuntimeError(f"Conflicting frozen records for {name}")
        files[name] = digest

    for p, digest in read(clock)["source_hashes"].items():
        add(p, digest)
    for folder in (CLOCK, BASE / "k4k8_inference_20261208"):
        manifest = folder / "reproducibility_manifest.json"
        for item in read(manifest)["files"]:
            add(folder / item["path"], item["sha256"])
        add(manifest)
    code_paths = ["exp_combo_methods.py", "holdings_ledger.py", "fiveleg_variant_utils.py",
                  "data_loader.py", "factor_eval.py", "factors.py", "characteristics_alpha3.py",
                  "characteristics_alpha4.py", "portfolio_multifactor.py", "research/ipca_alpha/l18_core.py"]
    for p in [*(ROOT / name for name in code_paths), config, previous, clock,
              *(OLD / name for name in ("baseline_config.json", "p02_config.json", "p04_config.json",
                                         "p01_baseline.py", "p02_ipca_reconnect.py", "p04_attribution.py",
                                         "p03_capital_ledger.py", "p03_pb/p03_config.json"))]:
        add(p)
    data = (ROOT / "Data").resolve(strict=True)
    assert data == Path(r"E:\Alpha lab data\Data\Data")
    ff = data / "CRSP/ff_factors_daily.parquet"
    crsp = data / "CRSP/crsp_clean_daily.parquet"
    add(ff)
    verify(files)
    # Hash only the candidate production input itself, without scanning raw observations.
    add(crsp)
    p01 = read(OLD / "baseline_config.json")
    hist_ff = p01["data"]["ff"]
    historic_path = Path(hist_ff["path"])
    RUNS.mkdir(exist_ok=True)
    for n in count(1):
        run = RUNS / f"run_{n:03}"
        try:
            run.mkdir()
            break
        except FileExistsError:
            continue
    save(run / "00_preflight_isolation.json", {
        "project_root": str(ROOT), "python": sys.executable, "python_version": sys.version,
        "packages": {p: version(p) for p in ("numpy", "pandas", "pyarrow", "scipy", "ipca", "statsmodels")},
        "gate_d_historical": "FAIL", "conditional_research_release": True,
        "data_junction": str(ROOT / "Data"), "actual_data_root": str(data),
        "current_crsp": {"path": str(crsp), "bytes": crsp.stat().st_size, "sha256": files[str(crsp)]},
        "current_ff": {"path": str(ff), "bytes": ff.stat().st_size, "sha256": files[str(ff)]},
        "historic_ff": hist_ff | {"original_path_exists": historic_path.is_file(),
                                   "current_file_matches_historical_hash": files[str(ff)].startswith(hist_ff["sha256_16"])},
        "historical_crsp_hash_in_p01_p03_configuration": None,
        "historical_strategy_commit_recorded": p01["commit"],
        "production_flat_paths_present": {name: (ROOT / "Data" / name).is_file() for name in (ff.name, crsp.name)},
        "frozen_hashes": files,
        "write_scope": [str(Path(__file__).parent), str(run)],
        "allowed_reads": ["Frozen ALPHA-STRATEGY evidence", "authoritative CRSP input files read only",
                          "existing Python environment", "current execution specification"],
        "run_reservation": "New directory created atomically; existing runs are never reused",
    })
    print(run)


if __name__ == "__main__":
    main()
