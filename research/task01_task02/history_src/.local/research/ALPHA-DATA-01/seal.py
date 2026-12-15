"""Create the DATA01 version inventory and request an append-only registration."""
import hashlib
import json
import platform

from run_data01 import *


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def save(path, value):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def seal():
    strategy_results = STRATEGY / "results"
    adoption = strategy_results / "ibes6_baseline_20261209"
    window = strategy_results / "window_layer_20261204"
    sources = [
        BASE / "SEAL.sha256", BASE / "OUTPUTS.csv", BASE / "INPUTS.csv",
        BASE / "d02/params.npy", BASE / "d02/keys.npz", CACHE / "keys.npz",
        GA / "old_w5.csv", GA / "signals.py", GA / "k9build.py", GA / "fit9.py",
        GA / "k9/raw.parquet", GA / "k9/equity.parquet", GA / "k9/original.parquet",
        GA / "k9/original_fit.npz",
        GA / "DAILY-02-963cf7146420/RANK_ROLL.csv", GA / "DAILY-02-963cf7146420/RANK_NAMES.csv",
        adoption / "ADOPTION.md", adoption / "adoption_manifest.json",
        ROOT / ".local/research/ALPHA-OPT-03/evidence_first/CORE_INNER_36_RECONSTRUCTION.csv",
        strategy_results / "ipca_full_gamma_20100101.csv",
        strategy_results / "ipca_full_ols_holdings_20100101.csv",
        DATA / "Raw/alt/ibes_link.parquet", DATA / "Raw/compustat/comp_funda.parquet",
        DATA / "_legacy/V1/Compustat/clean/comp_funda.parquet",
        DATA / "_legacy/V1/Compustat/link.parquet",
    ]
    sources += [GA / "private" / (name + ".parquet") for name in
                "wq40Q daily neissQ n252 ibes core ipca".split()]
    sources += [DATA / f"Raw/alt/ibes_epsus/{year}.parquet" for year in range(2010, 2026)]
    sources += list(CACHE.glob("ib*.parquet"))
    sources += [window / f"window_layer_{name}.csv" for name in ("outer_weights", "core_risk", "signal_weights")]
    sources += [STRATEGY / (name + ".py") for name in (
        "research_ibes_small_replacement_h8", "research_ibes_fiveleg_ablation",
        "research_new_data_alpha", "characteristics", "data_loader", "walkforward_protocol",
        "alpha_ops", "fiveleg_variant_utils", "portfolio_multifactor",
        "ipca_full", "ipca_kselect", "ipca_portfolio")]
    cache_fields = "prc adjclose mvel1 high vol shrout cfacshr adjhigh adjopen delret".split()
    expected = pd.read_csv(BASE / "OUTPUTS.csv").set_index("name").sha256
    for name in cache_fields:
        path = CACHE / (name + ".npy")
        actual = digest(path)
        assert actual == expected.loc[f"private2/{path.name}"], path
        sources.append(path)
    outputs = [*HERE.glob("*.py"), HERE / "reproduce.ps1", *HERE.glob("DATA01_*"),
               *sorted((HERE / "artifacts").glob("*"))]
    assert (HERE / "artifacts/V10_NET_TARGET_INSTRUCTIONS.parquet").is_file()
    monthly = pd.read_csv(HERE / "DATA01_SIGNAL_DIFF.csv")
    assert len(monthly) == 650 and len(monthly.realization_month.unique()) == 130
    assert not monthly.duplicated(["realization_month", "leg"]).any()
    source_paths = {str(p): (expected.loc[f"private2/{p.name}"] if
                    p.parent == CACHE and p.suffix == ".npy" else digest(p)) for p in sources}
    output_paths = {str(p): digest(p) for p in outputs}
    manifest = HERE / "VERSION_MANIFEST.json"
    save(manifest, dict(version="V10-DATA01", parent="V10-20261212-01 / H8-SIGNED-IBES6",
                        state="LOCAL_CONDITIONAL", realization_window=["2015-02", "2025-11"],
                        budgets_frozen=True, v0_mix=.9, market_mix=.1, python=platform.python_version(),
                        pandas=pd.__version__, numpy=np.__version__, input_sha256=source_paths,
                        deliverable_sha256=output_paths))
    request = HERE / "REGISTER_REQUEST.json"
    deliverables = [str(p) for p in outputs] + [str(manifest)]
    save(request, dict(research_id="ALPHA-DATA-01", predecessor="ALPHA-OPT-03-EXP33",
                       version="V10-DATA01", adoption="NOT_ADMITTED", deployment=False,
                       scientific_state="LOCAL_CONDITIONAL_SIGNALS_REBUILT", dataset_versions=[],
                       original_ga03="NOT_PASSED", capacity="PARTIAL",
                       locked_sources={**output_paths, str(manifest): digest(manifest)},
                       artifact_paths=deliverables,
                       conclusions=["130 realized months of five-leg signal and target instructions",
                                    "Frozen H8 allocations and frozen original V10; point-in-time input proxies",
                                    "D04 annual first-filed vintages, D02 receipt times and D05 archive unavailable",
                                    "Target instructions compared; no account ledger rerun or promotion"]))


if __name__ == "__main__":
    seal()
