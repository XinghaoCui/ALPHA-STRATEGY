'''Frozen input paths and execution clocks for the window-layer experiment.'''
from __future__ import annotations

from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Iterable, Mapping

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent

# Exact reviewed Python and test closure, including the registry itself.
PYTHON_DEPENDENCIES = (
    'results/window_layer_20261204/window_layer_experiment.py',
    'results/window_layer_20261204/test_window_layer_experiment.py',
    'results/window_layer_20261204/audit_saved_outputs.py',
    'results/window_layer_20261204/publish_transaction.py',
    'results/window_layer_20261204/test_publish_transaction.py',
    'results/window_layer_20261204/window_layer_registry.py',
    'results/window_layer_20261204/test_window_layer_registry.py',
    'results/core_window_20261203/core_window_experiment.py',
    'results/fiveleg_improvement_20261201/p01_baseline.py',
    'results/fiveleg_improvement_20261201/p03_capital_ledger.py',
    'results/fiveleg_improvement_20261201/p04_attribution.py',
    'exp_combo_methods.py', 'data_loader.py', 'factors.py', 'factor_eval.py',
    'characteristics_alpha.py', 'characteristics_alpha3.py',
    'characteristics_alpha4.py', 'momentum_targetvol.py',
    'portfolio_multifactor.py', 'portfolio_multifactor_strategy.py',
    'overnight_smallcap_leg.py', 'sota_additions.py', 'capped_weights.py',
    'fiveleg_variant_utils.py', 'holdings_ledger.py', 'exp_weight_opt.py',
    'characteristics.py', 'characteristics_alpha2.py',
    'factor_fundamentals_ext.py', 'alpha_ops.py', 'labels_zh.py',
    'factor_fundamentals.py', 'flagship_optimize.py', 'exp_rebalance_freq.py',
)

PROTOCOL_INPUTS = ('results/window_layer_20261204/PRE_REGISTRATION.md',)
DATA_INPUTS = (
    'Data/crsp_clean_daily.parquet',
    'Data/ff_factors_daily.parquet',
    'Data/Compustat/clean/comp_funda.parquet',
    'Data/Compustat/link.parquet',
    'Data/Compustat/raw/crsp_secinfo.parquet',
    'results/ipca_full_ols_holdings_20100101.csv',
    'results/fiveleg_improvement_20261201/p03_config_pb.json',
    'results/fiveleg_improvement_20261201/p03_pb/p03_ledger_monthly.csv',
    'results/core_window_20261203/core_window_outer_weights.csv',
)
REVIEW_ATTESTATIONS = (
    'results/window_layer_20261204/code_review.md',
    'results/window_layer_20261204/code_review.json',
)

# A review attestation cannot hash itself. Manifest/audit additionally freeze
# every data input and both completed attestation files.
REVIEW_GATE_INPUTS = PYTHON_DEPENDENCIES + PROTOCOL_INPUTS
MANIFEST_INPUTS = REVIEW_GATE_INPUTS + DATA_INPUTS + REVIEW_ATTESTATIONS
SAVED_AUDIT_INPUTS = MANIFEST_INPUTS
INPUT_ROLES: Mapping[str, str] = MappingProxyType({
    **{path: 'python_source' for path in PYTHON_DEPENDENCIES},
    **{path: 'protocol' for path in PROTOCOL_INPUTS},
    **{path: 'data' for path in DATA_INPUTS},
    **{path: 'review_attestation' for path in REVIEW_ATTESTATIONS},
})

BOOK_WINDOWS = (36, 24, 18, 12)
BOOK_EXECUTION_CLOCKS: Mapping[str, str] = MappingProxyType({
    'common_small': 'next_open',
    'common_wq40Q': 'next_close',
    'common_neissQ': 'next_close',
    'common_ipca': 'next_close',
    **{f'core_{window}': 'next_close' for window in BOOK_WINDOWS},
    **{f'raw_core_{window}': 'next_close' for window in BOOK_WINDOWS},
})


def _validate_relative_path(relative_path: str) -> None:
    path = PurePosixPath(relative_path)
    if (not relative_path or path.is_absolute() or '..' in path.parts
            or path.as_posix() != relative_path):
        raise ValueError(f'invalid repository-relative path: {relative_path}')


def resolve_input(relative_path: str, root: Path = ROOT) -> Path:
    '''Resolve one registered POSIX path below an explicit repository root.'''
    if relative_path not in INPUT_ROLES:
        raise KeyError(f'unregistered frozen input: {relative_path}')
    _validate_relative_path(relative_path)
    return Path(root).joinpath(*PurePosixPath(relative_path).parts)


def resolve_inputs(relative_paths: Iterable[str], root: Path = ROOT) -> Mapping[str, Path]:
    return MappingProxyType({path: resolve_input(path, root) for path in relative_paths})


def execution_clock_for(book_id: str) -> str:
    try:
        return BOOK_EXECUTION_CLOCKS[str(book_id)]
    except KeyError as exc:
        raise KeyError(f'unregistered audit book: {book_id}') from exc


def _validate_registry() -> None:
    groups = (PYTHON_DEPENDENCIES, PROTOCOL_INPUTS, DATA_INPUTS, REVIEW_ATTESTATIONS)
    for group in groups:
        for relative_path in group:
            _validate_relative_path(relative_path)
    if len(PYTHON_DEPENDENCIES) != 35:
        raise RuntimeError('Python dependency registry must contain exactly 35 files')
    if len(DATA_INPUTS) != 9:
        raise RuntimeError('data registry must contain exactly nine inputs')
    if len(REVIEW_GATE_INPUTS) != 36:
        raise RuntimeError('review gate must contain exactly 36 frozen inputs')
    if len(MANIFEST_INPUTS) != 47:
        raise RuntimeError('manifest must contain exactly 47 frozen inputs')
    if len(BOOK_EXECUTION_CLOCKS) != 12:
        raise RuntimeError('book clock registry must contain exactly twelve books')
    if len(MANIFEST_INPUTS) != len(set(MANIFEST_INPUTS)):
        raise RuntimeError('frozen input registry contains duplicate paths')
    if set(INPUT_ROLES) != set(MANIFEST_INPUTS):
        raise RuntimeError('input-role registry differs from manifest registry')
    if any(not path.endswith('.py') for path in PYTHON_DEPENDENCIES):
        raise RuntimeError('Python registry contains a non-Python path')
    expected_books = {
        'common_small', 'common_wq40Q', 'common_neissQ', 'common_ipca',
        *(f'core_{window}' for window in BOOK_WINDOWS),
        *(f'raw_core_{window}' for window in BOOK_WINDOWS),
    }
    if set(BOOK_EXECUTION_CLOCKS) != expected_books:
        raise RuntimeError('book clock registry is incomplete or contains extras')
    if (BOOK_EXECUTION_CLOCKS['common_small'] != 'next_open'
            or any(clock != 'next_close' for book, clock in BOOK_EXECUTION_CLOCKS.items()
                   if book != 'common_small')):
        raise RuntimeError('book clock registry violates the frozen timing policy')


_validate_registry()
