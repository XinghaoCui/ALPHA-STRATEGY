'''Two-stage historical pseudo-OOS validation for 48 frozen window paths.'''

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

VERSION = 'window-layer-holdout-v1'
HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
PARENT_DIR = REPO_ROOT / 'results' / 'window_layer_20261204'
PARENT_MANIFEST = PARENT_DIR / 'window_layer_manifest.json'
PARENT_MONTHLY = PARENT_DIR / 'window_layer_monthly.csv'
PARENT_AUDIT = PARENT_DIR / 'saved_output_audit.json'
EXPECTED_PARENT_MANIFEST_SHA256 = '00e024f7f0a60b0ad7e758da07795831f121041ab0ef6b715f12b5bd99d7dd27'

TRAIN_START = pd.Period('2015-02', freq='M')
TRAIN_END = pd.Period('2020-12', freq='M')
EMBARGO_MONTHS = (pd.Period('2021-01', freq='M'),)
TEST_START = pd.Period('2021-02', freq='M')
TEST_END = pd.Period('2025-12', freq='M')
INNER_WINDOWS = (36, 24, 18, 12)
OUTER_WINDOWS = (36, 24, 18, 12)
REEST_VALUES = (3, 6, 12)
INCUMBENT = 'inner36_outer36_reest6'
BOOTSTRAP_N = 4_000
BOOTSTRAP_BLOCK = 12
BOOTSTRAP_SEED = 20_261_205
TEST_BOOTSTRAP_SEED = 20_261_206
TOL = 1e-12
REQUIRED_COLUMNS = (
    'spec_id', 'analysis_tier', 'inner_window', 'outer_window', 'reest',
    'realized_month', 'total_net', 'rf', 'excess_total', 'margin_violation',
)


@dataclass(frozen=True)
class Split:
    start: pd.Period
    end: pd.Period

    @property
    def months(self) -> pd.PeriodIndex:
        return pd.period_range(self.start, self.end, freq='M')


TRAIN_SPLIT = Split(TRAIN_START, TRAIN_END)
TEST_SPLIT = Split(TEST_START, TEST_END)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_hash(payload: Any) -> str:
    raw = json.dumps(
        payload, sort_keys=True, separators=(',', ':'), ensure_ascii=False
    ).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def expected_specs() -> dict[str, tuple[int, int, int]]:
    return {
        f'inner{inner}_outer{outer}_reest{reest}': (inner, outer, reest)
        for inner in INNER_WINDOWS
        for outer in OUTER_WINDOWS
        for reest in REEST_VALUES
    }


def _load_json(path: Path) -> dict[str, Any]:
    with path.open('r', encoding='utf-8') as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f'expected JSON object: {path}')
    return value


def validate_frozen_parent(
    manifest_path: Path = PARENT_MANIFEST,
    monthly_path: Path = PARENT_MONTHLY,
    audit_path: Path = PARENT_AUDIT,
    expected_manifest_sha256: str = EXPECTED_PARENT_MANIFEST_SHA256,
) -> dict[str, str]:
    for path in (manifest_path, monthly_path, audit_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    manifest_hash = sha256_file(manifest_path)
    if manifest_hash != expected_manifest_sha256:
        raise RuntimeError(
            f'parent manifest hash mismatch: expected '
            f'{expected_manifest_sha256}, got {manifest_hash}'
        )
    manifest = _load_json(manifest_path)
    registered = manifest.get('outputs', {}).get(
        'window_layer_monthly.csv', {}
    ).get('sha256')
    monthly_hash = sha256_file(monthly_path)
    if registered != monthly_hash:
        raise RuntimeError(
            f'parent monthly hash mismatch: registered={registered}, '
            f'actual={monthly_hash}'
        )
    audit = _load_json(audit_path)
    if audit.get('status') != 'passed':
        raise RuntimeError('parent saved-output audit is not passed')
    return {
        'parent_manifest_sha256': manifest_hash,
        'parent_monthly_sha256': monthly_hash,
        'parent_audit_sha256': sha256_file(audit_path),
    }


def _normalise_month(values: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(values, errors='raise')
    return parsed.dt.to_period('M')


def read_month_window(
    start: pd.Period,
    end: pd.Period,
    allowed_specs: Iterable[str] | None = None,
    source: Path = PARENT_MONTHLY,
) -> pd.DataFrame:
    '''Read only requested realized-month rows; never load CRSP or holdings.'''
    allowed = None if allowed_specs is None else set(allowed_specs)
    pieces: list[pd.DataFrame] = []
    for chunk in pd.read_csv(source, usecols=list(REQUIRED_COLUMNS), chunksize=2048):
        chunk = chunk.copy()
        chunk['month'] = _normalise_month(chunk['realized_month'])
        keep = chunk['month'].between(start, end)
        if allowed is not None:
            keep &= chunk['spec_id'].isin(allowed)
        if keep.any():
            pieces.append(chunk.loc[keep].copy())
    if not pieces:
        raise ValueError(f'no rows found for {start}..{end}')
    result = pd.concat(pieces, ignore_index=True)
    return result.sort_values(['spec_id', 'month']).reset_index(drop=True)


def validate_panel(
    frame: pd.DataFrame,
    split: Split,
    allowed_specs: Iterable[str],
) -> pd.DataFrame:
    allowed = set(allowed_specs)
    found = set(frame['spec_id'].astype(str))
    if found != allowed:
        raise ValueError(
            f'spec set mismatch: missing={sorted(allowed - found)}, '
            f'extra={sorted(found - allowed)}'
        )
    if frame.duplicated(['spec_id', 'month']).any():
        raise ValueError('duplicate spec/month rows')
    numeric = frame[['total_net', 'rf', 'excess_total']].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError('non-finite return or RF value')
    if (frame['total_net'].astype(float) <= -1.0).any():
        raise ValueError('total return at or below -100%')
    if not np.allclose(
        frame['excess_total'].astype(float),
        frame['total_net'].astype(float) - frame['rf'].astype(float),
        atol=1e-14,
        rtol=0.0,
    ):
        raise ValueError('excess_total != total_net - rf')
    margin = frame['margin_violation']
    if margin.dtype == object:
        margin = margin.astype(str).str.lower().map({'true': True, 'false': False})
    if margin.isna().any() or margin.astype(bool).any():
        raise ValueError('margin violation present or invalid')

    spec_map = expected_specs()
    for spec_id, group in frame.groupby('spec_id', sort=False):
        ordered_group = group.sort_values('month')
        months = pd.PeriodIndex(ordered_group['month'].tolist(), freq='M')
        if not months.equals(split.months):
            raise ValueError(f'month coverage mismatch for {spec_id}')
        inner, outer, reest = spec_map[spec_id]
        if set(group['inner_window'].astype(int)) != {inner}:
            raise ValueError(f'inner window mismatch for {spec_id}')
        if set(group['outer_window'].astype(int)) != {outer}:
            raise ValueError(f'outer window mismatch for {spec_id}')
        if set(group['reest'].astype(int)) != {reest}:
            raise ValueError(f'reest mismatch for {spec_id}')
        expected_tier = 'primary' if reest == 6 else 'reest_sensitivity'
        if set(group['analysis_tier'].astype(str)) != {expected_tier}:
            raise ValueError(f'analysis tier mismatch for {spec_id}')

    rf_wide = frame.pivot(index='month', columns='spec_id', values='rf')
    if not np.allclose(
        rf_wide.to_numpy(dtype=float),
        rf_wide.iloc[:, [0]].to_numpy(dtype=float),
        atol=0.0,
        rtol=0.0,
    ):
        raise ValueError('RF differs across paths')
    return frame.copy()


def annualized_sharpe(excess: np.ndarray) -> float:
    values = np.asarray(excess, dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError('invalid excess return vector')
    volatility = values.std(ddof=1)
    if volatility <= 0.0:
        raise ValueError('non-positive excess-return volatility')
    return float(math.sqrt(12.0) * values.mean() / volatility)


def max_drawdown(returns: np.ndarray) -> float:
    nav = np.r_[1.0, np.cumprod(1.0 + np.asarray(returns, dtype=float))]
    peaks = np.maximum.accumulate(nav)
    return float(np.min(nav / peaks - 1.0))


def cvar95(returns: np.ndarray) -> float:
    values = np.sort(np.asarray(returns, dtype=float))
    count = max(1, int(math.ceil(0.05 * len(values))))
    return float(values[:count].mean())


def performance_metrics(group: pd.DataFrame) -> dict[str, Any]:
    ordered = group.sort_values('month')
    total = ordered['total_net'].to_numpy(dtype=float)
    rf = ordered['rf'].to_numpy(dtype=float)
    excess = total - rf
    n = len(total)
    total_cagr = float(np.prod(1.0 + total) ** (12.0 / n) - 1.0)
    rf_cagr = float(np.prod(1.0 + rf) ** (12.0 / n) - 1.0)
    return {
        'n_months': n,
        'start_month': str(ordered['month'].iloc[0]),
        'end_month': str(ordered['month'].iloc[-1]),
        'sharpe_rf': annualized_sharpe(excess),
        'ann_excess_mean': float(12.0 * excess.mean()),
        'ann_vol_excess': float(math.sqrt(12.0) * excess.std(ddof=1)),
        'total_cagr': total_cagr,
        'rf_cagr': rf_cagr,
        'cagr_minus_rf_cagr': total_cagr - rf_cagr,
        'max_drawdown': max_drawdown(total),
        'cvar95_total_monthly': cvar95(total),
    }


def circular_block_indices(
    n_obs: int,
    n_boot: int,
    block: int,
    seed: int,
) -> np.ndarray:
    if n_obs < 2 or n_boot < 2 or block < 1:
        raise ValueError('invalid bootstrap dimensions')
    rng = np.random.default_rng(seed)
    n_blocks = int(math.ceil(n_obs / block))
    starts = rng.integers(0, n_obs, size=(n_boot, n_blocks))
    offsets = np.arange(block, dtype=int)
    indices = (starts[:, :, None] + offsets[None, None, :]) % n_obs
    return indices.reshape(n_boot, -1)[:, :n_obs]


def bootstrap_sharpes(matrix: np.ndarray, indices: np.ndarray) -> np.ndarray:
    values = np.asarray(matrix, dtype=float)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError('bootstrap matrix must be finite and two-dimensional')
    samples = values[indices, :]
    means = samples.mean(axis=1)
    stds = samples.std(axis=1, ddof=1)
    if (stds <= 0.0).any():
        raise ValueError('bootstrap sample produced non-positive volatility')
    return math.sqrt(12.0) * means / stds


def _winner_order(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        -float(row['sharpe_rf']),
        -int(row['outer_window']),
        -int(row['inner_window']),
        -int(row['reest']),
        str(row['spec_id']),
    )


def _distance_from_incumbent(row: dict[str, Any]) -> tuple[Any, ...]:
    distance = (
        abs(int(row['inner_window']) - 36) / 24.0
        + abs(int(row['outer_window']) - 36) / 24.0
        + abs(int(row['reest']) - 6) / 6.0
    )
    return (
        distance,
        -int(row['outer_window']),
        -int(row['inner_window']),
        -int(row['reest']),
        str(row['spec_id']),
    )


def select_from_training(
    frame: pd.DataFrame,
    n_boot: int = BOOTSTRAP_N,
    block: int = BOOTSTRAP_BLOCK,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    specs = expected_specs()
    validated = validate_panel(frame, TRAIN_SPLIT, specs)
    score_rows: list[dict[str, Any]] = []
    for spec_id, group in validated.groupby('spec_id', sort=False):
        inner, outer, reest = specs[spec_id]
        score_rows.append(
            {
                'spec_id': spec_id,
                'inner_window': inner,
                'outer_window': outer,
                'reest': reest,
                **performance_metrics(group),
            }
        )

    ranked = sorted(score_rows, key=_winner_order)
    raw_winner = str(ranked[0]['spec_id'])
    spec_order = [str(row['spec_id']) for row in ranked]
    wide = validated.pivot(index='month', columns='spec_id', values='excess_total')
    wide = wide.reindex(index=TRAIN_SPLIT.months, columns=spec_order)
    if wide.isna().any().any():
        raise ValueError('training excess return matrix has missing values')
    indices = circular_block_indices(len(wide), n_boot, block, seed)
    boot = bootstrap_sharpes(wide.to_numpy(dtype=float), indices)
    winner_col = spec_order.index(raw_winner)

    rows_by_spec = {str(row['spec_id']): row for row in score_rows}
    winner_sharpe = float(rows_by_spec[raw_winner]['sharpe_rf'])
    for column, spec_id in enumerate(spec_order):
        observed_diff = winner_sharpe - float(rows_by_spec[spec_id]['sharpe_rf'])
        boot_diff = boot[:, winner_col] - boot[:, column]
        se_diff = float(boot_diff.std(ddof=1))
        rows_by_spec[spec_id]['winner_minus_candidate_sharpe'] = observed_diff
        rows_by_spec[spec_id]['se_winner_minus_candidate'] = se_diff
        rows_by_spec[spec_id]['in_one_se'] = bool(observed_diff <= se_diff + TOL)

    ranked = sorted(rows_by_spec.values(), key=_winner_order)
    for rank, row in enumerate(ranked, start=1):
        row['train_rank'] = rank
    one_se_rows = [row for row in ranked if bool(row['in_one_se'])]
    one_se_specs = [str(row['spec_id']) for row in one_se_rows]
    if INCUMBENT in one_se_specs:
        robust_selected = INCUMBENT
        robust_reason = 'incumbent_in_one_se_set'
    else:
        robust_selected = str(min(one_se_rows, key=_distance_from_incumbent)['spec_id'])
        robust_reason = 'closest_to_incumbent_within_one_se_set'

    scores = pd.DataFrame(ranked)
    scores = scores[
        [
            'train_rank', 'spec_id', 'inner_window', 'outer_window', 'reest',
            'n_months', 'start_month', 'end_month', 'sharpe_rf',
            'winner_minus_candidate_sharpe', 'se_winner_minus_candidate',
            'in_one_se', 'ann_excess_mean', 'ann_vol_excess', 'total_cagr',
            'rf_cagr', 'cagr_minus_rf_cagr', 'max_drawdown',
            'cvar95_total_monthly',
        ]
    ]
    decision = {
        'raw_winner': raw_winner,
        'incumbent': INCUMBENT,
        'robust_selected': robust_selected,
        'robust_reason': robust_reason,
        'one_se_set': one_se_specs,
        'bootstrap': {'n': n_boot, 'block': block, 'seed': seed},
    }
    return scores, decision


def _code_hashes() -> dict[str, str]:
    paths = {
        'protocol_sha256': HERE / 'PRE_REGISTRATION.md',
        'script_sha256': HERE / 'holdout_experiment.py',
        'tests_sha256': HERE / 'test_holdout_experiment.py',
    }
    return {name: sha256_file(path) for name, path in paths.items()}


def _git_run(args: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ['git', *args],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=check,
    )


def sealed_relative_paths() -> list[str]:
    return [
        'results/window_layer_holdout_20261205/PRE_REGISTRATION.md',
        'results/window_layer_holdout_20261205/holdout_experiment.py',
        'results/window_layer_holdout_20261205/test_holdout_experiment.py',
        'results/window_layer_holdout_20261205/training_scores.csv',
        'results/window_layer_holdout_20261205/selection.json',
        'results/window_layer_holdout_20261205/SELECTION_REPORT.md',
    ]


def verify_git_seal(remote_ref: str = 'origin/main') -> dict[str, str]:
    root = Path(_git_run(['rev-parse', '--show-toplevel']).stdout.strip()).resolve()
    if root != REPO_ROOT.resolve():
        raise RuntimeError(f'git root mismatch: expected {REPO_ROOT}, got {root}')
    paths = sealed_relative_paths()
    _git_run(['ls-files', '--error-unmatch', '--', *paths])
    status = _git_run(['status', '--porcelain', '--', *paths]).stdout.strip()
    if status:
        raise RuntimeError(f'sealed files are not clean and tracked:\n{status}')
    head = _git_run(['rev-parse', 'HEAD']).stdout.strip()
    remote_commit = _git_run(['rev-parse', remote_ref]).stdout.strip()
    pushed = _git_run(
        ['merge-base', '--is-ancestor', head, remote_ref],
        check=False,
    )
    if pushed.returncode != 0:
        raise RuntimeError(f'current HEAD {head} has not been pushed to {remote_ref}')
    return {
        'selection_commit': head,
        'remote_ref': remote_ref,
        'remote_commit': remote_commit,
    }


def build_selection_payload(
    parent_hashes: dict[str, str],
    scores: pd.DataFrame,
    decision: dict[str, Any],
) -> dict[str, Any]:
    records = json.loads(scores.to_json(orient='records', double_precision=15))
    raw = str(decision['raw_winner'])
    incumbent_row = next(row for row in records if row['spec_id'] == INCUMBENT)
    winner_row = next(row for row in records if row['spec_id'] == raw)
    payload: dict[str, Any] = {
        'version': VERSION,
        'parent_hashes': parent_hashes,
        'code_hashes': _code_hashes(),
        'split': {
            'train': [str(TRAIN_START), str(TRAIN_END), len(TRAIN_SPLIT.months)],
            'embargo': [str(month) for month in EMBARGO_MONTHS],
            'test': [str(TEST_START), str(TEST_END), len(TEST_SPLIT.months)],
        },
        'grid': {
            'inner': list(INNER_WINDOWS),
            'outer': list(OUTER_WINDOWS),
            'reest': list(REEST_VALUES),
            'n_paths': len(expected_specs()),
        },
        'metric': 'annualized_rf_excess_sharpe_total_net_cost_after_pb',
        'decision': decision,
        'winner_training_metrics': winner_row,
        'incumbent_training_metrics': incumbent_row,
        'training_scores_sha256': canonical_hash(records),
        'test_access_policy': 'raw_winner_and_incumbent_only',
    }
    payload['selection_id'] = canonical_hash(payload)
    return payload


def verify_selection_payload(payload: dict[str, Any]) -> None:
    stored_id = payload.get('selection_id')
    body = dict(payload)
    body.pop('selection_id', None)
    if stored_id != canonical_hash(body):
        raise RuntimeError('selection id mismatch')
    if payload.get('version') != VERSION:
        raise RuntimeError('selection version mismatch')
    if payload.get('parent_hashes') != validate_frozen_parent():
        raise RuntimeError('frozen parent hashes changed after selection')
    if payload.get('code_hashes') != _code_hashes():
        raise RuntimeError('protocol, script, or tests changed after selection')
    expected_split = {
        'train': [str(TRAIN_START), str(TRAIN_END), len(TRAIN_SPLIT.months)],
        'embargo': [str(month) for month in EMBARGO_MONTHS],
        'test': [str(TEST_START), str(TEST_END), len(TEST_SPLIT.months)],
    }
    if payload.get('split') != expected_split:
        raise RuntimeError('selection split mismatch')
    decision = payload.get('decision', {})
    allowed = set(expected_specs())
    if decision.get('raw_winner') not in allowed:
        raise RuntimeError('invalid frozen challenger')
    if decision.get('incumbent') != INCUMBENT:
        raise RuntimeError('invalid frozen incumbent')
    if payload.get('test_access_policy') != 'raw_winner_and_incumbent_only':
        raise RuntimeError('invalid test access policy')
    scores_path = HERE / 'training_scores.csv'
    if not scores_path.is_file():
        raise FileNotFoundError('training_scores.csv is required')
    scores = pd.read_csv(scores_path, float_precision='round_trip')
    records = json.loads(scores.to_json(orient='records', double_precision=15))
    if payload.get('training_scores_sha256') != canonical_hash(records):
        raise RuntimeError('training scores hash mismatch')


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def write_selection_report(payload: dict[str, Any]) -> None:
    decision = payload['decision']
    winner = payload['winner_training_metrics']
    incumbent = payload['incumbent_training_metrics']
    raw_winner = decision['raw_winner']
    winner_sharpe = winner['sharpe_rf']
    incumbent_sharpe = incumbent['sharpe_rf']
    one_se_count = len(decision['one_se_set'])
    robust_selected = decision['robust_selected']
    robust_reason = decision['robust_reason']
    selection_id = payload['selection_id']
    lines = [
        '# 训练期选参冻结报告',
        '',
        f'- 训练期：{TRAIN_START} 至 {TRAIN_END}（{len(TRAIN_SPLIT.months)} 个月）',
        f'- 候选数：{len(expected_specs())}',
        f'- 原始 Sharpe 赢家：`{raw_winner}`，训练 Sharpe {winner_sharpe:.6f}',
        f'- 现行基准：`{INCUMBENT}`，训练 Sharpe {incumbent_sharpe:.6f}',
        f'- one-SE 集合数量：{one_se_count}',
        f'- 稳健选择：`{robust_selected}`（{robust_reason}）',
        f'- 冻结 selection id：`{selection_id}`',
        '',
        '测试期只允许打开原始训练赢家与现行基准。此文件本身不含任何测试期绩效。',
        '',
    ]
    (HERE / 'SELECTION_REPORT.md').write_text('\n'.join(lines), encoding='utf-8')


def run_select() -> None:
    parent_hashes = validate_frozen_parent()
    training = read_month_window(TRAIN_START, TRAIN_END)
    scores, decision = select_from_training(training)
    payload = build_selection_payload(parent_hashes, scores, decision)
    scores.to_csv(HERE / 'training_scores.csv', index=False)
    write_json(HERE / 'selection.json', payload)
    write_selection_report(payload)
    print(
        json.dumps(
            {
                'stage': 'select',
                'selection_id': payload['selection_id'],
                'raw_winner': decision['raw_winner'],
                'robust_selected': decision['robust_selected'],
                'one_se_count': len(decision['one_se_set']),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )


def verify_selection_reproducible(selection: dict[str, Any]) -> None:
    training = read_month_window(TRAIN_START, TRAIN_END)
    scores, decision = select_from_training(training)
    rebuilt = build_selection_payload(validate_frozen_parent(), scores, decision)
    if rebuilt['selection_id'] != selection.get('selection_id'):
        raise RuntimeError('selection cannot be reproduced from frozen training data')


def paired_test_comparison(
    challenger: pd.DataFrame,
    incumbent: pd.DataFrame,
    n_boot: int = BOOTSTRAP_N,
    block: int = BOOTSTRAP_BLOCK,
    seed: int = TEST_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    left = challenger.sort_values('month')
    right = incumbent.sort_values('month')
    left_months = pd.PeriodIndex(left['month'].tolist(), freq='M')
    right_months = pd.PeriodIndex(right['month'].tolist(), freq='M')
    if not left_months.equals(right_months):
        raise ValueError('challenger and incumbent months differ')
    matrix = np.column_stack(
        [
            left['excess_total'].to_numpy(dtype=float),
            right['excess_total'].to_numpy(dtype=float),
        ]
    )
    point = annualized_sharpe(matrix[:, 0]) - annualized_sharpe(matrix[:, 1])
    indices = circular_block_indices(len(matrix), n_boot, block, seed)
    boot = bootstrap_sharpes(matrix, indices)
    diff = boot[:, 0] - boot[:, 1]
    low, high = np.quantile(diff, [0.025, 0.975])
    return {
        'delta_sharpe_challenger_minus_incumbent': float(point),
        'delta_sharpe_ci95_low': float(low),
        'delta_sharpe_ci95_high': float(high),
        'bootstrap': {'n': n_boot, 'block': block, 'seed': seed},
    }


def write_final_report(
    selection: dict[str, Any],
    summaries: pd.DataFrame,
    comparison: dict[str, Any],
) -> None:
    challenger_id = str(selection['decision']['raw_winner'])
    indexed = summaries.set_index('spec_id')
    challenger = indexed.loc[challenger_id]
    incumbent = indexed.loc[INCUMBENT]
    delta = comparison['delta_sharpe_challenger_minus_incumbent']
    low = comparison['delta_sharpe_ci95_low']
    high = comparison['delta_sharpe_ci95_high']
    supported = bool(comparison['historical_supports_replacement'])
    challenger_sharpe = challenger['sharpe_rf']
    incumbent_sharpe = incumbent['sharpe_rf']
    support_text = '是' if supported else '否'
    decision = selection['decision']
    one_se_count = len(decision['one_se_set'])
    incumbent_in_one_se = INCUMBENT in decision['one_se_set']
    robust_selected = decision['robust_selected']
    incumbent_one_se_text = '是' if incumbent_in_one_se else '否'
    lines = [
        '# 双层窗口历史伪样本外结果',
        '',
        f'- 冻结测试期：{TEST_START} 至 {TEST_END}（{len(TEST_SPLIT.months)} 个月）',
        f'- 训练期唯一原始赢家：`{challenger_id}`',
        f'- 现行基准：`{INCUMBENT}`',
        f'- 挑战者测试 Sharpe：{challenger_sharpe:.6f}',
        f'- 基准测试 Sharpe：{incumbent_sharpe:.6f}',
        f'- ΔSharpe（挑战者−基准）：{delta:.6f}，95% 区间 [{low:.6f}, {high:.6f}]',
        f'- one-SE 集合数量：{one_se_count}',
        f'- 现行基准是否在 one-SE 集合：{incumbent_one_se_text}',
        f'- 训练期稳健选择：`{robust_selected}`',
        f'- 历史伪 OOS 是否支持替换：{support_text}',
        '',
        '## 风险对照',
        '',
        '| 路径 | Sharpe | 总收益 CAGR | CAGR−现金 CAGR | 年化波动 | 最大回撤 | 月度 CVaR95 |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for spec_id in (challenger_id, INCUMBENT):
        row = indexed.loc[spec_id]
        sharpe = row['sharpe_rf']
        total_cagr = row['total_cagr']
        cagr_minus_rf = row['cagr_minus_rf_cagr']
        ann_vol = row['ann_vol_excess']
        mdd = row['max_drawdown']
        cvar = row['cvar95_total_monthly']
        lines.append(
            f'| {spec_id} | {sharpe:.4f} | {total_cagr:.2%} | '
            f'{cagr_minus_rf:.2%} | {ann_vol:.2%} | {mdd:.2%} | {cvar:.2%} |'
        )
    lines.extend(
        [
            '',
            '本结果是对已观察开发历史进行的因果重放，不是真正未观察样本。测试期未计算其余 46 条路径，也不得根据本结果改选第二名。',
            '',
            '这里比较的是两条从更早时期起各自持续运行的固定规格路径。2021-01 被排除，但从基准切换到挑战者的证券级边界换仓成本没有重放，因此不能把后段收益直接解释为 2020-12 决策后可完整获得的实盘净收益。',
            '',
        ]
    )
    (HERE / 'FINAL_REPORT.md').write_text('\n'.join(lines), encoding='utf-8')


def historical_supports_replacement(
    selection: dict[str, Any],
    challenger_id: str,
    comparison: dict[str, Any],
) -> bool:
    return bool(
        comparison['delta_sharpe_challenger_minus_incumbent'] > 0.0
        and comparison['delta_sharpe_ci95_low'] > 0.0
        and comparison['challenger_mdd_not_worse']
        and comparison['challenger_cvar_not_worse']
        and selection['decision']['robust_selected'] == challenger_id
        and challenger_id != INCUMBENT
    )


def run_test() -> None:
    selection_path = HERE / 'selection.json'
    if not selection_path.is_file():
        raise FileNotFoundError(
            'selection.json is required before opening the test period'
        )
    selection = _load_json(selection_path)
    verify_selection_payload(selection)
    verify_selection_reproducible(selection)
    seal = verify_git_seal()
    challenger_id = str(selection['decision']['raw_winner'])
    allowed = {challenger_id, INCUMBENT}
    test = read_month_window(TEST_START, TEST_END, allowed_specs=allowed)
    validated = validate_panel(test, TEST_SPLIT, allowed)

    rows: list[dict[str, Any]] = []
    for spec_id in (challenger_id, INCUMBENT):
        group = validated.loc[validated['spec_id'] == spec_id]
        rows.append({'spec_id': spec_id, **performance_metrics(group)})
    summaries = pd.DataFrame(rows).drop_duplicates('spec_id', keep='first')

    challenger = validated.loc[validated['spec_id'] == challenger_id]
    incumbent = validated.loc[validated['spec_id'] == INCUMBENT]
    comparison = paired_test_comparison(challenger, incumbent)
    indexed = summaries.set_index('spec_id')
    challenger_metrics = indexed.loc[challenger_id]
    incumbent_metrics = indexed.loc[INCUMBENT]
    comparison.update(
        {
            **seal,
            'selection_id': selection['selection_id'],
            'challenger': challenger_id,
            'incumbent': INCUMBENT,
            'challenger_mdd_not_worse': bool(
                challenger_metrics['max_drawdown']
                >= incumbent_metrics['max_drawdown'] - TOL
            ),
            'challenger_cvar_not_worse': bool(
                challenger_metrics['cvar95_total_monthly']
                >= incumbent_metrics['cvar95_total_monthly'] - TOL
            ),
        }
    )
    comparison['historical_supports_replacement'] = historical_supports_replacement(
        selection,
        challenger_id,
        comparison,
    )

    output_columns = ['spec_id', 'month', 'total_net', 'rf', 'excess_total']
    validated[output_columns].to_csv(HERE / 'test_monthly.csv', index=False)
    summaries.to_csv(HERE / 'test_summary.csv', index=False)
    write_json(HERE / 'test_comparison.json', comparison)
    write_final_report(selection, summaries, comparison)
    print(
        json.dumps(
            {'stage': 'test', **comparison},
            ensure_ascii=False,
            sort_keys=True,
        )
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('select', 'test'))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.stage == 'select':
        run_select()
    else:
        run_test()


if __name__ == '__main__':
    main()
