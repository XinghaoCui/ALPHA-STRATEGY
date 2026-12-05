from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import holdout_experiment as h


def make_panel(
    split: h.Split = h.TRAIN_SPLIT,
    specs: set[str] | None = None,
    bonuses: dict[str, float] | None = None,
) -> pd.DataFrame:
    spec_map = h.expected_specs()
    selected = set(spec_map) if specs is None else set(specs)
    bonuses = {} if bonuses is None else bonuses
    rows: list[dict[str, object]] = []
    x = np.arange(len(split.months), dtype=float)
    base_excess = 0.002 + 0.004 * np.sin(x / 2.7) + 0.001 * np.cos(x / 5.1)
    rf = 0.0002 + 0.00005 * np.cos(x / 4.0)
    for spec_id in sorted(selected):
        inner, outer, reest = spec_map[spec_id]
        excess = base_excess + float(bonuses.get(spec_id, 0.0))
        for idx, month in enumerate(split.months):
            total = float(excess[idx] + rf[idx])
            rows.append(
                {
                    'spec_id': spec_id,
                    'analysis_tier': 'primary' if reest == 6 else 'reest_sensitivity',
                    'inner_window': inner,
                    'outer_window': outer,
                    'reest': reest,
                    'realized_month': str(month),
                    'month': month,
                    'total_net': total,
                    'rf': float(rf[idx]),
                    'excess_total': float(excess[idx]),
                    'margin_violation': False,
                }
            )
    return pd.DataFrame(rows)


def test_split_is_exact_and_disjoint() -> None:
    assert len(h.TRAIN_SPLIT.months) == 71
    assert len(h.EMBARGO_MONTHS) == 1
    assert len(h.TEST_SPLIT.months) == 59
    train = set(h.TRAIN_SPLIT.months)
    test = set(h.TEST_SPLIT.months)
    embargo = set(h.EMBARGO_MONTHS)
    assert train.isdisjoint(test)
    assert train.isdisjoint(embargo)
    assert test.isdisjoint(embargo)


def test_candidate_grid_is_exact() -> None:
    specs = h.expected_specs()
    assert len(specs) == 48
    assert h.INCUMBENT in specs
    assert set(value[0] for value in specs.values()) == {12, 18, 24, 36}
    assert set(value[1] for value in specs.values()) == {12, 18, 24, 36}
    assert set(value[2] for value in specs.values()) == {3, 6, 12}


def test_max_drawdown_includes_initial_nav() -> None:
    assert h.max_drawdown(np.array([-0.10, 0.20])) == pytest.approx(-0.10)


def test_equal_paths_use_deterministic_winner_and_keep_incumbent() -> None:
    scores, decision = h.select_from_training(make_panel(), n_boot=80)
    assert decision['raw_winner'] == 'inner36_outer36_reest12'
    assert decision['robust_selected'] == h.INCUMBENT
    assert set(scores['spec_id']) == set(h.expected_specs())
    assert scores['in_one_se'].all()


def test_true_training_bonus_selects_that_path() -> None:
    target = 'inner18_outer24_reest3'
    panel = make_panel(bonuses={target: 0.001})
    _, decision = h.select_from_training(panel, n_boot=80)
    assert decision['raw_winner'] == target
    assert decision['robust_selected'] == target


def test_distance_rule_prefers_closer_candidate() -> None:
    near = {
        'spec_id': 'inner24_outer36_reest6',
        'inner_window': 24,
        'outer_window': 36,
        'reest': 6,
    }
    far = {
        'spec_id': 'inner12_outer12_reest12',
        'inner_window': 12,
        'outer_window': 12,
        'reest': 12,
    }
    assert min([far, near], key=h._distance_from_incumbent) == near


def test_selection_and_bootstrap_are_deterministic() -> None:
    panel = make_panel(bonuses={'inner24_outer36_reest12': 0.0002})
    first_scores, first = h.select_from_training(panel, n_boot=100, seed=123)
    second_scores, second = h.select_from_training(panel, n_boot=100, seed=123)
    pd.testing.assert_frame_equal(first_scores, second_scores)
    assert first == second


def test_circular_bootstrap_uses_contiguous_twelve_month_blocks() -> None:
    indices = h.circular_block_indices(25, n_boot=20, block=12, seed=9)
    assert indices.shape == (20, 25)
    for row in indices:
        assert np.all(np.diff(row[:12]) % 25 == 1)
        assert np.all(np.diff(row[12:24]) % 25 == 1)


@pytest.mark.parametrize(
    'mutation, message',
    [
        ('missing_month', 'month coverage mismatch'),
        ('duplicate_month', 'duplicate spec/month'),
        ('bad_excess', 'excess_total != total_net - rf'),
        ('bad_rf', 'RF differs across paths'),
        ('margin', 'margin violation'),
        ('nonfinite', 'non-finite'),
        ('minus_one', 'at or below -100%'),
        ('bad_parameter', 'inner window mismatch'),
        ('bad_tier', 'analysis tier mismatch'),
    ],
)
def test_panel_mutations_are_rejected(mutation: str, message: str) -> None:
    panel = make_panel()
    first_spec = sorted(h.expected_specs())[0]
    if mutation == 'missing_month':
        index = panel.index[panel['spec_id'] == first_spec][0]
        panel = panel.drop(index)
    elif mutation == 'duplicate_month':
        panel = pd.concat([panel, panel.iloc[[0]]], ignore_index=True)
    elif mutation == 'bad_excess':
        panel.loc[0, 'excess_total'] = float(panel.loc[0, 'excess_total']) + 0.01
    elif mutation == 'bad_rf':
        panel.loc[panel['spec_id'] == first_spec, 'rf'] += 0.0001
        panel.loc[panel['spec_id'] == first_spec, 'excess_total'] = (
            panel.loc[panel['spec_id'] == first_spec, 'total_net']
            - panel.loc[panel['spec_id'] == first_spec, 'rf']
        )
    elif mutation == 'margin':
        panel.loc[0, 'margin_violation'] = True
    elif mutation == 'nonfinite':
        panel.loc[0, 'total_net'] = np.nan
    elif mutation == 'minus_one':
        panel.loc[0, 'total_net'] = -1.0
        panel.loc[0, 'excess_total'] = -1.0 - float(panel.loc[0, 'rf'])
    elif mutation == 'bad_parameter':
        panel.loc[0, 'inner_window'] = 999
    else:
        panel.loc[0, 'analysis_tier'] = 'wrong'
    with pytest.raises(ValueError, match=message):
        h.validate_panel(panel, h.TRAIN_SPLIT, h.expected_specs())


def _csv_ready(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.drop(columns=['month']).copy()


def test_future_perturbation_cannot_change_rows_read_for_training(tmp_path: Path) -> None:
    train = make_panel()
    test = make_panel(split=h.TEST_SPLIT)
    original = pd.concat([_csv_ready(train), _csv_ready(test)], ignore_index=True)
    perturbed = original.copy()
    future = pd.to_datetime(perturbed['realized_month']).dt.to_period('M') >= h.TEST_START
    perturbed.loc[future, 'total_net'] += 9.0
    perturbed.loc[future, 'excess_total'] += 9.0
    path_a = tmp_path / 'a.csv'
    path_b = tmp_path / 'b.csv'
    original.to_csv(path_a, index=False)
    perturbed.to_csv(path_b, index=False)
    left = h.read_month_window(h.TRAIN_START, h.TRAIN_END, source=path_a)
    right = h.read_month_window(h.TRAIN_START, h.TRAIN_END, source=path_b)
    pd.testing.assert_frame_equal(left, right)
    left_scores, left_decision = h.select_from_training(left, n_boot=40)
    right_scores, right_decision = h.select_from_training(right, n_boot=40)
    pd.testing.assert_frame_equal(left_scores, right_scores)
    assert left_decision == right_decision


def test_embargo_month_is_not_read_by_either_split(tmp_path: Path) -> None:
    spec = 'inner36_outer36_reest6'
    train = _csv_ready(make_panel(specs={spec}))
    test = _csv_ready(make_panel(split=h.TEST_SPLIT, specs={spec}))
    embargo = train.iloc[[0]].copy()
    embargo['realized_month'] = '2021-01'
    embargo['total_net'] = 99.0
    embargo['excess_total'] = embargo['total_net'] - embargo['rf']
    source = tmp_path / 'panel.csv'
    pd.concat([train, embargo, test], ignore_index=True).to_csv(source, index=False)
    train_read = h.read_month_window(h.TRAIN_START, h.TRAIN_END, source=source)
    test_read = h.read_month_window(h.TEST_START, h.TEST_END, source=source)
    assert pd.Period('2021-01', freq='M') not in set(train_read['month'])
    assert pd.Period('2021-01', freq='M') not in set(test_read['month'])


def test_real_reader_filters_test_to_two_allowed_specs(tmp_path: Path) -> None:
    challenger = 'inner24_outer24_reest12'
    source = tmp_path / 'all_48_test.csv'
    _csv_ready(make_panel(split=h.TEST_SPLIT)).to_csv(source, index=False)
    filtered = h.read_month_window(
        h.TEST_START,
        h.TEST_END,
        allowed_specs={challenger, h.INCUMBENT},
        source=source,
    )
    assert set(filtered['spec_id']) == {challenger, h.INCUMBENT}
    assert len(filtered) == 2 * len(h.TEST_SPLIT.months)


def test_real_parent_validator_rejects_all_hash_and_audit_mutations(
    tmp_path: Path,
) -> None:
    monthly = tmp_path / 'monthly.csv'
    manifest = tmp_path / 'manifest.json'
    audit = tmp_path / 'audit.json'
    monthly.write_text('frozen-monthly\n', encoding='utf-8')
    manifest.write_text(
        json.dumps(
            {
                'outputs': {
                    'window_layer_monthly.csv': {'sha256': h.sha256_file(monthly)}
                }
            }
        ),
        encoding='utf-8',
    )
    audit.write_text(json.dumps({'status': 'passed'}), encoding='utf-8')
    expected = h.sha256_file(manifest)
    result = h.validate_frozen_parent(manifest, monthly, audit, expected)
    assert result['parent_monthly_sha256'] == h.sha256_file(monthly)

    with pytest.raises(RuntimeError, match='parent manifest hash mismatch'):
        h.validate_frozen_parent(manifest, monthly, audit, '0' * 64)

    monthly.write_text('mutated-monthly\n', encoding='utf-8')
    with pytest.raises(RuntimeError, match='parent monthly hash mismatch'):
        h.validate_frozen_parent(manifest, monthly, audit, expected)

    monthly.write_text('frozen-monthly\n', encoding='utf-8')
    audit.write_text(json.dumps({'status': 'failed'}), encoding='utf-8')
    with pytest.raises(RuntimeError, match='audit is not passed'):
        h.validate_frozen_parent(manifest, monthly, audit, expected)


def build_test_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[dict[str, object], pd.DataFrame]:
    scores, decision = h.select_from_training(make_panel(), n_boot=60)
    parent_hashes = {'frozen': 'parent'}
    code_hashes = {'frozen': 'code'}
    monkeypatch.setattr(h, 'HERE', tmp_path)
    monkeypatch.setattr(h, 'validate_frozen_parent', lambda: parent_hashes)
    monkeypatch.setattr(h, '_code_hashes', lambda: code_hashes)
    payload = h.build_selection_payload(parent_hashes, scores, decision)
    scores.to_csv(tmp_path / 'training_scores.csv', index=False)
    return payload, scores


def test_selection_payload_rejects_id_tamper(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload, _ = build_test_selection(tmp_path, monkeypatch)
    h.verify_selection_payload(payload)
    payload['decision']['raw_winner'] = 'inner12_outer12_reest3'
    with pytest.raises(RuntimeError, match='selection id mismatch'):
        h.verify_selection_payload(payload)


def test_selection_payload_rejects_training_score_tamper(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload, scores = build_test_selection(tmp_path, monkeypatch)
    scores.loc[0, 'sharpe_rf'] += 0.5
    scores.to_csv(tmp_path / 'training_scores.csv', index=False)
    with pytest.raises(RuntimeError, match='training scores hash mismatch'):
        h.verify_selection_payload(payload)


def test_paired_comparison_is_deterministic_and_zero_for_identical_paths() -> None:
    left = make_panel(split=h.TEST_SPLIT, specs={'inner24_outer24_reest12'})
    right = make_panel(split=h.TEST_SPLIT, specs={h.INCUMBENT})
    first = h.paired_test_comparison(left, right, n_boot=100, seed=77)
    second = h.paired_test_comparison(left, right, n_boot=100, seed=77)
    assert first == second
    assert abs(first['delta_sharpe_challenger_minus_incumbent']) < 1e-14
    assert abs(first['delta_sharpe_ci95_low']) < 1e-14
    assert abs(first['delta_sharpe_ci95_high']) < 1e-14


def test_one_se_robust_selection_is_required_for_replacement() -> None:
    challenger = 'inner24_outer24_reest12'
    comparison = {
        'delta_sharpe_challenger_minus_incumbent': 0.5,
        'delta_sharpe_ci95_low': 0.1,
        'challenger_mdd_not_worse': True,
        'challenger_cvar_not_worse': True,
    }
    retained = {'decision': {'robust_selected': h.INCUMBENT}}
    promoted = {'decision': {'robust_selected': challenger}}
    assert not h.historical_supports_replacement(retained, challenger, comparison)
    assert h.historical_supports_replacement(promoted, challenger, comparison)


def test_test_stage_outputs_only_frozen_challenger_and_incumbent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    challenger = 'inner24_outer24_reest12'
    selection = {
        'selection_id': 'frozen-id',
        'decision': {
            'raw_winner': challenger,
            'robust_selected': challenger,
            'one_se_set': [challenger],
        },
    }
    (tmp_path / 'selection.json').write_text(json.dumps(selection), encoding='utf-8')
    panel = make_panel(split=h.TEST_SPLIT, specs={challenger, h.INCUMBENT})
    calls: list[set[str]] = []

    def fake_read(
        start: pd.Period,
        end: pd.Period,
        allowed_specs: set[str] | None = None,
        source: Path = h.PARENT_MONTHLY,
    ) -> pd.DataFrame:
        assert start == h.TEST_START and end == h.TEST_END
        calls.append(set(allowed_specs or set()))
        return panel.copy()

    monkeypatch.setattr(h, 'HERE', tmp_path)
    monkeypatch.setattr(h, 'verify_selection_payload', lambda payload: None)
    monkeypatch.setattr(h, 'verify_selection_reproducible', lambda payload: None)
    monkeypatch.setattr(
        h,
        'verify_git_seal',
        lambda: {
            'selection_commit': 'abc',
            'remote_ref': 'origin/main',
            'remote_commit': 'abc',
        },
    )
    monkeypatch.setattr(h, 'read_month_window', fake_read)
    monkeypatch.setattr(
        h,
        'paired_test_comparison',
        lambda left, right: {
            'delta_sharpe_challenger_minus_incumbent': 0.0,
            'delta_sharpe_ci95_low': -0.1,
            'delta_sharpe_ci95_high': 0.1,
            'bootstrap': {'n': 10, 'block': 12, 'seed': 1},
        },
    )
    h.run_test()
    assert calls == [{challenger, h.INCUMBENT}]
    saved = pd.read_csv(tmp_path / 'test_monthly.csv')
    assert set(saved['spec_id']) == {challenger, h.INCUMBENT}
    assert len(saved) == 2 * len(h.TEST_SPLIT.months)


def test_selection_payload_rejects_code_or_parent_hash_change(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload, _ = build_test_selection(tmp_path, monkeypatch)
    monkeypatch.setattr(h, '_code_hashes', lambda: {'frozen': 'changed'})
    with pytest.raises(RuntimeError, match='protocol, script, or tests changed'):
        h.verify_selection_payload(payload)
    monkeypatch.setattr(h, '_code_hashes', lambda: {'frozen': 'code'})
    monkeypatch.setattr(h, 'validate_frozen_parent', lambda: {'frozen': 'changed'})
    with pytest.raises(RuntimeError, match='parent hashes changed'):
        h.verify_selection_payload(payload)


def test_selection_reproduction_reads_training_window_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    panel = make_panel()
    scores, decision = h.select_from_training(panel, n_boot=40)
    parent_hashes = {'frozen': 'parent'}
    code_hashes = {'frozen': 'code'}
    monkeypatch.setattr(h, 'HERE', tmp_path)
    monkeypatch.setattr(h, 'validate_frozen_parent', lambda: parent_hashes)
    monkeypatch.setattr(h, '_code_hashes', lambda: code_hashes)
    monkeypatch.setattr(
        h,
        'select_from_training',
        lambda frame: (scores.copy(), dict(decision)),
    )
    selection = h.build_selection_payload(parent_hashes, scores, decision)
    calls: list[tuple[pd.Period, pd.Period]] = []

    def fake_read(
        start: pd.Period,
        end: pd.Period,
        allowed_specs: set[str] | None = None,
        source: Path = h.PARENT_MONTHLY,
    ) -> pd.DataFrame:
        calls.append((start, end))
        return panel.copy()

    monkeypatch.setattr(h, 'read_month_window', fake_read)
    h.verify_selection_reproducible(selection)
    assert calls == [(h.TRAIN_START, h.TRAIN_END)]


def test_recomputed_selection_id_cannot_hide_winner_tamper(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    panel = make_panel()
    scores, decision = h.select_from_training(panel)
    parent_hashes = {'frozen': 'parent'}
    code_hashes = {'frozen': 'code'}
    monkeypatch.setattr(h, 'HERE', tmp_path)
    monkeypatch.setattr(h, 'validate_frozen_parent', lambda: parent_hashes)
    monkeypatch.setattr(h, '_code_hashes', lambda: code_hashes)
    monkeypatch.setattr(h, 'read_month_window', lambda start, end: panel.copy())
    honest = h.build_selection_payload(parent_hashes, scores, decision)
    scores.to_csv(tmp_path / 'training_scores.csv', index=False)

    tampered = json.loads(json.dumps(honest))
    tampered['decision']['raw_winner'] = 'inner12_outer12_reest3'
    body = dict(tampered)
    body.pop('selection_id')
    tampered['selection_id'] = h.canonical_hash(body)
    h.verify_selection_payload(tampered)
    with pytest.raises(RuntimeError, match='cannot be reproduced'):
        h.verify_selection_reproducible(tampered)


@pytest.mark.parametrize(
    'dirty, pushed, expected_error',
    [
        (False, True, None),
        (True, True, 'not clean and tracked'),
        (False, False, 'has not been pushed'),
    ],
)
def test_git_seal_requires_clean_tracked_files_and_pushed_head(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dirty: bool,
    pushed: bool,
    expected_error: str | None,
) -> None:
    monkeypatch.setattr(h, 'REPO_ROOT', tmp_path)

    def fake_git(args: list[str], check: bool = True) -> SimpleNamespace:
        if args == ['rev-parse', '--show-toplevel']:
            return SimpleNamespace(stdout=str(tmp_path), returncode=0)
        if args[:2] == ['ls-files', '--error-unmatch']:
            return SimpleNamespace(stdout='', returncode=0)
        if args[:2] == ['status', '--porcelain']:
            text = ' M sealed-file\n' if dirty else ''
            return SimpleNamespace(stdout=text, returncode=0)
        if args == ['rev-parse', 'HEAD']:
            return SimpleNamespace(stdout='head123\n', returncode=0)
        if args == ['rev-parse', 'origin/main']:
            return SimpleNamespace(stdout='remote456\n', returncode=0)
        if args[:2] == ['merge-base', '--is-ancestor']:
            return SimpleNamespace(stdout='', returncode=0 if pushed else 1)
        raise AssertionError(args)

    monkeypatch.setattr(h, '_git_run', fake_git)
    if expected_error is None:
        result = h.verify_git_seal()
        assert result['selection_commit'] == 'head123'
    else:
        with pytest.raises(RuntimeError, match=expected_error):
            h.verify_git_seal()


def test_source_has_no_crsp_loader_dependency() -> None:
    source = Path(h.__file__).read_text(encoding='utf-8').lower()
    assert 'import data_loader' not in source
    assert 'crsp_clean_daily' not in source
    assert 'compustat' not in source
