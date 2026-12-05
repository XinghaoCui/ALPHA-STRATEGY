'''Independent structural tests for the window-layer dependency registry.'''
from pathlib import Path, PurePosixPath
import unittest

import window_layer_registry as registry


EXPECTED_PYTHON_DEPENDENCIES = {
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
}

EXPECTED_DATA_INPUTS = {
    'Data/crsp_clean_daily.parquet',
    'Data/ff_factors_daily.parquet',
    'Data/Compustat/clean/comp_funda.parquet',
    'Data/Compustat/link.parquet',
    'Data/Compustat/raw/crsp_secinfo.parquet',
    'results/ipca_full_ols_holdings_20100101.csv',
    'results/fiveleg_improvement_20261201/p03_config_pb.json',
    'results/fiveleg_improvement_20261201/p03_pb/p03_ledger_monthly.csv',
    'results/core_window_20261203/core_window_outer_weights.csv',
}

EXPECTED_BOOK_EXECUTION_CLOCKS = {
    'common_small': 'next_open',
    'common_wq40Q': 'next_close',
    'common_neissQ': 'next_close',
    'common_ipca': 'next_close',
    'core_36': 'next_close', 'core_24': 'next_close',
    'core_18': 'next_close', 'core_12': 'next_close',
    'raw_core_36': 'next_close', 'raw_core_24': 'next_close',
    'raw_core_18': 'next_close', 'raw_core_12': 'next_close',
}


class RegistryTests(unittest.TestCase):
    def test_exact_python_dependency_closure(self):
        self.assertEqual(len(registry.PYTHON_DEPENDENCIES), 35)
        self.assertEqual(set(registry.PYTHON_DEPENDENCIES),
                         EXPECTED_PYTHON_DEPENDENCIES)

    def test_exact_noncode_inputs_and_registry_layers(self):
        protocol = {'results/window_layer_20261204/PRE_REGISTRATION.md'}
        attestations = {
            'results/window_layer_20261204/code_review.md',
            'results/window_layer_20261204/code_review.json',
        }
        self.assertEqual(set(registry.PROTOCOL_INPUTS), protocol)
        self.assertEqual(set(registry.DATA_INPUTS), EXPECTED_DATA_INPUTS)
        self.assertEqual(set(registry.REVIEW_ATTESTATIONS), attestations)
        self.assertEqual(set(registry.REVIEW_GATE_INPUTS),
                         EXPECTED_PYTHON_DEPENDENCIES | protocol)
        self.assertEqual(len(registry.REVIEW_GATE_INPUTS), 36)
        self.assertEqual(set(registry.MANIFEST_INPUTS),
                         EXPECTED_PYTHON_DEPENDENCIES | protocol
                         | EXPECTED_DATA_INPUTS | attestations)
        self.assertEqual(registry.SAVED_AUDIT_INPUTS,
                         registry.MANIFEST_INPUTS)
        self.assertEqual(len(registry.MANIFEST_INPUTS), 47)

    def test_paths_are_unique_canonical_and_repository_relative(self):
        self.assertEqual(len(registry.MANIFEST_INPUTS),
                         len(set(registry.MANIFEST_INPUTS)))
        for relative_path in registry.MANIFEST_INPUTS:
            path = PurePosixPath(relative_path)
            self.assertFalse(path.is_absolute())
            self.assertNotIn('..', path.parts)
            self.assertEqual(path.as_posix(), relative_path)

    def test_role_registry_is_exact(self):
        self.assertEqual(set(registry.INPUT_ROLES),
                         set(registry.MANIFEST_INPUTS))
        groups = (
            (registry.PYTHON_DEPENDENCIES, 'python_source'),
            (registry.PROTOCOL_INPUTS, 'protocol'),
            (registry.DATA_INPUTS, 'data'),
            (registry.REVIEW_ATTESTATIONS, 'review_attestation'),
        )
        for paths, role in groups:
            for path in paths:
                self.assertEqual(registry.INPUT_ROLES[path], role)

    def test_resolution_preserves_relative_identity(self):
        root = Path('X:/independent/repository')
        selected = registry.resolve_inputs(registry.DATA_INPUTS, root=root)
        self.assertEqual(set(selected), EXPECTED_DATA_INPUTS)
        for relative_path, absolute_path in selected.items():
            expected = root.joinpath(*PurePosixPath(relative_path).parts)
            self.assertEqual(absolute_path, expected)
        with self.assertRaises(KeyError):
            registry.resolve_input('Data/not_registered.parquet', root=root)

    def test_exact_execution_clock_mapping(self):
        self.assertEqual(len(registry.BOOK_EXECUTION_CLOCKS), 12)
        self.assertEqual(dict(registry.BOOK_EXECUTION_CLOCKS),
                         EXPECTED_BOOK_EXECUTION_CLOCKS)
        for book_id, clock in EXPECTED_BOOK_EXECUTION_CLOCKS.items():
            self.assertEqual(registry.execution_clock_for(book_id), clock)
        with self.assertRaises(KeyError):
            registry.execution_clock_for('common_wq40M')


if __name__ == '__main__':
    unittest.main()
