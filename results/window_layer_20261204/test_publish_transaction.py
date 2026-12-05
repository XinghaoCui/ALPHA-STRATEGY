import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import publish_transaction as tx


class TestLosslessPublishTransaction(unittest.TestCase):
    NAMES = ('a.txt', 'b.txt')

    def write_set(self, directory: Path, prefix: str) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        for name in self.NAMES:
            (directory / name).write_text(f'{prefix}-{name}', encoding='utf-8')

    def assert_set(self, directory: Path, prefix: str) -> None:
        for name in self.NAMES:
            self.assertEqual(
                (directory / name).read_text(encoding='utf-8'),
                f'{prefix}-{name}',
            )

    def assert_old_and_new_hashes_exist(self, root: Path) -> None:
        actual = {
            tx.sha256(path)
            for path in root.rglob('*')
            if path.is_file()
        }
        for name in self.NAMES:
            for prefix in ('old', 'new'):
                expected = hashlib.sha256(
                    f'{prefix}-{name}'.encode('utf-8')
                ).hexdigest()
                self.assertIn(expected, actual, f'missing {prefix} SHA for {name}')

    def test_normal_success_commits_new_set(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source = root / 'source'
            outdir = root / 'out'
            self.write_set(source, 'new')
            self.write_set(outdir, 'old')

            result = tx.publish_files(source, outdir, self.NAMES)

            self.assertEqual(result['status'], 'committed')
            self.assert_set(outdir, 'new')
            self.assert_set(source, 'new')
            self.assertEqual(list(root.glob('.publish_txn_*')), [])

    def test_normal_rollback_restores_old_and_keeps_caller_staging(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source = root / 'source'
            outdir = root / 'out'
            self.write_set(source, 'new')
            self.write_set(outdir, 'old')
            real_copy = tx._copy_without_clobber

            def fail_second_promotion(src, dst):
                src, dst = Path(src), Path(dst)
                if src.parent.name == 'incoming' and dst == outdir / 'b.txt':
                    raise OSError('injected second-promotion failure')
                return real_copy(src, dst)

            with patch.object(
                tx, '_copy_without_clobber', side_effect=fail_second_promotion
            ):
                with self.assertRaisesRegex(OSError, 'second-promotion'):
                    tx.publish_files(source, outdir, self.NAMES)

            self.assert_set(outdir, 'old')
            self.assert_set(source, 'new')
            self.assertEqual(list(root.glob('.publish_txn_*')), [])

    def test_completed_promotion_that_raises_is_reconciled(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source = root / 'source'
            outdir = root / 'out'
            self.write_set(source, 'new')
            self.write_set(outdir, 'old')
            real_copy = tx._copy_without_clobber

            def copy_then_raise(src, dst):
                src, dst = Path(src), Path(dst)
                result = real_copy(src, dst)
                if src.parent.name == 'incoming' and dst == outdir / 'a.txt':
                    raise OSError('injected post-promotion failure')
                return result

            with patch.object(tx, '_copy_without_clobber', side_effect=copy_then_raise):
                with self.assertRaisesRegex(OSError, 'post-promotion'):
                    tx.publish_files(source, outdir, self.NAMES)

            self.assert_set(outdir, 'old')
            self.assert_set(source, 'new')
            self.assertEqual(list(root.glob('.publish_txn_*')), [])

    def test_rescue_and_restore_double_fault_requires_recovery(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source = root / 'source'
            outdir = root / 'out'
            self.write_set(source, 'new')
            self.write_set(outdir, 'old')
            real_copy = tx._copy_without_clobber

            def fail_primary_rescue_and_restore(src, dst):
                src, dst = Path(src), Path(dst)
                if src.parent.name == 'incoming' and dst == outdir / 'b.txt':
                    raise OSError('injected primary failure')
                if dst.parent.name == 'rescue' and dst.name.startswith('a.txt.'):
                    raise OSError('injected rescue failure')
                if src.parent.name == 'backup' and dst == outdir / 'b.txt':
                    raise OSError('injected restore failure')
                return real_copy(src, dst)

            with patch.object(
                tx,
                '_copy_without_clobber',
                side_effect=fail_primary_rescue_and_restore,
            ):
                with self.assertRaises(tx.PublishRecoveryError) as raised:
                    tx.publish_files(source, outdir, self.NAMES)

            transaction_dir = raised.exception.transaction_dir
            state = json.loads(
                (transaction_dir / 'state.json').read_text(encoding='utf-8')
            )
            self.assertEqual(state['state'], 'RECOVERY_REQUIRED')
            self.assertEqual(
                (outdir / 'a.txt').read_text(encoding='utf-8'), 'new-a.txt'
            )
            self.assertFalse((outdir / 'b.txt').exists())
            self.assertEqual(
                (transaction_dir / 'backup' / 'a.txt').read_text(encoding='utf-8'),
                'old-a.txt',
            )
            self.assertEqual(
                (transaction_dir / 'backup' / 'b.txt').read_text(encoding='utf-8'),
                'old-b.txt',
            )
            self.assert_old_and_new_hashes_exist(root)

    def test_restore_failure_keeps_rescued_new_and_backup_old(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source = root / 'source'
            outdir = root / 'out'
            self.write_set(source, 'new')
            self.write_set(outdir, 'old')
            real_copy = tx._copy_without_clobber

            def fail_primary_and_restore(src, dst):
                src, dst = Path(src), Path(dst)
                if src.parent.name == 'incoming' and dst == outdir / 'b.txt':
                    raise OSError('injected primary failure')
                if src.parent.name == 'backup' and dst == outdir / 'a.txt':
                    raise OSError('injected restore failure')
                return real_copy(src, dst)

            with patch.object(
                tx, '_copy_without_clobber', side_effect=fail_primary_and_restore
            ):
                with self.assertRaises(tx.PublishRecoveryError) as raised:
                    tx.publish_files(source, outdir, self.NAMES)

            transaction_dir = raised.exception.transaction_dir
            rescued = list((transaction_dir / 'rescue').glob('a.txt.*'))
            self.assertEqual(len(rescued), 1)
            self.assertEqual(rescued[0].read_text(encoding='utf-8'), 'new-a.txt')
            self.assertEqual(
                (transaction_dir / 'backup' / 'a.txt').read_text(encoding='utf-8'),
                'old-a.txt',
            )
            self.assertFalse((outdir / 'a.txt').exists())
            self.assert_old_and_new_hashes_exist(root)

    def test_text_pair_rollback_preserves_new_attestation_stage(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            outdir = root / 'out'
            outdir.mkdir()
            payloads = {
                'saved_output_audit.json': 'new-json',
                'saved_output_audit.md': 'new-markdown',
            }
            for name in payloads:
                (outdir / name).write_text(f'old-{name}', encoding='utf-8')
            real_copy = tx._copy_without_clobber

            def fail_second_attestation(src, dst):
                src, dst = Path(src), Path(dst)
                if (src.parent.name == 'incoming'
                        and dst == outdir / 'saved_output_audit.md'):
                    raise OSError('injected attestation promotion failure')
                return real_copy(src, dst)

            with patch.object(
                tx, '_copy_without_clobber', side_effect=fail_second_attestation
            ):
                with self.assertRaisesRegex(OSError, 'attestation promotion'):
                    tx.publish_text_files(outdir, payloads)

            for name in payloads:
                self.assertEqual(
                    (outdir / name).read_text(encoding='utf-8'), f'old-{name}'
                )
            stages = list(root.glob('.attestation_stage_*'))
            self.assertEqual(len(stages), 1)
            for name, text in payloads.items():
                self.assertEqual(
                    (stages[0] / name).read_text(encoding='utf-8'), text
                )

    def test_commit_marker_completed_then_raised_stays_committed(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source = root / 'source'
            outdir = root / 'out'
            self.write_set(source, 'new')
            self.write_set(outdir, 'old')
            real_write_state = tx._write_state

            def write_then_raise(transaction_dir, state, details=None):
                result = real_write_state(transaction_dir, state, details)
                if state == 'COMMIT_DURABLE':
                    raise OSError('injected post-commit-marker failure')
                return result

            with patch.object(tx, '_write_state', side_effect=write_then_raise):
                result = tx.publish_files(source, outdir, self.NAMES)

            self.assertEqual(result['status'], 'committed')
            self.assertIn('post-commit-marker', result['commit_warning'])
            self.assert_set(outdir, 'new')
            self.assertEqual(list(root.glob('.publish_txn_*')), [])

    def test_commit_cleanup_failure_never_rolls_back(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source = root / 'source'
            outdir = root / 'out'
            self.write_set(source, 'new')
            self.write_set(outdir, 'old')
            real_rmtree = tx.shutil.rmtree

            def fail_transaction_cleanup(path, *args, **kwargs):
                if Path(path).name.startswith('.publish_txn_'):
                    raise OSError('injected committed-cleanup failure')
                return real_rmtree(path, *args, **kwargs)

            with patch.object(
                tx.shutil, 'rmtree', side_effect=fail_transaction_cleanup
            ):
                result = tx.publish_files(source, outdir, self.NAMES)

            self.assertEqual(result['status'], 'committed_cleanup_pending')
            self.assert_set(outdir, 'new')
            transaction_dir = Path(result['transaction_dir'])
            state = json.loads(
                (transaction_dir / 'state.json').read_text(encoding='utf-8')
            )
            self.assertEqual(state['state'], 'COMMITTED_CLEANUP_PENDING')
            self.assert_set(transaction_dir / 'backup', 'old')


if __name__ == '__main__':
    unittest.main(verbosity=2)
