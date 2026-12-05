'''Crash-conscious same-volume publication with lossless double-fault handling.'''
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile


class PublishRecoveryError(RuntimeError):
    '''Publication failed and preserved a transaction directory for recovery.'''

    def __init__(self, message: str, transaction_dir: Path):
        super().__init__(message)
        self.transaction_dir = Path(transaction_dir)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _write_state(transaction_dir: Path, state: str, details=None) -> None:
    payload = {'state': state, 'details': details or []}
    temporary = transaction_dir / '.state.tmp'
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(temporary, transaction_dir / 'state.json')


def _sha_if_file(path: Path) -> str | None:
    path = Path(path)
    return sha256(path) if path.is_file() else None


def _copy_without_clobber(source: Path, target: Path) -> None:
    '''Create a verified duplicate without replacing an existing destination.'''
    source = Path(source)
    target = Path(target)
    if not source.is_file():
        raise FileNotFoundError(f'publication source is not a file: {source}')
    if target.exists():
        raise FileExistsError(f'publication target already exists: {target}')
    target.parent.mkdir(parents=True, exist_ok=True)
    created = False
    try:
        with source.open('rb') as src, target.open('xb') as dst:
            created = True
            shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)
            dst.flush()
            os.fsync(dst.fileno())
    except BaseException:
        if created and target.exists():
            try:
                target.unlink()
            except BaseException:
                pass
        raise
    source_sha = sha256(source)
    target_sha = sha256(target)
    if source_sha != target_sha:
        raise RuntimeError(
            f'publication copy hash mismatch: {source} ({source_sha}) '
            f'-> {target} ({target_sha})'
        )


def _copy_reconciled(source: Path, target: Path, expected_sha: str) -> None:
    '''Copy for rollback, accepting a copy that completed before raising.'''
    source = Path(source)
    target = Path(target)
    if target.exists():
        if target.is_file() and sha256(target) == expected_sha:
            return
        raise FileExistsError(f'rollback target already exists: {target}')
    try:
        _copy_without_clobber(source, target)
    except BaseException:
        if (source.is_file() and sha256(source) == expected_sha
                and target.is_file() and sha256(target) == expected_sha):
            return
        raise
    if sha256(target) != expected_sha:
        raise RuntimeError(f'rollback copy hash mismatch: {source} -> {target}')


def _unlink_reconciled(path: Path) -> None:
    '''Unlink for rollback, accepting an unlink that completed before raising.'''
    path = Path(path)
    if not path.exists():
        return
    try:
        path.unlink()
    except BaseException:
        if not path.exists():
            return
        raise


def _read_state(transaction_dir: Path) -> dict:
    return json.loads(
        (Path(transaction_dir) / 'state.json').read_text(encoding='utf-8')
    )


def _snapshot_inputs(source_dir: Path, incoming_dir: Path, names) -> dict:
    records = {}
    for name in names:
        source = source_dir / name
        if not source.is_file():
            raise FileNotFoundError(f'missing staged publication file: {source}')
        snapshot = incoming_dir / name
        _copy_without_clobber(source, snapshot)
        records[name] = {'new_sha256': sha256(snapshot)}
    return records


def _commit_matches(plan: dict) -> bool:
    outdir = Path(plan['outdir'])
    for name in plan['names']:
        if _sha_if_file(outdir / name) != plan['records'][name]['new_sha256']:
            return False
    return all(not (outdir / name).exists() for name in plan['remove_names'])


def _old_targets_restored(plan: dict) -> bool:
    outdir = Path(plan['outdir'])
    for name in (*plan['names'], *plan['remove_names']):
        record = plan['records'][name]
        target = outdir / name
        if record['old_existed']:
            if _sha_if_file(target) != record['old_sha256']:
                return False
        elif target.exists():
            return False
    return True


def _describe_file(path: Path) -> dict:
    path = Path(path)
    try:
        return {
            'path': str(path),
            'exists': path.exists(),
            'sha256': _sha_if_file(path),
        }
    except BaseException as exc:
        return {
            'path': str(path),
            'exists': None,
            'sha256': None,
            'error': f'{type(exc).__name__}: {exc}',
        }


def _inventory(plan: dict, transaction_dir: Path) -> list[dict]:
    outdir = Path(plan['outdir'])
    transaction_dir = Path(transaction_dir)
    rescue_dir = transaction_dir / 'rescue'
    rows = []
    for name in (*plan['names'], *plan['remove_names']):
        record = plan['records'][name]
        target = outdir / name
        incoming = transaction_dir / 'incoming' / name
        backup = transaction_dir / 'backup' / name
        rows.append({
            'name': name,
            'old_sha256': record['old_sha256'],
            'new_sha256': record['new_sha256'],
            'target': _describe_file(target),
            'incoming': _describe_file(incoming),
            'backup': _describe_file(backup),
            'rescue': [
                _describe_file(path)
                for path in sorted(rescue_dir.glob(f'{name}.*'))
                if path.is_file()
            ],
        })
    return rows


def _rollback_transaction(plan: dict, transaction_dir: Path) -> None:
    '''Restore old targets without overwriting any occupied path.'''
    transaction_dir = Path(transaction_dir)
    outdir = Path(plan['outdir'])
    backup_dir = transaction_dir / 'backup'
    rescue_dir = transaction_dir / 'rescue'
    errors = []
    try:
        _write_state(transaction_dir, 'ROLLING_BACK')
    except BaseException as exc:
        errors.append(f'state ROLLING_BACK: {type(exc).__name__}: {exc}')

    for name in (*plan['names'], *plan['remove_names']):
        record = plan['records'][name]
        old_sha = record['old_sha256']
        target = outdir / name
        backup = backup_dir / name
        try:
            if target.exists():
                if not target.is_file():
                    raise RuntimeError(f'rollback target is not a file: {target}')
                current_sha = sha256(target)
                if not (record['old_existed'] and current_sha == old_sha):
                    rescue = rescue_dir / f'{name}.{current_sha}'
                    _copy_reconciled(target, rescue, current_sha)
                    _unlink_reconciled(target)
                    if target.exists():
                        raise RuntimeError(f'rollback could not clear target: {target}')

            if record['old_existed']:
                if _sha_if_file(backup) != old_sha:
                    raise RuntimeError(f'valid old backup is unavailable: {backup}')
                if not target.exists():
                    _copy_reconciled(backup, target, old_sha)
                if _sha_if_file(target) != old_sha:
                    raise RuntimeError(f'old target was not restored: {target}')
            elif target.exists():
                raise RuntimeError(f'new target remains after rollback: {target}')
        except BaseException as exc:
            errors.append(f'{name}: {type(exc).__name__}: {exc}')

    try:
        restored = _old_targets_restored(plan)
    except BaseException as exc:
        restored = False
        errors.append(f'restore verification: {type(exc).__name__}: {exc}')
    if errors or not restored:
        if not restored:
            errors.append('old target set not fully restored')
        try:
            inventory = _inventory(plan, transaction_dir)
        except BaseException as exc:
            inventory = [{
                'inventory_error': f'{type(exc).__name__}: {exc}',
                'transaction_dir': str(transaction_dir),
            }]
        details = {'errors': errors, 'inventory': inventory}
        try:
            _write_state(transaction_dir, 'RECOVERY_REQUIRED', [details])
        except BaseException as state_exc:
            errors.append(
                f'state RECOVERY_REQUIRED: {type(state_exc).__name__}: {state_exc}'
            )
        raise PublishRecoveryError(
            f'publication rollback requires recovery at {transaction_dir}: '
            + '; '.join(errors),
            transaction_dir,
        )

    try:
        _write_state(transaction_dir, 'ROLLED_BACK')
    except BaseException as exc:
        raise PublishRecoveryError(
            f'rollback restored all targets but could not persist state at '
            f'{transaction_dir}: {type(exc).__name__}: {exc}',
            transaction_dir,
        ) from exc


def publish_files(source_dir: Path, outdir: Path, names, remove_names=()) -> dict:
    '''Publish files while preserving old and new copies under every failure path.'''
    source_dir = Path(source_dir)
    outdir = Path(outdir)
    names = tuple(str(name) for name in names)
    remove_names = tuple(str(name) for name in remove_names)
    all_names = names + remove_names
    if (not names or len(set(all_names)) != len(all_names)
            or any(Path(name).name != name for name in all_names)):
        raise ValueError('publication names must be unique plain filenames')
    outdir.mkdir(parents=True, exist_ok=True)
    transaction_dir = Path(tempfile.mkdtemp(prefix='.publish_txn_', dir=outdir.parent))
    incoming_dir = transaction_dir / 'incoming'
    backup_dir = transaction_dir / 'backup'
    rescue_dir = transaction_dir / 'rescue'
    incoming_dir.mkdir()
    backup_dir.mkdir()
    rescue_dir.mkdir()
    try:
        records = _snapshot_inputs(source_dir, incoming_dir, names)
        for name in remove_names:
            records[name] = {'new_sha256': None}
        for name in all_names:
            target = outdir / name
            if target.exists() and not target.is_file():
                raise RuntimeError(f'publication target is not a file: {target}')
            records[name]['old_existed'] = target.is_file()
            records[name]['old_sha256'] = _sha_if_file(target)
        plan = {
            'version': 1,
            'source_dir': str(source_dir),
            'outdir': str(outdir),
            'names': list(names),
            'remove_names': list(remove_names),
            'records': records,
        }
        (transaction_dir / 'plan.json').write_text(
            json.dumps(plan, ensure_ascii=False, indent=2), encoding='utf-8'
        )
        _write_state(transaction_dir, 'PREPARED')
    except BaseException:
        shutil.rmtree(transaction_dir, ignore_errors=True)
        raise

    committed = False
    commit_warning = None
    try:
        _write_state(transaction_dir, 'BACKING_UP')
        for name in all_names:
            record = records[name]
            target = outdir / name
            backup = backup_dir / name
            if record['old_existed']:
                if _sha_if_file(target) != record['old_sha256']:
                    raise RuntimeError(f'old target changed before backup: {target}')
                _copy_without_clobber(target, backup)
                if _sha_if_file(backup) != record['old_sha256']:
                    raise RuntimeError(f'old backup hash mismatch: {backup}')
                target.unlink()
            elif target.exists():
                raise RuntimeError(f'new target appeared during publication: {target}')

        _write_state(transaction_dir, 'PROMOTING')
        for name in names:
            target = outdir / name
            if target.exists():
                raise FileExistsError(f'promotion target unexpectedly exists: {target}')
            _copy_without_clobber(incoming_dir / name, target)
            if _sha_if_file(target) != records[name]['new_sha256']:
                raise RuntimeError(f'promoted hash mismatch: {target}')

        if not _commit_matches(plan):
            raise RuntimeError('commit verification failed')
        try:
            _write_state(transaction_dir, 'COMMIT_DURABLE')
        except BaseException as exc:
            state_path = transaction_dir / 'state.json'
            state = _read_state(transaction_dir) if state_path.is_file() else {}
            if state.get('state') != 'COMMIT_DURABLE' or not _commit_matches(plan):
                raise
            commit_warning = f'{type(exc).__name__}: {exc}'
        committed = True
    except BaseException as original:
        try:
            _rollback_transaction(plan, transaction_dir)
        except PublishRecoveryError as recovery:
            raise recovery from original
        cleanup_error = None
        try:
            shutil.rmtree(transaction_dir)
        except BaseException as exc:
            cleanup_error = f'{type(exc).__name__}: {exc}'
        if cleanup_error and hasattr(original, 'add_note'):
            original.add_note(
                f'rollback completed; cleanup remains at {transaction_dir}: '
                f'{cleanup_error}'
            )
        raise

    if not committed:
        raise AssertionError('unreachable publication state')

    cleanup_error = None
    try:
        shutil.rmtree(transaction_dir)
    except BaseException as exc:
        cleanup_error = f'{type(exc).__name__}: {exc}'
        try:
            if transaction_dir.exists():
                _write_state(
                    transaction_dir, 'COMMITTED_CLEANUP_PENDING', [cleanup_error]
                )
        except BaseException:
            pass
    return {
        'status': 'committed' if cleanup_error is None else 'committed_cleanup_pending',
        'transaction_dir': None if cleanup_error is None else str(transaction_dir),
        'cleanup_error': cleanup_error,
        'commit_warning': commit_warning,
    }


def recover_transaction(transaction_dir: Path, cleanup: bool = False) -> dict:
    '''Idempotently finish rollback, or clean up a verified durable commit.'''
    transaction_dir = Path(transaction_dir)
    plan = json.loads(
        (transaction_dir / 'plan.json').read_text(encoding='utf-8')
    )
    state = _read_state(transaction_dir).get('state')
    if state in {'COMMIT_DURABLE', 'COMMITTED_CLEANUP_PENDING'}:
        if not _commit_matches(plan):
            raise PublishRecoveryError(
                f'durable commit target set is inconsistent at {transaction_dir}',
                transaction_dir,
            )
        status = 'committed_cleanup_pending'
    else:
        _rollback_transaction(plan, transaction_dir)
        status = 'rolled_back'

    if cleanup:
        try:
            shutil.rmtree(transaction_dir)
        except BaseException as exc:
            return {
                'status': f'{status}_cleanup_pending',
                'transaction_dir': str(transaction_dir),
                'cleanup_error': f'{type(exc).__name__}: {exc}',
            }
        return {'status': status, 'transaction_dir': None, 'cleanup_error': None}
    return {
        'status': status,
        'transaction_dir': str(transaction_dir),
        'cleanup_error': None,
    }


def publish_text_files(outdir: Path, payloads: dict[str, str]) -> dict:
    '''Write text payloads through the same lossless publication transaction.'''
    outdir = Path(outdir)
    outdir.parent.mkdir(parents=True, exist_ok=True)
    source_dir = Path(tempfile.mkdtemp(prefix='.attestation_stage_', dir=outdir.parent))
    failed = False
    try:
        for name, text in payloads.items():
            (source_dir / name).write_text(text, encoding='utf-8')
        return publish_files(source_dir, outdir, payloads.keys())
    except BaseException as exc:
        failed = True
        if hasattr(exc, 'add_note'):
            exc.add_note(f'new text payloads preserved at {source_dir}')
        raise
    finally:
        # Text payloads have no caller-owned staging directory, so retain this
        # copy after every failure, including a successful ordinary rollback.
        if not failed:
            shutil.rmtree(source_dir, ignore_errors=True)
