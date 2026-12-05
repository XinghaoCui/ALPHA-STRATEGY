"""Validated, process-safe cache for repeated CRSP slice reads.

The cache is deliberately separate from :mod:`data_loader`, so completed
experiments keep their frozen inputs. Future research may opt in by replacing
``load_crsp(...)`` with ``load_crsp_cached(...)``.

Cache modes:
``metadata`` trusts stable file metadata and Parquet metadata; ``session``
hashes the source once per process for each metadata identity; ``strict``
hashes a hit once and a miss three times: initial identity, guarded pre-scan,
and guarded post-scan validation.
"""
from __future__ import annotations

import errno
import hashlib
import json
import math
import os
import sys
import tempfile
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO, Iterator, Sequence

import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from data_loader import CRSP_PATH, _filter, _to_pandas


CACHE_VERSION = "crsp-slices-v3"
_SESSION_SOURCE_HASHES: dict[tuple, str] = {}


class SourceChangedError(RuntimeError):
    """Raised when the CRSP source changes while a cache is being built."""


def _sha256_stream(handle: BinaryIO) -> str:
    digest = hashlib.sha256()
    for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return _sha256_stream(handle)


def _stat_identity(stat: os.stat_result) -> tuple:
    return (
        stat.st_size,
        stat.st_mtime_ns,
        stat.st_ctime_ns,
        getattr(stat, "st_dev", 0),
        getattr(stat, "st_ino", 0),
    )


def _schema_sha256(schema) -> str:
    return hashlib.sha256(schema.serialize().to_pybytes()).hexdigest()


def _source_metadata(path: Path) -> dict:
    before = path.stat()
    parquet = pq.ParquetFile(path)
    metadata = parquet.metadata
    schema = parquet.schema_arrow

    date_min = None
    date_max = None
    date_stats_complete = False
    if "date" in metadata.schema.names and metadata.num_row_groups:
        date_index = metadata.schema.names.index("date")
        minima = []
        maxima = []
        for index in range(metadata.num_row_groups):
            statistics = metadata.row_group(index).column(date_index).statistics
            if statistics is None or not statistics.has_min_max:
                break
            minima.append(statistics.min)
            maxima.append(statistics.max)
        else:
            date_stats_complete = True
            date_min = pd.Timestamp(min(minima)).isoformat()
            date_max = pd.Timestamp(max(maxima)).isoformat()

    after = path.stat()
    if _stat_identity(before) != _stat_identity(after):
        raise SourceChangedError(f"source changed while reading metadata: {path}")
    return {
        "path": str(path.resolve()),
        "size": after.st_size,
        "mtime_ns": after.st_mtime_ns,
        "ctime_ns": after.st_ctime_ns,
        "device": getattr(after, "st_dev", 0),
        "inode": getattr(after, "st_ino", 0),
        "rows": metadata.num_rows,
        "row_groups": metadata.num_row_groups,
        "schema": str(schema),
        "schema_sha256": _schema_sha256(schema),
        "date_stats_complete": date_stats_complete,
        "date_min": date_min,
        "date_max": date_max,
    }


def _metadata_key(metadata: dict) -> tuple:
    return tuple(
        (key, json.dumps(value, sort_keys=True))
        for key, value in sorted(metadata.items())
    )


def _source_fingerprint(path: Path, mode: str) -> dict:
    if mode not in {"strict", "session", "metadata"}:
        raise ValueError("cache_mode must be 'strict', 'session', or 'metadata'")
    metadata = _source_metadata(path)
    if mode == "metadata":
        payload = json.dumps(metadata, ensure_ascii=False, sort_keys=True).encode()
        source_hash = "metadata:" + hashlib.sha256(payload).hexdigest()
    elif mode == "session":
        key = _metadata_key(metadata)
        source_hash = _SESSION_SOURCE_HASHES.get(key)
        if source_hash is None:
            source_hash = _sha256(path)
            if _source_metadata(path) != metadata:
                raise SourceChangedError(f"source changed while hashing: {path}")
            _SESSION_SOURCE_HASHES[key] = source_hash
    else:
        source_hash = _sha256(path)
        if _source_metadata(path) != metadata:
            raise SourceChangedError(f"source changed while hashing: {path}")
    return {**metadata, "sha256": source_hash, "mode": mode}


def _fingerprint_metadata(fingerprint: dict) -> dict:
    return {
        key: value
        for key, value in fingerprint.items()
        if key not in {"sha256", "mode"}
    }


def _validate_timeout(lock_timeout: float) -> float:
    timeout = float(lock_timeout)
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("lock_timeout must be finite and greater than zero")
    return timeout


@contextmanager
def _exclusive_file_lock(lock_path: Path, lock_timeout: float) -> Iterator[None]:
    """Acquire a cross-process OS lock released automatically on process exit."""
    timeout = _validate_timeout(lock_timeout)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    handle = lock_path.open("a+b", buffering=0)
    if handle.seek(0, os.SEEK_END) == 0:
        handle.write(b"\0")
        handle.flush()
    deadline = time.monotonic() + timeout
    acquired = False
    try:
        if os.name == "nt":
            import msvcrt

            while not acquired:
                handle.seek(0)
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    acquired = True
                except OSError as exc:
                    if exc.errno not in {
                        errno.EACCES,
                        errno.EAGAIN,
                        errno.EDEADLK,
                    }:
                        raise
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            f"timed out waiting for cache writer: {lock_path}"
                        )
                    time.sleep(0.05)
        else:
            import fcntl

            while not acquired:
                try:
                    fcntl.flock(
                        handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB
                    )
                    acquired = True
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            f"timed out waiting for cache writer: {lock_path}"
                        )
                    time.sleep(0.05)
        yield
    finally:
        if acquired:
            try:
                if os.name == "nt":
                    import msvcrt

                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except OSError:
                # Closing the handle still releases the OS-backed lock. Never
                # mask the original cache/build exception with cleanup noise.
                pass
        handle.close()


@contextmanager
def _stable_source_guard(
    source: Path, lock_timeout: float
) -> Iterator[None]:
    """Keep the source readable but deny concurrent writes/replacement.

    Windows share-mode checks are symmetric: this open also fails if a writer
    already holds the source. Thus every path-based Arrow read inside the
    context observes one immutable file version and cannot suffer A->B->A ABA.
    The POSIX branch takes a shared advisory lock; source publishers on POSIX
    must take an exclusive advisory lock before replacing or writing the file.
    """
    timeout = _validate_timeout(lock_timeout)
    deadline = time.monotonic() + timeout
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        create_file = kernel32.CreateFileW
        create_file.argtypes = (
            wintypes.LPCWSTR,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.LPVOID,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.HANDLE,
        )
        create_file.restype = wintypes.HANDLE
        close_handle = kernel32.CloseHandle
        close_handle.argtypes = (wintypes.HANDLE,)
        close_handle.restype = wintypes.BOOL
        generic_read = 0x80000000
        file_share_read = 0x00000001
        open_existing = 3
        file_attribute_normal = 0x00000080
        file_flag_sequential_scan = 0x08000000
        invalid_handle = wintypes.HANDLE(-1).value
        while True:
            handle = create_file(
                str(source),
                generic_read,
                file_share_read,
                None,
                open_existing,
                file_attribute_normal | file_flag_sequential_scan,
                None,
            )
            if handle != invalid_handle:
                break
            error = ctypes.get_last_error()
            if error not in {32, 33}:
                raise ctypes.WinError(error)
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"timed out waiting for stable source access: {source}"
                )
            time.sleep(0.05)
        try:
            yield
        finally:
            if not close_handle(handle):
                close_error = ctypes.WinError(ctypes.get_last_error())
                active_error = sys.exc_info()[1]
                if active_error is None:
                    raise close_error
                active_error.add_note(f"CloseHandle also failed: {close_error}")
    else:
        import fcntl

        with source.open("rb") as handle:
            while True:
                try:
                    fcntl.flock(
                        handle.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB
                    )
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            f"timed out waiting for stable source access: {source}"
                        )
                    time.sleep(0.05)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _normalized_request(
    source_schema: Sequence[str],
    columns: Sequence[str] | None,
    start,
    end,
    permnos: Sequence[int] | None,
    tickers: Sequence[str] | None,
    float32: bool,
    categorize: bool,
) -> tuple[dict, list[str]]:
    requested = list(source_schema) if columns is None else list(columns)
    if not requested:
        raise ValueError("columns must contain at least one column")
    if len(requested) != len(set(requested)):
        raise ValueError("columns must not contain duplicates")
    unknown = sorted(set(requested) - set(source_schema))
    if unknown:
        raise ValueError(f"unknown CRSP columns: {unknown}")

    normalized_permnos = None
    if permnos is not None:
        normalized_permnos = []
        for value in permnos:
            if isinstance(value, bool) or not hasattr(value, "__index__"):
                raise TypeError("permnos must contain integer values")
            normalized_permnos.append(int(value))
        normalized_permnos = sorted(set(normalized_permnos))

    normalized_tickers = None
    if tickers is not None:
        normalized_tickers = []
        for value in tickers:
            if not isinstance(value, str):
                raise TypeError("tickers must contain string values")
            normalized_tickers.append(value)
        normalized_tickers = sorted(set(normalized_tickers))

    request = {
        "version": CACHE_VERSION,
        "stored_columns": sorted(requested),
        "start": None if start is None else pd.Timestamp(start).isoformat(),
        "end": None if end is None else pd.Timestamp(end).isoformat(),
        "permnos": normalized_permnos,
        "tickers": normalized_tickers,
        "float32": bool(float32),
        "categorize": bool(categorize),
    }
    return request, requested


def _frame_signature(frame: pd.DataFrame) -> dict:
    categories = {}
    for column in frame.columns:
        dtype = frame[column].dtype
        if isinstance(dtype, pd.CategoricalDtype):
            categories[column] = {
                "ordered": dtype.ordered,
                "dtype": str(dtype.categories.dtype),
                "values": [repr(value) for value in dtype.categories.tolist()],
            }
    return {
        "columns": list(frame.columns),
        "dtypes": [str(dtype) for dtype in frame.dtypes],
        "index_type": type(frame.index).__name__,
        "categories": categories,
    }


def _canonical_json_sha256(value) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _validate_frame_signature(signature) -> dict:
    if not isinstance(signature, dict) or set(signature) != {
        "columns",
        "dtypes",
        "index_type",
        "categories",
    }:
        raise RuntimeError("cache DataFrame signature is invalid")
    columns = signature["columns"]
    dtypes = signature["dtypes"]
    categories = signature["categories"]
    if (
        not isinstance(columns, list)
        or not all(isinstance(value, str) for value in columns)
        or len(columns) != len(set(columns))
        or not isinstance(dtypes, list)
        or not all(isinstance(value, str) for value in dtypes)
        or len(columns) != len(dtypes)
        or not isinstance(signature["index_type"], str)
        or not isinstance(categories, dict)
    ):
        raise RuntimeError("cache DataFrame signature is invalid")
    for column, spec in categories.items():
        if (
            not isinstance(column, str)
            or column not in columns
            or not isinstance(spec, dict)
            or set(spec) != {"ordered", "dtype", "values"}
            or type(spec["ordered"]) is not bool
            or not isinstance(spec["dtype"], str)
            or not isinstance(spec["values"], list)
            or not all(isinstance(value, str) for value in spec["values"])
        ):
            raise RuntimeError("cache DataFrame signature is invalid")
    return signature


def _restore_empty_category_metadata(
    frame: pd.DataFrame, signature: dict
) -> pd.DataFrame:
    category_specs = _validate_frame_signature(signature)["categories"]
    for column, spec in category_specs.items():
        if column not in frame.columns:
            raise RuntimeError("cache category signature is invalid")
        try:
            series = frame[column].astype("category")
            if series.cat.categories.empty:
                categories = pd.Index([], dtype=spec["dtype"])
                series = series.cat.set_categories(
                    categories, ordered=spec["ordered"]
                )
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError("cache category signature is invalid") from exc
        frame[column] = series
    return frame


def _read_validated_cache(
    data_path: Path,
    ready_path: Path,
    expected: dict,
    return_columns: list[str],
) -> pd.DataFrame | None:
    if not ready_path.exists():
        return None
    try:
        ready = json.loads(ready_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"cache manifest is unreadable: {ready_path}") from exc
    if not isinstance(ready, dict):
        raise RuntimeError(f"cache manifest is invalid: {ready_path}")
    if ready.get("identity") != expected:
        return None
    frame_signature = _validate_frame_signature(ready.get("frame_signature"))
    if ready.get("frame_signature_sha256") != _canonical_json_sha256(
        frame_signature
    ):
        raise RuntimeError(f"cache DataFrame signature hash mismatch: {ready_path}")
    if not data_path.is_file():
        raise RuntimeError(f"cache data is missing: {data_path}")

    try:
        with data_path.open("rb") as handle:
            if os.fstat(handle.fileno()).st_size != ready.get("cache_size"):
                raise RuntimeError(f"cache size mismatch: {data_path}")
            if _sha256_stream(handle) != ready.get("cache_sha256"):
                raise RuntimeError(f"cache hash mismatch: {data_path}")
            handle.seek(0)
            cache_schema = pq.read_schema(handle)
            if _schema_sha256(cache_schema) != ready.get("schema_sha256"):
                raise RuntimeError(f"cache Arrow schema mismatch: {data_path}")
            handle.seek(0)
            frame = pd.read_parquet(handle)
    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError(f"cache data is unreadable: {data_path}") from exc

    if expected["request"]["categorize"]:
        frame = _restore_empty_category_metadata(
            frame, frame_signature
        )
    if len(frame) != ready.get("rows"):
        raise RuntimeError(f"cache row count mismatch: {data_path}")
    if _frame_signature(frame) != frame_signature:
        raise RuntimeError(f"cache DataFrame schema mismatch: {data_path}")
    if list(frame.columns) != expected["request"]["stored_columns"]:
        raise RuntimeError(f"cache columns mismatch: {data_path}")
    return frame.loc[:, return_columns]


def _source_lock_path(source: Path) -> Path:
    stat = source.stat()
    if getattr(stat, "st_ino", 0):
        source_identity = (
            f"file:{getattr(stat, 'st_dev', 0)}:{getattr(stat, 'st_ino', 0)}"
        )
    else:
        normalized = os.path.normcase(os.path.normpath(str(source.resolve())))
        source_identity = f"path:{normalized}"
    source_key = hashlib.sha256(source_identity.encode("utf-8")).hexdigest()
    return (
        Path(tempfile.gettempdir())
        / "alphalab-crsp-cache-locks-v2"
        / f"{source_key}.lock"
    )


def _read_source_slice(source: Path, request: dict) -> pd.DataFrame:
    if request["permnos"] == [] or request["tickers"] == []:
        filter_expression = ds.scalar(False)
    else:
        filter_expression = _filter(
            request["start"],
            request["end"],
            request["permnos"],
            request["tickers"],
        )
    table = ds.dataset(source, format="parquet").to_table(
        columns=request["stored_columns"],
        filter=filter_expression,
    )
    return _to_pandas(table, request["float32"], request["categorize"])


def _best_effort_unlink(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def load_crsp_cached(
    columns: Sequence[str] | None = None,
    *,
    start=None,
    end=None,
    permnos: Sequence[int] | None = None,
    tickers: Sequence[str] | None = None,
    float32: bool = False,
    categorize: bool = True,
    cache_mode: str = "session",
    cache_dir: str | Path | None = None,
    source_path: str | Path = CRSP_PATH,
    lock_timeout: float = 300.0,
) -> pd.DataFrame:
    """Load one CRSP slice through an immutable, validated Parquet cache.

    Cache hits do not acquire the source-build lock. Every miss, regardless of
    requested columns or filters, acquires one source-level OS lock before
    materializing an Arrow table, so high-memory CRSP scans remain serial.

    Unlike ``load_crsp``, this cache API rejects empty/duplicate column lists,
    non-integer permnos, and non-string tickers so every request has one
    unambiguous cache identity. ``strict`` is the formal-validation mode;
    ``session`` (default) avoids rehashing an unchanged source in one process;
    ``metadata`` is fastest but deliberately trusts file metadata.
    """
    timeout = _validate_timeout(lock_timeout)
    source = Path(source_path).resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    with _stable_source_guard(source, timeout):
        fingerprint = _source_fingerprint(source, cache_mode)
        request, return_columns = _normalized_request(
            pq.ParquetFile(source).schema_arrow.names,
            columns,
            start,
            end,
            permnos,
            tickers,
            float32,
            categorize,
        )
        identity = {"source": fingerprint, "request": request}
        request_hash = hashlib.sha256(
            json.dumps(identity, ensure_ascii=False, sort_keys=True).encode()
        ).hexdigest()
        root = (
            Path(cache_dir)
            if cache_dir is not None
            else source.parent / ".cache" / CACHE_VERSION
        )
        slice_dir = root / fingerprint["sha256"].replace(":", "_")
        slice_dir.mkdir(parents=True, exist_ok=True)
        data_path = slice_dir / f"{request_hash}.parquet"
        ready_path = slice_dir / f"{request_hash}.ready.json"

        cached = _read_validated_cache(
            data_path, ready_path, identity, return_columns
        )
        if cached is not None:
            return cached

    with _exclusive_file_lock(_source_lock_path(source), timeout):
        with _stable_source_guard(source, timeout):
            locked_fingerprint = _source_fingerprint(source, cache_mode)
            if locked_fingerprint != fingerprint:
                raise SourceChangedError(f"source changed before cache scan: {source}")
            cached = _read_validated_cache(
                data_path, ready_path, identity, return_columns
            )
            if cached is not None:
                return cached

            temp_data = slice_dir / f".{request_hash}.{uuid.uuid4().hex}.parquet.tmp"
            temp_ready = slice_dir / f".{request_hash}.{uuid.uuid4().hex}.ready.tmp"
            try:
                frame = _read_source_slice(source, request)
                frame_signature = _frame_signature(frame)
                frame.to_parquet(temp_data, index=False)
                roundtrip = pd.read_parquet(temp_data)
                if request["categorize"]:
                    roundtrip = _restore_empty_category_metadata(
                        roundtrip, frame_signature
                    )
                try:
                    pd.testing.assert_frame_equal(
                        frame,
                        roundtrip,
                        check_exact=True,
                        check_dtype=True,
                        check_categorical=True,
                        check_like=False,
                    )
                except AssertionError as exc:
                    raise RuntimeError("cache Parquet roundtrip changed data") from exc

                post_fingerprint = _source_fingerprint(source, cache_mode)
                if post_fingerprint != fingerprint:
                    raise SourceChangedError(
                        f"source changed during cache scan: {source}"
                    )

                cache_schema = pq.read_schema(temp_data)
                ready = {
                    "identity": identity,
                    "rows": len(roundtrip),
                    "cache_size": temp_data.stat().st_size,
                    "cache_sha256": _sha256(temp_data),
                    "schema_sha256": _schema_sha256(cache_schema),
                    "frame_signature": frame_signature,
                    "frame_signature_sha256": _canonical_json_sha256(
                        frame_signature
                    ),
                }
                temp_ready.write_text(
                    json.dumps(ready, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                os.replace(temp_data, data_path)
                os.replace(temp_ready, ready_path)
                cached = _read_validated_cache(
                    data_path, ready_path, identity, return_columns
                )
                if cached is None:  # pragma: no cover - local exact identity
                    raise RuntimeError("published cache could not be reopened")
                return cached
            finally:
                _best_effort_unlink(temp_data)
                _best_effort_unlink(temp_ready)
