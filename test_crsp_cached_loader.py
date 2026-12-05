import json
import multiprocessing as mp
import os
import tempfile
import time
import traceback
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

import crsp_cached_loader as cached_loader
from data_loader import _filter, _to_pandas


def _windows_create_write_handle(path):
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    close_handle = kernel32.CloseHandle
    close_handle.argtypes = (wintypes.HANDLE,)
    close_handle.restype = wintypes.BOOL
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
    handle = create_file(
        str(path),
        0x40000000,
        0x00000001 | 0x00000002 | 0x00000004,
        None,
        3,
        0x00000080,
        None,
    )
    if handle == wintypes.HANDLE(-1).value:
        return kernel32, None, ctypes.get_last_error()
    return kernel32, handle, None


def _windows_write_denial_error(path):
    kernel32, handle, error = _windows_create_write_handle(path)
    if handle is not None:
        kernel32.CloseHandle(handle)
    return error


def _hold_windows_write_handle(source, ready, release, events):
    kernel32, handle, error = _windows_create_write_handle(source)
    if handle is None:
        events.put(("error", error))
        ready.set()
        return
    try:
        events.put(("holding", None))
        ready.set()
        release.wait(10)
    finally:
        kernel32.CloseHandle(handle)


def _concurrent_load_worker(
    source, cache, columns, ready, start, events, delay
):
    original = cached_loader._read_source_slice

    def observed_read(source_path, request):
        started = time.monotonic()
        time.sleep(delay)
        frame = original(source_path, request)
        finished = time.monotonic()
        events.put(("scan", started, finished))
        return frame

    try:
        ready.put("ready")
        if not start.wait(10):
            raise TimeoutError("concurrent test start gate was not released")
        with mock.patch.object(
            cached_loader, "_read_source_slice", side_effect=observed_read
        ):
            result = cached_loader.load_crsp_cached(
                columns=columns,
                source_path=source,
                cache_dir=cache,
                cache_mode="metadata",
                lock_timeout=10,
            )
        events.put(("result", tuple(result.columns), len(result)))
    except Exception:
        events.put(("error", traceback.format_exc()))


def _hold_lock_worker(lock_path, ready):
    with cached_loader._exclusive_file_lock(Path(lock_path), 10):
        ready.set()
        time.sleep(60)


def _load_once_worker(source, cache, columns, timeout, events):
    try:
        result = cached_loader.load_crsp_cached(
            columns=columns,
            source_path=source,
            cache_dir=cache,
            cache_mode="metadata",
            lock_timeout=timeout,
        )
        events.put(("result", len(result)))
    except Exception as exc:
        events.put(("error", type(exc).__name__, str(exc)))


class CachedLoaderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.source = root / "source.parquet"
        self.cache = root / "cache"
        self.frame = pd.DataFrame({
            "permno": [1, 1, 2, 2],
            "date": pd.to_datetime(["2020-01-02", "2020-01-03"] * 2),
            "ticker": ["A", None, "B", "B"],
            "primaryexch": ["N", "N", "Q", "Q"],
            "prcflg": [None, "A", "B", "B"],
            "tot_ret": np.array([0.01, np.nan, -0.02, 0.03], dtype=np.float64),
            "adjclose": np.array([10.0, 10.1, 20.0, 20.6], dtype=np.float64),
        })
        self.frame.to_parquet(self.source, index=False, row_group_size=2)

    def tearDown(self):
        self.temp.cleanup()

    def load(self, **kwargs):
        return cached_loader.load_crsp_cached(
            source_path=self.source,
            cache_dir=self.cache,
            cache_mode="strict",
            **kwargs,
        )

    def direct(self, *, columns=None, start=None, end=None, permnos=None,
               tickers=None, float32=False, categorize=True):
        if ((permnos is not None and len(permnos) == 0) or
                (tickers is not None and len(tickers) == 0)):
            filter_expression = ds.scalar(False)
        else:
            filter_expression = _filter(start, end, permnos, tickers)
        table = ds.dataset(self.source, format="parquet").to_table(
            columns=list(columns) if columns is not None else None,
            filter=filter_expression,
        )
        return _to_pandas(table, float32, categorize)

    def test_miss_hit_and_direct_read_are_exactly_identical(self):
        kwargs = dict(
            columns=["date", "permno", "tot_ret", "ticker"],
            start="2020-01-03",
            end="2020-01-03",
            permnos=[2, 1],
            float32=True,
        )
        expected = self.direct(**kwargs)
        first = self.load(**kwargs)
        second = self.load(**kwargs)
        pd.testing.assert_frame_equal(first, expected, check_exact=True)
        pd.testing.assert_frame_equal(second, expected, check_exact=True)
        self.assertEqual(list(first.columns), kwargs["columns"])
        self.assertEqual(first["tot_ret"].dtype, np.dtype("float32"))
        self.assertEqual(str(first["ticker"].dtype), "category")
        self.assertEqual(first["tot_ret"].isna().tolist(), [True, False])

    def test_all_columns_no_category_and_empty_result_match_direct(self):
        all_cached = self.load(columns=None, float32=False, categorize=False)
        all_direct = self.direct(columns=None, float32=False, categorize=False)
        pd.testing.assert_frame_equal(all_cached, all_direct, check_exact=True)
        empty_cached = self.load(
            columns=["permno", "date"], tickers=[], categorize=False
        )
        empty_direct = self.direct(
            columns=["permno", "date"], tickers=[], categorize=False
        )
        pd.testing.assert_frame_equal(empty_cached, empty_direct, check_exact=True)
        empty_permno_cached = self.load(
            columns=["ticker", "tot_ret"], permnos=[], float32=True
        )
        empty_permno_direct = self.direct(
            columns=["ticker", "tot_ret"], permnos=[], float32=True
        )
        pd.testing.assert_frame_equal(
            empty_permno_cached, empty_permno_direct, check_exact=True
        )

    def test_empty_filter_combinations_miss_hit_and_identity(self):
        cases = [
            {"permnos": (), "start": "2020-01-02", "end": "2020-01-03"},
            {"permnos": [], "tickers": ["A"]},
            {"permnos": [1], "tickers": []},
            {"permnos": [], "tickers": []},
            {"permnos": [1], "tickers": ["B"]},
        ]
        for filters in cases:
            with self.subTest(filters=filters):
                kwargs = {
                    "columns": ["ticker", "tot_ret", "date", "permno"],
                    "float32": True,
                    **filters,
                }
                expected = self.direct(**kwargs)
                first = self.load(**kwargs)
                second = self.load(**kwargs)
                pd.testing.assert_frame_equal(first, expected, check_exact=True)
                pd.testing.assert_frame_equal(second, expected, check_exact=True)
                self.assertTrue(first.empty)

        separate_cache = Path(self.temp.name) / "identity-cache"
        unrestricted = cached_loader.load_crsp_cached(
            columns=["permno"],
            source_path=self.source,
            cache_dir=separate_cache,
            cache_mode="strict",
            permnos=None,
        )
        explicitly_empty = cached_loader.load_crsp_cached(
            columns=["permno"],
            source_path=self.source,
            cache_dir=separate_cache,
            cache_mode="strict",
            permnos=[],
        )
        self.assertFalse(unrestricted.empty)
        self.assertTrue(explicitly_empty.empty)
        self.assertEqual(len(list(separate_cache.rglob("*.ready.json"))), 2)

    def test_all_null_and_numeric_named_categories_match_direct(self):
        root = Path(self.temp.name)
        dates = pa.array(
            [pd.Timestamp("2020-01-02"), pd.Timestamp("2020-01-03")],
            type=pa.timestamp("ns"),
        )
        sources = {
            "all-null": pa.table({
                "permno": pa.array([1, 2], type=pa.int64()),
                "date": dates,
                "ticker": pa.array([None, None], type=pa.string()),
                "primaryexch": pa.array([None, None], type=pa.large_string()),
                "prcflg": pa.array([None, None], type=pa.string()),
            }),
            "numeric": pa.table({
                "permno": pa.array([1, 2], type=pa.int64()),
                "date": dates,
                "ticker": pa.array([10, 20], type=pa.int64()),
                "primaryexch": pa.array([1.5, 2.5], type=pa.float64()),
                "prcflg": pa.array([True, False], type=pa.bool_()),
            }),
        }
        columns = ["prcflg", "ticker", "date", "primaryexch", "permno"]
        for name, table in sources.items():
            source = root / f"{name}.parquet"
            cache = root / f"{name}-cache"
            pq.write_table(table, source)
            for permnos in (None, []):
                with self.subTest(source=name, permnos=permnos):
                    expected_table = ds.dataset(
                        source, format="parquet"
                    ).to_table(
                        columns=columns,
                        filter=(
                            None if permnos is None else ds.scalar(False)
                        ),
                    )
                    expected = _to_pandas(
                        expected_table, float32=False, categorize=True
                    )
                    kwargs = dict(
                        columns=columns,
                        source_path=source,
                        cache_dir=cache,
                        cache_mode="strict",
                        permnos=permnos,
                    )
                    first = cached_loader.load_crsp_cached(**kwargs)
                    second = cached_loader.load_crsp_cached(**kwargs)
                    pd.testing.assert_frame_equal(
                        first, expected, check_exact=True
                    )
                    pd.testing.assert_frame_equal(
                        second, expected, check_exact=True
                    )

    def test_ordered_category_survives_nonempty_and_empty_hits(self):
        root = Path(self.temp.name)
        source = root / "ordered.parquet"
        cache = root / "ordered-cache"
        ordered = pd.DataFrame({
            "permno": [1, 2],
            "date": pd.to_datetime(["2020-01-02", "2020-01-03"]),
            "ticker": pd.Categorical(
                ["B", "A"], categories=["A", "B"], ordered=True
            ),
        })
        pq.write_table(pa.Table.from_pandas(ordered, preserve_index=False), source)
        columns = ["ticker", "date", "permno"]
        for permnos in (None, []):
            with self.subTest(permnos=permnos):
                expected_table = ds.dataset(source, format="parquet").to_table(
                    columns=columns,
                    filter=None if permnos is None else ds.scalar(False),
                )
                expected = _to_pandas(
                    expected_table, float32=False, categorize=True
                )
                kwargs = dict(
                    columns=columns,
                    source_path=source,
                    cache_dir=cache,
                    cache_mode="strict",
                    permnos=permnos,
                )
                first = cached_loader.load_crsp_cached(**kwargs)
                second = cached_loader.load_crsp_cached(**kwargs)
                self.assertTrue(expected["ticker"].cat.ordered)
                pd.testing.assert_frame_equal(first, expected, check_exact=True)
                pd.testing.assert_frame_equal(second, expected, check_exact=True)

    def test_all_string_categories_and_nulls_survive_hit(self):
        columns = ["ticker", "primaryexch", "prcflg"]
        expected = self.direct(columns=columns)
        first = self.load(columns=columns)
        second = self.load(columns=columns)
        pd.testing.assert_frame_equal(first, expected, check_exact=True)
        pd.testing.assert_frame_equal(second, expected, check_exact=True)
        self.assertEqual(first.isna().sum().to_dict(), expected.isna().sum().to_dict())

    def test_ticker_and_permno_filters_are_combined(self):
        kwargs = dict(
            columns=["permno", "date", "ticker"],
            permnos=[2, 1],
            tickers=["B"],
        )
        pd.testing.assert_frame_equal(
            self.load(**kwargs), self.direct(**kwargs), check_exact=True
        )

    def test_invalid_or_ambiguous_inputs_are_rejected(self):
        for timeout in (0, -1, float("nan"), float("inf")):
            with self.subTest(timeout=timeout):
                with self.assertRaisesRegex(ValueError, "lock_timeout"):
                    self.load(columns=["permno"], lock_timeout=timeout)
        with self.assertRaisesRegex(ValueError, "at least one"):
            self.load(columns=[])
        with self.assertRaisesRegex(ValueError, "duplicates"):
            self.load(columns=["permno", "permno"])
        with self.assertRaisesRegex(TypeError, "integer"):
            self.load(columns=["permno"], permnos=[1.5])
        with self.assertRaisesRegex(TypeError, "string"):
            self.load(columns=["permno"], tickers=[1])
        with self.assertRaisesRegex(ValueError, "cache_mode"):
            cached_loader.load_crsp_cached(
                columns=["permno"],
                source_path=self.source,
                cache_dir=self.cache,
                cache_mode="unknown",
            )

    def test_distinct_filter_requests_get_distinct_ready_manifests(self):
        self.load(columns=["permno", "date"], permnos=[1])
        self.load(columns=["permno", "date"], permnos=[2])
        self.assertEqual(len(list(self.cache.rglob("*.ready.json"))), 2)

    def test_corrupt_cache_and_manifest_are_rejected(self):
        kwargs = dict(columns=["permno", "date", "tot_ret"], float32=True)
        self.load(**kwargs)
        data_path = next(self.cache.rglob("*.parquet"))
        ready_path = next(self.cache.rglob("*.ready.json"))
        data_path.write_bytes(b"corrupt")
        with self.assertRaisesRegex(
            RuntimeError, "cache size mismatch|cache hash mismatch"
        ):
            self.load(**kwargs)
        data_path.unlink()
        ready_path.write_text("not-json", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "manifest is unreadable"):
            self.load(**kwargs)

    def test_corrupt_category_signature_is_rejected(self):
        kwargs = dict(columns=["ticker", "permno"], permnos=[])
        self.load(**kwargs)
        ready_path = next(self.cache.rglob("*.ready.json"))
        original = json.loads(ready_path.read_text(encoding="utf-8"))

        for field, value in (("dtype", "int64"), ("ordered", True)):
            with self.subTest(field=field):
                damaged = json.loads(json.dumps(original))
                damaged["frame_signature"]["categories"]["ticker"][field] = value
                ready_path.write_text(json.dumps(damaged), encoding="utf-8")
                with self.assertRaisesRegex(RuntimeError, "signature hash mismatch"):
                    self.load(**kwargs)

        damaged = json.loads(json.dumps(original))
        damaged["frame_signature"]["categories"]["ticker"]["ordered"] = 0
        damaged["frame_signature_sha256"] = (
            cached_loader._canonical_json_sha256(damaged["frame_signature"])
        )
        ready_path.write_text(json.dumps(damaged), encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "signature is invalid"):
            self.load(**kwargs)

        ready_path.write_text(json.dumps([]), encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "manifest is invalid"):
            self.load(**kwargs)

    def test_ready_without_data_is_rejected(self):
        kwargs = dict(columns=["permno", "date"])
        self.load(**kwargs)
        data_path = next(self.cache.rglob("*.parquet"))
        data_path.unlink()
        with self.assertRaisesRegex(RuntimeError, "data is missing"):
            self.load(**kwargs)

    def test_missing_ready_is_never_used_and_is_rebuilt(self):
        result = self.load(columns=["permno", "date"])
        ready_path = next(self.cache.rglob("*.ready.json"))
        data_path = next(self.cache.rglob("*.parquet"))
        ready_path.unlink()
        data_path.write_bytes(b"partial")
        rebuilt = self.load(columns=["permno", "date"])
        pd.testing.assert_frame_equal(result, rebuilt, check_exact=True)

    def test_source_change_invalidates_cache_identity(self):
        self.load(columns=["permno", "date"])
        changed = self.frame.copy()
        changed.loc[0, "permno"] = 99
        changed.to_parquet(self.source, index=False, row_group_size=2)
        result = self.load(columns=["permno", "date"])
        self.assertEqual(result.iloc[0]["permno"], 99)
        self.assertEqual(len(list(self.cache.rglob("*.ready.json"))), 2)

    def test_strict_mode_hashes_again_even_if_mtime_is_restored(self):
        self.load(columns=["permno", "date"])
        original_stat = self.source.stat()
        changed = self.frame.copy()
        changed.loc[0, "permno"] = 9
        changed.to_parquet(self.source, index=False, row_group_size=2)
        os.utime(
            self.source,
            ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns),
        )
        result = self.load(columns=["permno", "date"])
        self.assertEqual(result.iloc[0]["permno"], 9)
        manifests = [
            json.loads(path.read_text(encoding="utf-8"))
            for path in self.cache.rglob("*.ready.json")
        ]
        self.assertEqual(len({m["identity"]["source"]["sha256"] for m in manifests}), 2)

    def test_strict_hashes_source_on_every_hit_and_three_times_on_miss(self):
        original_hash = cached_loader._sha256
        with mock.patch.object(
            cached_loader, "_sha256", wraps=original_hash
        ) as hashed:
            self.load(columns=["permno"])
        miss_source_hashes = [
            call for call in hashed.call_args_list
            if Path(call.args[0]).resolve() == self.source.resolve()
        ]
        self.assertEqual(len(miss_source_hashes), 3)

        with mock.patch.object(
            cached_loader, "_sha256", wraps=original_hash
        ) as hashed:
            self.load(columns=["permno"])
        hit_source_hashes = [
            call for call in hashed.call_args_list
            if Path(call.args[0]).resolve() == self.source.resolve()
        ]
        self.assertEqual(len(hit_source_hashes), 1)

    def test_source_change_during_scan_is_not_published(self):
        original = cached_loader._read_source_slice

        def rewrite_after_read(source, request):
            result = original(source, request)
            if os.name == "nt":
                import ctypes

                error = _windows_write_denial_error(self.source)
                if error is not None:
                    raise ctypes.WinError(error)
            changed = self.frame.copy()
            changed.loc[0, "permno"] = 77
            changed.to_parquet(self.source, index=False, row_group_size=2)
            return result

        with mock.patch.object(
            cached_loader, "_read_source_slice", side_effect=rewrite_after_read
        ):
            if os.name == "nt":
                with self.assertRaises(OSError) as caught:
                    self.load(columns=["permno", "date"])
                self.assertIn(getattr(caught.exception, "winerror", None), {32, 33})
            else:
                with self.assertRaises(cached_loader.SourceChangedError):
                    self.load(columns=["permno", "date"])
        self.assertEqual(list(self.cache.rglob("*.ready.json")), [])

    @unittest.skipUnless(os.name == "nt", "Windows mandatory share guard")
    def test_windows_guard_blocks_aba_rewrite_and_restore(self):
        original_read = cached_loader._read_source_slice

        def attempt_aba(source, request):
            result = original_read(source, request)
            import ctypes

            error = _windows_write_denial_error(self.source)
            if error is not None:
                raise ctypes.WinError(error)
            original_bytes = self.source.read_bytes()
            changed_bytes = bytearray(original_bytes)
            changed_bytes[0] ^= 1
            with self.source.open("r+b") as handle:
                handle.write(changed_bytes)
                handle.flush()
                os.fsync(handle.fileno())
                handle.seek(0)
                handle.write(original_bytes)
                handle.flush()
                os.fsync(handle.fileno())
            return result

        with mock.patch.object(
            cached_loader, "_read_source_slice", side_effect=attempt_aba
        ):
            with self.assertRaises(OSError) as caught:
                self.load(columns=["permno", "date"])
        self.assertIn(getattr(caught.exception, "winerror", None), {32, 33})
        self.assertEqual(list(self.cache.rglob("*.ready.json")), [])

    def test_missing_date_statistics_are_optional(self):
        self.frame.to_parquet(
            self.source,
            index=False,
            row_group_size=2,
            write_statistics=False,
        )
        result = cached_loader.load_crsp_cached(
            columns=["permno", "date"],
            source_path=self.source,
            cache_dir=self.cache,
            cache_mode="metadata",
        )
        pd.testing.assert_frame_equal(
            result,
            self.direct(columns=["permno", "date"]),
            check_exact=True,
        )
        ready = json.loads(
            next(self.cache.rglob("*.ready.json")).read_text(encoding="utf-8")
        )
        self.assertFalse(ready["identity"]["source"]["date_stats_complete"])

    def test_metadata_mode_miss_and_hit(self):
        kwargs = dict(
            columns=["ticker", "tot_ret"],
            source_path=self.source,
            cache_dir=self.cache,
            cache_mode="metadata",
        )
        first = cached_loader.load_crsp_cached(**kwargs)
        second = cached_loader.load_crsp_cached(**kwargs)
        pd.testing.assert_frame_equal(first, second, check_exact=True)

    @unittest.skipUnless(os.name == "nt", "Windows mandatory share guard")
    def test_all_cache_mode_hits_guard_source_identity_and_schema(self):
        original_fingerprint = cached_loader._source_fingerprint
        for mode in ("strict", "session", "metadata"):
            with self.subTest(mode=mode):
                cached_loader._SESSION_SOURCE_HASHES.clear()
                kwargs = dict(
                    columns=["permno", "date"],
                    source_path=self.source,
                    cache_dir=self.cache / mode,
                    cache_mode=mode,
                )
                expected = cached_loader.load_crsp_cached(**kwargs)
                observed = []

                def guarded_fingerprint(path, selected_mode):
                    error = _windows_write_denial_error(path)
                    observed.append(error)
                    if error not in {32, 33}:
                        raise AssertionError(
                            "source identity was read without the stable guard"
                        )
                    return original_fingerprint(path, selected_mode)

                with mock.patch.object(
                    cached_loader,
                    "_source_fingerprint",
                    side_effect=guarded_fingerprint,
                ):
                    actual = cached_loader.load_crsp_cached(**kwargs)
                self.assertEqual(len(observed), 1)
                self.assertIn(observed[0], {32, 33})
                pd.testing.assert_frame_equal(actual, expected, check_exact=True)

    def test_second_hit_revalidates_source_after_waiting_for_build_lock(self):
        changed = self.frame.copy()
        changed.loc[0, "permno"] = 88

        @contextmanager
        def source_changes_while_waiting(*_args, **_kwargs):
            changed.to_parquet(self.source, index=False, row_group_size=2)
            yield

        fake_cached = self.frame.loc[:, ["permno", "date"]].copy()
        with mock.patch.object(
            cached_loader,
            "_read_validated_cache",
            side_effect=[None, fake_cached],
        ) as read_cache, mock.patch.object(
            cached_loader,
            "_exclusive_file_lock",
            side_effect=source_changes_while_waiting,
        ):
            with self.assertRaisesRegex(
                cached_loader.SourceChangedError, "before cache scan"
            ):
                self.load(columns=["permno", "date"])
        self.assertEqual(read_cache.call_count, 1)

    def test_session_hashes_source_once_per_metadata_identity(self):
        cached_loader._SESSION_SOURCE_HASHES.clear()
        original_hash = cached_loader._sha256
        kwargs = dict(
            columns=["permno", "date"],
            source_path=self.source,
            cache_dir=self.cache,
            cache_mode="session",
        )
        with mock.patch.object(
            cached_loader, "_sha256", wraps=original_hash
        ) as hashed:
            cached_loader.load_crsp_cached(**kwargs)
            cached_loader.load_crsp_cached(**kwargs)
        source_hashes = [
            call for call in hashed.call_args_list
            if Path(call.args[0]).resolve() == self.source.resolve()
        ]
        self.assertEqual(len(source_hashes), 1)

        changed = self.frame.copy()
        changed.loc[0, "permno"] = 66
        changed.to_parquet(self.source, index=False, row_group_size=2)
        with mock.patch.object(
            cached_loader, "_sha256", wraps=original_hash
        ) as hashed:
            result = cached_loader.load_crsp_cached(**kwargs)
        self.assertEqual(result.iloc[0]["permno"], 66)
        source_hashes = [
            call for call in hashed.call_args_list
            if Path(call.args[0]).resolve() == self.source.resolve()
        ]
        self.assertEqual(len(source_hashes), 1)

    def test_metadata_mode_invalidates_after_metadata_change(self):
        kwargs = dict(
            columns=["permno", "date"],
            source_path=self.source,
            cache_dir=self.cache,
            cache_mode="metadata",
        )
        cached_loader.load_crsp_cached(**kwargs)
        changed = self.frame.copy()
        changed.loc[0, "permno"] = 55
        changed.to_parquet(self.source, index=False, row_group_size=2)
        result = cached_loader.load_crsp_cached(**kwargs)
        self.assertEqual(result.iloc[0]["permno"], 55)
        self.assertEqual(len(list(self.cache.rglob("*.ready.json"))), 2)

    def test_os_lock_is_released_when_writer_is_terminated(self):
        context = mp.get_context("spawn")
        ready = context.Event()
        lock_path = Path(self.temp.name) / "crash.lock"
        process = context.Process(
            target=_hold_lock_worker,
            args=(str(lock_path), ready),
        )
        process.start()
        self.assertTrue(ready.wait(10), "child never acquired lock")
        process.terminate()
        process.join(10)
        self.assertFalse(process.is_alive())
        with cached_loader._exclusive_file_lock(lock_path, 2):
            pass

    @unittest.skipUnless(os.name == "nt", "Windows mandatory share guard")
    def test_stable_source_guard_times_out_then_recovers(self):
        context = mp.get_context("spawn")
        ready = context.Event()
        release = context.Event()
        events = context.Queue()
        process = context.Process(
            target=_hold_windows_write_handle,
            args=(str(self.source), ready, release, events),
        )
        process.start()
        self.assertTrue(ready.wait(10), "writer did not open source")
        self.assertEqual(events.get(timeout=2), ("holding", None))
        with self.assertRaisesRegex(TimeoutError, "stable source"):
            with cached_loader._stable_source_guard(self.source, 0.25):
                pass
        release.set()
        process.join(10)
        self.assertFalse(process.is_alive(), "writer did not release source")
        self.assertEqual(process.exitcode, 0)
        with cached_loader._stable_source_guard(self.source, 2):
            pass

    def test_different_miss_times_out_while_source_lock_is_held(self):
        context = mp.get_context("spawn")
        events = context.Queue()
        lock_path = cached_loader._source_lock_path(self.source)
        with cached_loader._exclusive_file_lock(lock_path, 2):
            process = context.Process(
                target=_load_once_worker,
                args=(
                    str(self.source),
                    str(self.cache),
                    ["permno", "date"],
                    0.25,
                    events,
                ),
            )
            process.start()
            process.join(10)
            self.assertFalse(process.is_alive(), "blocked cache worker did not exit")
            self.assertEqual(process.exitcode, 0)
            message = events.get(timeout=2)
            self.assertEqual(message[0:2], ("error", "TimeoutError"))
        result = cached_loader.load_crsp_cached(
            columns=["permno", "date"],
            source_path=self.source,
            cache_dir=self.cache,
            cache_mode="metadata",
            lock_timeout=2,
        )
        self.assertEqual(len(result), len(self.frame))

    def test_different_cache_misses_scan_the_source_serially(self):
        context = mp.get_context("spawn")
        events = context.Queue()
        ready = context.Queue()
        start = context.Event()
        processes = [
            context.Process(
                target=_concurrent_load_worker,
                args=(
                    str(self.source),
                    str(self.cache),
                    columns,
                    ready,
                    start,
                    events,
                    0.35,
                ),
            )
            for columns in (["permno", "date"], ["ticker", "tot_ret"])
        ]
        for process in processes:
            process.start()
        self.assertEqual([ready.get(timeout=10) for _ in processes], ["ready", "ready"])
        start.set()
        for process in processes:
            process.join(15)
            self.assertFalse(process.is_alive(), "cache worker did not exit")
            self.assertEqual(process.exitcode, 0)

        messages = [events.get(timeout=2) for _ in range(4)]
        errors = [message for message in messages if message[0] == "error"]
        self.assertEqual(errors, [])
        scans = sorted(
            (message[1], message[2])
            for message in messages
            if message[0] == "scan"
        )
        self.assertEqual(len(scans), 2)
        self.assertLessEqual(scans[0][1], scans[1][0])


if __name__ == "__main__":
    mp.freeze_support()
    unittest.main()
