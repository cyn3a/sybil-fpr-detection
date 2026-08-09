"""Regression tests for a collection run in which every fetch fails.

The failure mode these pin, observed on a real run: `sybilfpr hop-funding`
ground through 2,517 addresses at 34 s each - 24 hours - with every single
fetch exhausting its retries. The resulting parquet held only `(address, error)`
rows, so it had no `first_funder` column at all, and three later stages died
with `AttributeError` / `KeyError` far from the cause.

Three separate defects, one per section below.
"""

from __future__ import annotations

import pandas as pd
import pytest

from sybilfpr import funders, heuristics
from sybilfpr.storage import (
    CollectionAborted,
    collection_errors,
    describe_failure,
    load_progress,
    resumable_map,
    save_progress,
)


def all_failing(_item):
    raise RuntimeError("NOTOK: Max daily rate limit reached")


# ------------------------------------------------- 1. fail fast, not in a day


def test_a_systematic_failure_aborts_instead_of_grinding_through_everything(tmp_path):
    """Don't spend a day discovering the API key is dead on address one."""
    path = tmp_path / "out.parquet"
    attempts = []

    def fetch(address):
        attempts.append(address)
        raise RuntimeError("NOTOK: Max daily rate limit reached")

    with pytest.raises(CollectionAborted) as exc:
        resumable_map(
            [f"0x{i}" for i in range(5000)],
            fetch,
            path,
            abort_after_consecutive_errors=25,
        )

    assert len(attempts) == 25
    assert "Max daily rate limit reached" in str(exc.value)
    assert "retried automatically" in str(exc.value)


def test_the_abort_still_saves_what_was_collected(tmp_path):
    path = tmp_path / "out.parquet"
    with pytest.raises(CollectionAborted):
        resumable_map(range(100), all_failing, path, key="address",
                      abort_after_consecutive_errors=10)
    assert len(load_progress(path)) == 10


def test_intermittent_failures_do_not_trip_the_guard(tmp_path):
    """Only a run of failures is systematic; scattered ones are just the internet."""
    path = tmp_path / "out.parquet"

    def flaky(i):
        if i % 3 == 0:
            raise RuntimeError("transient")
        return {"address": i, "first_funder": "0xf"}

    result = resumable_map(range(90), flaky, path, abort_after_consecutive_errors=5)
    assert len(result) == 90
    assert result.first_funder.notna().sum() == 60


def test_the_guard_can_be_disabled(tmp_path):
    path = tmp_path / "out.parquet"
    result = resumable_map(
        range(30), all_failing, path, abort_after_consecutive_errors=None
    )
    assert len(result) == 30


# --------------------------------------------- 2. failed rows must be retried


def test_rerunning_retries_failed_rows_rather_than_skipping_them(tmp_path):
    """The trap: after a wholesale failure, every address is 'done'.

    Without this, re-running the fixed command completes instantly and produces
    exactly the same unusable table.
    """
    path = tmp_path / "out.parquet"
    save_progress(
        [{"address": f"0x{i}", "error": "boom"} for i in range(5)], path
    )

    attempts = []

    def fetch(address):
        attempts.append(address)
        return {"address": address, "first_funder": "0xtreasury"}

    result = resumable_map([f"0x{i}" for i in range(5)], fetch, path)

    assert len(attempts) == 5
    assert len(result) == 5  # replaced, not duplicated
    assert result.first_funder.notna().all()
    assert "error" not in result.columns or result.error.isna().all()


def test_successful_rows_are_still_never_refetched(tmp_path):
    path = tmp_path / "out.parquet"
    save_progress(
        [
            {"address": "0xgood", "first_funder": "0xf", "error": None},
            {"address": "0xbad", "first_funder": None, "error": "boom"},
        ],
        path,
    )
    attempts = []

    def fetch(address):
        attempts.append(address)
        return {"address": address, "first_funder": "0xf2", "error": None}

    resumable_map(["0xgood", "0xbad"], fetch, path)
    assert attempts == ["0xbad"]


def test_retry_can_be_turned_off(tmp_path):
    path = tmp_path / "out.parquet"
    save_progress([{"address": "0xa", "error": "boom"}], path)
    attempts = []
    resumable_map(
        ["0xa"],
        lambda a: attempts.append(a) or {"address": a},
        path,
        retry_errors=False,
    )
    assert attempts == []


# ------------------------------------- 3. downstream diagnoses, not stack trace


def failed_table():
    """Exactly the shape the real hop-funding run left on disk."""
    return pd.DataFrame(
        [
            {"address": f"0x{i}", "error": "NOTOK: Max daily rate limit reached"}
            for i in range(2517)
        ]
    )


def test_describe_failure_names_the_most_common_error():
    summary = describe_failure(failed_table())
    assert "2517 of 2517" in summary
    assert "Max daily rate limit reached" in summary


def test_collection_errors_extracts_the_failed_rows():
    errors = collection_errors(failed_table())
    assert len(errors) == 2517
    assert set(errors.columns) == {"address", "error"}


def test_coverage_report_diagnoses_instead_of_raising_attributeerror():
    """Was: AttributeError: 'DataFrame' object has no attribute 'first_funder'."""
    report = funders.coverage_report(failed_table())
    assert report["failed"] is True
    assert report["coverage"] == 0.0
    assert "Max daily rate limit reached" in report["diagnosis"]


def test_coverage_report_counts_partial_failures():
    frame = pd.DataFrame(
        [
            {"address": "0xa", "first_funder": "0xf", "error": None},
            {"address": "0xb", "first_funder": None, "error": "boom"},
        ]
    )
    report = funders.coverage_report(frame)
    assert report["coverage"] == pytest.approx(0.5)
    assert report["n_failed"] == 1


def test_cluster_building_explains_the_missing_column():
    """Was: KeyError: ['first_funder'] from deep inside pandas."""
    with pytest.raises(ValueError) as exc:
        heuristics.build_funding_clusters(failed_table())
    message = str(exc.value)
    assert "every " in message and "failed" in message
    assert "Max daily rate limit reached" in message


def test_an_empty_table_is_still_allowed():
    """A stage that has not run yet is not the same as one that failed."""
    empty = pd.DataFrame(columns=["address", "first_funder", "first_funded_ts"])
    assert heuristics.build_funding_clusters(empty) == {}
    assert funders.coverage_report(empty)["coverage"] == 0.0


# ------------------------------------------------------ 4. concurrency


def test_parallel_collection_returns_the_same_rows_as_sequential(tmp_path):
    """Ordering differs; content must not."""
    def fetch(address):
        return {"address": address, "first_funder": f"f{address}"}

    items = [f"0x{i}" for i in range(200)]
    seq = resumable_map(items, fetch, tmp_path / "seq.parquet", workers=1)
    par = resumable_map(items, fetch, tmp_path / "par.parquet", workers=8)

    assert len(par) == len(seq) == 200
    assert (
        par.sort_values("address").reset_index(drop=True).equals(
            seq.sort_values("address").reset_index(drop=True)
        )
    )


def test_parallel_collection_overlaps_latency(tmp_path):
    """The point of the exercise: wall-clock should drop roughly linearly.

    Each fetch sleeps, standing in for a network round trip. Eight workers
    should finish far faster than one - if they do not, the work is being
    serialised somewhere it should not be.
    """
    import time

    def slow(address):
        time.sleep(0.02)
        return {"address": address, "first_funder": "0xf"}

    items = [f"0x{i}" for i in range(64)]

    start = time.perf_counter()
    resumable_map(items, slow, tmp_path / "one.parquet", workers=1)
    sequential = time.perf_counter() - start

    start = time.perf_counter()
    resumable_map(items, slow, tmp_path / "many.parquet", workers=8)
    parallel = time.perf_counter() - start

    assert parallel < sequential / 3


def test_the_shared_rate_limiter_still_caps_parallel_workers():
    """Concurrency must not become a way to exceed the API's ceiling."""
    import time
    from concurrent.futures import ThreadPoolExecutor

    from sybilfpr.ratelimit import RateLimiter

    limiter = RateLimiter(per_sec=10)
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda _: limiter.wait(), range(40)))
    elapsed = time.perf_counter() - start

    # 40 calls at 10/sec cannot legitimately finish in under ~3 seconds.
    assert elapsed >= 2.9


def test_parallel_collection_still_aborts_on_systematic_failure(tmp_path):
    with pytest.raises(CollectionAborted):
        resumable_map(
            [f"0x{i}" for i in range(500)],
            all_failing,
            tmp_path / "out.parquet",
            workers=8,
            abort_after_consecutive_errors=25,
        )


def test_parallel_collection_checkpoints_and_resumes(tmp_path):
    path = tmp_path / "out.parquet"
    resumable_map(
        [f"0x{i}" for i in range(100)],
        lambda a: {"address": a, "first_funder": "0xf"},
        path,
        workers=8,
    )
    attempts = []
    resumable_map(
        [f"0x{i}" for i in range(120)],
        lambda a: attempts.append(a) or {"address": a, "first_funder": "0xf"},
        path,
        workers=8,
    )
    assert len(attempts) == 20
    assert len(load_progress(path)) == 120
