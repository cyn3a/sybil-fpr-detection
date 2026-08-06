"""Tests for the resumable-collection pattern.

Collection runs for hours against a free API tier. If resumption is broken, a
disconnect costs a day of API budget.
"""

from __future__ import annotations

import pandas as pd
import pytest

from sybilfpr.storage import load_progress, resumable_map, save_progress


def test_load_progress_of_a_missing_file_is_empty():
    assert load_progress("/nonexistent/nope.parquet").empty


def test_load_progress_survives_a_corrupt_checkpoint(tmp_path):
    path = tmp_path / "broken.parquet"
    path.write_bytes(b"not parquet")
    assert load_progress(path).empty


def test_resumable_map_skips_work_already_on_disk(tmp_path):
    path = tmp_path / "out.parquet"
    calls = []

    def fetch(address):
        calls.append(address)
        return {"address": address, "value": len(address)}

    resumable_map(["a", "bb"], fetch, path)
    assert calls == ["a", "bb"]

    resumable_map(["a", "bb", "ccc"], fetch, path)
    assert calls == ["a", "bb", "ccc"]  # only the new one was fetched

    assert set(pd.read_parquet(path).address) == {"a", "bb", "ccc"}


def test_resumable_map_checkpoints_during_a_run(tmp_path):
    """A crash mid-run must not lose everything before it."""
    path = tmp_path / "out.parquet"
    seen = []

    def fetch(address):
        seen.append(address)
        if address == "x50":
            # By now a checkpoint at every 10 items should have landed.
            assert len(load_progress(path)) >= 40
        return {"address": address}

    resumable_map([f"x{i}" for i in range(60)], fetch, path, checkpoint_every=10)
    assert len(pd.read_parquet(path)) == 60


def test_checkpoint_counter_tracks_this_run_not_the_whole_table(tmp_path):
    """Regression: counting previously-completed rows makes the first new item
    trigger a checkpoint and then nothing for another `checkpoint_every` items."""
    path = tmp_path / "out.parquet"
    save_progress([{"address": f"old{i}"} for i in range(199)], path)

    checkpoints = []

    def fetch(address):
        checkpoints.append(len(load_progress(path)))
        return {"address": address}

    resumable_map(
        [f"new{i}" for i in range(5)], fetch, path, checkpoint_every=200
    )
    # No mid-run checkpoint should fire: only 5 new items were done.
    assert checkpoints == [199] * 5


def test_errors_are_recorded_and_collection_continues(tmp_path):
    path = tmp_path / "out.parquet"

    def fetch(address):
        if address == "bad":
            raise RuntimeError("explorer said no")
        return {"address": address, "ok": True}

    result = resumable_map(["good", "bad", "also_good"], fetch, path)
    assert len(result) == 3
    assert "explorer said no" in result.set_index("address").loc["bad", "error"]


def test_on_error_raise_saves_what_was_collected(tmp_path):
    path = tmp_path / "out.parquet"

    def fetch(address):
        if address == "bad":
            raise RuntimeError("boom")
        return {"address": address}

    with pytest.raises(RuntimeError):
        resumable_map(["a", "b", "bad"], fetch, path, on_error="raise")
    assert set(load_progress(path).address) == {"a", "b"}


def test_save_progress_is_atomic(tmp_path):
    path = tmp_path / "out.parquet"
    save_progress([{"address": "a"}], path)
    assert not list(tmp_path.glob("*.tmp"))
    assert len(pd.read_parquet(path)) == 1


def test_resumable_map_works_with_a_non_address_key(tmp_path):
    path = tmp_path / "svc.parquet"
    resumable_map([1, 2, 3], lambda s: {"service_id": s}, path, key="service_id")
    calls = []
    resumable_map(
        [1, 2, 3, 4],
        lambda s: calls.append(s) or {"service_id": s},
        path,
        key="service_id",
    )
    assert calls == [4]
