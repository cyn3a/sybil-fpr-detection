"""Resumable collection (guide 2.6).

Every slow loop must survive a crash. ``resumable_map`` is the guide's
load/skip/checkpoint pattern with the off-by-one fixed: the guide checkpoints on
``len(rows) % 200``, which counts *previously completed* rows too and so can
checkpoint on the first new item and then not again for 200 more. Here the
counter tracks work actually done in this run.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import pandas as pd


class CollectionAborted(RuntimeError):
    """Collection stopped early because every item was failing."""


def collection_errors(frame: pd.DataFrame, key: str = "address") -> pd.DataFrame:
    """The failed rows of a checkpoint, with their error text.

    The first thing to look at when a stage produced a table missing the columns
    it should have: the reason is sitting in the ``error`` column.
    """
    if not len(frame) or "error" not in frame.columns:
        return pd.DataFrame(columns=[key, "error"])
    cols = [c for c in (key, "error") if c in frame.columns]
    return frame[frame.error.notna()][cols]


def describe_failure(frame: pd.DataFrame, key: str = "address") -> str:
    """One-line summary of what went wrong in a collection run."""
    errors = collection_errors(frame, key=key)
    if not len(errors):
        return "no recorded errors"
    counts = errors.error.value_counts()
    top = counts.index[0]
    return (
        f"{len(errors)} of {len(frame)} rows failed; most common ({counts.iloc[0]}x): "
        f"{top}"
    )


def load_progress(path: str | Path) -> pd.DataFrame:
    """Return what has already been collected, or an empty frame."""
    path = Path(path)
    if path.exists():
        try:
            return pd.read_parquet(path)
        except Exception:  # a truncated checkpoint should not kill the run
            return pd.DataFrame()
    return pd.DataFrame()


def save_progress(rows: Sequence[dict] | pd.DataFrame, path: str | Path) -> Path:
    """Write rows to parquet atomically, so a crash mid-write is survivable."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(list(rows))
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)
    return path


def resumable_map(
    items: Iterable[Any],
    fetch: Callable[[Any], dict],
    path: str | Path,
    key: str = "address",
    checkpoint_every: int = 200,
    progress: Callable[[Iterable], Iterable] | None = None,
    on_error: str = "record",
    retry_errors: bool = True,
    abort_after_consecutive_errors: int | None = 25,
) -> pd.DataFrame:
    """Apply ``fetch`` to every item, skipping work already on disk.

    Parameters
    ----------
    items
        The things to fetch (usually addresses).
    fetch
        ``item -> dict``. The returned dict must contain ``key``.
    path
        Parquet checkpoint file. Re-running the same call resumes from it.
    key
        Column identifying an item, used to work out what is already done.
    on_error
        ``"record"`` stores the exception text in an ``error`` column and keeps
        going; ``"raise"`` aborts (useful in tests).
    retry_errors
        Re-attempt items whose stored row is an error. Transient API failures
        (expired quota, a bad afternoon at the explorer) must not be baked in
        permanently: without this, a run that failed wholesale is indistinguishable
        from one that succeeded, and re-running it skips every address.
    abort_after_consecutive_errors
        Stop the run once this many items fail in a row, and raise with the last
        error. A systematic failure - wrong key, exhausted daily quota,
        unsupported chain - fails on every item, and grinding through thousands
        of addresses at the full retry-and-backoff cost turns a 15-second
        diagnosis into a day of wasted wall-clock. ``None`` disables the guard.

    Returns
    -------
    The full accumulated table, including rows from previous runs.
    """
    items = list(items)
    done = load_progress(path)
    rows: list[dict] = done.to_dict("records") if len(done) else []

    if len(done) and key in done:
        if retry_errors and "error" in done.columns:
            failed = set(done[done.error.notna()][key])
            already = set(done[done.error.isna()][key])
            # Drop the stale error rows so the retry replaces rather than duplicates.
            rows = [r for r in rows if r.get(key) not in failed]
        else:
            already = set(done[key])
    else:
        already = set()

    todo = [i for i in items if i not in already]
    iterator = progress(todo) if progress else todo

    completed = 0
    consecutive_errors = 0
    last_error = ""
    for item in iterator:
        try:
            row = fetch(item)
            consecutive_errors = 0
        except Exception as exc:  # noqa: BLE001 - collection must be resilient
            if on_error == "raise":
                save_progress(rows, path)
                raise
            last_error = str(exc)
            row = {key: item, "error": last_error}
            consecutive_errors += 1
        rows.append(row)
        completed += 1
        if checkpoint_every and completed % checkpoint_every == 0:
            save_progress(rows, path)

        if (
            abort_after_consecutive_errors
            and consecutive_errors >= abort_after_consecutive_errors
        ):
            save_progress(rows, path)
            raise CollectionAborted(
                f"aborting: {consecutive_errors} consecutive failures, so this is "
                f"a systematic problem rather than bad luck.\n"
                f"Last error: {last_error}\n"
                f"Progress saved to {path}; fix the cause and re-run the same "
                f"command - failed rows are retried automatically."
            )

    save_progress(rows, path)
    return pd.DataFrame(rows)


def write_json(obj: Any, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))
    return path


def read_parquet_or_die(path: str | Path, stage_hint: str) -> pd.DataFrame:
    """Load a required input, with a message naming the stage that builds it."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found — run `sybilfpr {stage_hint}` first."
        )
    return pd.read_parquet(path)
