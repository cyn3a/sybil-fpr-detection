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

    Returns
    -------
    The full accumulated table, including rows from previous runs.
    """
    items = list(items)
    done = load_progress(path)
    already = set(done[key]) if len(done) and key in done else set()
    rows: list[dict] = done.to_dict("records") if len(done) else []

    todo = [i for i in items if i not in already]
    iterator = progress(todo) if progress else todo

    completed = 0
    for item in iterator:
        try:
            row = fetch(item)
        except Exception as exc:  # noqa: BLE001 - collection must be resilient
            if on_error == "raise":
                save_progress(rows, path)
                raise
            row = {key: item, "error": str(exc)}
        rows.append(row)
        completed += 1
        if checkpoint_every and completed % checkpoint_every == 0:
            save_progress(rows, path)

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
