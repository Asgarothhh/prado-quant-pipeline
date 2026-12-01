"""Purged K-fold cross-validation for overlapping financial labels (AFML 7.3).

Polars-first implementation. Datetime labels are represented explicitly:

* ``X`` may be a Polars DataFrame with a sorted ``timestamp`` column.
* ``t1`` is a Polars DataFrame with ``timestamp`` (event start) and ``t1``
  (event end) columns.
* If no timestamp column is used, ``t1`` may instead be a one-dimensional
  integer array/Series of positional end bars.

``split`` yields NumPy row positions, as expected by scikit-learn. The splitter
never passes timestamps or Polars objects to an estimator.

Purging removes a training event if its inclusive lifespan overlaps the union
of the test events' lifespans. Forward embargo then removes the configured
number of observations immediately after the final test-label end position.
"""

from __future__ import annotations

import math
import numbers
from typing import Any, Iterator

import numpy as np
import polars as pl

__all__ = ["PurgedKFold"]

TIMESTAMP_COL = "timestamp"
T1_COL = "t1"


def _sample_size(X: Any) -> int:
    """Return the number of rows without materialising feature data."""
    if isinstance(X, pl.DataFrame):
        return X.height
    if isinstance(X, pl.Series):
        return len(X)
    shape = getattr(X, "shape", None)
    if shape is not None and len(shape) >= 1:
        return int(shape[0])
    try:
        return len(X)
    except TypeError as exc:
        raise TypeError("X must be a Polars object or a row-oriented array-like object.") from exc


def _is_datetime_dtype(dtype: pl.DataType) -> bool:
    return dtype == pl.Date or dtype.base_type() is pl.Datetime


def _as_datetime(series: pl.Series, name: str) -> pl.Series:
    if series.null_count():
        raise ValueError(f"{name} contains null timestamps.")
    if series.dtype == pl.Date:
        return series.cast(pl.Datetime("ns"))
    if series.dtype.base_type() is pl.Datetime:
        return series.cast(pl.Datetime("ns", time_zone=series.dtype.time_zone))
    raise TypeError(f"{name} must have Polars Date or Datetime dtype; got {series.dtype}.")


def _time_ns(series: pl.Series) -> np.ndarray:
    """Convert Date/Datetime values to comparable epoch nanoseconds."""
    normalized = _as_datetime(series, series.name)
    return normalized.cast(pl.Int64).to_numpy().astype(np.int64, copy=False)


def _time_zone(series: pl.Series) -> str | None:
    if series.dtype == pl.Date:
        return None
    if series.dtype.base_type() is pl.Datetime:
        return series.dtype.time_zone
    raise TypeError(f"{series.name} must be a Date or Datetime column.")


def _sample_timestamps(X: Any, timestamp_col: str | None) -> pl.Series | None:
    """Get the optional time grid from X; otherwise the grid is positional."""
    if timestamp_col is None:
        return None
    if isinstance(X, pl.DataFrame):
        if timestamp_col not in X.columns:
            return None
        result = _as_datetime(X.get_column(timestamp_col), f"X.{timestamp_col}")
    elif isinstance(X, pl.Series) and _is_datetime_dtype(X.dtype):
        result = _as_datetime(X, X.name or timestamp_col)
    else:
        return None

    values = _time_ns(result)
    if values.size > 1 and np.any(values[1:] <= values[:-1]):
        raise ValueError(
            f"X.{timestamp_col} must be strictly increasing with no duplicate timestamps."
        )
    return result


def _integer_end_positions(values: Any, n: int, name: str = "t1") -> np.ndarray:
    """Validate end bars supplied as integer positions, aligned row by row."""
    if isinstance(values, pl.Series):
        if values.null_count():
            raise ValueError(f"{name} contains null values.")
        raw = values.to_numpy()
    else:
        raw = np.asarray(values)

    if raw.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {raw.shape}.")
    if raw.shape[0] != n:
        raise ValueError(f"{name} must have one end position per X row ({n}), got {raw.shape[0]}.")
    if raw.dtype.kind not in "iu":
        raise TypeError(f"{name} must contain integer end positions, got dtype {raw.dtype}.")

    if np.any(raw >= n):
        first = int(np.flatnonzero(raw >= n)[0])
        raise ValueError(f"t1 end position at row {first} is outside X (n_rows={n}).")
    if np.any(raw < 0):
        first = int(np.flatnonzero(raw < 0)[0])
        raise ValueError(f"t1 end position at row {first} is negative.")

    ends = np.asarray(raw, dtype=np.int64)
    starts = np.arange(n, dtype=np.int64)
    if np.any(ends < starts):
        first = int(np.flatnonzero(ends < starts)[0])
        raise ValueError(f"t1 end position precedes event start at row {first}: {ends[first]} < {first}.")
    return ends


def _datetime_end_positions(
    grid: pl.Series,
    t1: pl.DataFrame,
    *,
    timestamp_col: str,
    t1_end_col: str,
) -> np.ndarray:
    """Align timestamp-labelled event ends to X's time grid by event start."""
    missing = {timestamp_col, t1_end_col}.difference(t1.columns)
    if missing:
        raise ValueError(f"t1 is missing required columns: {sorted(missing)}.")
    if t1.height != len(grid):
        raise ValueError(f"t1 must have one row per X observation ({len(grid)}), got {t1.height}.")

    starts = _as_datetime(t1.get_column(timestamp_col), f"t1.{timestamp_col}")
    end_raw = t1.get_column(t1_end_col)
    if end_raw.dtype == pl.Null:
        ends = pl.Series(t1_end_col, [None] * t1.height, dtype=starts.dtype)
    elif end_raw.dtype == pl.Date:
        ends = end_raw.cast(pl.Datetime("ns"))
    elif end_raw.dtype.base_type() is pl.Datetime:
        ends = end_raw.cast(pl.Datetime("ns", time_zone=end_raw.dtype.time_zone))
    else:
        raise TypeError(
            f"t1.{t1_end_col} must contain Date/Datetime event ends; got {end_raw.dtype}."
        )

    start_tz = _time_zone(starts)
    end_tz = _time_zone(ends)
    grid_tz = _time_zone(grid)
    if (start_tz is None) != (grid_tz is None):
        raise ValueError(
            f"X timestamp timezone ({grid_tz}) and t1 start timezone ({start_tz}) "
            "must both be timezone-aware or both timezone-naive."
        )
    if (end_tz is None) != (grid_tz is None):
        raise ValueError(
            f"X timestamp timezone ({grid_tz}) and t1 end timezone ({end_tz}) "
            "must both be timezone-aware or both timezone-naive."
        )

    grid_ns = _time_ns(grid)
    starts_ns = _time_ns(starts)
    if np.unique(starts_ns).size != starts_ns.size:
        raise ValueError("t1 contains duplicate event start timestamps.")

    row_positions = np.searchsorted(grid_ns, starts_ns, side="left")
    if np.any(row_positions >= grid_ns.size) or not np.array_equal(grid_ns[row_positions], starts_ns):
        raise ValueError("t1 start timestamps must match X timestamps exactly.")

    ends_ns = np.zeros(t1.height, dtype=np.int64)
    has_end = ends.is_not_null().to_numpy()
    if has_end.any():
        ends_ns[has_end] = _time_ns(ends.filter(pl.Series("__valid", has_end)))
        bad = has_end & (ends_ns < starts_ns)
        if bad.any():
            row = int(np.flatnonzero(bad)[0])
            raise ValueError(
                f"t1 end precedes event start at t1 row {row}: "
                f"{ends[row]!r} < {starts[row]!r}."
            )

    end_by_t1_row = np.full(t1.height, len(grid) - 1, dtype=np.int64)
    if has_end.any():
        end_by_t1_row[has_end] = (
            np.searchsorted(grid_ns, ends_ns[has_end], side="right") - 1
        )

    end_positions = np.empty(len(grid), dtype=np.int64)
    end_positions[row_positions] = end_by_t1_row
    return end_positions


def _end_positions(
    X: Any,
    t1: Any | None,
    n: int,
    *,
    timestamp_col: str | None,
    t1_end_col: str,
) -> np.ndarray:
    """Map each event end to an inclusive row position in X."""
    if t1 is None:
        return np.arange(n, dtype=np.int64)

    grid = _sample_timestamps(X, timestamp_col)
    if isinstance(t1, pl.DataFrame):
        start_col = timestamp_col or TIMESTAMP_COL
        if grid is None:
            if start_col not in t1.columns:
                raise ValueError(
                    f"t1 must contain {start_col!r} when X has no timestamp column."
                )
            # With an unlabelled X (for example a NumPy matrix or a Polars frame
            # containing features only), t1 supplies the chronological row grid.
            # Its rows are assumed to be in the same order as X.
            grid = _as_datetime(t1.get_column(start_col), f"t1.{start_col}")
            grid_ns = _time_ns(grid)
            if grid_ns.size > 1 and np.any(grid_ns[1:] <= grid_ns[:-1]):
                raise ValueError(
                    f"t1.{start_col} must be strictly increasing when X has no timestamp column."
                )
        return _datetime_end_positions(
            grid,
            t1,
            timestamp_col=start_col,
            t1_end_col=t1_end_col,
        )

    if isinstance(t1, pl.Series) and _is_datetime_dtype(t1.dtype):
        if grid is None:
            raise ValueError("datetime t1 requires X to contain a Date/Datetime timestamp column.")
        if len(t1) != n:
            raise ValueError(f"t1 must have one end time per X row ({n}), got {len(t1)}.")
        ends = _as_datetime(t1, "t1")
        if (_time_zone(ends) is None) != (_time_zone(grid) is None):
            raise ValueError("X timestamps and t1 end timestamps must both be timezone-aware or both naive.")
        grid_ns = _time_ns(grid)
        start_ns = grid_ns
        end_ns = _time_ns(ends)
        bad = end_ns < start_ns
        if bad.any():
            row = int(np.flatnonzero(bad)[0])
            raise ValueError(f"t1 end precedes event start at row {row}.")
        return np.searchsorted(grid_ns, end_ns, side="right").astype(np.int64) - 1

    return _integer_end_positions(t1, n)


def _make_group_labels(n: int, n_splits: int) -> np.ndarray:
    """Assign contiguous folds, matching ``numpy.array_split`` sizing."""
    q, r = divmod(n, n_splits)
    sizes = np.full(n_splits, q, dtype=np.int64)
    sizes[:r] += 1
    labels = np.empty(n, dtype=np.int64)
    start = 0
    for fold, size in enumerate(sizes):
        stop = start + int(size)
        labels[start:stop] = fold
        start = stop
    return labels


def _train_mask(
    start_pos: np.ndarray,
    end_pos: np.ndarray,
    blocks: list[tuple[int, int]],
    embargo: int,
) -> np.ndarray:
    """Return rows whose event intervals neither overlap test labels nor embargo.

    For a test block ``[s, e]``, the union of test-event lifespans ends at
    ``max(e, max(end_pos[s:e+1]))``. Training intervals intersecting that union
    are purged. The embargo then excludes the next ``embargo`` row positions.
    """
    n = start_pos.size
    keep = np.ones(n, dtype=bool)
    for block_start, block_end in blocks:
        if not (0 <= block_start <= block_end < n):
            raise ValueError(f"invalid test block ({block_start}, {block_end}) for n={n}.")
        test_label_end = max(block_end, int(np.max(end_pos[block_start:block_end + 1])))

        overlaps = (start_pos <= test_label_end) & (end_pos >= block_start)
        keep &= ~overlaps

        embargo_start = test_label_end + 1
        embargo_stop = min(n, embargo_start + embargo)
        if embargo_start < embargo_stop:
            keep[embargo_start:embargo_stop] = False
    return keep


class PurgedKFold:
    """Purged, forward-embargoed K-fold splitter for overlapping labels.

    Parameters
    ----------
    n_splits : int, default 5
        Number of contiguous folds (at least 2).
    t1 : Polars DataFrame, Polars Series, or integer array-like, optional
        Event end per observation. Preferred datetime form is a DataFrame with
        ``timestamp`` (event start) and ``t1`` (event end). Null end timestamps
        mean that the event extends to the last observation. A one-dimensional
        integer Series/array gives inclusive end positions. If omitted, each
        observation is treated as a one-row event.
    embargo_pct : float, default 0.0
        Forward embargo as a fraction of the full sample length.
    timestamp_col : str or None, default "timestamp"
        Timestamp column in a Polars ``X`` DataFrame. Set to ``None`` to use
        positional event ends only.
    t1_end_col : str, default "t1"
        Event-end column in the datetime ``t1`` DataFrame.

    Notes
    -----
    Duck-types the scikit-learn splitter protocol (``split``, ``get_n_splits``).
    ``split`` returns NumPy row positions. The timestamp column is used only
    for aligning event lifespans and is not included in any estimator features
    by this splitter.
    """

    def __init__(
        self,
        n_splits: int = 5,
        t1: pl.DataFrame | pl.Series | np.ndarray | None = None,
        embargo_pct: float = 0.0,
        timestamp_col: str | None = TIMESTAMP_COL,
        t1_end_col: str = T1_COL,
    ) -> None:
        if isinstance(n_splits, (bool, np.bool_)) or not isinstance(n_splits, numbers.Integral) or n_splits < 2:
            raise ValueError(f"n_splits must be an integer >= 2, got {n_splits!r}.")
        if isinstance(embargo_pct, (bool, np.bool_)) or not isinstance(embargo_pct, numbers.Real):
            raise ValueError(f"embargo_pct must be a real number in [0, 1), got {embargo_pct!r}.")
        if not math.isfinite(float(embargo_pct)) or not 0.0 <= float(embargo_pct) < 1.0:
            raise ValueError(f"embargo_pct must be finite and in [0, 1), got {embargo_pct!r}.")
        if timestamp_col is not None and (not isinstance(timestamp_col, str) or not timestamp_col):
            raise ValueError("timestamp_col must be a non-empty string or None.")
        if not isinstance(t1_end_col, str) or not t1_end_col:
            raise ValueError("t1_end_col must be a non-empty string.")

        # Store constructor parameters unchanged for sklearn.clone compatibility.
        self.n_splits = n_splits
        self.t1 = t1
        self.embargo_pct = embargo_pct
        self.timestamp_col = timestamp_col
        self.t1_end_col = t1_end_col

    def get_n_splits(self, X: Any = None, y: Any = None, groups: Any = None) -> int:
        """Return the configured number of folds.

        ``X``, ``y`` and ``groups`` are optional scikit-learn compatibility arguments.
        """
        return int(self.n_splits)

    def split(
        self,
        X: Any,
        y: Any = None,
        groups: Any = None,
        t1: pl.DataFrame | pl.Series | np.ndarray | None = None,
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield ``(train_positions, test_positions)`` for each fold.

        ``t1`` passed to ``split`` overrides the constructor's ``t1``.
        ``X`` may be a Polars DataFrame or any row-oriented array-like object.
        """
        n = _sample_size(X)
        if n < self.n_splits:
            raise ValueError(f"n_samples ({n}) must be >= n_splits ({self.n_splits}).")

        event_ends = self.t1 if t1 is None else t1
        end_pos = _end_positions(
            X,
            event_ends,
            n,
            timestamp_col=self.timestamp_col,
            t1_end_col=self.t1_end_col,
        )

        # Embargo length follows the original convention, avoiding ceil noise
        # around decimal products such as 0.07 * 100.
        embargo = int(math.ceil(round(float(self.embargo_pct) * n, 9))) if self.embargo_pct else 0
        return self._iter(n, end_pos, embargo)

    def _iter(
        self,
        n: int,
        end_pos: np.ndarray,
        embargo: int,
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        labels = _make_group_labels(n, int(self.n_splits))
        all_pos = np.arange(n, dtype=np.int64)
        start_pos = all_pos

        for fold in range(int(self.n_splits)):
            test_mask = labels == fold
            test_pos = all_pos[test_mask]
            blocks = [(int(test_pos[0]), int(test_pos[-1]))]
            train_mask = _train_mask(start_pos, end_pos, blocks, embargo)
            train_mask &= ~test_mask

            if not train_mask.any():
                raise ValueError(
                    f"fold {fold} retains 0 training observations after purge and embargo; "
                    f"n_samples={n}, n_splits={self.n_splits}. Lengthen the sample, shorten the "
                    "label horizon, reduce embargo_pct or n_splits."
                )

            yield all_pos[train_mask], test_pos
