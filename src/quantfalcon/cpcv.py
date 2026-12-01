"""Internal implementation of Combinatorial Purged Cross-Validation for Polars.

Import from the package's public ``quantowl.cv`` API rather than this private
module.  This module is a splitter + path-map only: it does not calculate
returns, PnL, or compound backtest paths.

The input timeline may be supplied as a Polars DataFrame with an explicit
``timestamp`` column, or as an array-like object with positional observations.
For timestamped data, event lifespans are supplied as a Polars DataFrame with
columns ``timestamp`` (event start) and ``t1`` (event end).  For positional
data, ``t1`` may instead be a one-dimensional array/Series of integer end
positions.
"""

from __future__ import annotations

import itertools
import math
import numbers
import warnings
from dataclasses import dataclass
from typing import Iterator

import numpy as np
import numpy.typing as npt
import polars as pl

__all__ = ["CombinatorialPurgedCV", "CPCVPaths", "make_t1"]

_Base = object

_INT_DTYPES = {
    pl.Int8, pl.Int16, pl.Int32, pl.Int64,
    pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64,
}


def _require_int(name: str, value: object, *, minimum: int | None = None) -> int:
    """Accept integer scalars and integral floats; reject bool and silent truncation."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer, got {value!r}.")
    if isinstance(value, numbers.Integral):
        result = int(value)
    elif isinstance(value, (float, np.floating)) and math.isfinite(float(value)) and float(value).is_integer():
        result = int(value)
    else:
        raise ValueError(f"{name} must be an integer, got {value!r}.")
    if minimum is not None and result < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}.")
    return result


def _is_datetime_dtype(dtype: pl.DataType) -> bool:
    return isinstance(dtype, pl.Datetime)


def _series_kind(series: pl.Series, name: str) -> tuple[str, bool]:
    """Return (kind, timezone-aware) for supported timestamp/position columns."""
    if _is_datetime_dtype(series.dtype):
        return "datetime", getattr(series.dtype, "time_zone", None) is not None
    if series.dtype in _INT_DTYPES:
        return "integer", False
    raise ValueError(
        f"{name} must have a Polars Datetime or integer dtype; got {series.dtype}."
    )


def _series_values(series: pl.Series, name: str) -> tuple[np.ndarray, str, bool]:
    """Convert a non-null Datetime/integer Series to comparable int64 values."""
    if series.null_count():
        rows = np.flatnonzero(series.is_null().to_numpy())[:5].tolist()
        raise ValueError(f"{name} contains null values at row positions {rows}.")
    kind, aware = _series_kind(series, name)
    if kind == "datetime":
        # Epoch nanoseconds put different timezone-aware zones on the same UTC timeline.
        values = series.dt.epoch(time_unit="ns").to_numpy()
        return np.asarray(values, dtype=np.int64), kind, aware
    try:
        values = series.cast(pl.Int64, strict=True).to_numpy()
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} values cannot be represented as signed int64 positions.") from exc
    return np.asarray(values, dtype=np.int64), kind, aware


def _check_sorted_unique(values: np.ndarray, name: str) -> None:
    if values.size > 1 and np.any(values[1:] <= values[:-1]):
        raise ValueError(f"{name} must be strictly increasing and unique.")


def make_t1(
    index: pl.Series | npt.ArrayLike,
    horizon: int,
    *,
    timestamp_col: str = "timestamp",
    end_col: str = "t1",
) -> pl.DataFrame:
    """Build an event-end table for a fixed holding period.

    ``index[i]`` is mapped to ``index[i + horizon]``.  The final ``horizon``
    observations are clipped to the last available observation, matching the
    original quantowl helper.

    Returns a Polars DataFrame with ``timestamp_col`` and ``end_col``.  The
    input may be a Polars Series or a one-dimensional array-like of datetime or
    integer labels.
    """
    h = _require_int("horizon", horizon, minimum=1)
    if not isinstance(timestamp_col, str) or not timestamp_col:
        raise ValueError("timestamp_col must be a non-empty string.")
    if not isinstance(end_col, str) or not end_col or end_col == timestamp_col:
        raise ValueError("end_col must be a non-empty name different from timestamp_col.")

    if isinstance(index, pl.Series):
        labels = index.rename(timestamp_col)
    else:
        arr = np.asarray(index)
        if arr.ndim != 1:
            raise ValueError(f"index must be one-dimensional, got shape {arr.shape}.")
        labels = pl.Series(timestamp_col, arr)

    values, _, _ = _series_values(labels, "index")
    _check_sorted_unique(values, "index")
    n = len(labels)
    if n == 0:
        ends = labels.clone().rename(end_col)
    else:
        end_pos = np.minimum(np.arange(n, dtype=np.int64) + min(h, n), n - 1)
        ends = labels.gather(pl.Series(end_pos, dtype=pl.UInt32)).rename(end_col)
    return pl.DataFrame([labels, ends])


def _sample_index(
    X: object,
    timestamp_col: str | None = "timestamp",
) -> tuple[int, pl.Series, bool]:
    """Return sample count, output index Series, and whether it is positional."""
    if type(X).__module__.split(".", 1)[0] == "pandas":
        raise TypeError("Pandas inputs are not supported; pass a Polars DataFrame or NumPy array.")
    if isinstance(X, pl.DataFrame):
        n = X.height
        if timestamp_col is None:
            return n, pl.Series("position", np.arange(n, dtype=np.int64)), True
        if timestamp_col not in X.columns:
            raise ValueError(
                f"X has no timestamp column {timestamp_col!r}; pass timestamp_col=None "
                "for positional splitting."
            )
        labels = X.get_column(timestamp_col)
        values, _, _ = _series_values(labels, f"X[{timestamp_col!r}]")
        _check_sorted_unique(values, f"X[{timestamp_col!r}]")
        return n, labels.clone(), False

    if isinstance(X, pl.Series):
        n = len(X)
    else:
        shape = getattr(X, "shape", None)
        if shape is not None:
            if len(shape) == 0:
                raise TypeError("X must have a sample dimension.")
            n = int(shape[0])
        else:
            try:
                n = len(X)  # type: ignore[arg-type]
            except TypeError as exc:
                raise TypeError(
                    f"X must be a Polars DataFrame/Series or array-like with a length; "
                    f"got {type(X).__name__}."
                ) from exc
    return n, pl.Series("position", np.arange(n, dtype=np.int64)), True


def _position_end_array(t1: pl.Series | npt.ArrayLike, n: int) -> np.ndarray:
    """Validate an end-position vector aligned positionally with X."""
    if isinstance(t1, pl.Series):
        if t1.dtype not in _INT_DTYPES:
            raise ValueError(
                "positional t1 Series must have an integer dtype; for timestamp event ends "
                "pass a DataFrame with timestamp and t1 columns."
            )
        if t1.null_count():
            raise ValueError("t1 contains null end positions.")
        raw = t1.cast(pl.Int64, strict=True).to_numpy()
    else:
        raw = np.asarray(t1)
    if raw.ndim != 1 or raw.shape[0] != n:
        raise ValueError(f"positional t1 must have shape ({n},), got {raw.shape}.")
    if raw.dtype.kind not in "iu":
        raise ValueError("positional t1 must contain integer end positions.")
    if raw.dtype.kind == "u" and raw.size and np.any(raw > np.iinfo(np.int64).max):
        raise ValueError("positional t1 contains values outside int64 range.")
    end = np.asarray(raw, dtype=np.int64)
    starts = np.arange(n, dtype=np.int64)
    early = np.flatnonzero(end < starts)
    if early.size:
        raise ValueError(f"t1 ends before the event start at row positions {early[:5].tolist()}.")
    return np.minimum(end, max(n - 1, 0))


def _end_positions(
    index: pl.Series,
    t1: pl.DataFrame | pl.Series | npt.ArrayLike | None,
    *,
    positional: bool,
    timestamp_col: str = "timestamp",
    end_col: str = "t1",
) -> npt.NDArray[np.int_]:
    """Resolve event ends to positions in X, rejecting ambiguous/misaligned t1."""
    n = len(index)
    if t1 is None:
        warnings.warn(
            "t1 is None: purging is skipped and every observation is treated as a "
            "one-bar event, so overlapping labels can leak across the train/test "
            "boundary. The embargo is still applied. Pass t1 (see make_t1) to purge.",
            UserWarning,
            stacklevel=3,
        )
        return np.arange(n, dtype=np.int64)

    if not isinstance(t1, pl.DataFrame):
        return _position_end_array(t1, n)

    if positional:
        start_col = "position" if "position" in t1.columns else timestamp_col
    else:
        start_col = timestamp_col
    if start_col not in t1.columns or end_col not in t1.columns:
        raise ValueError(
            f"t1 DataFrame must contain {start_col!r} and {end_col!r} columns."
        )
    starts_s = t1.get_column(start_col)
    ends_s = t1.get_column(end_col)
    x_values, x_kind, x_aware = _series_values(index, "X index")
    t1_starts, start_kind, start_aware = _series_values(starts_s, f"t1[{start_col!r}]")
    t1_ends, end_kind, end_aware = _series_values(ends_s, f"t1[{end_col!r}]")

    if start_kind != x_kind or end_kind != x_kind:
        raise ValueError(
            "X timestamps/positions and t1 start/end columns must use the same kind "
            "(all Datetime or all integer)."
        )
    if x_kind == "datetime" and (
        start_aware != x_aware or end_aware != x_aware
    ):
        raise ValueError(
            "X timestamp, t1 start and t1 end must all be timezone-aware or all naive. "
            "Convert them consistently with Polars datetime timezone operations."
        )
    _check_sorted_unique(x_values, "X index")
    if t1_starts.size > 1 and np.unique(t1_starts).size != t1_starts.size:
        raise ValueError("t1 start column must be unique.")

    # Extra rows outside the X span are harmless. Extra keys inside the span
    # indicate that t1 was built on a denser timeline and would shrink horizons.
    if n and t1_starts.size:
        interior = t1_starts[(t1_starts > x_values[0]) & (t1_starts < x_values[-1])]
        if interior.size:
            extras = np.setdiff1d(interior, x_values, assume_unique=False)
            if extras.size:
                raise ValueError(
                    f"t1 was built for a denser sample than X: {extras.size} of its "
                    "start timestamps fall between X timestamps. Rebuild t1 for "
                    "this X so label horizons are not shortened in positional space."
                )

    order = np.argsort(t1_starts, kind="stable")
    sorted_starts = t1_starts[order]
    loc = np.searchsorted(sorted_starts, x_values, side="left")
    in_bounds = loc < sorted_starts.size
    present = np.zeros(n, dtype=bool)
    if np.any(in_bounds):
        present[in_bounds] = sorted_starts[loc[in_bounds]] == x_values[in_bounds]
    if not np.all(present):
        missing = np.flatnonzero(~present)[:5].tolist()
        raise ValueError(
            f"t1 must provide an event end for every X observation; missing X row positions {missing}."
        )
    aligned_ends = t1_ends[order[loc]]
    early = aligned_ends < x_values
    if np.any(early):
        bad = np.flatnonzero(early)[:3]
        shown = ", ".join(
            f"{index[i]!s} -> {ends_s[order[loc[i]]]!s}" for i in bad
        )
        raise ValueError(
            f"t1 precedes the event start for {int(early.sum())} rows; first: {shown}."
        )

    pos = np.searchsorted(x_values, aligned_ends, side="left")
    end_pos = np.clip(pos, 0, max(n - 1, 0)).astype(np.int64)
    return np.maximum(end_pos, np.arange(n, dtype=np.int64))


def _make_group_labels(n_samples: int, n_groups: int) -> npt.NDArray[np.int_]:
    """Assign positions to contiguous groups; the remainder belongs to the last group."""
    block = n_samples // n_groups
    labels = np.arange(n_samples, dtype=np.int64) // block
    labels[labels >= n_groups] = n_groups - 1
    return labels


def _contiguous_blocks(
    group_labels: npt.NDArray[np.int_], groups: tuple[int, ...]
) -> list[tuple[int, int]]:
    """Return inclusive positional spans for selected groups, merging adjacent runs."""
    in_test = np.isin(group_labels, groups)
    if not in_test.any():
        return []
    edges = np.flatnonzero(np.diff(in_test.astype(np.int8)))
    starts = np.r_[0, edges + 1]
    ends = np.r_[edges, len(in_test) - 1]
    return [(int(s), int(e)) for s, e in zip(starts, ends) if in_test[s]]


def _train_mask(
    start_pos: npt.NDArray[np.int_],
    end_pos: npt.NDArray[np.int_],
    test_blocks: list[tuple[int, int]],
    embargo: int,
    anchor: str,
) -> npt.NDArray[np.bool_]:
    """Mask training observations surviving interval purge and forward embargo."""
    remove = np.zeros(start_pos.shape, dtype=bool)
    for b0, b1 in test_blocks:
        label_end = int(end_pos[b0 : b1 + 1].max())
        # Purge any training event whose [start, end] intersects [b0, label_end].
        remove |= (end_pos >= b0) & (start_pos <= label_end)
        if embargo:
            anchor_pos = label_end if anchor == "label_end" else b1
            remove |= (start_pos > anchor_pos) & (start_pos <= anchor_pos + embargo)
    return ~remove


@dataclass(frozen=True)
class CPCVPaths:
    """Combinatorial path map. Columns are paths; values identify simulation IDs."""

    is_test: npt.NDArray[np.bool_]
    paths: npt.NDArray[np.int_]
    path_folds: npt.NDArray[np.int_]
    index: pl.Series
    n_sims: int
    n_paths: int

    def combine(self, pred: npt.NDArray) -> npt.NDArray:
        """Gather simulation predictions into complete out-of-sample paths."""
        pred = np.asarray(pred)
        expected = (self.paths.shape[0], self.n_sims)
        if pred.ndim != 2 or pred.shape != expected:
            raise ValueError(
                f"pred must be a 2-D array of shape {expected}, got shape {pred.shape}."
            )
        rows = np.arange(pred.shape[0])[:, None]
        return pred[rows, self.paths]

    def to_frame(self, pred: npt.NDArray) -> pl.DataFrame:
        """Combine predictions and return a Polars frame with an explicit index column."""
        combined = self.combine(pred)
        if self.index.name in {f"path_{p}" for p in range(self.n_paths)}:
            raise ValueError("index column name collides with generated path column name.")
        data: dict[str, object] = {self.index.name or "position": self.index}
        for p in range(self.n_paths):
            data[f"path_{p}"] = combined[:, p]
        return pl.DataFrame(data)


class CombinatorialPurgedCV(_Base):
    """Combinatorial Purged Cross-Validation with forward embargo (AFML ch. 7)."""

    _VALID_ANCHORS = ("label_end", "test_end")

    def __init__(
        self,
        n_groups: int,
        n_test_groups: int,
        embargo_pct: float = 0.0,
        t1: pl.DataFrame | pl.Series | npt.ArrayLike | None = None,
        embargo_anchor: str = "label_end",
        min_train_size: int = 1,
        timestamp_col: str | None = "timestamp",
        end_col: str = "t1",
    ) -> None:
        self.n_groups = _require_int("n_groups", n_groups, minimum=2)
        self.n_test_groups = _require_int("n_test_groups", n_test_groups, minimum=1)
        if self.n_test_groups >= self.n_groups:
            raise ValueError(
                f"n_test_groups must satisfy 1 <= k < n_groups; "
                f"got k={n_test_groups!r}, n_groups={n_groups!r}."
            )
        if isinstance(embargo_pct, (bool, np.bool_)) or not math.isfinite(float(embargo_pct)) or not 0.0 <= float(embargo_pct) < 1.0:
            raise ValueError(f"embargo_pct must be finite and in [0, 1), got {embargo_pct!r}.")
        if embargo_anchor not in self._VALID_ANCHORS:
            raise ValueError(
                f"embargo_anchor must be one of {self._VALID_ANCHORS}, got {embargo_anchor!r}."
            )
        self.min_train_size = _require_int("min_train_size", min_train_size, minimum=0)
        if timestamp_col is not None and (not isinstance(timestamp_col, str) or not timestamp_col):
            raise ValueError("timestamp_col must be a non-empty string or None.")
        if not isinstance(end_col, str) or not end_col:
            raise ValueError("end_col must be a non-empty string.")
        self.embargo_pct = float(embargo_pct)
        self.t1 = t1
        self.embargo_anchor = embargo_anchor
        self.timestamp_col = timestamp_col
        self.end_col = end_col

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        """Number of simulations, C(n_groups, n_test_groups)."""
        return math.comb(self.n_groups, self.n_test_groups)

    def get_n_paths(self) -> int:
        """Number of fully sampled paths, C(n_groups - 1, n_test_groups - 1)."""
        return self.get_n_splits() * self.n_test_groups // self.n_groups

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(n_groups={self.n_groups}, "
            f"n_test_groups={self.n_test_groups}, embargo_pct={self.embargo_pct}, "
            f"embargo_anchor={self.embargo_anchor!r}, min_train_size={self.min_train_size}, "
            f"t1={'set' if self.t1 is not None else None}, "
            f"timestamp_col={self.timestamp_col!r})"
        )

    def _validate_n(self, n_samples: int) -> None:
        if n_samples < self.n_groups:
            raise ValueError(
                f"n_samples ({n_samples}) must be >= n_groups ({self.n_groups})."
            )

    def _embargo_size(self, n_samples: int) -> int:
        return math.ceil(round(self.embargo_pct * n_samples, 9)) if self.embargo_pct else 0

    def split(
        self,
        X,
        y=None,
        groups=None,
        t1: pl.DataFrame | pl.Series | npt.ArrayLike | None = None,
    ) -> Iterator[tuple[npt.NDArray[np.int_], npt.NDArray[np.int_]]]:
        """Yield positional ``(train_idx, test_idx)`` arrays for each simulation."""
        if groups is not None:
            warnings.warn(
                "groups is accepted for sklearn API compatibility but is never used: "
                "CombinatorialPurgedCV forms contiguous time groups from n_groups. "
                "Pass t1 to control label lifespans.",
                UserWarning,
                stacklevel=2,
            )
        effective_t1 = self.t1 if t1 is None else t1
        n, index, positional = _sample_index(X, self.timestamp_col)
        self._validate_n(n)
        end_pos = _end_positions(
            index,
            effective_t1,
            positional=positional,
            timestamp_col=self.timestamp_col or "timestamp",
            end_col=self.end_col,
        )
        # Validate all folds before returning the iterator, so configuration errors
        # are raised by split() itself rather than only when a consumer advances it.
        return iter(list(self._iter_splits(n, index, end_pos)))

    def _iter_splits(
        self,
        n: int,
        index: pl.Series,
        end_pos: npt.NDArray[np.int_],
    ) -> Iterator[tuple[npt.NDArray[np.int_], npt.NDArray[np.int_]]]:
        group_labels = _make_group_labels(n, self.n_groups)
        start_pos = np.arange(n, dtype=np.int64)
        embargo = self._embargo_size(n)
        all_idx = np.arange(n, dtype=np.int64)

        for combo in itertools.combinations(range(self.n_groups), self.n_test_groups):
            test_mask = np.isin(group_labels, combo)
            blocks = _contiguous_blocks(group_labels, combo)
            train_mask = _train_mask(
                start_pos, end_pos, blocks, embargo, self.embargo_anchor
            )
            train_mask &= ~test_mask
            n_train = int(train_mask.sum())
            if n_train < self.min_train_size:
                horizon = int((end_pos - start_pos).max()) if n else 0
                raise ValueError(
                    f"split with test groups {combo} retains {n_train} training "
                    f"observation(s) after purge and embargo, below "
                    f"min_train_size={self.min_train_size}. n_samples={n}, "
                    f"longest label horizon={horizon} bars, embargo={embargo} bars. "
                    "Lengthen the sample, shorten the label horizon, reduce "
                    "embargo_pct or n_test_groups, or pass min_train_size=0 "
                    "to allow degenerate folds."
                )
            yield all_idx[train_mask], all_idx[test_mask]

    def build_paths(
        self,
        X,
        t1: pl.DataFrame | pl.Series | npt.ArrayLike | None = None,
    ) -> CPCVPaths:
        """Build the simulation-to-path map; event lifespans do not affect its geometry."""
        n, index, _ = _sample_index(X, self.timestamp_col)
        self._validate_n(n)

        N, k = self.n_groups, self.n_test_groups
        group_labels = _make_group_labels(n, N)
        combos = list(itertools.combinations(range(N), k))
        n_sims = len(combos)
        n_paths = self.get_n_paths()

        is_test = np.zeros((n, n_sims), dtype=bool)
        is_test_group = np.zeros((N, n_sims), dtype=bool)
        for c, combo in enumerate(combos):
            is_test_group[list(combo), c] = True
            is_test[np.isin(group_labels, combo), c] = True

        degree = is_test_group.sum(axis=1)
        if not np.all(degree == n_paths):
            raise RuntimeError(
                "path-stitch precondition violated: every group must be a test fold "
                f"in exactly {n_paths} simulations, got {degree.tolist()}."
            )

        work = is_test_group.copy()
        path_folds = np.full((N, n_paths), -1, dtype=np.int64)
        for p in range(n_paths):
            for g in range(N):
                sim = int(work[g].argmax())
                path_folds[g, p] = sim
                work[g, sim] = False

        paths = np.full((n, n_paths), -1, dtype=np.int64)
        for g in range(N):
            paths[group_labels == g, :] = path_folds[g, :]

        return CPCVPaths(
            is_test=is_test,
            paths=paths,
            path_folds=path_folds,
            index=index,
            n_sims=n_sims,
            n_paths=n_paths,
        )
