from __future__ import annotations

import numpy as np
import polars as pl
from numpy.typing import ArrayLike, NDArray

from .bars import (
    _check_threshold,
    _float64_column,
    _refuse_ambiguous_naive_timestamps,
    _validate_timestamp_series,
)
from .jit import jit

__all__ = ["cusum_filter"]


@jit
def _cusum_events(y: NDArray[np.float64], h: float) -> NDArray[np.int64]:
    n = y.shape[0]
    events = np.empty(n, dtype=np.int64)
    k = 0
    s_pos = 0.0
    s_neg = 0.0

    for t in range(n):
        s_pos = max(0.0, s_pos + y[t])
        s_neg = min(0.0, s_neg + y[t])

        if s_neg < -h:
            s_neg = 0.0
            events[k] = t
            k += 1
        elif s_pos > h:
            s_pos = 0.0
            events[k] = t
            k += 1

    return events[:k]


def cusum_filter(
    data: pl.DataFrame | pl.Series | ArrayLike,
    threshold: float,
    *,
    is_returns: bool = False,
    value_col: str = "value",
    timestamp_col: str | None = "timestamp",
) -> pl.Series | NDArray[np.int64]:
    """Return CUSUM event timestamps for a DataFrame, otherwise event positions.

    For a DataFrame, ``value_col`` contains levels or returns. If
    ``timestamp_col`` is not None, timestamps are validated, stably sorted, and
    returned as a Polars Series. For a Polars Series or NumPy-like input, event
    positions are returned because Polars Series have no index.
    """
    h = _check_threshold(threshold)
    labels: pl.Series | None = None

    if isinstance(data, pl.DataFrame):
        if value_col not in data.columns:
            raise ValueError(f"value column {value_col!r} is missing.")
        frame = data
        if timestamp_col is not None:
            if timestamp_col not in frame.columns:
                raise ValueError(f"timestamp column {timestamp_col!r} is missing.")
            timestamp = frame.get_column(timestamp_col)
            _validate_timestamp_series(timestamp, timestamp_col)
            _refuse_ambiguous_naive_timestamps(timestamp)
            frame = frame.sort(timestamp_col, maintain_order=True)
            labels = frame.get_column(timestamp_col)
        x = _float64_column(frame, value_col)
    elif isinstance(data, pl.Series):
        if data.null_count():
            raise ValueError("series contains null values.")
        if not data.dtype.is_numeric():
            raise TypeError(f"series must be numeric; got {data.dtype}.")
        x = np.ascontiguousarray(data.cast(pl.Float64).to_numpy(), dtype=np.float64)
    else:
        x = np.asarray(data, dtype=np.float64)
        if x.ndim >= 2 and int(np.prod(x.shape[1:])) > 1:
            raise ValueError(
                f"series must be one-dimensional or one column, got shape {x.shape}."
            )
        x = x.reshape(-1)
        x = np.ascontiguousarray(x, dtype=np.float64)

    if not np.all(np.isfinite(x)):
        raise ValueError("series must be finite.")

    if is_returns:
        y = x
        offset = 0
    else:
        if x.shape[0] < 2:
            positions = np.empty(0, dtype=np.int64)
            return labels.gather(positions) if labels is not None else positions
        with np.errstate(over="ignore", invalid="ignore"):
            y = np.diff(x)
        offset = 1

    if not np.all(np.isfinite(y)):
        raise ValueError("series increments must be finite.")

    positions = _cusum_events(np.ascontiguousarray(y), h) + offset
    if labels is None:
        return positions.astype(np.int64, copy=False)
    return labels.gather(positions)
