"""Supervised-learning labels for financial data (AFML Chapter 3), Polars edition.

All public functions use Polars DataFrames/Series. Since Polars has no index,
market and event timestamps are explicit columns (default: ``timestamp``).
NumPy arrays are used only at the boundary to the Numba kernels.

Implemented:
* get_daily_vol: calendar one-day returns and exponentially weighted volatility.
* add_vertical_barrier: expiry timestamp for each event.
* get_events: triple-barrier event detection.
* get_bins / meta_labels: event returns and supervised labels.
* drop_labels: recursive removal of rare classes.
* trend_scanning_labels: forward trend-scanning labels.

The Numba kernels scan positions, not Python/Polars rows. Inputs are sorted
chronologically where the algorithm requires it. Returned DataFrames retain
the input timestamp column and do not use a hidden index.
"""

from __future__ import annotations

import math
import numbers
import warnings
from typing import Sequence

import numpy as np
import polars as pl
from numba import prange

from .jit import jit, pjit

__all__ = [
    "get_daily_vol",
    "add_vertical_barrier",
    "get_events",
    "get_bins",
    "meta_labels",
    "drop_labels",
    "trend_scanning_labels",
    "BARRIER_NAMES",
]

BARRIER_NAMES: tuple[str, ...] = ("none", "pt", "sl", "vertical")
_TIME_COL = "timestamp"
_INT64_MIN = np.iinfo(np.int64).min
_INT64_MAX = np.iinfo(np.int64).max
_DAY_NS = 86_400_000_000_000


def _require_frame(value: object, name: str) -> pl.DataFrame:
    if not isinstance(value, pl.DataFrame):
        raise TypeError(f"{name} must be a polars.DataFrame.")
    return value


def _datetime_dtype(series: pl.Series, name: str) -> str | None:
    dtype = series.dtype
    if dtype.base_type() != pl.Datetime:
        raise TypeError(f"{name} must have a Polars Datetime dtype, got {dtype!r}.")
    return dtype.time_zone


def _require_time_column(
    frame: pl.DataFrame, time_col: str, name: str = "frame"
) -> tuple[pl.Series, str | None]:
    _require_frame(frame, name)
    if time_col not in frame.columns:
        raise ValueError(f"{name} must contain a {time_col!r} column.")
    series = frame.get_column(time_col)
    tz = _datetime_dtype(series, f"{name}.{time_col}")
    if series.null_count():
        raise ValueError(f"{name}.{time_col} contains null timestamps.")
    return series, tz


def _time_to_ns(series: pl.Series, name: str = "timestamps") -> np.ndarray:
    """Convert a Polars Datetime Series to UTC/naive epoch nanoseconds."""
    tz = _datetime_dtype(series, name)
    if series.null_count():
        raise ValueError(f"{name} contains null timestamps.")
    out = (
        series.cast(pl.Datetime("ns", time_zone=tz))
        .cast(pl.Int64)
        .to_numpy()
    )
    return np.ascontiguousarray(out, dtype=np.int64)


def _time_to_ns_allow_null(series: pl.Series, name: str = "timestamps") -> np.ndarray:
    """Convert a Datetime Series to ns; nulls are represented by int64-min."""
    tz = _datetime_dtype(series, name)
    physical = (
        series.cast(pl.Datetime("ns", time_zone=tz))
        .cast(pl.Int64)
        .fill_null(_INT64_MIN)
    )
    return np.ascontiguousarray(physical.to_numpy(), dtype=np.int64)


def _datetime_series_from_ns(
    name: str, values: np.ndarray, time_zone: str | None
) -> pl.Series:
    """Build a Datetime[ns] Series, treating int64-min as a null timestamp."""
    vals = [None if int(value) == _INT64_MIN else int(value) for value in values]
    return pl.Series(name, vals, dtype=pl.Int64).cast(
        pl.Datetime("ns", time_zone=time_zone)
    )


def _as_datetime_series(values: pl.Series | Sequence, name: str) -> pl.Series:
    if isinstance(values, pl.Series):
        out = values.rename(name)
    else:
        values = list(values)
        if not values:
            return pl.Series(name, [], dtype=pl.Datetime("ns"))
        out = pl.Series(name, values)
    if out.dtype == pl.String:
        out = out.str.to_datetime(strict=True)
    _datetime_dtype(out, name)
    if out.null_count():
        raise ValueError(f"{name} contains null timestamps.")
    return out


def _check_same_timezone(left: str | None, right: str | None, left_name: str, right_name: str) -> None:
    if left != right:
        raise ValueError(
            f"{left_name} timezone ({left}) must match {right_name} timezone ({right}); "
            "convert one of them before calling."
        )


def _strictly_increasing(values: np.ndarray, name: str) -> None:
    if values.size > 1 and np.any(values[1:] <= values[:-1]):
        raise ValueError(f"{name} must be strictly increasing with no duplicate timestamps.")


def _float_values(series: pl.Series, name: str, *, allow_leading_nan: bool = False) -> np.ndarray:
    try:
        values = series.cast(pl.Float64, strict=True).fill_null(float("nan")).to_numpy()
    except Exception as exc:
        raise TypeError(f"{name} must be convertible to Float64.") from exc
    values = np.ascontiguousarray(values, dtype=np.float64)
    if allow_leading_nan:
        finite = np.isfinite(values)
        if np.isinf(values).any() or (
            finite.any() and not finite[int(np.argmax(finite)):].all()
        ):
            raise ValueError(f"{name} must contain only finite values after its leading missing values.")
    elif not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must contain only finite values.")
    return values


def _market_arrays(
    close: pl.DataFrame,
    time_col: str,
    price_col: str,
) -> tuple[pl.Series, str | None, np.ndarray, np.ndarray]:
    close = _require_frame(close, "close")
    if price_col not in close.columns:
        raise ValueError(f"close must contain a {price_col!r} column.")
    times, tz = _require_time_column(close, time_col, "close")
    time_ns = _time_to_ns(times, f"close.{time_col}")
    _strictly_increasing(time_ns, f"close.{time_col}")
    px = _float_values(close.get_column(price_col), f"close.{price_col}")
    if np.any(px <= 0.0):
        raise ValueError(f"close.{price_col} must contain strictly positive prices.")
    return times, tz, time_ns, px


def _aligned_values(
    frame: pl.DataFrame,
    query_ns: np.ndarray,
    value_col: str,
    time_col: str,
    frame_name: str,
    *,
    require_all: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Label-align one column by timestamp; source rows may be unsorted."""
    frame = _require_frame(frame, frame_name)
    if value_col not in frame.columns:
        raise ValueError(f"{frame_name} must contain a {value_col!r} column.")
    times, _ = _require_time_column(frame, time_col, frame_name)
    source_ns = _time_to_ns(times, f"{frame_name}.{time_col}")
    if source_ns.size:
        order = np.argsort(source_ns, kind="stable")
        sorted_ns = source_ns[order]
        if sorted_ns.size > 1 and np.any(sorted_ns[1:] == sorted_ns[:-1]):
            raise ValueError(f"{frame_name}.{time_col} must be unique.")
        try:
            raw_values = (
                frame.get_column(value_col)
                .cast(pl.Float64, strict=True)
                .fill_null(float("nan"))
                .to_numpy()
            )
        except Exception as exc:
            raise TypeError(f"{frame_name}.{value_col} must be convertible to Float64.") from exc
        values = np.ascontiguousarray(raw_values, dtype=np.float64)[order]
    else:
        sorted_ns = source_ns
        values = np.empty(0, dtype=np.float64)
    pos = np.searchsorted(sorted_ns, query_ns, side="left")
    found = pos < sorted_ns.size
    if sorted_ns.size:
        found &= sorted_ns[np.minimum(pos, sorted_ns.size - 1)] == query_ns
    else:
        found[:] = False
    if require_all and not np.all(found):
        covered = int(found.sum())
        raise ValueError(
            f"{frame_name} must contain a value for every retained event; "
            f"it covers {covered} of {len(query_ns)} events."
        )
    out = np.full(query_ns.shape[0], np.nan, dtype=np.float64)
    out[found] = values[pos[found]]
    return out, found


def get_daily_vol(
    close: pl.DataFrame,
    span: int = 100,
    *,
    time_col: str = _TIME_COL,
    price_col: str = "close",
) -> pl.DataFrame:
    """EW standard deviation of calendar one-day returns (AFML Snippet 3.1).

    ``close`` must contain ``time_col`` and ``price_col``. The output contains
    the original timestamps and ``daily_vol`` and preserves the input row order.
    Leading null/NaN prices are allowed; all later prices must be finite and positive.
    """
    close = _require_frame(close, "close")
    if isinstance(span, (bool, np.bool_)) or not isinstance(span, numbers.Real):
        raise ValueError(f"span must be a finite number >= 1, got {span!r}.")
    if not math.isfinite(float(span)) or span < 1:
        raise ValueError(f"span must be a finite number >= 1, got {span!r}.")
    if price_col not in close.columns:
        raise ValueError(f"close must contain a {price_col!r} column.")
    original_times, tz = _require_time_column(close, time_col, "close")
    original_ns = _time_to_ns(original_times, f"close.{time_col}")
    px_original = _float_values(
        close.get_column(price_col), f"close.{price_col}", allow_leading_nan=True
    )
    if np.any(px_original[np.isfinite(px_original)] <= 0.0):
        raise ValueError(f"close.{price_col} must contain strictly positive prices.")

    order = np.argsort(original_ns, kind="stable")
    ts = original_ns[order]
    _strictly_increasing(ts, f"close.{time_col}")
    px = px_original[order]
    prev = np.searchsorted(ts, ts - _DAY_NS, side="left") - 1
    valid = prev >= 0
    current = np.flatnonzero(valid)
    if current.size:
        returns = px[current] / px[prev[valid]] - 1.0
        # Match pandas ewm(span=span).std(): adjust=True, bias=False.
        ret_series = pl.Series("returns", returns, dtype=pl.Float64).fill_nan(None)
        vol_series = ret_series.ewm_std(
            span=float(span), adjust=True, bias=False, min_samples=1, ignore_nulls=False
        )
        vol_values = vol_series.fill_null(float("nan")).to_numpy()
    else:
        vol_values = np.empty(0, dtype=np.float64)

    vol_sorted = np.full(ts.shape[0], np.nan, dtype=np.float64)
    vol_sorted[current] = vol_values
    vol_original = np.empty_like(vol_sorted)
    vol_original[order] = vol_sorted
    vol_out = [None if not np.isfinite(x) else float(x) for x in vol_original]
    return pl.DataFrame(
        [original_times.rename(time_col), pl.Series("daily_vol", vol_out, dtype=pl.Float64)]
    )



def add_vertical_barrier(
    t_events: pl.Series | Sequence,
    close: pl.DataFrame,
    num_days: float = 0,
    *,
    time_col: str = _TIME_COL,
) -> pl.DataFrame:
    """Return the first close timestamp at or after each event plus ``num_days``.

    Returns ``timestamp`` (event time) and ``vertical_barrier_time``. Expiries
    beyond the final close are null. ``num_days`` is a fixed 24-hour duration,
    matching the source implementation's ``Timedelta(days=...)`` semantics.
    """
    try:
        num_days_value = float(num_days)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"num_days must be a finite, non-negative number of days, got {num_days!r}."
        ) from exc
    if isinstance(num_days, (bool, np.bool_)) or not math.isfinite(num_days_value) or num_days_value < 0:
        raise ValueError(f"num_days must be a finite, non-negative number of days, got {num_days!r}.")
    events = _as_datetime_series(t_events, "timestamp")
    grid_series, grid_tz = _require_time_column(close, time_col, "close")
    event_tz = _datetime_dtype(events, "t_events")
    _check_same_timezone(event_tz, grid_tz, "t_events", f"close.{time_col}")
    grid = _time_to_ns(grid_series, f"close.{time_col}")
    _strictly_increasing(grid, f"close.{time_col}")
    event_ns = _time_to_ns(events, "t_events")
    delta_float = num_days_value * _DAY_NS
    if not math.isfinite(delta_float) or delta_float > _INT64_MAX:
        raise ValueError(f"num_days={num_days!r} is out of range for a timestamp offset.")
    delta = int(round(delta_float))
    if event_ns.size and np.any(event_ns > _INT64_MAX - delta):
        raise ValueError(f"num_days={num_days!r} is out of range for a timestamp offset.")
    expiry = event_ns + delta
    positions = np.searchsorted(grid, expiry, side="left")
    valid = positions < grid.size
    values = np.full(event_ns.shape[0], _INT64_MIN, dtype=np.int64)
    values[valid] = grid[positions[valid]]
    return pl.DataFrame(
        [
            events.rename(time_col),
            _datetime_series_from_ns("vertical_barrier_time", values, grid_tz),
        ]
    )


@pjit
def _scan_first_touch(
    close: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    trgt: np.ndarray,
    side: np.ndarray,
    pt_mult: float,
    sl_mult: float,
) -> tuple[np.ndarray, np.ndarray]:
    n_ev = starts.shape[0]
    hit_pos = np.full(n_ev, -1, dtype=np.int64)
    code = np.zeros(n_ev, dtype=np.int8)
    for i in prange(n_ev):
        s = starts[i]
        e = ends[i]
        p0 = close[s]
        sd = side[i]
        up = pt_mult * trgt[i]
        lo = -sl_mult * trgt[i]
        for j in range(s + 1, e + 1):
            r = (close[j] / p0 - 1.0) * sd
            if sl_mult > 0.0 and r < lo:
                hit_pos[i] = j
                code[i] = 2
                break
            if pt_mult > 0.0 and r > up:
                hit_pos[i] = j
                code[i] = 1
                break
    return hit_pos, code


def get_events(
    close: pl.DataFrame,
    t_events: pl.Series | Sequence,
    pt_sl: Sequence[float],
    target: pl.DataFrame,
    min_ret: float,
    vertical_barrier_times: pl.DataFrame | None = None,
    side: pl.DataFrame | None = None,
    *,
    time_col: str = _TIME_COL,
    price_col: str = "close",
    target_col: str = "trgt",
    side_col: str = "side",
    vertical_col: str = "vertical_barrier_time",
) -> pl.DataFrame:
    """Build triple-barrier events. Inputs are timestamp-keyed Polars frames.

    ``close``: timestamp + price_col; ``target``: timestamp + target_col;
    optional ``side``: timestamp + side_col; optional vertical frame:
    timestamp + vertical_col. Output columns are timestamp, t1, trgt, side,
    barrier. Horizontal touches use strict comparisons; stop loss wins a tie.
    """
    grid_series, grid_tz = _require_time_column(close, time_col, "close")
    if price_col not in close.columns:
        raise ValueError(f"close must contain a {price_col!r} column.")
    grid = _time_to_ns(grid_series, f"close.{time_col}")
    _strictly_increasing(grid, f"close.{time_col}")
    px = _float_values(close.get_column(price_col), f"close.{price_col}")
    if np.any(px <= 0.0):
        raise ValueError(f"close.{price_col} must contain strictly positive prices.")

    events = _as_datetime_series(t_events, "timestamp")
    event_tz = _datetime_dtype(events, "t_events")
    _check_same_timezone(event_tz, grid_tz, "t_events", f"close.{time_col}")
    ev_ns_all = _time_to_ns(events, "t_events")
    if np.unique(ev_ns_all).size != ev_ns_all.size:
        raise ValueError("t_events must not contain duplicates.")
    starts_all = np.searchsorted(grid, ev_ns_all, side="left")
    on_grid = starts_all < grid.size
    if grid.size:
        on_grid &= grid[np.minimum(starts_all, grid.size - 1)] == ev_ns_all
    else:
        on_grid[:] = False
    if not np.all(on_grid):
        raise ValueError("every t_events timestamp must be present in close.")

    pt_sl_arr = np.asarray(pt_sl, dtype=float).reshape(-1)
    if pt_sl_arr.size != 2 or not np.all(np.isfinite(pt_sl_arr)) or np.any(pt_sl_arr < 0.0):
        raise ValueError("pt_sl must contain two finite, non-negative floats.")
    if side is None and (pt_sl_arr[0] == 0.0) != (pt_sl_arr[1] == 0.0):
        raise ValueError(
            "without side, pt_sl[0] is used for both barriers; pass side or make both multipliers zero/positive."
        )
    try:
        min_ret_value = float(min_ret)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("min_ret must be finite or -inf; NaN and +inf are not allowed.") from exc
    if math.isnan(min_ret_value) or min_ret_value == math.inf:
        raise ValueError("min_ret must be finite or -inf; NaN and +inf are not allowed.")

    target_values, _ = _aligned_values(
        target, ev_ns_all, target_col, time_col, "target", require_all=False
    )
    if ev_ns_all.size:
        target_times, target_tz = _require_time_column(target, time_col, "target")
        _check_same_timezone(target_tz, grid_tz, "target", "close")
        target_ns = _time_to_ns(target_times, "target timestamps")
        if not np.intersect1d(target_ns, ev_ns_all, assume_unique=False).size:
            raise ValueError("target has no timestamp in common with t_events; align target to events.")
    if np.any(np.isfinite(target_values) & (target_values <= 0.0) & (target_values > min_ret_value)):
        raise ValueError("target must be positive for every retained event (an absolute return width).")
    keep = np.isfinite(target_values) & (target_values > min_ret_value)
    ev_ns = ev_ns_all[keep]
    trgt = target_values[keep]
    starts = starts_all[keep].astype(np.int64)

    if side is None:
        side_values = np.ones(ev_ns.size, dtype=np.float64)
    else:
        side_values, _ = _aligned_values(
            side, ev_ns, side_col, time_col, "side", require_all=True
        )
        if not np.all(np.isin(side_values, (-1.0, 1.0))):
            raise ValueError("side must equal -1 or +1 for every retained event.")
        _, side_tz = _require_time_column(side, time_col, "side")
        _check_same_timezone(side_tz, grid_tz, "side", "close")

    ends = np.full(ev_ns.size, grid.size - 1, dtype=np.int64)
    vert_ns = np.full(ev_ns.size, _INT64_MIN, dtype=np.int64)
    has_vert = np.zeros(ev_ns.size, dtype=bool)
    if vertical_barrier_times is not None:
        vframe = _require_frame(vertical_barrier_times, "vertical_barrier_times")
        if vertical_col not in vframe.columns:
            raise ValueError(f"vertical_barrier_times must contain {vertical_col!r}.")
        v_events, v_event_tz = _require_time_column(vframe, time_col, "vertical_barrier_times")
        _check_same_timezone(v_event_tz, grid_tz, "vertical_barrier_times", "close")
        v_times_ns = _time_to_ns(v_events, "vertical_barrier_times event timestamps")
        if np.unique(v_times_ns).size != v_times_ns.size:
            raise ValueError("vertical_barrier_times event timestamps must be unique.")
        if ev_ns.size and not np.intersect1d(v_times_ns, ev_ns, assume_unique=False).size:
            raise ValueError("vertical_barrier_times has no timestamp in common with retained events.")
        # Vertical values may be null; compare their timezone using the column dtype.
        value_series = vframe.get_column(vertical_col)
        value_tz = _datetime_dtype(value_series, f"vertical_barrier_times.{vertical_col}")
        _check_same_timezone(value_tz, grid_tz, "vertical barrier", "close")
        raw_v = _time_to_ns_allow_null(value_series, f"vertical_barrier_times.{vertical_col}")
        order = np.argsort(v_times_ns, kind="stable")
        sorted_v_times = v_times_ns[order]
        sorted_v_values = raw_v[order]
        vpos = np.searchsorted(sorted_v_times, ev_ns, side="left")
        matched = vpos < sorted_v_times.size
        if sorted_v_times.size:
            matched &= sorted_v_times[np.minimum(vpos, sorted_v_times.size - 1)] == ev_ns
        has_vert = matched
        vert_ns[matched] = sorted_v_values[vpos[matched]]
        has_vert &= vert_ns != _INT64_MIN
        if np.any(has_vert):
            ends_v = np.searchsorted(grid, vert_ns[has_vert], side="right") - 1
            if np.any(ends_v < starts[has_vert]):
                raise ValueError("a vertical barrier falls before its event start.")
            ends[has_vert] = ends_v

    sl_mult = float(pt_sl_arr[0]) if side is None else float(pt_sl_arr[1])
    if side is None and pt_sl_arr[1] != pt_sl_arr[0] and pt_sl_arr[1] > 0:
        warnings.warn(
            "side is omitted, so both barriers use pt_sl[0]; pt_sl[1] is ignored. Pass side to use pt_sl[1] for stop loss.",
            UserWarning,
            stacklevel=2,
        )

    hit_pos, code = _scan_first_touch(
        np.ascontiguousarray(px),
        np.ascontiguousarray(starts),
        np.ascontiguousarray(ends),
        np.ascontiguousarray(trgt),
        np.ascontiguousarray(side_values),
        float(pt_sl_arr[0]),
        sl_mult,
    )

    t1_ns = np.full(ev_ns.size, _INT64_MIN, dtype=np.int64)
    horizontal = code > 0
    t1_ns[horizontal] = grid[hit_pos[horizontal]]
    vertical_only = (~horizontal) & has_vert
    code_out = code.astype(np.int64)
    code_out[vertical_only] = 3
    t1_ns[vertical_only] = vert_ns[vertical_only]
    return pl.DataFrame(
        [
            _datetime_series_from_ns(time_col, ev_ns, grid_tz),
            _datetime_series_from_ns("t1", t1_ns, grid_tz),
            pl.Series("trgt", trgt, dtype=pl.Float64),
            pl.Series("side", side_values, dtype=pl.Float64),
            pl.Series("barrier", [BARRIER_NAMES[int(x)] for x in code_out], dtype=pl.String),
        ]
    )


def get_bins(
    events: pl.DataFrame,
    close: pl.DataFrame,
    meta: bool = False,
    *,
    time_col: str = _TIME_COL,
    price_col: str = "close",
) -> pl.DataFrame:
    """Compute event returns and labels from timestamp-keyed Polars frames.

    ``events`` must contain ``time_col`` and ``t1``; optional ``side`` is used
    only when ``meta=True``. Returns columns ``timestamp``, ``ret``, ``bin``.
    """
    events = _require_frame(events, "events")
    if "t1" not in events.columns:
        raise ValueError("events must contain a 't1' column.")
    close_times, close_tz, grid, px = _market_arrays(close, time_col, price_col)
    event_times, event_tz = _require_time_column(events, time_col, "events")
    _check_same_timezone(event_tz, close_tz, "events", "close")
    event_ns_all = _time_to_ns(event_times, "events timestamps")
    t1_series = events.get_column("t1")
    t1_tz = _datetime_dtype(t1_series, "events.t1")
    _check_same_timezone(t1_tz, close_tz, "events.t1", "close")
    t1_ns_all = _time_to_ns_allow_null(t1_series, "events.t1")

    if meta:
        if "side" not in events.columns:
            raise ValueError("meta=True requires a 'side' column in events.")
        side_all = _float_values(events.get_column("side"), "events.side")
        if not np.all(np.isin(side_all, (-1.0, 1.0))):
            raise ValueError("side must equal -1 or +1 for every event.")
    elif "side" in events.columns:
        warnings.warn(
            "get_bins(meta=False) with a 'side' column labels raw-return direction. Use meta=True to label side-adjusted P&L.",
            UserWarning,
            stacklevel=2,
        )

    valid_t1 = t1_ns_all != _INT64_MIN
    if np.any(valid_t1 & (t1_ns_all < event_ns_all)):
        raise ValueError("t1 must not precede the event start.")
    event_ns = event_ns_all[valid_t1]
    t1_ns = t1_ns_all[valid_t1]
    rows = np.flatnonzero(valid_t1)
    if event_ns.size:
        start_pos = np.searchsorted(grid, event_ns, side="left")
        end_pos = np.searchsorted(grid, t1_ns, side="right") - 1
        valid = (start_pos < grid.size) & (end_pos >= 0) & (end_pos < grid.size)
        valid &= end_pos >= start_pos
        valid &= t1_ns <= grid[-1] if grid.size else False
        if grid.size:
            safe_start = np.minimum(start_pos, grid.size - 1)
            valid &= grid[safe_start] >= event_ns
        else:
            valid[:] = False
        selected = np.flatnonzero(valid)
        start_pos = start_pos[valid]
        end_pos = end_pos[valid]
        raw_ret = px[end_pos] / px[start_pos] - 1.0
        if meta:
            raw_ret *= side_all[rows[valid]]
        finite = np.isfinite(raw_ret)
        selected = selected[finite]
        raw_ret = raw_ret[finite]
        source_rows = rows[selected]
    else:
        source_rows = np.empty(0, dtype=np.int64)
        raw_ret = np.empty(0, dtype=np.float64)

    if events.height and raw_ret.size == 0:
        warnings.warn(
            "get_bins dropped every event (no t1 inside close and finite return); result is empty.",
            UserWarning,
            stacklevel=2,
        )
    labels = (raw_ret > 0).astype(np.int64) if meta else np.sign(raw_ret).astype(np.int64)
    out_times = event_times.gather(source_rows).rename(time_col)
    return pl.DataFrame(
        [out_times, pl.Series("ret", raw_ret, dtype=pl.Float64), pl.Series("bin", labels, dtype=pl.Int64)]
    )


def meta_labels(
    events: pl.DataFrame,
    close: pl.DataFrame,
    side: pl.DataFrame | pl.Series | np.ndarray,
    *,
    time_col: str = _TIME_COL,
    price_col: str = "close",
    side_col: str = "side",
) -> pl.DataFrame:
    """Create binary meta-labels from primary-model side predictions.

    A side DataFrame is aligned by ``time_col`` and must contain ``side_col``.
    A bare Series/array is aligned positionally to the events rows.
    """
    events = _require_frame(events, "events")
    event_times, event_tz = _require_time_column(events, time_col, "events")
    event_ns = _time_to_ns(event_times, "events timestamps")
    if isinstance(side, pl.DataFrame):
        values, _ = _aligned_values(side, event_ns, side_col, time_col, "side", require_all=True)
        _, side_tz = _require_time_column(side, time_col, "side")
        _check_same_timezone(side_tz, event_tz, "side", "events")
    elif isinstance(side, pl.Series):
        values = _float_values(side, "side")
        if values.size != events.height:
            raise ValueError("side Series must have one entry per event and be positionally aligned.")
    else:
        values = np.asarray(side, dtype=np.float64).reshape(-1)
        if values.size != events.height:
            raise ValueError("side array must have one entry per event.")
    if not np.all(np.isfinite(values)):
        raise ValueError("side is missing or non-finite for some events.")
    if not np.all(np.isin(values, (-1.0, 1.0))):
        raise ValueError("side must equal -1 or +1 (drop abstentions first).")
    updated = events.with_columns(pl.Series(side_col, values, dtype=pl.Float64))
    return get_bins(updated, close, meta=True, time_col=time_col, price_col=price_col)


def drop_labels(events: pl.DataFrame, min_pct: float = 0.05) -> pl.DataFrame:
    """Recursively drop the rarest class while at least three classes remain."""
    events = _require_frame(events, "events")
    if "bin" not in events.columns:
        raise ValueError("events must contain a 'bin' column.")
    try:
        min_pct_value = float(min_pct)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("min_pct must be finite and in [0, 1).") from exc
    if isinstance(min_pct, (bool, np.bool_)) or not math.isfinite(min_pct_value) or not 0.0 <= min_pct_value < 1.0:
        raise ValueError("min_pct must be finite and in [0, 1).")
    if events.get_column("bin").null_count():
        raise ValueError("events.bin contains null labels.")
    out = events
    while out.height:
        counts = (
            out.group_by("bin", maintain_order=True)
            .len(name="count")
            .sort("count", maintain_order=True)
        )
        if counts.height < 3 or counts.get_column("count")[0] / out.height >= min_pct_value:
            break
        rare_label = counts.get_column("bin")[0]
        out = out.filter(pl.col("bin") != rare_label)
    return out


@jit
def _slope_t(y: np.ndarray, start: int, length: int) -> float:
    xbar = 0.5 * (length - 1)
    ybar = 0.0
    for k in range(length):
        ybar += y[start + k]
    ybar /= length
    sxx = length * (length * length - 1.0) / 12.0
    sxy = 0.0
    for k in range(length):
        sxy += (k - xbar) * (y[start + k] - ybar)
    b = sxy / sxx
    a = ybar - b * xbar
    sse = 0.0
    for k in range(length):
        resid = y[start + k] - a - b * k
        sse += resid * resid
    dof = length - 2
    s2 = sse / dof
    if s2 <= 0.0:
        if b == 0.0:
            return 0.0
        return np.inf if b > 0.0 else -np.inf
    se = np.sqrt(s2 / sxx)
    return b / se


@pjit
def _trend_scan_kernel(
    logp: np.ndarray, windows: np.ndarray, threshold: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = logp.shape[0]
    t_best = np.full(n, np.nan)
    w_best = np.full(n, np.nan)
    lab = np.full(n, np.nan)
    for i in prange(n):
        best_abs = -1.0
        best_t = 0.0
        best_w = 0
        for w in range(windows.shape[0]):
            length = windows[w]
            if i + length > logp.shape[0]:
                continue
            t = _slope_t(logp, i, length)
            if abs(t) > best_abs:
                best_abs = abs(t)
                best_t = t
                best_w = length
        if best_abs >= 0.0:
            t_best[i] = best_t
            w_best[i] = best_w
            if best_abs > threshold:
                lab[i] = 1.0 if best_t > 0.0 else -1.0
            else:
                lab[i] = 0.0
    return t_best, w_best, lab


def trend_scanning_labels(
    close: pl.DataFrame,
    window_sizes: Sequence[int],
    t_threshold: float = 1.96,
    *,
    time_col: str = _TIME_COL,
    price_col: str = "close",
) -> pl.DataFrame:
    """Trend-scanning labels from the best-fitting forward OLS window."""
    times, _, _, px = _market_arrays(close, time_col, price_col)
    try:
        threshold_value = float(t_threshold)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"t_threshold must be finite and non-negative, got {t_threshold!r}."
        ) from exc
    if isinstance(t_threshold, (bool, np.bool_)) or not math.isfinite(threshold_value) or threshold_value < 0:
        raise ValueError(f"t_threshold must be finite and non-negative, got {t_threshold!r}.")
    if isinstance(window_sizes, (str, bytes)):
        raise ValueError("window_sizes must be a sequence of integers, not a string.")
    window_sizes = list(window_sizes)
    for window in window_sizes:
        if (
            isinstance(window, (str, bytes, bool, np.bool_))
            or not isinstance(window, numbers.Real)
            or not float(window).is_integer()
        ):
            raise ValueError(f"window sizes must be integers, got {window!r}.")
    windows = np.asarray(sorted({int(window) for window in window_sizes}), dtype=np.int64)
    if windows.size == 0 or windows.min() < 3:
        raise ValueError("window_sizes must be non-empty integers >= 3.")
    windows = windows[windows <= px.size]
    if windows.size == 0:
        raise ValueError("every window is longer than the series.")
    t_best, w_best, labels = _trend_scan_kernel(
        np.log(px), windows, threshold_value
    )
    return pl.DataFrame(
        [
            times.rename(time_col),
            pl.Series("t_value", t_best, dtype=pl.Float64),
            pl.Series("window", w_best, dtype=pl.Float64),
            pl.Series("bin", labels, dtype=pl.Float64),
        ]
    )
