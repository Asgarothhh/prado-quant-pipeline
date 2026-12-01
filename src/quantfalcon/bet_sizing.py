"""Bet sizing from predicted probabilities and forecasts (AFML ch. 10).

Polars/NumPy implementation. Vector functions accept NumPy-like inputs or
Polars Series. ``average_active_signals`` uses explicit timestamp columns because
Polars has no index.

Functions map probabilities or forecasts to position sizes; they do not estimate
probabilities or forecasts. The concurrency-based averaging of active signals
uses event start/end timestamps and a difference-array sweep.
"""

from __future__ import annotations

import math
import numbers
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl
from scipy.special import ndtr

__all__ = [
    "prob_bet_size",
    "sigmoid_bet_size",
    "calibrate_sigmoid_width",
    "target_position",
    "limit_price",
    "average_active_signals",
    "discretize_signal",
]

FloatArray = npt.NDArray[np.float64]


def _as_float_array(value: Any, name: str) -> FloatArray:
    """Convert a NumPy-like object or Polars Series to float64."""
    try:
        if isinstance(value, pl.Series):
            # Nulls become NaN after conversion; downstream validation or the
            # active-signal special-value handling decides what to do with them.
            arr = value.cast(pl.Float64, strict=True).fill_null(float("nan")).to_numpy()
        else:
            arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, pl.exceptions.PolarsError) as exc:
        raise ValueError(f"{name} must contain numeric values.") from exc
    return np.asarray(arr, dtype=np.float64)


def _restore_series(values: npt.ArrayLike, source: Any, name: str) -> FloatArray | pl.Series:
    """Return a Polars Series when the input vector was a Polars Series."""
    arr = np.asarray(values, dtype=np.float64)
    if isinstance(source, pl.Series):
        return pl.Series(name, arr.reshape(-1), dtype=pl.Float64)
    return arr


def _as_integer(value: object) -> int | None:
    """Return ``value`` as an int when it is a whole number; bool is never whole here."""
    if isinstance(value, (bool, np.bool_)):
        return None
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real) and math.isfinite(value) and float(value).is_integer():
        return int(math.floor(value))
    return None


def prob_bet_size(
    prob: npt.ArrayLike | pl.Series,
    side: npt.ArrayLike | pl.Series | None = None,
    num_classes: int = 2,
) -> FloatArray | pl.Series:
    """Map predicted probabilities to bet sizes in ``[-1, 1]`` [AFML 10.3].

    For two classes, ``prob`` is the probability of label +1. For more than two
    classes, it is the maximum predicted class probability and ``side`` supplies
    the predicted direction in {-1, +1}.

    If Polars Series are supplied, they are matched positionally (Polars has no
    index semantics) and a Polars Series is returned when ``prob`` is a Series.
    """
    p = _as_float_array(prob, "prob")
    if isinstance(prob, pl.Series) and isinstance(side, pl.Series):
        # Polars Series have no labels: only positional alignment is available.
        if len(prob) != len(side):
            raise ValueError(f"side has length {len(side)} but prob has length {len(prob)}.")

    if np.any((p < 0.0) | (p > 1.0)) or np.any(np.isnan(p)):
        raise ValueError("probabilities must lie in [0, 1].")

    whole = _as_integer(num_classes)
    if whole is None:
        raise ValueError(f"num_classes must be an integer, got {num_classes!r}.")
    num_classes = whole
    if num_classes < 2:
        raise ValueError(f"num_classes must be >= 2, got {num_classes!r}.")

    s = None if side is None else _as_float_array(side, "side")
    if s is not None and s.ndim > 0 and s.shape != p.shape:
        if p.ndim == 0:
            raise ValueError(f"side shape {s.shape} does not match prob shape ().")
        raise ValueError(f"side has length {s.shape[0]} but prob has length {p.shape[0]}.")
    if s is not None and not np.all(np.isin(s, (-1.0, 1.0))):
        raise ValueError("side values must be -1 or +1.")

    with np.errstate(divide="ignore", invalid="ignore"):
        if num_classes == 2:
            z = (p - 0.5) / np.sqrt(p * (1.0 - p))
            m = 2.0 * ndtr(z) - 1.0
            if s is not None:
                m = s * m
        else:
            if s is None:
                raise ValueError("side is required when num_classes > 2.")
            floor = 1.0 / num_classes
            if np.any(p < floor):
                raise ValueError(f"probabilities must be at least 1/num_classes = {floor!r}.")
            z = (p - floor) / np.sqrt(p * (1.0 - p))
            m = s * (2.0 * ndtr(z) - 1.0)

    # At p=0.5 the two-class formula has the exact limiting value zero.
    m = np.where(np.isnan(m) & (p == 0.5), 0.0, m)
    return _restore_series(m, prob, "bet_size")


def sigmoid_bet_size(w: float, x: npt.ArrayLike | pl.Series) -> FloatArray | pl.Series | float:
    """Sigmoid bet size ``m(w, x) = x / sqrt(w + x**2)`` [AFML 10.6]."""
    if not w > 0:  # rejects zero, negatives and NaN
        raise ValueError(f"w must be > 0, got {w!r}.")
    values = _as_float_array(x, "x")
    # hypot avoids overflow in x*x. Infinite x is handled by its limiting value.
    with np.errstate(invalid="ignore"):
        bet = values / np.hypot(math.sqrt(w), values)
    bet = np.where(np.isinf(values), np.sign(values), bet)
    if isinstance(x, pl.Series):
        return pl.Series("bet_size", np.asarray(bet).reshape(-1), dtype=pl.Float64)
    return np.asarray(bet)[()]  # preserve scalar input as a scalar


def calibrate_sigmoid_width(x: float, m_star: float) -> float:
    """Find width ``w`` such that ``sigmoid_bet_size(w, x) == m_star`` [AFML 10.6].

    ``x`` must be positive and ``m_star`` must lie in (0, 1).
    """
    if x == 0:
        raise ValueError("x must be nonzero to calibrate the sigmoid width.")
    if x < 0:
        raise ValueError(f"x must be positive to calibrate the sigmoid width, got {x!r}.")
    if m_star < 0:
        raise ValueError(f"m_star must be positive for x > 0, got {m_star!r}.")
    if not 0.0 < abs(m_star) < 1.0:
        raise ValueError(f"|m_star| must be in (0, 1), got {m_star!r}.")
    if math.isnan(x):
        raise ValueError("x must not be NaN.")
    if not math.isfinite(x):
        warnings.warn(
            "calibrate_sigmoid_width: non-finite x gives a non-finite width",
            UserWarning,
            stacklevel=2,
        )

    m = float(abs(m_star))
    y = float(x) / m
    q = y * y
    if math.isfinite(q):
        # Factoring 1-m*m avoids cancellation when m is close to one.
        w = float(q * ((1.0 - m) * (1.0 + m)))
    else:
        ys = y * math.sqrt((1.0 - m) * (1.0 + m))
        w = float(ys * ys)

    if math.isfinite(x) and w < np.finfo(np.float64).tiny:
        back = float(sigmoid_bet_size(w, x)) if w > 0.0 else float("nan")
        step = float(np.nextafter(0.0, 1.0))
        denom = float(x) * float(x) + w
        rounding = (step / denom) * (abs(m_star) / 2.0) if w > 0.0 else float("inf")
        if not (rounding <= 1e-3 and abs(back - m_star) <= 1e-9 + rounding):
            raise ValueError(f"the width underflows for x = {x!r}; x is too small to calibrate.")
    if math.isfinite(x) and not math.isfinite(w):
        raise ValueError(f"the width overflows for x = {x!r}; x is too large to calibrate.")
    return w


def _require_position_int(name: str, value: object) -> None:
    """Reject non-integer position arguments; bool is not an integer position here."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name} must be an integer, got {value!r}.")


def target_position(w: float, forecast: float, market_price: float, max_position: int) -> int:
    """Integer target position ``int(m(w, forecast-market_price) * Q)`` [AFML 10.6]."""
    _require_position_int("max_position", max_position)
    if max_position < 1:
        raise ValueError(f"max_position must be >= 1, got {max_position!r}.")
    if not (math.isfinite(w) and w > 0):
        raise ValueError(f"w must be > 0 and finite, got {w!r}.")
    if not math.isfinite(market_price):
        raise ValueError(f"market_price must be finite, got {market_price!r}.")
    if math.isnan(forecast):
        raise ValueError(f"forecast must not be NaN, got {forecast!r}.")
    m = float(sigmoid_bet_size(w, forecast - market_price))
    return int(m * max_position)  # truncation toward zero, as specified


def limit_price(
    target: int,
    current: int,
    forecast: float,
    w: float,
    max_position: int,
) -> float:
    """Average breakeven limit price for moving from ``current`` to ``target`` [AFML 10.6].

    Returns NaN when no order is needed or the target reaches the position cap.
    """
    for name, value in (("target", target), ("current", current), ("max_position", max_position)):
        _require_position_int(name, value)
    if max_position < 1:
        raise ValueError(f"max_position must be >= 1, got {max_position!r}.")
    if abs(target) > max_position:
        raise ValueError(f"target {target!r} exceeds max_position {max_position!r}.")
    if abs(current) > max_position:
        raise ValueError(f"current {current!r} exceeds max_position {max_position!r}.")
    if not (w > 0 and math.isfinite(w)):
        raise ValueError(f"w must be > 0 and finite, got {w!r}.")
    if not math.isfinite(forecast):
        raise ValueError(f"forecast must be finite, got {forecast!r}.")
    if target == current or abs(target) == max_position:
        return float("nan")

    step = 1 if target > current else -1
    n_fills = abs(target - current)
    total = 0.0
    position = current
    for _ in range(n_fills):
        position += step
        m = position / max_position
        total += forecast - m * math.sqrt(w / (1.0 - m * m))
    return total / n_fills


def _datetime_ns(series: pl.Series, name: str) -> npt.NDArray[np.int64]:
    """Convert Polars Date/Datetime values to comparable nanoseconds.

    Aware timestamps are converted to UTC. Naive timestamps retain their wall
    clock value, matching the prior Pandas implementation's mixed-awareness rule.
    """
    if series.null_count():
        rows = np.flatnonzero(series.is_null().to_numpy()).tolist()
        raise ValueError(f"{name} contains null timestamp(s) at rows {rows}.")

    dtype = series.dtype
    if dtype == pl.Date:
        converted = series.cast(pl.Datetime("ns"))
    else:
        try:
            base_type = dtype.base_type()
        except AttributeError:
            base_type = dtype
        if base_type != pl.Datetime:
            raise TypeError(f"{name} must have Polars Date or Datetime dtype, got {dtype!r}.")
        timezone = getattr(dtype, "time_zone", None)
        if timezone is not None:
            converted = series.dt.convert_time_zone("UTC").cast(
                pl.Datetime("ns", time_zone="UTC")
            )
        else:
            converted = series.cast(pl.Datetime("ns"))

    try:
        return converted.cast(pl.Int64).to_numpy().astype(np.int64, copy=False)
    except Exception as exc:
        raise ValueError(f"could not convert {name} to nanosecond timestamps.") from exc


def _extract_grid(
    index: pl.Series | pl.DataFrame | Sequence[Any] | np.ndarray | None,
    default: pl.Series,
    timestamp_col: str,
) -> pl.Series:
    """Get the output time grid as a Polars Series."""
    if index is None:
        grid = default
    elif isinstance(index, pl.Series):
        grid = index
    elif isinstance(index, pl.DataFrame):
        if timestamp_col not in index.columns:
            raise ValueError(f"index DataFrame must contain {timestamp_col!r}.")
        grid = index.get_column(timestamp_col)
    else:
        try:
            grid = pl.Series(timestamp_col, index)
        except Exception as exc:
            raise TypeError("index must be a Polars Series/DataFrame or a sequence of timestamps.") from exc
    if grid.name != timestamp_col:
        grid = grid.rename(timestamp_col)
    return grid.sort()


def average_active_signals(
    signals: pl.DataFrame,
    t1: pl.DataFrame,
    index: pl.Series | pl.DataFrame | Sequence[Any] | np.ndarray | None = None,
    *,
    timestamp_col: str = "timestamp",
    signal_col: str = "signal",
    end_col: str = "t1",
) -> pl.DataFrame:
    """Average active bets at each timestamp using a difference-array sweep [AFML 10.4].

    ``signals`` must contain event start times and signal values. ``t1`` must
    contain the same event start times, in the same row order, and their end times.
    The optional ``index`` is the output time grid; by default event start times
    are used. Events are active at both their start and end grid points.

    Expected inputs::

        signals: [timestamp, signal]
        t1:      [timestamp, t1]

    Returns a Polars DataFrame with ``timestamp`` and ``signal`` columns. A NaN
    signal active at a timestamp makes the average NaN; +inf/-inf are handled
    explicitly, matching the original implementation.
    """
    if not isinstance(signals, pl.DataFrame):
        raise TypeError("signals must be a polars.DataFrame.")
    if not isinstance(t1, pl.DataFrame):
        raise TypeError("t1 must be a polars.DataFrame.")

    missing_signals = [c for c in (timestamp_col, signal_col) if c not in signals.columns]
    missing_t1 = [c for c in (timestamp_col, end_col) if c not in t1.columns]
    if missing_signals:
        raise ValueError(f"signals is missing column(s): {missing_signals}.")
    if missing_t1:
        raise ValueError(f"t1 is missing column(s): {missing_t1}.")
    if signals.height != t1.height:
        raise ValueError(
            f"signals and t1 must have the same number of rows; got {signals.height} and {t1.height}."
        )

    sig_start = _datetime_ns(signals.get_column(timestamp_col), f"signals.{timestamp_col}")
    t1_start = _datetime_ns(t1.get_column(timestamp_col), f"t1.{timestamp_col}")
    if not np.array_equal(sig_start, t1_start):
        raise ValueError("signals and t1 must contain identical event timestamps in the same row order.")
    end_ns = _datetime_ns(t1.get_column(end_col), f"t1.{end_col}")
    before_start = np.flatnonzero(end_ns < sig_start)
    if before_start.size:
        raise ValueError(
            f"t1 is before the start at rows {before_start.tolist()}; every event must end at or after it."
        )

    grid_series = _extract_grid(index, signals.get_column(timestamp_col), timestamp_col)
    grid_ns = _datetime_ns(grid_series, f"index.{timestamp_col}")
    signal_values = _as_float_array(signals.get_column(signal_col), signal_col).reshape(-1)

    # First grid point >= start, and last grid point <= end. This makes both
    # event boundaries inclusive, matching the original searchsorted logic.
    start = np.searchsorted(grid_ns, sig_start, side="left")
    end = np.searchsorted(grid_ns, end_ns, side="right") - 1
    valid = (end >= start) & (start < len(grid_ns))

    n = len(grid_ns)
    total = np.zeros(n + 1, dtype=np.float64)
    count = np.zeros(n + 1, dtype=np.float64)
    vals = signal_values[valid]
    s = start[valid]
    e = end[valid]

    is_nan = np.isnan(vals)
    is_pinf = np.isposinf(vals)
    is_ninf = np.isneginf(vals)
    special = is_nan | is_pinf | is_ninf
    clean = np.where(special, 0.0, vals)
    present = (~special).astype(np.float64)

    np.add.at(total, s, clean)
    np.add.at(total, e + 1, -clean)
    np.add.at(count, s, present)
    np.add.at(count, e + 1, -present)

    flags: dict[str, npt.NDArray[np.bool_]] = {}
    for name, mask in (("nan", is_nan), ("pinf", is_pinf), ("ninf", is_ninf)):
        delta = np.zeros(n + 1, dtype=np.float64)
        np.add.at(delta, s, mask.astype(np.float64))
        np.add.at(delta, e + 1, -mask.astype(np.float64))
        flags[name] = np.cumsum(delta)[:n] > 0

    total = np.cumsum(total)[:n]
    count = np.cumsum(count)[:n]
    with np.errstate(divide="ignore", invalid="ignore"):
        avg = np.where(count > 0, total / np.maximum(count, 1.0), 0.0)
    avg = np.where(flags["pinf"], np.inf, avg)
    avg = np.where(flags["ninf"], -np.inf, avg)
    avg = np.where(flags["pinf"] & flags["ninf"], np.nan, avg)
    avg = np.where(flags["nan"], np.nan, avg)

    return pl.DataFrame(
        {
            timestamp_col: grid_series,
            "signal": pl.Series("signal", avg, dtype=pl.Float64),
        }
    )


def discretize_signal(
    signal: npt.ArrayLike | pl.Series,
    step: float,
) -> FloatArray | pl.Series:
    """Round bet sizes to multiples of ``step`` [AFML 10.5]."""
    if not 0.0 < step <= 1.0:
        raise ValueError(f"step must be in (0, 1], got {step!r}.")
    values = _as_float_array(signal, "signal")
    if not np.all(np.isfinite(values) & (np.abs(values) <= 1.0)):
        raise ValueError("discretize_signal: signal values must be finite and lie in [-1, 1].")
    with np.errstate(over="ignore"):
        q = values / step
    if not np.all(np.isfinite(q)):
        raise ValueError(f"step is too small: signal / step overflows for step = {step!r}.")
    result = np.clip(np.round(q) * step, -1.0, 1.0)
    if isinstance(signal, pl.Series):
        return pl.Series(signal.name or "signal", np.asarray(result).reshape(-1), dtype=pl.Float64)
    return np.asarray(result, dtype=np.float64)
