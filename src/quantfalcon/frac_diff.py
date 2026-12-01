"""Fractionally differentiated features (AFML Chapter 5), Polars edition.

Implements the binomial fractional-difference operator (1 - B)**d, expanding
and fixed-width fractional differentiation, and the minimum-d search from AFML.

Polars DataFrames use an explicit-row model rather than a pandas index. For a
DataFrame, numeric columns are transformed by default and non-numeric columns
(such as a Datetime timestamp) are preserved. Pass ``columns=`` to select the
columns to transform explicitly. Polars nulls and floating NaNs are treated as
missing values: they are forward-filled before filtering, then restored as
nulls in the output. NumPy inputs retain NumPy NaNs.

Weights are returned in lag order: ``w[k]`` is the weight on ``X[t-k]``.
The fixed-width and expanding filters preserve the input length. Warm-up rows
and originally missing observations are null for Polars inputs and NaN for
NumPy inputs.

The ADF test is deliberately injected into :func:`find_min_d`; statsmodels is
not a dependency of this module.
"""

from __future__ import annotations

import math
import numbers
import warnings
from typing import Callable, NamedTuple, Sequence

import numpy as np
import polars as pl
from numba import prange
from numpy.typing import ArrayLike, NDArray

from src.jit import jit, pjit

__all__ = [
    "get_weights",
    "get_weights_ffd",
    "frac_diff",
    "frac_diff_ffd",
    "find_min_d",
    "MinDResult",
]

_MAX_WIDTH = 10_000_000
_BLOCK = 2048


@jit
def _ffd_width(d: float, thres: float, cap: int) -> int:
    """Return the exclusive FFD width at the first weight below ``thres``."""
    w = 1.0
    k = 1
    while k < cap:
        w_new = -w * (d - k + 1.0) / k
        if abs(w_new) < thres:
            break
        w = w_new
        k += 1
    return k


@jit
def _fill_weights(d: float, n: int) -> NDArray[np.float64]:
    """Generate lag-ordered binomial weights by the AFML recursion."""
    w = np.empty(n, dtype=np.float64)
    w[0] = 1.0
    for k in range(1, n):
        w[k] = -w[k - 1] * (d - k + 1.0) / k
    return w


@pjit
def _fixed_width_apply(
    x: NDArray[np.float64], w: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Apply a fixed lag window; the first ``len(w)-1`` outputs are NaN."""
    n = x.shape[0]
    width = w.shape[0]
    out = np.full(n, np.nan)
    n_blocks = max(0, (n - (width - 1) + _BLOCK - 1) // _BLOCK)

    for block in prange(n_blocks):
        start = width - 1 + block * _BLOCK
        stop = min(start + _BLOCK, n)

        for t in range(start, stop):
            out[t] = 0.0

        # Keep the accumulation order identical for every output and thread count.
        for k in range(width):
            wk = w[k]
            for t in range(start, stop):
                out[t] += wk * x[t - k]

    return out


@pjit
def _expanding_apply(
    x: NDArray[np.float64], w: NDArray[np.float64], first: int
) -> NDArray[np.float64]:
    """Apply all available lags, beginning at the allowed weight-loss position."""
    n = x.shape[0]
    out = np.full(n, np.nan)
    n_blocks = max(0, (n - first + _BLOCK - 1) // _BLOCK)

    for block in prange(n_blocks):
        start = first + block * _BLOCK
        stop = min(start + _BLOCK, n)

        for t in range(start, stop):
            out[t] = 0.0

        for k in range(stop):
            wk = w[k]
            for t in range(max(start, k), stop):
                out[t] += wk * x[t - k]

    return out


def _real_float(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a real number, got {value!r}.")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite real number, got {value!r}.") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return result


def _check_d(d: float) -> float:
    return _real_float(d, "d")


def _check_thres(thres: float, *, strict: bool) -> float:
    value = _real_float(thres, "thres")
    if value < 0.0 or (strict and value <= 0.0):
        relation = "> 0" if strict else ">= 0"
        raise ValueError(f"thres must be {relation}, got {thres!r}.")
    return value


def _check_size(size: int) -> int:
    if isinstance(size, (bool, np.bool_)) or not isinstance(size, numbers.Real):
        raise ValueError(f"size must be a positive integer, got {size!r}.")
    if isinstance(size, numbers.Integral):
        value = int(size)
        if value >= 1:
            return value
        raise ValueError(f"size must be a positive integer, got {size!r}.")
    try:
        numeric = float(size)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"size must be a positive integer, got {size!r}.") from exc
    if not math.isfinite(numeric) or not numeric.is_integer() or numeric < 1:
        raise ValueError(f"size must be a positive integer, got {size!r}.")
    return int(numeric)


def _checked_weights(d: float, size: int) -> NDArray[np.float64]:
    weights = _fill_weights(d, size)
    if not np.all(np.isfinite(weights)):
        raise ValueError(
            "fractional-difference weights overflow float64; use a smaller |d| or shorter series."
        )
    return weights


def _series_to_numpy(series: pl.Series) -> NDArray[np.float64]:
    """Convert one numeric Polars Series to writable, contiguous float64 data."""
    if not series.dtype.is_numeric():
        raise TypeError(f"column {series.name!r} must be numeric, got {series.dtype}.")
    try:
        values = series.cast(pl.Float64, strict=True).to_numpy(writable=True)
    except Exception as exc:
        raise TypeError(f"column {series.name!r} cannot be converted to Float64.") from exc
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError(f"column {series.name!r} must be one-dimensional.")
    if np.isinf(values).any():
        raise ValueError("series must not contain inf; null and NaN are forward-filled.")
    return np.ascontiguousarray(values)


def _forward_fill(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Forward-fill NaNs without a pandas dependency; leading NaNs stay NaN."""
    if values.size == 0:
        return values.copy()
    valid = np.flatnonzero(~np.isnan(values))
    if valid.size == 0:
        return values.copy()
    positions = np.arange(values.size)
    previous = np.maximum.accumulate(np.where(~np.isnan(values), positions, 0))
    out = values[previous].copy()
    out[: valid[0]] = np.nan
    return out


def _apply_one(
    values: ArrayLike,
    fn: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    *,
    polars_output: bool = False,
    name: str | None = None,
) -> NDArray[np.float64] | pl.Series:
    raw = np.asarray(values, dtype=np.float64)
    if raw.ndim != 1:
        raise ValueError(f"each input series must be one-dimensional, got shape {raw.shape}.")
    raw = np.ascontiguousarray(raw)
    if np.isinf(raw).any():
        raise ValueError("series must not contain inf; null and NaN are forward-filled.")

    missing = np.isnan(raw)
    filled = _forward_fill(raw)
    out = np.asarray(fn(np.ascontiguousarray(filled)), dtype=np.float64)
    if out.shape != raw.shape:
        raise RuntimeError("fractional-difference kernel returned an unexpected shape.")
    out[missing] = np.nan

    if polars_output:
        # Polars uses null as its standard missing-value representation.
        return pl.Series(name or "", out, dtype=pl.Float64).fill_nan(None)
    return out


def _apply_per_column(
    data: pl.Series | pl.DataFrame | ArrayLike,
    fn: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    *,
    columns: Sequence[str] | None = None,
) -> pl.Series | pl.DataFrame | NDArray[np.float64]:
    """Apply a one-dimensional kernel, retaining the Polars/NumPy container."""
    if isinstance(data, pl.Series):
        if columns is not None:
            raise TypeError("columns= is only valid when data is a Polars DataFrame.")
        raw = _series_to_numpy(data)
        result = _apply_one(raw, fn, polars_output=True, name=data.name)
        assert isinstance(result, pl.Series)
        return result

    if isinstance(data, pl.DataFrame):
        if columns is None:
            selected = [name for name, dtype in data.schema.items() if dtype.is_numeric()]
        else:
            if isinstance(columns, (str, bytes)):
                raise TypeError("columns must be a sequence of column names, not a string.")
            selected = list(columns)
            if len(set(selected)) != len(selected):
                raise ValueError("columns must not contain duplicate names.")
            missing_columns = [name for name in selected if name not in data.columns]
            if missing_columns:
                raise ValueError(f"unknown columns: {missing_columns!r}.")
            non_numeric = [name for name in selected if not data.schema[name].is_numeric()]
            if non_numeric:
                raise TypeError(f"selected columns must be numeric: {non_numeric!r}.")
        if not selected:
            raise ValueError("no numeric columns selected for fractional differentiation.")

        replacements: list[pl.Series] = []
        for name in selected:
            raw = _series_to_numpy(data.get_column(name))
            result = _apply_one(raw, fn, polars_output=True, name=name)
            assert isinstance(result, pl.Series)
            replacements.append(result)
        return data.with_columns(*replacements)

    if columns is not None:
        raise TypeError("columns= is only valid when data is a Polars DataFrame.")
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim == 1:
        return _apply_one(arr, fn)
    if arr.ndim == 2:
        if arr.shape[1] == 0:
            raise ValueError("input array must contain at least one column.")
        return np.column_stack([_apply_one(arr[:, j], fn) for j in range(arr.shape[1])])
    raise ValueError(f"series must be 1-D or 2-D, got {arr.ndim}-D.")


def _one_numeric_input(
    data: pl.Series | pl.DataFrame | ArrayLike,
    column: str | None = None,
) -> NDArray[np.float64]:
    """Extract one numeric series for ``find_min_d``."""
    if isinstance(data, pl.Series):
        if column is not None:
            raise TypeError("column= is only valid when data is a Polars DataFrame.")
        return _series_to_numpy(data)
    if isinstance(data, pl.DataFrame):
        if column is None:
            candidates = [name for name, dtype in data.schema.items() if dtype.is_numeric()]
            if len(candidates) != 1:
                raise ValueError(
                    "find_min_d needs exactly one numeric DataFrame column; pass column='...' explicitly."
                )
            column = candidates[0]
        if column not in data.columns:
            raise ValueError(f"column {column!r} is not present in the DataFrame.")
        return _series_to_numpy(data.get_column(column))
    if column is not None:
        raise TypeError("column= is only valid when data is a Polars DataFrame.")
    raw = np.asarray(data, dtype=np.float64)
    if raw.ndim == 2 and raw.shape[1] == 1:
        raw = raw[:, 0]
    if raw.ndim != 1:
        raise ValueError(f"find_min_d takes one series (1-D or one column), got shape {raw.shape}.")
    if np.isinf(raw).any():
        raise ValueError("series must not contain inf; null and NaN are forward-filled.")
    return np.ascontiguousarray(raw)


def get_weights(d: float, size: int) -> NDArray[np.float64]:
    """Return expanding-window binomial weights in lag order."""
    order = _check_d(d)
    n = _check_size(size)
    return _checked_weights(order, n)


def get_weights_ffd(d: float, thres: float = 1e-5) -> NDArray[np.float64]:
    """Return fixed-width weights, excluding the first weight below ``thres``."""
    order = _check_d(d)
    if order <= -1.0:
        raise ValueError(
            f"d must be > -1 for a fixed-width window because weights do not decay, got {order!r}."
        )
    tolerance = _check_thres(thres, strict=True)
    size = _ffd_width(order, tolerance, _MAX_WIDTH)
    if size >= _MAX_WIDTH:
        raise RuntimeError("FFD window hit the safety cap; increase thres.")
    return _checked_weights(order, size)


def frac_diff_ffd(
    series: pl.Series | pl.DataFrame | ArrayLike,
    d: float,
    thres: float = 1e-5,
    *,
    columns: Sequence[str] | None = None,
) -> pl.Series | pl.DataFrame | NDArray[np.float64]:
    """Apply fixed-width fractional differentiation (AFML 5.5.2).

    For a Polars DataFrame, numeric columns are transformed by default and
    non-numeric columns are preserved. ``columns`` selects numeric columns
    explicitly. A Polars Series is returned as a Float64 Series. NumPy inputs
    return NumPy arrays.
    """
    weights = get_weights_ffd(d, thres)
    width = weights.shape[0] - 1
    n = len(series)
    if width >= n:
        warnings.warn(
            f"series of length {n} is shorter than the FFD window (width {width}); "
            "the output is all missing. Increase thres or use frac_diff.",
            UserWarning,
            stacklevel=2,
        )
    return _apply_per_column(
        series,
        lambda values: _fixed_width_apply(values, weights),
        columns=columns,
    )


def frac_diff(
    series: pl.Series | pl.DataFrame | ArrayLike,
    d: float,
    thres: float = 0.01,
    *,
    columns: Sequence[str] | None = None,
) -> pl.Series | pl.DataFrame | NDArray[np.float64]:
    """Apply expanding-window fractional differentiation (AFML 5.5.1).

    ``thres`` is the maximum tolerated fraction of absolute weight omitted from
    the available expanding history. For a Polars DataFrame, numeric columns
    are transformed and non-numeric columns are preserved unless ``columns``
    is supplied.
    """
    tolerance = _check_thres(thres, strict=False)
    order = _check_d(d)
    if order <= -1.0:
        warnings.warn(
            f"frac_diff: d={order!r} <= -1; weights do not decay and the usable prefix may be very short.",
            UserWarning,
            stacklevel=2,
        )

    def run_from_first_value(values: NDArray[np.float64]) -> NDArray[np.float64]:
        n = values.shape[0]
        if n == 0:
            return np.empty(0, dtype=np.float64)
        weights = _checked_weights(order, n)
        absolute = np.abs(weights)
        total = float(absolute.sum())
        if not math.isfinite(total) or total <= 0.0:
            raise ValueError("absolute fractional-difference weights have an invalid sum.")
        cumulative = np.cumsum(absolute)
        if not np.all(np.isfinite(cumulative)):
            raise ValueError("cumulative fractional-difference weights overflow float64.")
        lost = (total - cumulative) / total
        valid = np.flatnonzero(lost <= tolerance)
        first = int(valid[0]) if valid.size else n
        return _expanding_apply(values, weights, first)

    def run(values: NDArray[np.float64]) -> NDArray[np.float64]:
        finite_positions = np.flatnonzero(~np.isnan(values))
        if finite_positions.size == 0 or finite_positions[0] == 0:
            return run_from_first_value(values)
        first_valid = int(finite_positions[0])
        out = np.full(values.shape[0], np.nan)
        out[first_valid:] = run_from_first_value(values[first_valid:])
        return out

    return _apply_per_column(series, run, columns=columns)


class MinDResult(NamedTuple):
    """Smallest tested d that passes the injected stationarity test."""

    d: float | None
    pvalue: float | None
    corr: float | None


def _corr(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
    """Pearson correlation over finite pairs; NaN when it is undefined."""
    mask = np.isfinite(a) & np.isfinite(b)
    x = a[mask]
    y = b[mask]
    if x.size < 2 or np.std(x) == 0.0 or np.std(y) == 0.0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def find_min_d(
    series: pl.Series | pl.DataFrame | ArrayLike,
    adf_pvalue: float = 0.05,
    *,
    adf_test: Callable[[NDArray[np.float64]], float] | None = None,
    d_grid: ArrayLike | None = None,
    thres: float = 1e-2,
    column: str | None = None,
) -> MinDResult:
    """Find the smallest tested ``d`` whose injected ADF test passes.

    ``adf_test`` receives the finite FFD values and must return a p-value. For
    a Polars DataFrame, ``column`` selects the numeric input; it may be omitted
    only when the frame has exactly one numeric column.
    """
    if adf_test is None:
        raise TypeError(
            "find_min_d needs an adf_test callable (x -> p-value); no ADF test is bundled."
        )
    significance = _real_float(adf_pvalue, "adf_pvalue")
    if not 0.0 < significance < 1.0:
        raise ValueError(f"adf_pvalue must be in (0, 1), got {adf_pvalue!r}.")
    tolerance = _check_thres(thres, strict=True)

    if d_grid is None:
        candidates = np.linspace(0.0, 1.0, 11, dtype=np.float64)
    else:
        candidates = np.asarray(d_grid, dtype=np.float64).reshape(-1)
    if candidates.size == 0:
        raise ValueError("d_grid must contain at least one candidate.")
    if not np.all(np.isfinite(candidates)):
        raise ValueError("d_grid must contain only finite values.")
    candidates = np.unique(candidates)
    if np.any(candidates <= -1.0):
        raise ValueError("every d_grid value must be > -1 for fixed-width differentiation.")

    raw = _one_numeric_input(series, column=column)
    for order in candidates:
        transformed = frac_diff_ffd(raw, float(order), thres=tolerance)
        assert isinstance(transformed, np.ndarray)
        valid = np.isfinite(transformed)
        differentiated = transformed[valid]
        if differentiated.size < 3:
            continue
        pvalue = _real_float(adf_test(differentiated), "ADF p-value")
        if not 0.0 <= pvalue <= 1.0:
            raise ValueError(f"adf_test must return a p-value in [0, 1], got {pvalue!r}.")
        if pvalue <= significance:
            correlation = _corr(raw[valid], differentiated)
            return MinDResult(float(order), pvalue, correlation)

    return MinDResult(None, None, None)
