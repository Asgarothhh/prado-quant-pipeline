from __future__ import annotations

import math
import numbers
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

try:
    import polars as pl
except ImportError:
    pl = None

try:
    from numba import njit

    def jit(func):
        return njit(cache=False)(func)

except Exception:

    def jit(func):
        return func


__all__ = [
    "CusumResult",
    "CSWResult",
    "SDFCResult",
    "cusum_test",
    "chu_stinchcombe_white",
    "csw_critical_value",
    "adf_stat",
    "sadf",
    "sadf_null_quantiles",
    "qadf",
    "cadf",
    "chow_dfc",
    "sdfc",
    "smt",
]


_CONSTANT_CODES = {
    "nc": 0,
    "c": 1,
    "ct": 2,
    "ctt": 3,
}

_CSW_B_05 = 4.6
_SAFE_MAGNITUDE = 1e100


# ============================================================================
# Input / output helpers
# ============================================================================


def _is_polars(value: Any) -> bool:
    return pl is not None and isinstance(value, (pl.Series, pl.DataFrame))


def _require_polars() -> None:
    if pl is None:
        raise ImportError(
            "Polars is required for this operation. "
            "Install it using: pip install polars"
        )


def _require_integer(value: Any, message: str) -> None:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(message)

    if not isinstance(value, numbers.Real):
        raise ValueError(message)

    if not isinstance(value, numbers.Integral) and not math.isfinite(value):
        raise ValueError(message)

    if value != math.floor(value):
        raise ValueError(message)


def _require_real_in(
    value: Any,
    name: str,
    low: float,
    high: float,
    *,
    low_open: bool = False,
    high_open: bool = False,
) -> float:

    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, numbers.Real)
        or not math.isfinite(value)
    ):
        raise ValueError(
            f"{name} must be a finite number, got {value!r}."
        )

    value = float(value)

    below = value <= low if low_open else value < low
    above = value >= high if high_open else value > high

    if below or above:
        left = "(" if low_open else "["
        right = ")" if high_open else "]"

        raise ValueError(
            f"{name} must be in {left}{low}, {high}{right}, "
            f"got {value!r}."
        )

    return value


def _numeric_array(raw: Any, name: str) -> np.ndarray:
    arr = np.asarray(raw)

    if arr.dtype.kind not in "iuf":
        raise ValueError(
            f"{name} must contain real numeric values, "
            f"got dtype {arr.dtype}."
        )

    try:
        result = np.asarray(arr, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"{name} must be representable as float64."
        ) from exc

    if not np.all(np.isfinite(result)):
        raise ValueError(
            f"{name} contains NaN or infinite values."
        )

    return result


def _as_float_vector(series: Any) -> tuple[np.ndarray, bool]:
    """
    Convert a Polars Series, one-column DataFrame or array-like
    into a contiguous float64 vector.

    Returns:
        values
        was_polars
    """

    was_polars = _is_polars(series)

    if pl is not None and isinstance(series, pl.Series):
        raw = series.to_numpy()

    elif pl is not None and isinstance(series, pl.DataFrame):
        if series.width != 1:
            raise ValueError(
                "Expected a Polars Series or a one-column DataFrame, "
                f"got {series.width} columns."
            )

        raw = series.to_series(0).to_numpy()

    else:
        raw = np.asarray(series)

    values = _numeric_array(raw, "series")

    if values.ndim == 2 and values.shape[1] == 1:
        values = values[:, 0]

    if values.ndim != 1:
        raise ValueError(
            f"Expected a 1-D series, got shape {values.shape}."
        )

    return np.ascontiguousarray(values), was_polars


def _as_exog(exog: Any, n_obs: int) -> np.ndarray:
    """Convert regressors into a contiguous (T, p) NumPy matrix."""

    if pl is not None and isinstance(exog, pl.Series):
        raw = exog.to_numpy()

    elif pl is not None and isinstance(exog, pl.DataFrame):
        raw = exog.to_numpy()

    else:
        raw = np.asarray(exog)

    x = _numeric_array(raw, "exog")

    if x.ndim == 1:
        x = x.reshape(-1, 1)

    if x.ndim != 2:
        raise ValueError(
            f"exog must be one- or two-dimensional, got {x.shape}."
        )

    if x.shape[0] != n_obs:
        raise ValueError(
            f"exog has {x.shape[0]} rows, series has {n_obs}."
        )

    if x.shape[1] < 1:
        raise ValueError("exog must contain at least one regressor.")

    return np.ascontiguousarray(x)


def _wrap(
    values: np.ndarray,
    was_polars: bool,
    name: str = "statistic",
) -> Any:
    """Return a Polars Series for Polars input, otherwise ndarray."""

    if was_polars:
        _require_polars()
        return pl.Series(name, values)

    return values


def _rescale_for_adf(y: np.ndarray) -> np.ndarray:
    """
    Rescale extreme values before OLS.

    The ADF tau-statistic is invariant to non-zero scaling.
    """

    magnitude = (
        float(np.max(np.abs(y)))
        if y.size
        else 0.0
    )

    if (
        magnitude > _SAFE_MAGNITUDE
        or 0.0 < magnitude < 1.0 / _SAFE_MAGNITUDE
    ):
        return y / magnitude

    return y


def _large_scale(values: np.ndarray) -> float:
    magnitude = (
        float(np.max(np.abs(values)))
        if values.size
        else 0.0
    )

    if (
        magnitude > _SAFE_MAGNITUDE
        or 0.0 < magnitude < 1.0 / _SAFE_MAGNITUDE
    ):
        return magnitude

    return 1.0


def _center_for_adf(
    y: np.ndarray,
    const: int,
) -> np.ndarray:
    """
    Center levels when an intercept is included.

    This improves numerical conditioning without changing
    the tested ADF coefficient or its t-statistic.
    """

    if const >= 1 and y.size:
        return y - y.mean()

    return y


def _extreme_magnitude(*arrays: np.ndarray) -> bool:
    nonempty = [
        array.ravel()
        for array in arrays
        if array.size
    ]

    if not nonempty:
        return False

    maximum = float(
        np.max(np.abs(np.concatenate(nonempty)))
    )

    return (
        maximum > 1e100
        or 0.0 < maximum < 1e-100
    )


# ============================================================================
# Small matrix inverse
# ============================================================================


@jit
def _invert_small(a: np.ndarray) -> np.ndarray:
    """
    Gauss-Jordan matrix inversion with partial pivoting.

    Returns a matrix filled with NaNs if the matrix is singular.
    """

    p = a.shape[0]

    augmented = np.zeros((p, 2 * p))

    for i in range(p):
        for j in range(p):
            augmented[i, j] = a[i, j]

        augmented[i, p + i] = 1.0

    for col in range(p):

        pivot = col
        best = abs(augmented[col, col])

        for row in range(col + 1, p):
            if abs(augmented[row, col]) > best:
                best = abs(augmented[row, col])
                pivot = row

        if best == 0.0:
            return np.full((p, p), np.nan)

        if pivot != col:
            for j in range(2 * p):
                temporary = augmented[col, j]
                augmented[col, j] = augmented[pivot, j]
                augmented[pivot, j] = temporary

        diagonal = augmented[col, col]

        for j in range(2 * p):
            augmented[col, j] /= diagonal

        for row in range(p):

            if row == col:
                continue

            factor = augmented[row, col]

            if factor != 0.0:
                for j in range(2 * p):
                    augmented[row, j] -= (
                        factor * augmented[col, j]
                    )

    result = np.empty((p, p))

    for i in range(p):
        for j in range(p):
            result[i, j] = augmented[i, p + j]

    return result


# ============================================================================
# Brown-Durbin-Evans CUSUM
# ============================================================================


@jit
def _recursive_residuals(
    y: np.ndarray,
    x: np.ndarray,
) -> tuple[np.ndarray, bool]:

    n_obs, p = x.shape

    residuals = np.full(n_obs, np.nan)

    gram = np.zeros((p, p))
    xty = np.zeros(p)

    # Initial OLS estimation on first p observations.
    for t in range(p):

        for i in range(p):

            xty[i] += x[t, i] * y[t]

            for j in range(p):
                gram[i, j] += (
                    x[t, i] * x[t, j]
                )

    inverse = _invert_small(gram)

    if np.isnan(inverse[0, 0]):
        return residuals, False

    beta = np.zeros(p)

    for i in range(p):
        for j in range(p):
            beta[i] += inverse[i, j] * xty[j]

    px = np.zeros(p)

    # Recursive least squares.
    for t in range(p, n_obs):

        for i in range(p):

            px[i] = 0.0

            for j in range(p):
                px[i] += (
                    inverse[i, j] * x[t, j]
                )

        forecast_variance = 1.0
        prediction = 0.0

        for i in range(p):

            forecast_variance += (
                x[t, i] * px[i]
            )

            prediction += (
                x[t, i] * beta[i]
            )

        error = y[t] - prediction

        residuals[t] = (
            error / math.sqrt(forecast_variance)
        )

        for i in range(p):

            beta[i] += (
                px[i] * error / forecast_variance
            )

            for j in range(p):

                inverse[i, j] -= (
                    px[i] * px[j] / forecast_variance
                )

    return residuals, True


@dataclass(frozen=True)
class CusumResult:
    """Recursive-residual CUSUM output aligned to the input observations.

    ``statistic`` is the cumulative sum of recursive residuals divided by
    ``sigma``, their root-mean-square in input units. ``z`` also divides by the
    square root of the number of accumulated residuals. The three arrays
    ``statistic``, ``z`` and ``residuals`` have NaN in the first ``initial_size``
    positions used to fit the initial regression.
    """

    statistic: np.ndarray
    z: np.ndarray
    residuals: np.ndarray
    sigma: float
    initial_size: int


def cusum_test(
    series: Any,
    exog: Any = None,
) -> CusumResult:
    """
    Brown-Durbin-Evans CUSUM test on recursive residuals.

    If exog is None, a constant regressor is used.
    """

    y, _ = _as_float_vector(series)

    n_obs = y.size

    if n_obs == 0:
        raise ValueError(
            "series must contain at least one observation."
        )

    if exog is None:
        x = np.ones((n_obs, 1), dtype=np.float64)
    else:
        x = _as_exog(exog, n_obs)

    p = x.shape[1]

    if n_obs - p < 2:
        raise ValueError(
            "need at least two recursive residuals (T - p >= 2)."
        )

    y_scale = _large_scale(y)
    y_scaled = y / y_scale

    if exog is not None:

        column_scales = np.array([
            _large_scale(x[:, j])
            for j in range(p)
        ])

        x = x / column_scales

    residuals_scaled, ok = _recursive_residuals(
        y_scaled,
        x,
    )

    if not ok:
        raise ValueError(
            "initial design X_p'X_p is singular; "
            "use more leading rows."
        )

    recursive = residuals_scaled[p:]

    sigma_scaled = float(
        math.sqrt(
            np.mean(recursive * recursive)
        )
    )

    if not math.isfinite(sigma_scaled):

        if _extreme_magnitude(y, x):
            raise ValueError(
                "Recursive residuals are outside the usable "
                "floating-point magnitude range."
            )

        raise ValueError(
            "recursive residuals are not finite; this is usually "
            "caused by near-collinear regressors."
        )

    if sigma_scaled <= 0.0:

        if np.all(y == y[0]):
            raise ValueError(
                "recursive residuals are all zero; "
                "no variation in series."
            )

        raise ValueError(
            "recursive residuals are all zero because the "
            "regressors reproduce the series exactly."
        )

    residuals = residuals_scaled * y_scale
    sigma = sigma_scaled * y_scale

    if (
        not np.all(np.isfinite(residuals[p:]))
        or not math.isfinite(sigma)
    ):
        raise ValueError(
            "recursive residuals cannot be represented "
            "in the original series units; rescale the series."
        )

    statistic = np.full(n_obs, np.nan)
    z = np.full(n_obs, np.nan)

    cumulative = np.cumsum(recursive)

    counts = np.arange(
        1,
        recursive.size + 1,
        dtype=np.float64,
    )

    statistic[p:] = (
        cumulative / sigma_scaled
    )

    z[p:] = (
        cumulative
        / (sigma_scaled * np.sqrt(counts))
    )

    return CusumResult(
        statistic=statistic,
        z=z,
        residuals=residuals,
        sigma=sigma,
        initial_size=p,
    )


# ============================================================================
# Chu-Stinchcombe-White CUSUM
# ============================================================================


@jit
def _prefix_sigma(y: np.ndarray) -> np.ndarray:

    n_obs = y.shape[0]

    result = np.full(n_obs, np.nan)

    accumulated = 0.0

    for t in range(1, n_obs):

        difference = y[t] - y[t - 1]

        accumulated += difference * difference

        result[t] = math.sqrt(
            accumulated / t
        )

    return result


@jit
def _csw_fixed(
    y: np.ndarray,
    sigma: np.ndarray,
    reference: int,
) -> np.ndarray:

    n_obs = y.shape[0]

    result = np.full(n_obs, np.nan)

    for t in range(reference + 1, n_obs):

        denominator = (
            sigma[t]
            * math.sqrt(t - reference)
        )

        if denominator != 0.0:

            result[t] = (
                y[t] - y[reference]
            ) / denominator

    return result


@jit
def _csw_sup(
    y: np.ndarray,
    sigma: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:

    n_obs = y.shape[0]

    best = np.full(n_obs, np.nan)
    argmax = np.full(n_obs, -1, dtype=np.int64)

    for t in range(1, n_obs):

        if sigma[t] == 0.0:
            continue

        best_value = -np.inf
        best_reference = -1

        for reference in range(t):

            value = (
                y[t] - y[reference]
            ) / (
                sigma[t]
                * math.sqrt(t - reference)
            )

            if value > best_value:
                best_value = value
                best_reference = reference

        if best_reference >= 0:

            best[t] = best_value
            argmax[t] = best_reference

    return best, argmax


def csw_critical_value(
    lag: int | np.ndarray,
    b: float = _CSW_B_05,
) -> np.ndarray:
    """
    CSW critical value:

        c_alpha = sqrt(b + log(t - n))
    """

    if isinstance(b, (bool, np.bool_)):
        raise ValueError("b must be a finite real number.")

    if not isinstance(b, numbers.Real):
        raise ValueError("b must be a finite real number.")

    b = float(b)

    if not math.isfinite(b):
        raise ValueError("b must be finite.")

    lag_values = np.asarray(lag)

    if lag_values.dtype.kind not in "iuf":
        raise ValueError(
            "t - n must contain numeric values."
        )

    lag_values = np.asarray(
        lag_values,
        dtype=np.float64,
    )

    if (
        not np.all(np.isfinite(lag_values))
        or np.any(lag_values < 1)
    ):
        raise ValueError(
            "t - n must be finite and >= 1."
        )

    argument = b + np.log(lag_values)

    if not np.all(argument >= 0.0):
        raise ValueError(
            "b must satisfy b + log(t - n) >= 0."
        )

    return np.sqrt(argument)


@dataclass(frozen=True)
class CSWResult:
    """Pointwise Chu–Stinchcombe–White statistic, critical value and decision.

    In input row order, ``reject`` is true wherever the finite ``statistic``
    strictly exceeds its finite ``critical`` value. Unavailable statistics or
    critical values are NaN. For the supremum test, ``reference`` holds the
    maximizing zero-based reference positions, with ``-1`` where unavailable.
    With a fixed reference, ``reference`` is ``None``. Each path is a Polars
    Series for Polars input and otherwise a NumPy array.
    """

    statistic: Any
    critical: Any
    reject: Any
    reference: Any


def chu_stinchcombe_white(
    series: Any,
    reference: int | None = None,
    b: float = _CSW_B_05,
) -> CSWResult:
    """
    Chu-Stinchcombe-White CUSUM test on levels.

    reference=None:
        Supremum over all previous reference points.

    reference=int:
        Fixed reference point.
    """

    y, was_polars = _as_float_vector(series)

    n_obs = y.size

    if n_obs < 2:
        raise ValueError(
            "need at least two observations."
        )

    y_scaled = y / _large_scale(y)

    sigma = _prefix_sigma(y_scaled)

    if (
        not np.all(y_scaled == y_scaled[0])
        and (
            not math.isfinite(float(sigma[-1]))
            or sigma[-1] == 0.0
        )
    ):
        raise ValueError(
            "sigma is zero or not finite because squared "
            "differences underflowed or overflowed."
        )

    if reference is None:

        statistic, reference_path = _csw_sup(
            y_scaled,
            sigma,
        )

        lag = (
            np.arange(n_obs, dtype=np.float64)
            - reference_path.astype(np.float64)
        )

        critical = np.full(n_obs, np.nan)

        valid_reference = reference_path >= 0

        critical[valid_reference] = csw_critical_value(
            lag[valid_reference],
            b,
        )

        statistic = np.where(
            valid_reference,
            statistic,
            np.nan,
        )

        reference_result = _wrap(
            reference_path,
            was_polars,
            "reference",
        )

    else:

        _require_integer(
            reference,
            "reference must be an integer.",
        )

        reference = int(reference)

        if not 0 <= reference < n_obs - 1:
            raise ValueError(
                f"reference must be in [0, {n_obs - 2}]."
            )

        statistic = _csw_fixed(
            y_scaled,
            sigma,
            reference,
        )

        critical = np.full(n_obs, np.nan)

        t_values = np.arange(
            reference + 1,
            n_obs,
        )

        critical[reference + 1:] = csw_critical_value(
            t_values - reference,
            b,
        )

        reference_result = None

    reject = np.zeros(n_obs, dtype=bool)

    valid = (
        np.isfinite(statistic)
        & np.isfinite(critical)
    )

    reject[valid] = (
        statistic[valid] > critical[valid]
    )

    return CSWResult(
        statistic=_wrap(
            statistic,
            was_polars,
            "statistic",
        ),
        critical=_wrap(
            critical,
            was_polars,
            "critical",
        ),
        reject=_wrap(
            reject,
            was_polars,
            "reject",
        ),
        reference=reference_result,
    )


# ============================================================================
# ADF / SADF
# ============================================================================


@jit
def _n_deterministic(const: int) -> int:

    if const == 0:
        return 0

    if const == 1:
        return 1

    if const == 2:
        return 2

    return 3


@jit
def _adf_tau(
    y: np.ndarray,
    start: int,
    end: int,
    lag: int,
    const: int,
) -> float:
    """
    ADF tau-statistic for y[start:end+1].

    Regression:

        dy_t = beta*y_(t-1)
             + sum(gamma_i * dy_(t-i))
             + deterministic terms
             + error
    """

    n_levels = end - start + 1

    n_rows = n_levels - 1 - lag

    n_deterministic = _n_deterministic(const)

    n_parameters = (
        1 + lag + n_deterministic
    )

    if n_rows <= n_parameters:
        return np.nan

    x = np.empty(
        (n_rows, n_parameters)
    )

    target = np.empty(n_rows)

    for row in range(n_rows):

        t = start + lag + 1 + row

        target[row] = (
            y[t] - y[t - 1]
        )

        x[row, 0] = y[t - 1]

        for lag_index in range(1, lag + 1):

            x[row, lag_index] = (
                y[t - lag_index]
                - y[t - lag_index - 1]
            )

        column = 1 + lag

        if const >= 1:

            x[row, column] = 1.0
            column += 1

        if const >= 2:

            x[row, column] = float(
                t - lag - 1
            )

            column += 1

        if const >= 3:

            trend = float(
                t - lag - 1
            )

            x[row, column] = trend * trend

    gram = np.zeros(
        (n_parameters, n_parameters)
    )

    xty = np.zeros(n_parameters)

    for row in range(n_rows):

        for i in range(n_parameters):

            xty[i] += (
                x[row, i] * target[row]
            )

            for j in range(n_parameters):

                gram[i, j] += (
                    x[row, i] * x[row, j]
                )

    inverse = _invert_small(gram)

    if np.isnan(inverse[0, 0]):
        return np.nan

    beta = np.zeros(n_parameters)

    for i in range(n_parameters):

        for j in range(n_parameters):
            beta[i] += (
                inverse[i, j] * xty[j]
            )

    ssr = 0.0

    for row in range(n_rows):

        fitted = 0.0

        for i in range(n_parameters):
            fitted += (
                x[row, i] * beta[i]
            )

        error = target[row] - fitted

        ssr += error * error

    sigma2 = (
        ssr / (n_rows - n_parameters)
    )

    variance = (
        sigma2 * inverse[0, 0]
    )

    if variance <= 0.0:

        if beta[0] == 0.0:
            return 0.0

        return math.copysign(
            np.inf,
            beta[0],
        )

    return (
        beta[0] / math.sqrt(variance)
    )


@jit
def _sadf_kernel(
    y: np.ndarray,
    min_length: int,
    lag: int,
    const: int,
) -> tuple[np.ndarray, np.ndarray]:

    n_obs = y.shape[0]

    result = np.full(n_obs, np.nan)

    argmax = np.full(
        n_obs,
        -1,
        dtype=np.int64,
    )

    for end in range(min_length - 1, n_obs):

        best_value = -np.inf
        best_start = -1

        for start in range(
            0,
            end - min_length + 2,
        ):

            tau = _adf_tau(
                y,
                start,
                end,
                lag,
                const,
            )

            if (
                not np.isnan(tau)
                and tau > best_value
            ):
                best_value = tau
                best_start = start

        if best_start >= 0:

            result[end] = best_value
            argmax[end] = best_start

    return result, argmax


@jit
def _quantile_sorted(
    values: np.ndarray,
    q: float,
) -> float:
    """Linear-interpolated quantile of a sorted array."""

    n = values.shape[0]

    position = (n - 1) * q

    low = int(math.floor(position))

    fraction = position - low

    if fraction == 0.0 or low >= n - 1:
        return values[low]

    left = values[low]
    right = values[low + 1]

    if left == right:
        return left

    difference = right - left

    if fraction >= 0.5:
        return right - difference * (1.0 - fraction)

    return left + difference * fraction


@jit
def _adf_set_kernel(
    y: np.ndarray,
    min_length: int,
    lag: int,
    const: int,
    q: float,
    q_low: float,
    q_high: float,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:

    n_obs = y.shape[0]

    out_q = np.full(n_obs, np.nan)
    out_low = np.full(n_obs, np.nan)
    out_high = np.full(n_obs, np.nan)
    out_c = np.full(n_obs, np.nan)

    for end in range(min_length - 1, n_obs):

        n_windows = (
            end - min_length + 2
        )

        taus = np.empty(n_windows)

        count = 0

        for start in range(n_windows):

            tau = _adf_tau(
                y,
                start,
                end,
                lag,
                const,
            )

            if not np.isnan(tau):

                taus[count] = tau
                count += 1

        if count == 0:
            continue

        values = np.sort(taus[:count])

        quantile_value = _quantile_sorted(
            values,
            q,
        )

        out_q[end] = quantile_value

        out_low[end] = _quantile_sorted(
            values,
            q_low,
        )

        out_high[end] = _quantile_sorted(
            values,
            q_high,
        )

        total = 0.0
        tail_count = 0

        for i in range(count):

            if values[i] >= quantile_value:

                total += values[i]
                tail_count += 1

        if tail_count:
            out_c[end] = total / tail_count

    return (
        out_q,
        out_low,
        out_high,
        out_c,
    )


def _constant_code(constant: str) -> int:

    if constant not in _CONSTANT_CODES:
        raise ValueError(
            f"constant must be one of "
            f"{sorted(_CONSTANT_CODES)}, got {constant!r}."
        )

    return _CONSTANT_CODES[constant]


def _window_inputs(
    series: Any,
    min_length: Any,
    lag: Any,
    constant: str,
    lag_name: str,
) -> tuple[
    np.ndarray,
    bool,
    int,
    int,
    int,
]:

    y, was_polars = _as_float_vector(series)

    if y.size and np.all(y == y[0]):
        raise ValueError(
            "series has no variation; ADF regression is singular."
        )

    _require_integer(
        lag,
        f"{lag_name} must be an integer.",
    )

    _require_integer(
        min_length,
        "min_length must be an integer.",
    )

    lag = int(lag)
    min_length = int(min_length)

    if lag < 0:
        raise ValueError(
            f"{lag_name} must be >= 0."
        )

    code = _constant_code(constant)

    n_det = _n_deterministic(code)

    min_required = (
        2 * lag + n_det + 3
    )

    if min_length < min_required:

        raise ValueError(
            f"min_length={min_length} too small for "
            f"{lag_name}={lag}, constant={constant!r}; "
            f"need >= {min_required}."
        )

    if min_length > y.size:
        raise ValueError(
            "min_length exceeds the series length."
        )

    return (
        y,
        was_polars,
        lag,
        code,
        min_length,
    )


def adf_stat(
    series: Any,
    lag: int,
    constant: str = "c",
) -> float:
    """ADF tau-statistic on a single window."""

    y, _ = _as_float_vector(series)

    if y.size and np.all(y == y[0]):
        raise ValueError(
            "series has no variation; ADF regression is singular."
        )

    _require_integer(
        lag,
        "lag must be an integer.",
    )

    lag = int(lag)

    if lag < 0:
        raise ValueError(
            "lag must be >= 0."
        )

    code = _constant_code(constant)

    y = _center_for_adf(
        _rescale_for_adf(y),
        code,
    )

    tau = _adf_tau(
        y,
        0,
        y.size - 1,
        lag,
        code,
    )

    if np.isnan(tau):
        raise ValueError(
            "too few observations for the requested lag and constant."
        )

    return float(tau)


def sadf(
    series: Any,
    min_length: int,
    lags: int = 1,
    constant: str = "c",
) -> Any:
    """
    Supremum Augmented Dickey-Fuller series.

    For every endpoint, maximizes the ADF tau-statistic
    across all admissible start points.
    """

    (
        y,
        was_polars,
        lags,
        code,
        min_length,
    ) = _window_inputs(
        series,
        min_length,
        lags,
        constant,
        "lags",
    )

    y = _center_for_adf(
        _rescale_for_adf(y),
        code,
    )

    result, _ = _sadf_kernel(
        y,
        min_length,
        lags,
        code,
    )

    return _wrap(
        result,
        was_polars,
        "sadf",
    )


# ============================================================================
# SADF null critical values
# ============================================================================


def _require_integer_arg(
    value: Any,
    name: str,
    minimum: int,
) -> int:

    _require_integer(
        value,
        f"{name} must be an integer, got {value!r}.",
    )

    if value < minimum:
        raise ValueError(
            f"{name} must be >= {minimum}, got {value!r}."
        )

    return int(value)


def _quantile_column_names(
    levels: Sequence[float],
) -> list[str]:
    """Build readable, unique Polars column names."""

    result = []
    used = set()

    for i, q in enumerate(levels):

        name = f"q_{q:.12g}"

        if name in used:
            name = f"q_{q:.12g}_{i}"

        used.add(name)
        result.append(name)

    return result


def sadf_null_quantiles(
    n_obs: int,
    min_length: int,
    lags: int = 1,
    constant: str = "c",
    quantiles: Sequence[float] = (
        0.90,
        0.95,
        0.99,
    ),
    n_sim: int = 1000,
    seed: int | None = None,
):
    """
    Simulate SADF critical values under a random-walk null.

    Returns:
        pointwise:
            Polars DataFrame with `end` and quantile columns.

        maximum:
            Polars DataFrame with `quantile` and `critical_value`.
    """

    _require_polars()

    n_obs = _require_integer_arg(
        n_obs,
        "n_obs",
        2,
    )

    n_sim = _require_integer_arg(
        n_sim,
        "n_sim",
        1,
    )

    if seed is not None:
        seed = _require_integer_arg(
            seed,
            "seed",
            0,
        )

    try:
        raw_quantiles = list(quantiles)
    except TypeError:
        raise ValueError(
            "quantiles must be a sequence of numbers."
        ) from None

    levels = [
        _require_real_in(
            q,
            "quantiles",
            0.0,
            1.0,
            low_open=True,
            high_open=True,
        )
        for q in raw_quantiles
    ]

    if not levels:
        raise ValueError(
            "quantiles must not be empty."
        )

    if any(
        right <= left
        for left, right in zip(
            levels,
            levels[1:],
        )
    ):
        raise ValueError(
            "quantiles must be strictly increasing."
        )

    (
        _,
        _,
        lags,
        code,
        min_length,
    ) = _window_inputs(
        np.arange(n_obs, dtype=np.float64),
        min_length,
        lags,
        constant,
        "lags",
    )

    if code == _CONSTANT_CODES["nc"]:
        raise ValueError(
            "constant='nc' is not supported because the "
            "SADF null depends on the starting level. "
            "Use 'c', 'ct' or 'ctt'."
        )

    rng = np.random.default_rng(seed)

    simulations = np.empty(
        (n_sim, n_obs),
        dtype=np.float64,
    )

    for i in range(n_sim):

        walk = np.cumsum(
            rng.standard_normal(n_obs)
        )

        simulations[i] = sadf(
            walk,
            min_length,
            lags,
            constant,
        )

    first = min_length - 1

    if not np.all(
        np.isfinite(simulations[:, first:])
    ):

        bad = int(
            np.sum(
                ~np.isfinite(
                    simulations[:, first:]
                ).all(axis=1)
            )
        )

        raise ValueError(
            f"{bad} of {n_sim} simulated walks gave a "
            "non-finite SADF value. Increase min_length "
            "or reduce lags."
        )

    pointwise_values = np.full(
        (n_obs, len(levels)),
        np.nan,
    )

    pointwise_values[first:] = np.quantile(
        simulations[:, first:],
        levels,
        axis=0,
    ).T

    maximum_values = np.quantile(
        simulations[:, first:].max(axis=1),
        levels,
    )

    names = _quantile_column_names(levels)

    pointwise_data = {
        "end": np.arange(
            n_obs,
            dtype=np.int64,
        )
    }

    for i, name in enumerate(names):
        pointwise_data[name] = (
            pointwise_values[:, i]
        )

    pointwise = pl.DataFrame(
        pointwise_data
    )

    maximum = pl.DataFrame(
        {
            "quantile": levels,
            "critical_value": maximum_values,
        }
    )

    return pointwise, maximum


# ============================================================================
# QADF
# ============================================================================


def qadf(
    series: Any,
    min_length: int,
    lag: int,
    q: float = 0.95,
    constant: str = "c",
    v: float | None = None,
) -> Any:
    """
    Quantile ADF series.

    If v is supplied, returns:
        (QADF_q, QADF_(q+v) - QADF_(q-v))
    """

    (
        y,
        was_polars,
        lag,
        code,
        min_length,
    ) = _window_inputs(
        series,
        min_length,
        lag,
        constant,
        "lag",
    )

    q = _require_real_in(
        q,
        "q",
        0.0,
        1.0,
    )

    if v is None:

        q_low = q
        q_high = q

    else:

        v = _require_real_in(
            v,
            "v",
            0.0,
            1.0,
            low_open=True,
        )

        if q - v < 0.0 or q + v > 1.0:
            raise ValueError(
                f"v={v!r} puts q - v or q + v outside [0, 1]."
            )

        q_low = q - v
        q_high = q + v

    y = _center_for_adf(
        _rescale_for_adf(y),
        code,
    )

    # One kernel execution is sufficient for all three quantiles.
    out_q, out_low, out_high, _ = _adf_set_kernel(
        y,
        min_length,
        lag,
        code,
        q,
        q_low,
        q_high,
    )

    if v is None:

        return _wrap(
            out_q,
            was_polars,
            "qadf",
        )

    dispersion = out_high - out_low

    return (
        _wrap(
            out_q,
            was_polars,
            "qadf",
        ),
        _wrap(
            dispersion,
            was_polars,
            "dispersion",
        ),
    )


# ============================================================================
# CADF
# ============================================================================


def cadf(
    series: Any,
    min_length: int,
    lag: int,
    q: float = 0.95,
    constant: str = "c",
) -> Any:
    """
    Conditional ADF series.

    For each endpoint, averages ADF statistics greater than
    or equal to the selected QADF quantile.
    """

    (
        y,
        was_polars,
        lag,
        code,
        min_length,
    ) = _window_inputs(
        series,
        min_length,
        lag,
        constant,
        "lag",
    )

    q = _require_real_in(
        q,
        "q",
        0.0,
        1.0,
    )

    y = _center_for_adf(
        _rescale_for_adf(y),
        code,
    )

    _, _, _, out_c = _adf_set_kernel(
        y,
        min_length,
        lag,
        code,
        q,
        q,
        q,
    )

    return _wrap(
        out_c,
        was_polars,
        "cadf",
    )


# ============================================================================
# Sub- and super-martingale tests
# ============================================================================


_SMT_KINDS = {
    "poly1": 0,
    "poly2": 1,
    "exp": 2,
    "power": 3,
}


@jit
def _smt_tstat(
    y_values: np.ndarray,
    base: np.ndarray,
    start: int,
    end: int,
    kind: int,
) -> float:

    n_rows = end - start + 1

    quadratic = kind <= 1

    n_parameters = (
        3 if quadratic else 2
    )

    if n_rows <= n_parameters:
        return np.nan

    mean = 0.0

    for row in range(start, end + 1):
        mean += base[row]

    mean /= n_rows

    x = np.empty(
        (n_rows, n_parameters)
    )

    target = np.empty(n_rows)

    for row in range(n_rows):

        centered = (
            base[start + row] - mean
        )

        x[row, 0] = 1.0
        x[row, 1] = centered

        if quadratic:
            x[row, 2] = centered * centered

        target[row] = y_values[start + row]

    gram = np.zeros(
        (n_parameters, n_parameters)
    )

    xty = np.zeros(n_parameters)

    for row in range(n_rows):

        for i in range(n_parameters):

            xty[i] += (
                x[row, i] * target[row]
            )

            for j in range(n_parameters):

                gram[i, j] += (
                    x[row, i] * x[row, j]
                )

    inverse = _invert_small(gram)

    if np.isnan(inverse[0, 0]):
        return np.nan

    beta = np.zeros(n_parameters)

    for i in range(n_parameters):

        for j in range(n_parameters):
            beta[i] += (
                inverse[i, j] * xty[j]
            )

    ssr = 0.0

    for row in range(n_rows):

        fitted = 0.0

        for i in range(n_parameters):
            fitted += (
                x[row, i] * beta[i]
            )

        error = target[row] - fitted

        ssr += error * error

    tested_index = (
        2 if quadratic else 1
    )

    variance = (
        ssr
        / (n_rows - n_parameters)
        * inverse[tested_index, tested_index]
    )

    if variance <= 0.0:

        if beta[tested_index] == 0.0:
            return 0.0

        return math.copysign(
            np.inf,
            beta[tested_index],
        )

    return (
        beta[tested_index]
        / math.sqrt(variance)
    )


@jit
def _smt_kernel(
    y_values: np.ndarray,
    base: np.ndarray,
    min_length: int,
    kind: int,
    phi: float,
) -> np.ndarray:

    n_obs = y_values.shape[0]

    result = np.full(n_obs, np.nan)

    for end in range(min_length - 1, n_obs):

        best = -np.inf
        found = False

        for start in range(
            0,
            end - min_length + 2,
        ):

            t_stat = _smt_tstat(
                y_values,
                base,
                start,
                end,
                kind,
            )

            if np.isnan(t_stat):
                continue

            value = (
                abs(t_stat)
                / (float(end - start) ** phi)
            )

            if value > best:

                best = value
                found = True

        if found:
            result[end] = best

    return result


def smt(
    series: Any,
    min_length: int,
    kind: str = "poly1",
    phi: float = 0.0,
) -> Any:
    """
    Sub- and super-martingale test statistic.

    kind:
        poly1 - quadratic model in levels
        poly2 - quadratic model in log levels
        exp   - linear model in log levels
        power - linear log-log model
    """

    y, was_polars = _as_float_vector(series)

    if kind not in _SMT_KINDS:
        raise ValueError(
            f"kind must be one of "
            f"{sorted(_SMT_KINDS)}, got {kind!r}."
        )

    _require_integer(
        min_length,
        "min_length must be an integer.",
    )

    min_length = int(min_length)

    phi = _require_real_in(
        phi,
        "phi",
        0.0,
        1.0,
    )

    code = _SMT_KINDS[kind]

    n_parameters = (
        3 if code <= 1 else 2
    )

    if min_length < n_parameters + 1:
        raise ValueError(
            f"min_length={min_length} too small for "
            f"kind={kind!r}; need >= {n_parameters + 1}."
        )

    if min_length > y.size:
        raise ValueError(
            "min_length exceeds the series length."
        )

    if code == 0:

        y_values = _rescale_for_adf(y)

    else:

        if np.any(y <= 0.0):

            count = int(
                np.sum(y <= 0.0)
            )

            raise ValueError(
                f"kind={kind!r} takes log(series), so every "
                f"value must be strictly positive; "
                f"found {count} non-positive values."
            )

        y_values = np.log(y)

    positions = np.arange(
        1,
        y.size + 1,
        dtype=np.float64,
    )

    base = (
        np.log(positions)
        if code == 3
        else positions
    )

    result = _smt_kernel(
        y_values,
        base,
        min_length,
        code,
        phi,
    )

    return _wrap(
        result,
        was_polars,
        "smt",
    )


# ============================================================================
# Chow-type Dickey-Fuller tests
# ============================================================================


def _break_index(
    tau: float,
    n_obs: int,
) -> int:
    return math.ceil(
        round(tau * n_obs, 9)
    )


def _chow_inputs(series: Any) -> np.ndarray:

    y, _ = _as_float_vector(series)

    if y.size < 3:
        raise ValueError(
            "need at least three observations."
        )

    if np.all(y == y[0]):
        raise ValueError(
            "series has no variation; DFC regression is degenerate."
        )

    return _rescale_for_adf(y)


@jit
def _dfc_at(
    y: np.ndarray,
    break_index: int,
) -> float:

    n_obs = y.shape[0]

    if n_obs - 2 < 1:
        return np.nan

    sxx = 0.0
    sxy = 0.0

    for t in range(
        max(break_index, 1),
        n_obs,
    ):

        regressor = y[t - 1]

        sxx += (
            regressor * regressor
        )

        sxy += (
            regressor
            * (y[t] - y[t - 1])
        )

    if sxx == 0.0:
        return np.nan

    delta = sxy / sxx

    ssr = 0.0

    for t in range(1, n_obs):

        if t >= break_index:
            fitted = delta * y[t - 1]
        else:
            fitted = 0.0

        error = (
            (y[t] - y[t - 1])
            - fitted
        )

        ssr += error * error

    variance = (
        ssr / (n_obs - 2) / sxx
    )

    if variance <= 0.0:

        if delta == 0.0:
            return 0.0

        return math.copysign(
            np.inf,
            delta,
        )

    return (
        delta / math.sqrt(variance)
    )


@jit
def _dfc_path(
    y: np.ndarray,
    break_low: int,
    break_high: int,
) -> np.ndarray:

    result = np.empty(
        break_high - break_low + 1
    )

    for i in range(result.shape[0]):

        result[i] = _dfc_at(
            y,
            break_low + i,
        )

    return result


def chow_dfc(
    series: Any,
    tau: float,
) -> float:
    """Chow-type Dickey-Fuller statistic for one break fraction."""

    y = _chow_inputs(series)

    tau = _require_real_in(
        tau,
        "tau",
        0.0,
        1.0,
        low_open=True,
        high_open=True,
    )

    n_obs = y.size

    break_index = max(
        _break_index(tau, n_obs),
        1,
    )

    if break_index > n_obs - 1:
        raise ValueError(
            f"tau={tau!r} places the break after the last observation."
        )

    statistic = float(
        _dfc_at(
            y,
            break_index,
        )
    )

    if math.isnan(statistic):
        raise ValueError(
            "DFC is undefined: every post-break lagged level is zero."
        )

    return statistic


@dataclass(frozen=True)
class SDFCResult:
    """The maximum Chow-type Dickey–Fuller statistic across admissible breaks.

    ``breaks`` lists candidate zero-based break positions in order. ``dfc``
    contains their corresponding statistics, with NaN where undefined.
    ``break_index`` identifies the first candidate attaining the maximum over
    defined statistics. ``statistic`` reports that value, possibly infinite
    for an exact fit.
    """

    statistic: float
    break_index: int
    breaks: np.ndarray
    dfc: np.ndarray


def sdfc(
    series: Any,
    tau0: float = 0.15,
) -> SDFCResult:
    """Supremum Chow-type Dickey-Fuller statistic."""

    y = _chow_inputs(series)

    tau0 = _require_real_in(
        tau0,
        "tau0",
        0.0,
        0.5,
        low_open=True,
        high_open=True,
    )

    n_obs = y.size

    break_low = max(
        _break_index(tau0, n_obs),
        1,
    )

    break_high = min(
        _break_index(1.0 - tau0, n_obs),
        n_obs - 1,
    )

    if break_low > break_high:
        raise ValueError(
            f"tau0={tau0!r} leaves no admissible break."
        )

    dfc_values = _dfc_path(
        y,
        break_low,
        break_high,
    )

    if np.all(np.isnan(dfc_values)):
        raise ValueError(
            "DFC is undefined at every admissible break."
        )

    best_index = int(
        np.nanargmax(dfc_values)
    )

    return SDFCResult(
        statistic=float(
            dfc_values[best_index]
        ),
        break_index=break_low + best_index,
        breaks=np.arange(
            break_low,
            break_high + 1,
            dtype=np.int64,
        ),
        dfc=dfc_values,
    )
