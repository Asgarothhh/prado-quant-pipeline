"""Backtest and bet/drawdown statistics for NumPy and Polars (AFML ch. 14).

Scalar efficiency statistics
----------------------------
* ``sharpe_ratio`` -- sample Sharpe ratio, optionally annualised.
* ``probabilistic_sharpe_ratio`` -- PSR, AFML 14.7.2.
* ``expected_max_sharpe`` -- Euler--Mascheroni approximation to the expected
  maximum of N IID standard-normal Sharpe estimates, scaled by ``sqrt(var_sr)``.
* ``deflated_sharpe`` / ``deflated_sharpe_ratio`` -- DSR, AFML 14.7.3.
* ``min_track_record_length`` -- minTRL, the inverse PSR calculation.
* ``hhi_concentration`` -- normalised Herfindahl-Hirschman concentration.

Time-dependent statistics
-------------------------
* ``bet_timing`` -- timestamps at which a position is flattened or flipped.
* ``holding_period`` -- average holding period weighted by closed position size.
* ``return_concentration`` -- HHI of positive/negative returns and calendar-period
  return counts.
* ``drawdown_time_under_water`` -- drawdown depth and time under water.

Polars has no index. Time-dependent functions therefore accept a DataFrame with
an explicit timestamp column and a value column. They return DataFrames with an
explicit timestamp column rather than an indexed Series. Scalar functions accept
NumPy-like inputs or a Polars Series / one-column DataFrame.

Sharpe-ratio convention
-----------------------
All ``sr_*`` arguments of PSR, DSR and minTRL are non-annualised Sharpe ratios
at the sampling frequency of the observations. De-annualise an annualised
``sharpe_ratio`` by dividing it by ``sqrt(periods_per_year)`` before passing it
to these functions. ``kurt`` is non-excess kurtosis (Gaussian returns: 3).

Assumptions and scope
--------------------
The square-root annualisation assumes IID returns. PSR uses sample skewness and
non-excess kurtosis supplied by the caller. DSR assumes the trial Sharpe ratios
can be represented by IID Normal estimates and that ``var_sr`` is supplied by
the caller. This module does not estimate those moments, trial variance, or the
number of effectively independent trials.

The time-frequency argument of ``return_concentration`` uses Polars duration
strings (for example ``"1mo"``, ``"1w"`` or ``"1d"``); ``None`` means calendar
months. Calendar bins with no observations between the first and last bin are
included with count zero.
"""

from __future__ import annotations

import html
import math
import numbers
import warnings
from dataclasses import dataclass
from typing import Any, TypeAlias

import numpy as np
import numpy.typing as npt
from scipy.stats import norm

try:
    import polars as pl
except ImportError:  # scalar NumPy statistics remain usable without Polars installed
    pl = None  # type: ignore[assignment]

try:
    from numba import njit
except Exception:  # Numba is an optional acceleration for the holding-period loop
    def njit(*args: Any, **kwargs: Any):  # type: ignore[misc]
        if args and callable(args[0]) and len(args) == 1:
            return args[0]

        def decorate(func):
            return func

        return decorate


__all__ = [
    "sharpe_ratio",
    "probabilistic_sharpe_ratio",
    "expected_max_sharpe",
    "deflated_sharpe_ratio",
    "deflated_sharpe",
    "DeflatedSharpeResult",
    "min_track_record_length",
    "bet_timing",
    "holding_period",
    "hhi_concentration",
    "return_concentration",
    "ReturnConcentration",
    "drawdown_time_under_water",
    "EULER_MASCHERONI",
]

EULER_MASCHERONI: float = 0.5772156649015329
FloatArray: TypeAlias = npt.NDArray[np.float64]


def _require_polars():
    if pl is None:
        raise ImportError(
            "Polars is required for this function. Install it with: pip install polars"
        )
    return pl


def _as_1d(values: Any, *, name: str = "returns") -> FloatArray:
    """Convert a numeric vector, Polars Series, or one-column DataFrame to float64."""
    polars = pl
    if polars is not None and isinstance(values, polars.DataFrame):
        if values.width != 1:
            raise ValueError(
                f"{name} must be one-dimensional or a one-column DataFrame, "
                f"got {values.width} columns."
            )
        if values.width == 0:
            raise ValueError(f"{name} must contain one numeric column.")
        values = values.to_series()

    if polars is not None and isinstance(values, polars.Series):
        dtype = values.dtype
        if dtype == polars.Boolean or not _polars_numeric_dtype(dtype):
            raise ValueError(f"{name} must contain real numeric values, got dtype {dtype!r}.")
        try:
            # Nulls become NaN. sharpe_ratio drops them; HHI explicitly refuses them.
            arr = (
                values.cast(polars.Float64, strict=True)
                .fill_null(float("nan"))
                .to_numpy()
            )
        except Exception as exc:
            raise ValueError(f"{name} cannot be converted to float64.") from exc
        return np.asarray(arr, dtype=np.float64).reshape(-1)

    try:
        raw = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a one-dimensional sequence of real numbers.") from exc

    if raw.ndim == 0:
        raise ValueError(f"{name} must be a sequence of numbers, got a scalar.")
    if raw.ndim >= 2 and int(np.prod(raw.shape[1:])) > 1:
        raise ValueError(
            f"{name} must be one-dimensional or one column, got shape {raw.shape}."
        )

    flat = raw.reshape(-1)
    if flat.dtype.kind == "b" or flat.dtype.kind == "c":
        raise ValueError(f"{name} must contain real numbers, not bool or complex values.")
    if flat.dtype.kind in "iuf":
        return np.asarray(flat, dtype=np.float64)

    # Object arrays are accepted only when every element is a real scalar. This
    # rejects strings, None, booleans and complex values rather than coercing them.
    converted = np.empty(flat.size, dtype=np.float64)
    for i, value in enumerate(flat):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
            raise ValueError(
                f"{name} must contain real numbers; invalid value at position {i}: {value!r}."
            )
        converted[i] = float(value)
    return converted


def _polars_numeric_dtype(dtype: Any) -> bool:
    """Check a Polars dtype without relying on a particular dtype registry API."""
    try:
        return bool(dtype.is_numeric())
    except (AttributeError, TypeError):
        if pl is None:
            return False
        numeric_types = {
            pl.Int8, pl.Int16, pl.Int32, pl.Int64,
            pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64,
            pl.Float32, pl.Float64,
        }
        return dtype in numeric_types


def _as_int(name: str, value: object, minimum: int) -> int:
    """Accept Python/NumPy integers and integral-valued finite floats; reject bool."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}.")
    if isinstance(value, numbers.Integral):
        result = int(value)
    elif math.isfinite(float(value)) and float(value).is_integer():
        result = int(float(value))
    else:
        raise ValueError(f"{name} must be an integer, got {value!r}.")
    if result < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {result}.")
    return result


def _as_finite(name: str, value: object) -> float:
    """Return a finite real scalar, rejecting bool, arrays with dimensions, and NaN/inf."""
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value.item()
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a real number, got {type(value).__name__}.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {result!r}.")
    return result


def _as_real_allow_infinity(name: str, value: object) -> float:
    """Return a real scalar while allowing +/-inf as a limiting benchmark."""
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value.item()
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a real number, got {type(value).__name__}.")
    result = float(value)
    if math.isnan(result):
        raise ValueError(f"{name} must not be NaN.")
    return result


def _check_var_sr(var_sr: object) -> float:
    value = _as_finite("var_sr", var_sr)
    if value < 0.0:
        raise ValueError(f"var_sr must be non-negative, got {value!r}.")
    return value


def _psr_denominator(sr_hat: float, skew: float, kurt: float) -> float:
    """Return sqrt(1 - skew*SR + (kurt-1)/4 * SR**2)."""
    if not math.isfinite(sr_hat):
        raise ValueError(f"sr_hat must be finite, got {sr_hat!r}.")
    inside = 1.0 - skew * sr_hat + ((kurt - 1.0) / 4.0) * sr_hat * sr_hat
    if not (inside > 0.0 and math.isfinite(inside)):
        raise ValueError(
            "non-positive or non-finite PSR variance term; "
            "skew/kurtosis may be incompatible with sr_hat"
        )
    return math.sqrt(inside)


def sharpe_ratio(
    returns: Any,
    periods_per_year: float = 252.0,
    *,
    annualize: bool = True,
) -> float:
    """Compute mean return / sample standard deviation, optionally annualised.

    NaNs are dropped; infinities are rejected. A one-column Polars DataFrame is
    accepted. Fewer than two observations return NaN with a warning. An all-zero
    series returns 0.0; a non-zero constant (or numerically near-constant) series
    returns NaN with a warning.

    The annualised result is multiplied by ``sqrt(periods_per_year)``. This
    square-root scaling assumes IID returns and is not valid under material
    serial correlation or non-stationarity.
    """
    if not isinstance(annualize, (bool, np.bool_)):
        raise TypeError("annualize must be a bool.")
    if annualize:
        periods = _as_finite("periods_per_year", periods_per_year)
        if periods <= 0.0:
            raise ValueError("periods_per_year must be positive and finite.")

    x = _as_1d(returns)
    if np.isinf(x).any():
        raise ValueError("returns must not contain +/-inf; NaN is dropped as missing data.")
    x = x[np.isfinite(x)]
    if x.size < 2:
        warnings.warn(
            "sharpe_ratio: fewer than two finite observations, returning NaN",
            UserWarning,
            stacklevel=2,
        )
        return float("nan")
    if np.all(x == 0.0):
        return 0.0

    scale = float(np.max(np.abs(x)))
    # Scale first so the near-constant check and moments remain stable for very
    # large or very small finite returns.
    z = x / scale
    if float(np.ptp(z)) <= 1e-12:
        warnings.warn(
            "sharpe_ratio: returns are constant or numerically near-constant; returning NaN",
            UserWarning,
            stacklevel=2,
        )
        return float("nan")

    sd = float(np.std(z, ddof=1))
    sr = float(np.mean(z)) / sd
    return sr * math.sqrt(periods) if annualize else sr


def probabilistic_sharpe_ratio(
    sr_hat: float,
    sr_benchmark: float,
    n_obs: int,
    skew: float = 0.0,
    kurtosis: float = 3.0,
) -> float:
    """Compute PSR: probability that the true non-annualised SR exceeds a benchmark.

    Implements AFML 14.7.2:

    ``Z(((sr_hat - sr_benchmark) * sqrt(T - 1)) / ``
    ``sqrt(1 - skew*sr_hat + (kurtosis - 1)*sr_hat**2/4))``.

    ``skew`` is sample skewness and ``kurtosis`` is non-excess kurtosis.
    Infinite benchmarks are accepted as limiting cases (PSR 0 or 1); NaN is not.
    """
    sr = _as_finite("sr_hat", sr_hat)
    benchmark = _as_real_allow_infinity("sr_benchmark", sr_benchmark)
    observations = _as_int("n_obs", n_obs, minimum=2)
    g3 = _as_finite("skew", skew)
    g4 = _as_finite("kurtosis", kurtosis)

    denominator = _psr_denominator(sr, g3, g4)
    if benchmark == math.inf:
        return 0.0
    if benchmark == -math.inf:
        return 1.0

    z = (sr - benchmark) * math.sqrt(observations - 1) / denominator
    return float(norm.cdf(z))


def expected_max_sharpe(n_trials: int, var_sr: float) -> float:
    """Estimate the expected maximum SR among N IID zero-mean Normal trials.

    Uses the Euler--Mascheroni approximation from AFML 14.7.3, scaled by the
    standard deviation ``sqrt(var_sr)`` of trial Sharpe ratios. For one trial,
    returns 0.0 (the book's two-quantile approximation is undefined at N=1).
    """
    count = _as_int("n_trials", n_trials, minimum=1)
    variance = _check_var_sr(var_sr)
    if count == 1 or variance == 0.0:
        return 0.0

    try:
        n = float(count)
    except OverflowError as exc:
        raise ValueError("n_trials is too large for the floating-point approximation.") from exc
    tail = 1.0 / n
    # isf(q) is numerically more stable than ppf(1-q) when q is very small.
    a = float(norm.isf(tail))
    b = float(norm.isf(tail / math.e))
    expected_standard_max = (
        (1.0 - EULER_MASCHERONI) * a + EULER_MASCHERONI * b
    )
    return math.sqrt(variance) * expected_standard_max


@dataclass(frozen=True)
class DeflatedSharpeResult:
    """DSR together with the expected-maximum benchmark and its input values."""

    dsr: float
    sr_hat: float
    sr_star: float
    n_trials: int
    n_obs: int
    skew: float
    kurt: float

    def _repr_html_(self) -> str:
        """Compact notebook representation without a project-specific display helper."""
        rows = [
            ("dsr", self.dsr),
            ("sr_hat", self.sr_hat),
            ("sr_star", self.sr_star),
            ("n_trials", self.n_trials),
            ("n_obs", self.n_obs),
            ("skew", self.skew),
            ("kurt", self.kurt),
        ]
        body = "".join(
            f"<tr><th>{html.escape(str(key))}</th><td>{html.escape(str(value))}</td></tr>"
            for key, value in rows
        )
        return f'<table><caption>DeflatedSharpeResult</caption><tbody>{body}</tbody></table>'


def deflated_sharpe(
    sr_hat: float,
    n_trials: int,
    var_sr: float,
    n_obs: int,
    skew: float = 0.0,
    kurt: float = 3.0,
) -> DeflatedSharpeResult:
    """Compute DSR and return the expected-maximum Sharpe benchmark as well.

    ``sr_hat`` is the selected (usually best) observed non-annualised SR.
    ``var_sr`` is the cross-trial variance of non-annualised SR estimates and is
    an input: this function does not estimate it. ``skew`` and ``kurt`` describe
    the selected strategy's return distribution.
    """
    trials = _as_int("n_trials", n_trials, minimum=1)
    observations = _as_int("n_obs", n_obs, minimum=2)
    sr = _as_finite("sr_hat", sr_hat)
    variance = _check_var_sr(var_sr)
    g3 = _as_finite("skew", skew)
    g4 = _as_finite("kurt", kurt)

    sr_star = expected_max_sharpe(trials, variance)
    dsr = probabilistic_sharpe_ratio(sr, sr_star, observations, g3, g4)
    return DeflatedSharpeResult(
        dsr=dsr,
        sr_hat=sr,
        sr_star=sr_star,
        n_trials=trials,
        n_obs=observations,
        skew=g3,
        kurt=g4,
    )


def deflated_sharpe_ratio(
    sr_hat: float,
    n_trials: int,
    var_sr: float,
    n_obs: int,
    skew: float = 0.0,
    kurt: float = 3.0,
) -> float:
    """Return only the DSR probability; see :func:`deflated_sharpe` for details."""
    return deflated_sharpe(sr_hat, n_trials, var_sr, n_obs, skew, kurt).dsr


def min_track_record_length(
    sr_hat: float,
    sr_benchmark: float,
    skew: float = 0.0,
    kurt: float = 3.0,
    prob: float = 0.95,
) -> float:
    """Solve the PSR equation for the minimum number of observations.

    Returns a real-valued T; use ``ceil`` for a whole-number observation count.
    Requires ``sr_hat > sr_benchmark`` and ``prob >= 0.5``. The latter follows
    because PSR is above 0.5 for every positive track length when the observed
    SR exceeds the benchmark.
    """
    sr = _as_finite("sr_hat", sr_hat)
    benchmark = _as_finite("sr_benchmark", sr_benchmark)
    g3 = _as_finite("skew", skew)
    g4 = _as_finite("kurt", kurt)
    target = _as_finite("prob", prob)

    if not 0.0 < target < 1.0:
        raise ValueError("prob must lie in (0, 1).")
    if sr <= benchmark:
        raise ValueError("minTRL requires sr_hat > sr_benchmark.")
    if target < 0.5:
        raise ValueError(
            "minTRL requires prob >= 0.5 when sr_hat > sr_benchmark; "
            "no track length reaches a lower probability."
        )

    denom = _psr_denominator(sr, g3, g4)
    z = float(norm.ppf(target))
    return 1.0 + denom * denom * (z / (sr - benchmark)) ** 2


def _finite_returns(returns: Any) -> FloatArray:
    """Return a finite 1-D return vector, refusing missing and infinite values."""
    x = _as_1d(returns)
    if np.isnan(x).any():
        raise ValueError("returns must not contain NaN/null values; drop missing values first.")
    if np.isinf(x).any():
        raise ValueError("returns must contain only finite values.")
    return x


def _unit_scale(values: FloatArray) -> FloatArray:
    """Scale a vector by its maximum absolute value without changing its HHI."""
    if values.size == 0:
        return values
    largest = float(np.max(np.abs(values)))
    return values / largest if largest > 0.0 else values


def _sums_to_zero(values: FloatArray) -> bool:
    """Detect a zero (or numerically negligible) sum relative to total magnitude."""
    if values.size == 0:
        return True
    return bool(abs(float(np.sum(values))) <= 1e-12 * float(np.sum(np.abs(values))))


def _hhi(values: FloatArray) -> float:
    """Normalised HHI; NaN for <=2 observations, error for a zero total."""
    n = values.size
    if n <= 2:
        return float("nan")
    scaled = _unit_scale(values)
    if _sums_to_zero(scaled):
        raise ValueError("returns sum to zero, so HHI weights r / sum(r) are undefined.")
    weights = scaled / float(np.sum(scaled))
    raw_hhi = float(np.sum(weights * weights))
    return (raw_hhi - 1.0 / n) / (1.0 - 1.0 / n)


def _concentration_or_nan(values: FloatArray) -> float:
    """HHI for a sub-series; undefined/short sub-series map to NaN."""
    if values.size <= 2 or _sums_to_zero(_unit_scale(values)):
        return float("nan")
    return _hhi(values)


def hhi_concentration(returns: Any) -> float:
    """Compute normalised HHI concentration for a return vector (AFML Snippet 14.3).

    ``w_i = r_i / sum(r)`` and
    ``HHI = (sum(w_i**2) - 1/n) / (1 - 1/n)``.
    Equal returns produce 0; one non-zero return among n produces 1. For mixed
    signs, weights need not lie in [0, 1], so the result can exceed 1.
    """
    return _hhi(_finite_returns(returns))


@dataclass(frozen=True)
class ReturnConcentration:
    """HHI of non-negative returns, negative returns, and calendar-period counts."""

    positive: float
    negative: float
    time: float


def _require_time_frame(
    frame: Any,
    *,
    timestamp_col: str,
    value_col: str,
    name: str,
) -> tuple[Any, Any]:
    """Validate a Polars time/value DataFrame and return its timestamp/value Series."""
    polars = _require_polars()
    if not isinstance(frame, polars.DataFrame):
        raise TypeError(f"{name} must be a polars.DataFrame with explicit time and value columns.")
    if timestamp_col == value_col:
        raise ValueError("timestamp_col and value_col must be different column names.")
    missing = [c for c in (timestamp_col, value_col) if c not in frame.columns]
    if missing:
        raise ValueError(f"{name} is missing required column(s): {missing!r}.")

    timestamps = frame.get_column(timestamp_col)
    values = frame.get_column(value_col)
    if values.dtype == polars.Boolean or not _polars_numeric_dtype(values.dtype):
        raise ValueError(f"{name}.{value_col} must be numeric, got dtype {values.dtype!r}.")
    if values.null_count():
        rows = np.flatnonzero(values.is_null().to_numpy()).tolist()
        raise ValueError(f"{name}.{value_col} contains null values at rows {rows}.")
    try:
        numeric = values.cast(polars.Float64, strict=True).to_numpy().astype(np.float64, copy=False)
    except Exception as exc:
        raise ValueError(f"{name}.{value_col} cannot be converted to float64.") from exc
    if not np.isfinite(numeric).all():
        bad_row = int(np.flatnonzero(~np.isfinite(numeric))[0])
        raise ValueError(f"{name}.{value_col} must be finite; invalid value at row {bad_row}.")

    _timestamp_units(timestamps, name=timestamp_col)  # validates dtype and null timestamps
    return timestamps, numeric


def _timestamp_units(timestamps: Any, *, name: str) -> tuple[npt.NDArray[np.int64], float]:
    """Return integer timestamp units and units-per-day for Polars Date/Datetime.

    Keeping the original integer unit avoids an unnecessary conversion to
    nanoseconds (and its narrower representable date range).
    """
    polars = _require_polars()
    if timestamps.null_count():
        rows = np.flatnonzero(timestamps.is_null().to_numpy()).tolist()
        raise ValueError(f"{name} contains null timestamp(s) at rows {rows}.")

    dtype = timestamps.dtype
    if dtype == polars.Date:
        raw = timestamps.cast(polars.Int32).to_numpy().astype(np.int64, copy=False)
        return raw, 1.0

    try:
        base_type = dtype.base_type()
    except AttributeError:
        base_type = dtype
    if base_type != polars.Datetime:
        raise TypeError(f"{name} must have Polars Date or Datetime dtype, got {dtype!r}.")

    unit = getattr(dtype, "time_unit", "us")
    units_per_day = {
        "ns": 86_400_000_000_000.0,
        "us": 86_400_000_000.0,
        "ms": 86_400_000.0,
    }.get(unit)
    if units_per_day is None:
        raise ValueError(f"unsupported Polars Datetime unit {unit!r} in {name}.")
    raw = timestamps.cast(polars.Int64).to_numpy().astype(np.int64, copy=False)
    return raw, units_per_day


def _time_days_from_start(timestamps: Any, *, name: str) -> tuple[FloatArray, npt.NDArray[np.int64]]:
    raw, units_per_day = _timestamp_units(timestamps, name=name)
    if raw.size == 0:
        return np.empty(0, dtype=np.float64), raw
    # Subtract while still integer-valued, then convert the smaller difference.
    offsets = (raw - raw[0]).astype(np.float64) / units_per_day
    return offsets, raw


def _strictly_increasing(raw: npt.NDArray[np.int64], *, name: str) -> None:
    if raw.size > 1 and np.any(raw[1:] <= raw[:-1]):
        raise ValueError(f"{name} timestamps must be strictly increasing and unique.")


def _frame_with_time_mask(
    timestamps: Any,
    timestamp_col: str,
    mask: npt.NDArray[np.bool_],
) -> Any:
    """Filter timestamps by a positional mask while preserving Polars time dtype."""
    polars = _require_polars()
    return polars.DataFrame({timestamp_col: timestamps}).filter(
        polars.Series("_keep", mask)
    )


def bet_timing(
    positions: Any,
    *,
    timestamp_col: str = "timestamp",
    position_col: str = "position",
) -> Any:
    """Return timestamps at which a bet is flattened or its sign is flipped.

    ``positions`` must be a Polars DataFrame containing ``timestamp_col`` and
    ``position_col``. Timestamps must be strictly increasing. The first row is
    treated as having no predecessor, so a flat first position is a bet end.
    The final timestamp is always included to report an open position at the
    end of the sample.
    """
    timestamps, values = _require_time_frame(
        positions,
        timestamp_col=timestamp_col,
        value_col=position_col,
        name="positions",
    )
    _, raw = _time_days_from_start(timestamps, name=timestamp_col)
    _strictly_increasing(raw, name="positions")
    if values.size == 0:
        raise ValueError("positions must contain at least one observation.")

    ends = np.zeros(values.size, dtype=bool)
    if values.size:
        previous_open = np.r_[True, values[:-1] != 0.0]
        ends |= (values == 0.0) & previous_open
        if values.size > 1:
            prev = values[:-1]
            curr = values[1:]
            flips = ((prev < 0.0) & (curr > 0.0)) | ((prev > 0.0) & (curr < 0.0))
            ends[1:] |= flips
        ends[-1] = True

    return _frame_with_time_mask(timestamps, timestamp_col, ends)


@njit(cache=True)
def _holding_kernel(pos: FloatArray, tdiff: FloatArray) -> tuple[float, float]:
    """Return (days * size closed, size closed), matching AFML Snippet 14.2."""
    weighted = 0.0
    closed = 0.0
    t_entry = 0.0
    for i in range(1, pos.shape[0]):
        p_prev = pos[i - 1]
        p_now = pos[i]
        p_diff = p_now - p_prev

        # Increase or unchanged: update the size-weighted average entry time.
        if p_prev == 0.0 or p_diff == 0.0 or ((p_diff > 0.0) == (p_prev > 0.0)):
            if p_now != 0.0:
                t_entry = (t_entry * p_prev + tdiff[i] * p_diff) / p_now
        # Flip: close the entire old side and start the new side at this timestamp.
        elif p_now != 0.0 and ((p_now > 0.0) != (p_prev > 0.0)):
            size = abs(p_prev)
            weighted += (tdiff[i] - t_entry) * size
            closed += size
            t_entry = tdiff[i]
        # Reduction or flattening: only the size removed is closed.
        else:
            size = abs(p_diff)
            weighted += (tdiff[i] - t_entry) * size
            closed += size

    return weighted, closed


def holding_period(
    positions: Any,
    *,
    timestamp_col: str = "timestamp",
    position_col: str = "position",
) -> float:
    """Return size-weighted average holding period in days (AFML Snippet 14.2).

    Only position size that is closed by a reduction, flattening or flip
    contributes. An open position at the final timestamp is not included. When
    no size is closed, returns NaN. Long and short positions are both supported.
    """
    timestamps, values = _require_time_frame(
        positions,
        timestamp_col=timestamp_col,
        value_col=position_col,
        name="positions",
    )
    tdiff, raw = _time_days_from_start(timestamps, name=timestamp_col)
    _strictly_increasing(raw, name="positions")
    if values.size == 0:
        raise ValueError("positions must contain at least one observation.")

    if values.size < 2:
        return float("nan")
    # The metric is invariant to a common scale of all position sizes. Normalising
    # prevents multiplication by time from overflowing for very large positions.
    largest = float(np.max(np.abs(values)))
    if largest > 0.0:
        values = values / largest
    weighted, closed = _holding_kernel(
        np.ascontiguousarray(values, dtype=np.float64),
        np.ascontiguousarray(tdiff, dtype=np.float64),
    )
    return float(weighted / closed) if closed > 0.0 else float("nan")


def _normalise_frequency(freq: str | None) -> str:
    """Translate common Pandas-style aliases to Polars duration strings."""
    if freq is None:
        return "1mo"
    if not isinstance(freq, str) or not freq.strip():
        raise ValueError("freq must be a non-empty Polars duration string or None.")
    value = freq.strip()
    aliases = {
        "M": "1mo", "ME": "1mo", "MS": "1mo",
        "W": "1w", "D": "1d", "H": "1h", "T": "1m", "min": "1m",
    }
    return aliases.get(value, value)


def _calendar_counts(timestamps: Any, *, freq: str) -> FloatArray:
    """Count observations in each calendar bin, including empty bins in between."""
    polars = _require_polars()
    bucket = timestamps.dt.truncate(every=freq)
    first = bucket.min()
    last = bucket.max()
    if first is None or last is None:
        return np.empty(0, dtype=np.float64)

    if timestamps.dtype == polars.Date:
        grid = polars.date_range(start=first, end=last, interval=freq, eager=True)
    else:
        dtype = timestamps.dtype
        time_unit = getattr(dtype, "time_unit", "us")
        grid = polars.datetime_range(
            start=first,
            end=last,
            interval=freq,
            time_unit=time_unit,
            eager=True,
        )

    bucket_name = "_period"
    count_name = "_count"
    counts = (
        polars.DataFrame({bucket_name: bucket})
        .group_by(bucket_name)
        .len(name=count_name)
    )
    complete = (
        polars.DataFrame({bucket_name: grid})
        .join(counts, on=bucket_name, how="left")
        .get_column(count_name)
        .fill_null(0)
        .cast(polars.Float64)
        .to_numpy()
    )
    return np.asarray(complete, dtype=np.float64)


def return_concentration(
    returns: Any,
    freq: str | None = None,
    *,
    timestamp_col: str = "timestamp",
    return_col: str = "return",
) -> ReturnConcentration:
    """Compute sign and calendar-time concentration (AFML Snippet 14.3).

    Input is a Polars DataFrame with explicit timestamp and return columns.
    ``positive`` uses returns >= 0; ``negative`` uses returns < 0; ``time`` uses
    the counts of observations in each calendar bin. Missing bins between the
    first and last observation are represented by zero counts. A component is
    NaN when it has <=2 values or its total is zero.
    """
    timestamps, values = _require_time_frame(
        returns,
        timestamp_col=timestamp_col,
        value_col=return_col,
        name="returns",
    )
    if values.size == 0:
        raise ValueError("returns must contain at least one observation.")

    period = _normalise_frequency(freq)
    counts = _calendar_counts(timestamps, freq=period)
    return ReturnConcentration(
        positive=_concentration_or_nan(values[values >= 0.0]),
        negative=_concentration_or_nan(values[values < 0.0]),
        time=_concentration_or_nan(counts),
    )


def drawdown_time_under_water(
    pnl: Any,
    dollars: bool = False,
    *,
    timestamp_col: str = "timestamp",
    pnl_col: str = "pnl",
) -> tuple[Any, Any]:
    """Return drawdown depth and time under water for each high-water mark.

    ``pnl`` is a Polars DataFrame with explicit timestamp and PnL/equity columns.
    With ``dollars=False``, PnL must be strictly positive and drawdown is
    ``1 - trough / high_water_mark``. With ``dollars=True``, it is the absolute
    difference ``high_water_mark - trough``.

    The returned pair contains two DataFrames:
    * ``dd``: ``timestamp_col`` and ``dd``; one row for each high-water-mark
      segment that is followed by a drawdown, including an open final drawdown.
    * ``tuw``: ``timestamp_col`` and ``tuw``; elapsed years from each drawdown's
      high-water mark to the immediately following, strictly higher HWM. The
      final open drawdown has no time-under-water observation.

    A year is 365.25 days. Importantly, the recovery time is measured to the next
    HWM even when that intermediate HWM itself has no drawdown.
    """
    if not isinstance(dollars, (bool, np.bool_)):
        raise TypeError("dollars must be a bool.")

    timestamps, values = _require_time_frame(
        pnl,
        timestamp_col=timestamp_col,
        value_col=pnl_col,
        name="pnl",
    )
    if values.size == 0:
        raise ValueError("pnl must contain at least one observation.")
    tdiff, raw = _time_days_from_start(timestamps, name=timestamp_col)
    _strictly_increasing(raw, name="pnl")

    if not dollars and not bool(np.all(values > 0.0)):
        raise ValueError(
            "pnl must be strictly positive when dollars=False because drawdown is "
            "divided by the high-water mark."
        )

    hwm = np.maximum.accumulate(values)
    starts = np.flatnonzero(np.r_[True, hwm[1:] != hwm[:-1]])
    run_min = np.minimum.reduceat(values, starts)
    run_hwm = hwm[starts]
    keep = run_hwm > run_min

    dd_values = (
        run_hwm[keep] - run_min[keep]
        if dollars
        else 1.0 - run_min[keep] / run_hwm[keep]
    )
    dd_mask = np.zeros(values.size, dtype=bool)
    dd_mask[starts[keep]] = True
    dd_timestamps = _frame_with_time_mask(timestamps, timestamp_col, dd_mask)
    dd = dd_timestamps.with_columns(
        pl.Series("dd", np.asarray(dd_values, dtype=np.float64))
    )

    # For drawdown run j, recovery is the next HWM segment, not the next segment
    # that also happens to contain a drawdown. This avoids overstating TuW when an
    # intermediate HWM has no drawdown of its own.
    tuw_run_mask = keep & (np.arange(starts.size) < starts.size - 1)
    tuw_indices = starts[tuw_run_mask]
    next_hwm_indices = starts[np.flatnonzero(tuw_run_mask) + 1]
    tuw_values = (tdiff[next_hwm_indices] - tdiff[tuw_indices]) / 365.25
    tuw_mask = np.zeros(values.size, dtype=bool)
    tuw_mask[tuw_indices] = True
    tuw_timestamps = _frame_with_time_mask(timestamps, timestamp_col, tuw_mask)
    tuw = tuw_timestamps.with_columns(
        pl.Series("tuw", np.asarray(tuw_values, dtype=np.float64))
    )
    return dd, tuw
