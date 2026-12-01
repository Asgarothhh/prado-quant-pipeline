"""Strategy risk statistics (AFML chapter 15), with Polars input/output support.

The model assumes IID bets with two outcomes: pt > 0 with probability p and
sl < 0 otherwise. Scalar statistics use Python floats; return samples may be
provided as Polars Series/DataFrames, NumPy arrays, or one-dimensional lists.

Functions
---------
binomial_sharpe
    Annualised Sharpe ratio of IID two-outcome bets.
implied_precision
    Hit rate required to reach a target annualised Sharpe ratio.
implied_frequency
    Annual bet frequency required to reach a target Sharpe ratio.
probability_of_failure
    AFML Snippet 15.5 probability-of-failure approximation.
mixture_returns
    Sample from a mixture of two Gaussian distributions.

Polars conventions
------------------
For ``probability_of_failure``, pass a ``pl.Series`` or a one-column
``pl.DataFrame``. ``mixture_returns`` returns a ``pl.Series`` named
``"return"`` when Polars is installed. NumPy inputs are also supported.

Notes
-----
The model assumes IID bets. It does not estimate dependence, hit rate,
payoff means, or the parameters of the Gaussian mixture.
"""

from __future__ import annotations

import math
import numbers

import numpy as np
from scipy.stats import norm

try:
    import polars as pl
except ImportError:  # Scalar functions remain usable without Polars.
    pl = None

__all__ = [
    "binomial_sharpe",
    "implied_precision",
    "implied_frequency",
    "probability_of_failure",
    "mixture_returns",
]

_TINY = float(np.finfo(np.float64).tiny)


def _require_polars() -> None:
    if pl is None:
        raise ImportError(
            "Polars is required for Polars input/output. Install it with `pip install polars`."
        )


def _as_finite(name: str, value: object) -> float:
    """Convert a real scalar to finite float64; reject bool and non-real values."""
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value.item()
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a real number, got {type(value).__name__}")
    try:
        result = float(value)
    except OverflowError:
        raise ValueError(f"{name} is outside the float64 range") from None
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {result}")
    return result


def _as_count(name: str, value: object, minimum: int) -> int:
    """Convert an integer-like count; bool and integral-valued floats are rejected."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    result = int(value)
    if result < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {result}")
    return result


def _check_prob(p: object) -> float:
    result = _as_finite("p", p)
    if not 0.0 < result < 1.0:
        raise ValueError(f"p must be strictly between 0 and 1, got {result}")
    return result


def _check_freq(freq: object) -> float:
    result = _as_finite("freq", freq)
    if result <= 0.0:
        raise ValueError(f"freq must be positive, got {result}")
    return result


def _check_payoffs(pt: object, sl: object) -> tuple[float, float]:
    profit = _as_finite("pt", pt)
    stop = _as_finite("sl", sl)
    if profit <= 0.0:
        raise ValueError(f"pt must be positive (a winning bet's profit), got {profit}")
    if stop >= 0.0:
        raise ValueError(f"sl must be negative (a losing bet's return), got {stop}")
    return profit, stop


def _unit_payoffs(pt: float, sl: float) -> tuple[float, float]:
    """Scale payoffs without changing their ratio or the resulting Sharpe."""
    scale = max(pt, -sl)
    return pt / scale, sl / scale


def _to_numpy_1d(values: object, name: str = "returns") -> np.ndarray:
    """Convert a supported vector or one-column table to float64 NumPy data."""
    if pl is not None and isinstance(values, pl.Series):
        raw = values.to_numpy()
    elif pl is not None and isinstance(values, pl.DataFrame):
        if values.width != 1:
            raise ValueError(
                f"{name} must be a Polars Series or one-column DataFrame, got {values.width} columns"
            )
        raw = values.to_series(0).to_numpy()
    else:
        raw = np.asarray(values)

    if raw.ndim == 0:
        raise ValueError(f"{name} must be a sequence of numbers, got a scalar")
    if raw.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain real numeric values, got dtype {raw.dtype}")
    if raw.ndim > 1 and int(np.prod(raw.shape[1:])) > 1:
        raise ValueError(f"{name} must be one-dimensional or one column, got shape {raw.shape}")
    try:
        result = np.asarray(raw, dtype=np.float64).ravel()
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain values representable as float64") from exc
    return result


def _as_returns(returns: object) -> np.ndarray:
    """Return finite one-dimensional returns with both positive and non-positive values."""
    values = _to_numpy_1d(returns)
    if not np.isfinite(values).all():
        raise ValueError("returns must be finite; NaN and inf are not allowed")
    if not np.any(values > 0.0):
        raise ValueError("returns must contain at least one positive value")
    if not np.any(values <= 0.0):
        raise ValueError("returns must contain at least one value <= 0")
    return values


def binomial_sharpe(
    p: float,
    freq: float,
    pt: float = 1.0,
    sl: float = -1.0,
) -> float:
    """Annualised Sharpe ratio of IID bets with two possible outcomes.

    The per-bet mean is ``p * pt + (1-p) * sl`` and the standard deviation is
    ``(pt-sl) * sqrt(p*(1-p))``. IID annualisation multiplies the per-bet
    Sharpe ratio by ``sqrt(freq)``.
    """
    p = _check_prob(p)
    freq = _check_freq(freq)
    pt, sl = _unit_payoffs(*_check_payoffs(pt, sl))
    width = pt - sl
    mean = width * p + sl
    std = width * math.sqrt(p * (1.0 - p))
    return float(mean / std * math.sqrt(freq))


def implied_precision(
    sl: float,
    pt: float,
    freq: float,
    target_sharpe: float,
) -> float:
    """Return the unique hit rate in (0, 1) matching a target annualised Sharpe.

    Uses the quadratic solution from AFML Snippet 15.3. The negative-target
    branch uses the rationalised smaller root to reduce cancellation.
    """
    pt, sl = _unit_payoffs(*_check_payoffs(pt, sl))
    freq = _check_freq(freq)
    target = _as_finite("target_sharpe", target_sharpe)

    width = pt - sl
    target_width = target * width
    t2 = target_width * target_width
    a = (freq + target * target) * width * width
    c = freq * sl * sl
    minus_b = t2 + 2.0 * freq * (-sl) * width
    root = abs(target) * width * math.sqrt(t2 + 4.0 * freq * (-sl) * pt)

    if not all(math.isfinite(value) for value in (a, t2, minus_b, root)):
        raise ValueError("target_sharpe is too large in magnitude for float64 arithmetic")

    if target >= 0.0:
        precision = (minus_b + root) / (2.0 * a)
    else:
        denominator = minus_b + root
        precision = 2.0 * c / denominator if denominator > 0.0 else 0.0

    if not (_TINY <= precision < 1.0):
        raise ValueError(
            "target_sharpe gives a hit rate that is not a normal float strictly between 0 and 1"
        )
    return float(precision)


def implied_frequency(
    sl: float,
    pt: float,
    p: float,
    target_sharpe: float,
) -> float:
    """Return the positive annual bet frequency matching a target Sharpe.

    Returns NaN when no positive frequency can produce the requested signed
    Sharpe ratio, including a zero target or zero expected bet return.
    """
    pt, sl = _unit_payoffs(*_check_payoffs(pt, sl))
    p = _check_prob(p)
    target = _as_finite("target_sharpe", target_sharpe)

    width = pt - sl
    mean = width * p + sl
    if target == 0.0 or mean == 0.0:
        return float("nan")

    ratio = abs(target * width) * math.sqrt(p * (1.0 - p)) / abs(mean)
    freq = ratio * ratio
    if not math.isfinite(freq):
        raise ValueError("target_sharpe is too large in magnitude for float64 arithmetic")
    if freq < _TINY:
        raise ValueError(
            "target_sharpe gives a frequency below the normal float range; "
            "no float64 frequency reaches it"
        )

    achieved = binomial_sharpe(p, freq, pt, sl)
    if not math.isclose(achieved, target, rel_tol=1e-9, abs_tol=1e-12):
        return float("nan")
    return float(freq)


def probability_of_failure(
    returns: object,
    freq: float,
    target_sharpe: float,
) -> float:
    """Estimate the probability of falling short of a target Sharpe (AFML 15.5).

    ``returns`` may be a Polars Series, one-column DataFrame, NumPy array, or
    one-dimensional list. The function estimates the hit rate and the mean
    positive/non-positive payoffs from the supplied sample.

    This preserves the AFML Snippet 15.5 scale ``p*(1-p)`` in the normal CDF.
    It is not the conventional standard error ``sqrt(p*(1-p)/n)``.
    """
    values = _as_returns(returns)
    freq = _check_freq(freq)
    target = _as_finite("target_sharpe", target_sharpe)

    positive = values > 0.0
    scale = float(np.max(np.abs(values)))
    unit = values / scale
    r_pos = float(unit[positive].mean()) * scale
    r_neg = float(unit[~positive].mean()) * scale
    hit_rate = float(positive.mean())

    if r_neg == 0.0:
        raise ValueError("returns: every non-positive return is zero, so the mean loss is 0")

    threshold = implied_precision(r_neg, r_pos, freq, target)
    return float(
        norm.cdf(
            threshold,
            loc=hit_rate,
            scale=hit_rate * (1.0 - hit_rate),
        )
    )


def mixture_returns(
    mu1: float,
    mu2: float,
    sigma1: float,
    sigma2: float,
    prob1: float,
    n_obs: int,
    seed: int | None = None,
):
    """Sample a two-Gaussian mixture.

    Returns a Polars Series named ``"return"``. Component 1 contributes
    ``round(n_obs * prob1)`` observations; the combined sample is shuffled.
    """
    _require_polars()
    mu1 = _as_finite("mu1", mu1)
    mu2 = _as_finite("mu2", mu2)
    sigma1 = _as_finite("sigma1", sigma1)
    sigma2 = _as_finite("sigma2", sigma2)

    if sigma1 < 0.0 or sigma2 < 0.0:
        raise ValueError(f"sigma1 and sigma2 must be non-negative, got {sigma1} and {sigma2}")

    prob1 = _as_finite("prob1", prob1)
    if not 0.0 <= prob1 <= 1.0:
        raise ValueError(f"prob1 must be between 0 and 1, got {prob1}")

    n_obs = _as_count("n_obs", n_obs, minimum=1)
    if n_obs > np.iinfo(np.int64).max:
        raise ValueError(f"n_obs must be at most {np.iinfo(np.int64).max}, got {n_obs}")

    if seed is not None:
        seed = _as_count("seed", seed, minimum=0)

    rng = np.random.default_rng(seed)
    n1 = int(round(n_obs * prob1))
    first = rng.normal(mu1, sigma1, size=n1)
    second = rng.normal(mu2, sigma2, size=n_obs - n1)
    sample = np.concatenate((first, second))

    if not np.isfinite(sample).all():
        raise ValueError("sigma1, sigma2, mu1 or mu2 is too large: some draws overflow float64")

    rng.shuffle(sample)
    return pl.Series("return", sample)
