"""Market microstructure features (AFML ch. 19), with Polars/NumPy inputs.

Polars Series have no row index, so paired Series are aligned positionally.
Keep their row order identical before passing them to a function. Functions
that naturally return a vector preserve a Polars Series name; aggregate
statistics return Python floats, and bucket/regression helpers return NumPy
arrays as documented.

The numerical kernels remain NumPy/Numba based. Polars is used only at the
input/output boundary; no pandas dependency is required.
"""

from __future__ import annotations

import math
import numbers
from typing import TYPE_CHECKING, Any, Union

import numpy as np
from scipy.special import ndtr

from src.jit import jit

if TYPE_CHECKING:
    import polars as pl

__all__ = [
    "tick_rule",
    "roll_measure",
    "becker_parkinson_volatility",
    "corwin_schultz_spread",
    "kyle_lambda",
    "kyle_lambda_tstat",
    "amihud_illiquidity",
    "hasbrouck_lambda",
    "hasbrouck_lambda_tstat",
    "signed_root_dollar_volume",
    "bulk_volume_classification",
    "vpin",
]

ArrayLike = Union[np.ndarray, "pl.Series"]

_SQRT2 = math.sqrt(2.0)
_DEN = 3.0 - 2.0 * _SQRT2
_K2 = math.sqrt(8.0 / math.pi)
_SUM_FLOOR = float(np.finfo(np.float64).tiny)
_MAX_BARS = 10_000_000


def _is_polars_series(value: Any) -> bool:
    """Detect Polars Series without importing Polars at module import time."""
    cls = type(value)
    return cls.__name__ == "Series" and cls.__module__.split(".", 1)[0] == "polars"


def _polars_module():
    try:
        import polars as pl
    except ImportError as exc:
        raise ImportError(
            "Polars input/output requires Polars. Install it with: pip install polars"
        ) from exc
    return pl


def _raw_array(value: Any, name: str) -> np.ndarray:
    """Convert an array-like input to NumPy without changing its element dtype."""
    if _is_polars_series(value):
        if value.null_count():
            raise ValueError(f"{name} contains null values; remove or fill them first.")
        try:
            return np.asarray(value.to_numpy())
        except Exception as exc:
            raise ValueError(f"{name} could not be converted to a NumPy array.") from exc
    try:
        return np.asarray(value)
    except Exception as exc:
        raise ValueError(f"{name} must be array-like.") from exc


def _to_float(x: ArrayLike, name: str) -> np.ndarray:
    """Return a contiguous one-dimensional float64 array.

    Polars has no index, so temporal order is the order of the Series values.
    """
    if _is_polars_series(x):
        if x.null_count():
            raise ValueError(f"{name} contains null values; remove or fill them first.")
        pl = _polars_module()
        try:
            arr = x.cast(pl.Float64, strict=True).to_numpy()
        except Exception as exc:
            raise ValueError(f"{name} must contain numeric values.") from exc
    else:
        try:
            arr = np.asarray(x, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must contain numeric values.") from exc
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {arr.shape}")
    return np.ascontiguousarray(arr, dtype=np.float64)


def _check_same_index(a: ArrayLike, b: ArrayLike, what: str) -> None:
    """Check positional compatibility of paired inputs.

    Unlike pandas Series, Polars Series do not carry an index. Two Polars
    Series (or a Series and an ndarray) are therefore paired by row position;
    equality of timestamps must be established by the caller before extraction.
    """
    try:
        na = len(a)
        nb = len(b)
    except TypeError:
        return
    if na != nb:
        raise ValueError(f"{what} must have the same length; got {na} and {nb}.")


def _rewrap(out: np.ndarray, like: ArrayLike) -> ArrayLike:
    """Preserve the Polars Series interface and name when the input is Polars."""
    if _is_polars_series(like):
        pl = _polars_module()
        return pl.Series(name=like.name, values=out)
    return out


def _require_finite(arr: np.ndarray, name: str) -> np.ndarray:
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values.")
    return arr


# ---------------------------------------------------------------------------
# 19.3.1 Tick rule
# ---------------------------------------------------------------------------

@jit
def _tick_rule_kernel(prices: np.ndarray) -> np.ndarray:
    n = prices.shape[0]
    b = np.ones(n, dtype=np.int64)
    for t in range(1, n):
        dp = prices[t] - prices[t - 1]
        if dp > 0.0:
            b[t] = 1
        elif dp < 0.0:
            b[t] = -1
        else:
            b[t] = b[t - 1]
    return b


def tick_rule(prices: ArrayLike) -> ArrayLike:
    """Classify trades as buyer- or seller-initiated using the tick rule.

    Returns +1 when price rises, -1 when it falls, and carries the prior sign
    when price is unchanged. The first sign is +1. Polars Series are returned
    as Polars Series with the original name; NumPy inputs return arrays.
    """
    p = _require_finite(_to_float(prices, "prices"), "prices")
    out = _tick_rule_kernel(p) if p.size else np.empty(0, dtype=np.int64)
    return _rewrap(out, prices)


# ---------------------------------------------------------------------------
# 19.3.2 Roll model
# ---------------------------------------------------------------------------

def roll_measure(prices: ArrayLike) -> float:
    """Estimate Roll's full effective spread from serial covariance of dp."""
    p = _require_finite(_to_float(prices, "prices"), "prices")
    if p.size < 3:
        raise ValueError("roll_measure needs at least 3 prices")
    dp = np.diff(p)
    if not np.all(np.isfinite(dp)):
        raise ValueError("price differences overflow float64")
    x, y = dp[1:], dp[:-1]
    cov = float(np.mean((x - x.mean()) * (y - y.mean())))
    if not math.isfinite(cov):
        scale = float(np.max(np.abs(dp)))
        if scale > 0.0:
            xs, ys = x / scale, y / scale
            cov_scaled = float(np.mean((xs - xs.mean()) * (ys - ys.mean())))
            return 2.0 * scale * math.sqrt(max(0.0, -cov_scaled))
    return 2.0 * math.sqrt(max(0.0, -cov))


# ---------------------------------------------------------------------------
# 19.3.3 / 19.3.4 High-low estimators
# ---------------------------------------------------------------------------

@jit
def _hl_window_kernel(
    high: np.ndarray, low: np.ndarray, sl: int
) -> tuple[np.ndarray, np.ndarray]:
    n = high.shape[0]
    h2 = np.empty(n, dtype=np.float64)
    for s in range(n):
        # log(H/L) = log(H) - log(L), avoiding overflow in H/L.
        h = math.log(high[s]) - math.log(low[s])
        h2[s] = h * h
    beta = np.full(n, np.nan)
    gamma = np.full(n, np.nan)
    for t in range(sl, n):
        acc = 0.0
        for k in range(sl):
            acc += h2[t - k] + h2[t - k - 1]
        beta[t] = acc / sl
    for t in range(1, n):
        hh = max(high[t - 1], high[t])
        ll = min(low[t - 1], low[t])
        g = math.log(hh) - math.log(ll)
        gamma[t] = g * g
    return beta, gamma


def _check_hl(high: ArrayLike, low: ArrayLike, sl: int) -> tuple[np.ndarray, np.ndarray, int]:
    h = _to_float(high, "high")
    lo = _to_float(low, "low")
    _check_same_index(high, low, "high and low")
    if h.shape != lo.shape:
        raise ValueError("high and low must have the same length")
    if isinstance(sl, (bool, np.bool_)) or not isinstance(sl, numbers.Real):
        raise ValueError("sl must be an integer")
    if not math.isfinite(float(sl)) or float(sl) != int(sl):
        raise ValueError("sl must be an integer")
    sl = int(sl)
    if sl < 1:
        raise ValueError("sl must be >= 1")
    if sl > np.iinfo(np.int64).max:
        raise ValueError("sl is too large; it must fit in a 64-bit integer.")
    _require_finite(h, "high")
    _require_finite(lo, "low")
    if np.any(h <= 0.0) or np.any(lo <= 0.0):
        raise ValueError("high and low must be strictly positive")
    if np.any(h < lo):
        raise ValueError("high must be >= low in every bar")
    return h, lo, sl


def becker_parkinson_volatility(high: ArrayLike, low: ArrayLike, sl: int = 1) -> ArrayLike:
    """Becker-Parkinson high-low volatility estimate, per bar."""
    h, lo, sl = _check_hl(high, low, sl)
    beta, gamma = _hl_window_kernel(h, lo, sl)
    with np.errstate(invalid="ignore", over="ignore"):
        sigma = (
            (2.0**-0.5 - 1.0) * np.sqrt(beta) / (_K2 * _DEN)
            + np.sqrt(gamma / (_K2 * _K2 * _DEN))
        )
    sigma = np.where(sigma < 0.0, 0.0, sigma)
    return _rewrap(sigma, high)


def corwin_schultz_spread(high: ArrayLike, low: ArrayLike, sl: int = 1) -> ArrayLike:
    """Corwin-Schultz high-low bid-ask spread estimate as a price fraction."""
    h, lo, sl = _check_hl(high, low, sl)
    beta, gamma = _hl_window_kernel(h, lo, sl)
    with np.errstate(invalid="ignore", over="ignore"):
        alpha = (_SQRT2 - 1.0) * np.sqrt(beta) / _DEN - np.sqrt(gamma / _DEN)
    alpha = np.where(alpha < 0.0, 0.0, alpha)
    # Algebraically identical to 2*(exp(alpha)-1)/(1+exp(alpha)), but stable
    # for large alpha because it avoids exp(alpha) overflow.
    spread = 2.0 * np.tanh(alpha / 2.0)
    return _rewrap(spread, high)


# ---------------------------------------------------------------------------
# 19.4 Strategic trade models
# ---------------------------------------------------------------------------

@jit
def _ols_sums(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float]:
    n = x.shape[0]
    sxx = 0.0
    sxy = 0.0
    for i in range(n):
        sxx += x[i] * x[i]
        sxy += x[i] * y[i]
    lam = sxy / sxx
    ssr = 0.0
    for i in range(n):
        e = y[i] - lam * x[i]
        ssr += e * e
    return lam, sxx, sxy, ssr


@jit
def _ols_t(lam: float, ssr: float, sxx: float, n: int) -> float:
    dof = n - 1
    if ssr == 0.0:
        if lam > 0.0:
            return np.inf
        if lam < 0.0:
            return -np.inf
        return np.nan
    se = math.sqrt(ssr / dof / sxx)
    return lam / se


@jit
def _ols_origin(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """OLS through origin, scaling inputs when sums overflow or underflow."""
    n = x.shape[0]
    lam, sxx, sxy, ssr = _ols_sums(x, y)
    if math.isfinite(sxx) and math.isfinite(sxy) and math.isfinite(ssr) and sxx >= _SUM_FLOOR:
        return lam, _ols_t(lam, ssr, sxx, n)
    a = 0.0
    b = 0.0
    for i in range(n):
        a = max(a, abs(x[i]))
        b = max(b, abs(y[i]))
    if a == 0.0:
        return np.nan, np.nan
    xs = x / a
    ys = y / b if b > 0.0 else y
    lam_s, sxx_s, _, ssr_s = _ols_sums(xs, ys)
    scaled_lam = lam_s * (b / a) if b > 0.0 else 0.0
    return scaled_lam, _ols_t(lam_s, ssr_s, sxx_s, n)


def _kyle_inputs(prices: ArrayLike, signed_volume: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    _check_same_index(prices, signed_volume, "prices and signed_volume")
    p = _require_finite(_to_float(prices, "prices"), "prices")
    v = _require_finite(_to_float(signed_volume, "signed_volume"), "signed_volume")
    if p.shape != v.shape:
        raise ValueError("prices and signed_volume must have the same length")
    if p.size < 3:
        raise ValueError("kyle_lambda needs at least 3 observations")
    dp = np.diff(p)
    if not np.all(np.isfinite(dp)):
        raise ValueError("price differences overflow float64")
    return v[1:], dp


def kyle_lambda(prices: ArrayLike, signed_volume: ArrayLike) -> float:
    """Kyle's lambda: OLS slope of price changes on signed volume, no intercept."""
    x, y = _kyle_inputs(prices, signed_volume)
    if not np.any(x != 0.0):
        raise ValueError("signed_volume is identically zero")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        sxx = float(np.dot(x, x))
        sxy = float(np.dot(x, y))
    if math.isfinite(sxx) and math.isfinite(sxy) and sxx >= _SUM_FLOOR:
        return sxy / sxx
    return float(_ols_origin(x, y)[0])


def kyle_lambda_tstat(prices: ArrayLike, signed_volume: ArrayLike) -> tuple[float, float]:
    """Return Kyle's lambda and its no-intercept OLS t-statistic."""
    x, y = _kyle_inputs(prices, signed_volume)
    if not np.any(x != 0.0):
        raise ValueError("signed_volume is identically zero")
    lam, t = _ols_origin(x, y)
    return float(lam), float(t)


def amihud_illiquidity(
    returns: ArrayLike, dollar_volume: ArrayLike, method: str = "regression"
) -> float:
    """Amihud illiquidity: AFML regression or classic mean absolute-return ratio."""
    _check_same_index(returns, dollar_volume, "returns and dollar_volume")
    raw_r = _require_finite(_to_float(returns, "returns"), "returns")
    dv = _require_finite(_to_float(dollar_volume, "dollar_volume"), "dollar_volume")
    r = np.abs(raw_r)
    if r.shape != dv.shape:
        raise ValueError("returns and dollar_volume must have the same length")
    if r.size == 0:
        raise ValueError("empty input")
    if np.any(dv < 0.0):
        raise ValueError("dollar_volume must be non-negative")
    if method == "regression":
        scale = float(np.max(np.abs(dv)))
        if scale == 0.0:
            raise ValueError("dollar_volume is identically zero")
        dvs = dv / scale
        den = float(np.dot(dvs, dvs))
        num = float(np.dot(r, dvs))
        return float((num / den) / scale)
    if method == "ratio":
        if np.any(dv <= 0.0):
            raise ValueError("ratio method needs strictly positive dollar_volume")
        return float(np.mean(r / dv))
    raise ValueError(f"unknown method {method!r}")


def _hasbrouck_inputs(
    bar_close: ArrayLike, signed_root_dollar_volume: ArrayLike
) -> tuple[np.ndarray, np.ndarray]:
    _check_same_index(
        bar_close, signed_root_dollar_volume, "bar_close and signed_root_dollar_volume"
    )
    p = _require_finite(_to_float(bar_close, "bar_close"), "bar_close")
    x_all = _require_finite(
        _to_float(signed_root_dollar_volume, "signed_root_dollar_volume"),
        "signed_root_dollar_volume",
    )
    if p.shape != x_all.shape:
        raise ValueError("bar_close and signed_root_dollar_volume must have the same length")
    if p.size < 3:
        raise ValueError("hasbrouck_lambda needs at least 3 observations")
    if np.any(p <= 0.0):
        raise ValueError("bar_close must be strictly positive, since its logarithm is taken")
    return x_all[1:], np.diff(np.log(p))


def hasbrouck_lambda(bar_close: ArrayLike, signed_root_dollar_volume: ArrayLike) -> float:
    """Hasbrouck lambda: OLS slope of log-price changes on signed root-dollar volume."""
    x, y = _hasbrouck_inputs(bar_close, signed_root_dollar_volume)
    if not np.any(x != 0.0):
        raise ValueError("signed_root_dollar_volume is identically zero")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        sxx = float(np.dot(x, x))
        sxy = float(np.dot(x, y))
    if math.isfinite(sxx) and math.isfinite(sxy) and sxx >= _SUM_FLOOR:
        return sxy / sxx
    return float(_ols_origin(x, y)[0])


def hasbrouck_lambda_tstat(
    bar_close: ArrayLike, signed_root_dollar_volume: ArrayLike
) -> tuple[float, float]:
    """Return Hasbrouck lambda and its no-intercept OLS t-statistic."""
    x, y = _hasbrouck_inputs(bar_close, signed_root_dollar_volume)
    if not np.any(x != 0.0):
        raise ValueError("signed_root_dollar_volume is identically zero")
    lam, t = _ols_origin(x, y)
    return float(lam), float(t)


def signed_root_dollar_volume(
    prices: ArrayLike,
    volumes: ArrayLike,
    signs: ArrayLike,
    bar_ids: ArrayLike,
) -> np.ndarray:
    """Aggregate signed ``sqrt(price * volume)`` by integer bar id."""
    _check_same_index(prices, volumes, "prices and volumes")
    _check_same_index(prices, signs, "prices and signs")
    _check_same_index(prices, bar_ids, "prices and bar_ids")
    p = _require_finite(_to_float(prices, "prices"), "prices")
    v = _require_finite(_to_float(volumes, "volumes"), "volumes")
    sg = _require_finite(_to_float(signs, "signs"), "signs")
    b = _raw_array(bar_ids, "bar_ids")
    if b.ndim != 1:
        raise ValueError(f"bar_ids must be one-dimensional, got shape {b.shape}")
    if p.shape != v.shape or p.shape != sg.shape or p.shape != b.shape:
        raise ValueError("prices, volumes, signs and bar_ids must have the same length")
    if p.size == 0:
        raise ValueError("signed_root_dollar_volume needs at least one trade")
    if np.any(p <= 0.0):
        raise ValueError("prices must be strictly positive")
    if np.any(v <= 0.0):
        raise ValueError("volumes must be strictly positive")
    if not np.all(np.isin(sg, (-1.0, 0.0, 1.0))):
        raise ValueError("signs must be -1, 0 or 1")
    if b.dtype.kind not in "iu":
        raise ValueError(f"bar_ids must be integers, got dtype {b.dtype}")
    if np.any(b < 0):
        raise ValueError("bar_ids must be non-negative")
    n_bars = int(b.max()) + 1
    if n_bars > _MAX_BARS:
        raise ValueError(
            f"bar_ids name {n_bars:,} bars (max bar_id + 1), above the limit of "
            f"{_MAX_BARS:,}; bar_ids may be in the wrong units."
        )
    root = sg * np.sqrt(p) * np.sqrt(v)
    return np.bincount(b.astype(np.intp), weights=root, minlength=n_bars)


# ---------------------------------------------------------------------------
# 19.5.2 VPIN: bulk volume classification and volume buckets
# ---------------------------------------------------------------------------

def bulk_volume_classification(
    prices: ArrayLike, volume: ArrayLike, sigma: float | None = None
) -> np.ndarray:
    """Estimate buy-volume fraction using bulk volume classification (BVC)."""
    _check_same_index(prices, volume, "prices and volume")
    p = _require_finite(_to_float(prices, "prices"), "prices")
    v = _require_finite(_to_float(volume, "volume"), "volume")
    if p.shape != v.shape:
        raise ValueError("prices and volume must have the same length")
    if np.any(v < 0.0):
        raise ValueError("volume must be non-negative")
    buy = np.full(p.size, 0.5, dtype=np.float64)
    if p.size < 2:
        return buy
    dp = np.diff(p)
    if not np.all(np.isfinite(dp)):
        raise ValueError("price differences overflow float64")
    if sigma is not None:
        if isinstance(sigma, (bool, np.bool_)) or not math.isfinite(float(sigma)) or sigma <= 0.0:
            raise ValueError("sigma must be positive and finite")
        buy[1:] = ndtr(dp / float(sigma))
        return buy

    # Causal expanding sample standard deviation of past price changes.
    n = dp.size
    csum = np.concatenate(([0.0], np.cumsum(dp)))
    csq = np.concatenate(([0.0], np.cumsum(dp * dp)))
    if not (np.all(np.isfinite(csum)) and np.all(np.isfinite(csq))):
        raise ValueError("expanding variance calculation overflowed; rescale price changes")
    k = np.arange(n, dtype=np.float64)
    k_safe = np.maximum(k, 1.0)
    mean = csum[:-1] / k_safe
    var = (csq[:-1] - k * mean * mean) / np.maximum(k - 1.0, 1.0)
    scale = np.sqrt(np.maximum(var, 0.0))
    ok = (k >= 2) & (scale > 0.0)
    z = np.zeros(n, dtype=np.float64)
    z[ok] = dp[ok] / scale[ok]
    out = ndtr(z)
    out[~ok] = 0.5
    buy[1:] = out
    return buy


@jit
def _fill_buckets(
    volume: np.ndarray, buy_frac: np.ndarray, bucket_volume: float, max_buckets: int
) -> tuple[np.ndarray, np.ndarray, int]:
    """Split observations pro rata across equal-volume buckets."""
    out_b = np.zeros(max_buckets, dtype=np.float64)
    out_s = np.zeros(max_buckets, dtype=np.float64)
    nb = 0
    fill = 0.0
    cur_b = 0.0
    cur_s = 0.0
    tol = 1e-12 * bucket_volume
    for i in range(volume.shape[0]):
        v = volume[i]
        if v <= 0.0:
            continue
        bi = v * buy_frac[i]
        si = v - bi
        rem = v
        while rem > 0.0:
            space = bucket_volume - fill
            take = space if space < rem else rem
            f = take / v
            cur_b += bi * f
            cur_s += si * f
            fill += take
            rem -= take
            if bucket_volume - fill <= tol:
                if nb < max_buckets:
                    out_b[nb] = cur_b
                    out_s[nb] = cur_s
                nb += 1
                cur_b = 0.0
                cur_s = 0.0
                fill = 0.0
    return out_b, out_s, nb


def vpin(
    prices: ArrayLike,
    volume: ArrayLike,
    bucket_volume: float,
    n_window: int,
    sigma: float | None = None,
) -> np.ndarray:
    """Calculate volume-synchronized probability of informed trading (VPIN)."""
    _check_same_index(prices, volume, "prices and volume")
    p = _require_finite(_to_float(prices, "prices"), "prices")
    v = _require_finite(_to_float(volume, "volume"), "volume")
    if p.shape != v.shape:
        raise ValueError("prices and volume must have the same length")
    if np.any(v < 0.0):
        raise ValueError("volume must be non-negative")
    if isinstance(bucket_volume, (bool, np.bool_)) or not math.isfinite(float(bucket_volume)) or bucket_volume <= 0.0:
        raise ValueError("bucket_volume must be positive and finite")
    if isinstance(n_window, (bool, np.bool_)) or not isinstance(n_window, numbers.Integral):
        raise ValueError("n_window must be an integer")
    if n_window < 1:
        raise ValueError("n_window must be >= 1")
    total = float(v.sum())
    if not math.isfinite(total):
        raise ValueError("total volume overflows float64")
    n_buckets = total / float(bucket_volume)
    if n_buckets > 10_000_000:
        raise ValueError(
            f"bucket count {n_buckets:.3g} (total volume / bucket_volume) exceeds "
            "10,000,000; bucket_volume may be in the wrong units."
        )
    buy_frac = bulk_volume_classification(p, v, sigma=sigma)
    max_buckets = int(math.floor(total / float(bucket_volume))) + 2
    vb, vs, nb = _fill_buckets(v, buy_frac, float(bucket_volume), max_buckets)
    nb = min(nb, max_buckets)
    full = int(math.floor(total / float(bucket_volume) + 1e-12))
    nb = min(nb, full)
    out = np.full(nb, np.nan, dtype=np.float64)
    if nb < n_window:
        return out
    imbalance = np.abs(vb[:nb] - vs[:nb])
    csum = np.concatenate(([0.0], np.cumsum(imbalance)))
    idx = np.arange(n_window - 1, nb)
    window_sum = csum[idx + 1] - csum[idx + 1 - n_window]
    out[idx] = window_sum / (n_window * float(bucket_volume))
    return out
