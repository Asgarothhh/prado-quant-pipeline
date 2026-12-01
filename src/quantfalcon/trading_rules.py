"""Synthetic tests of exit rules on a discrete Ornstein–Uhlenbeck process.

See AFML §13.5, equation (13.7) and Snippets 13.1–13.2. The grid and its
parallel simulation follow QuantOwl's implementation (MIT, copyright 2026
landtml), with Polars results and an explicit choice of estimation method.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Literal

import numpy as np
import numpy.typing as npt
import polars as pl
from numba import prange

from .jit import jit, pjit

__all__ = ["OUFit", "fit_ou", "otr_grid", "ou_half_life", "ou_phi"]


@dataclass(frozen=True)
class OUFit:
    """AR(1) coefficient, innovation standard deviation, half-life and pair count.

    ``half_life`` is in sampling steps. It is infinite for ``phi >= 1`` and
    NaN for ``phi <= 0``, where monotonic mean reversion is undefined.
    """

    phi: float
    sigma: float
    half_life: float
    n_obs: int


def _finite_real(name: str, value: object) -> float:
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value.item()
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is outside the float64 range") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite real number")
    return result


def _check_integer(name: str, value: object, minimum: int, maximum: int | None = None) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    if value < minimum or (maximum is not None and value > maximum):
        limit = f" and <= {maximum}" if maximum is not None else ""
        raise ValueError(f"{name} must be an integer >= {minimum}{limit}")
    return int(value)


def _real_array(name: str, values: object) -> np.ndarray:
    if isinstance(values, (pl.Series, pl.DataFrame)):
        values = values.to_numpy()
    raw = np.asarray(values)
    if raw.dtype.kind == "O":
        if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Real) for v in raw.flat):
            raise ValueError(f"{name} must contain real numbers")
    elif raw.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain real numbers")
    try:
        with np.errstate(over="ignore"):
            array = np.asarray(raw, dtype=np.float64)
    except OverflowError as exc:
        raise ValueError(f"{name} is outside the float64 range") from exc
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def ou_half_life(phi: float) -> float:
    """Return ``-log(2) / log(phi)`` in steps for ``0 < phi < 1``."""
    decay = _finite_real("phi", phi)
    if not 0.0 < decay < 1.0:
        raise ValueError("phi must lie strictly between 0 and 1")
    return -math.log(2.0) / math.log(decay)


def ou_phi(half_life: float) -> float:
    """Return ``2**(-1 / half_life)`` for a positive half-life in steps."""
    steps = _finite_real("half_life", half_life)
    if steps <= 0.0:
        raise ValueError("half_life must be positive")
    return 2.0 ** (-1.0 / steps)


def fit_ou(
    prices: pl.Series | pl.DataFrame | npt.ArrayLike,
    forecast: float,
    *,
    method: Literal["covariance", "fixed"] = "covariance",
) -> OUFit:
    """Fit one regularly sampled path of at least three prices to a forecast.

    ``covariance`` uses the centered covariance slope of AFML equation (13.7).
    ``fixed`` uses the QuantOwl least-squares slope through the origin after
    subtracting the forecast from both current and lagged levels. In either
    case ``sigma`` is the sample standard deviation of the innovations.
    """
    level = _finite_real("forecast", forecast)
    if method not in ("covariance", "fixed"):
        raise ValueError("method must be 'covariance' or 'fixed'")
    values = _real_array("prices", prices)
    if values.ndim == 2 and values.shape[1] == 1:
        values = values[:, 0]
    if values.ndim != 1 or values.size < 3:
        raise ValueError("prices must be a one-column sequence of at least three values")

    with np.errstate(over="ignore"):
        deviations = values - level
    scale = float(np.max(np.abs(deviations)))
    if not math.isfinite(scale):
        raise ValueError("price deviations from forecast overflow float64")
    if scale == 0.0:
        raise ValueError("price deviations contain no variation for fitting phi")
    deviations /= scale
    lag, current = deviations[:-1], deviations[1:]
    if method == "covariance":
        lag = lag - lag.mean()
        current = current - current.mean()
    denominator = float(np.dot(lag, lag))
    if denominator == 0.0:
        raise ValueError("lagged price deviations do not identify phi")
    phi = float(np.dot(lag, current)) / denominator
    sigma = scale * float(np.std(current - phi * lag, ddof=1))
    if not math.isfinite(phi) or not math.isfinite(sigma):
        raise ValueError("fitted OU parameters overflow float64")
    if 0.0 < phi < 1.0:
        half_life = ou_half_life(phi)
    else:
        half_life = math.inf if phi >= 1.0 else math.nan
    return OUFit(phi, sigma, half_life, values.size - 1)


def _barrier_levels(name: str, values: npt.ArrayLike | pl.Series | None) -> np.ndarray:
    if values is None:
        return np.linspace(0.0, 10.0, 21)
    levels = _real_array(name, values)
    if levels.ndim != 1 or levels.size == 0 or np.any(levels < 0.0):
        raise ValueError(f"{name} must be a non-empty vector of non-negative levels")
    return levels


@jit
def _simulate_exits(phi, forecast, sigma, start, upper, lower, max_hp, n_iter, seed):
    np.random.seed(seed)
    exits = np.empty(n_iter, dtype=np.float64)
    for path in range(n_iter):
        price = start
        for _ in range(max_hp + 1):
            price = (1.0 - phi) * forecast + phi * price + sigma * np.random.standard_normal()
            pnl = price - start
            if pnl > upper or pnl < -lower:
                break
        exits[path] = pnl
    return exits


@jit
def _exit_stats(exits):
    scale = 0.0
    for value in exits:
        if not math.isfinite(value):
            return math.nan, math.nan
        scale = max(scale, abs(value))
    if scale == 0.0:
        return 0.0, 0.0

    total = 0.0
    for value in exits:
        total += value / scale
    mean = total / exits.size
    squared_diff = 0.0
    for value in exits:
        squared_diff += (value / scale - mean) ** 2
    return mean * scale, math.sqrt(squared_diff / exits.size) * scale


@pjit
def _simulate_grid(phi, forecast, sigma, start, upper, lower, max_hp, n_iter, seeds):
    means = np.empty(seeds.size, dtype=np.float64)
    stds = np.empty(seeds.size, dtype=np.float64)
    for pair in prange(seeds.size):
        exits = _simulate_exits(
            phi, forecast, sigma, start, upper[pair], lower[pair], max_hp, n_iter, seeds[pair]
        )
        means[pair], stds[pair] = _exit_stats(exits)
    return means, stds


def otr_grid(
    forecast: float,
    half_life: float,
    sigma: float = 1.0,
    profit_taking: npt.ArrayLike | pl.Series | None = None,
    stop_loss: npt.ArrayLike | pl.Series | None = None,
    n_iter: int = 100_000,
    max_hp: int = 100,
    seed: int = 0,
    start: float = 0.0,
) -> pl.DataFrame:
    """Score profit-taking and stop-loss levels on independent synthetic paths.

    The process starts at ``start`` and reverts toward ``forecast`` with
    Gaussian innovation standard deviation ``sigma``. Grid levels are in units
    of ``sigma`` and default to 21 values from 0 to 10 on each axis. A path exits
    on the first strict crossing, or after ``max_hp + 1`` updates as in the
    printed Snippet 13.2. Every pair uses its own seeded stream, independent of
    the thread schedule.

    The result has columns ``pt``, ``sl``, ``mean``, ``std`` and ``sharpe`` in
    profit-taking-major order. ``mean`` and population ``std`` are in price
    units. ``sharpe`` is their ratio (NaN at zero standard deviation). The grid
    describes simulated exits under the supplied process and has no trading costs.
    """
    level = _finite_real("forecast", forecast)
    phi = ou_phi(half_life)
    innovation = _finite_real("sigma", sigma)
    if innovation <= 0.0:
        raise ValueError("sigma must be positive")
    initial_price = _finite_real("start", start)
    max_int = int(np.iinfo(np.int64).max)
    paths = _check_integer("n_iter", n_iter, 2, max_int)
    holding = _check_integer("max_hp", max_hp, 0, max_int - 1)
    root_seed = _check_integer("seed", seed, 0)
    pt = _barrier_levels("profit_taking", profit_taking)
    sl = _barrier_levels("stop_loss", stop_loss)
    pt_column = np.repeat(pt, sl.size)
    sl_column = np.tile(sl, pt.size)
    with np.errstate(over="ignore"):
        upper = pt_column * innovation
        lower = sl_column * innovation
    if not (np.all(np.isfinite(upper)) and np.all(np.isfinite(lower))):
        raise ValueError("sigma times a barrier level overflows float64")

    seeds = np.fromiter(
        (child.generate_state(1)[0] for child in np.random.SeedSequence(root_seed).spawn(upper.size)),
        dtype=np.uint32,
        count=upper.size,
    )
    means, stds = _simulate_grid(phi, level, innovation, initial_price, upper, lower, holding, paths, seeds)
    if not (np.all(np.isfinite(means)) and np.all(np.isfinite(stds))):
        raise ValueError("simulated exits overflow float64; check price and sigma scales")
    sharpe = np.divide(means, stds, out=np.full_like(means, np.nan), where=stds > 0.0)
    return pl.DataFrame({"pt": pt_column, "sl": sl_column, "mean": means, "std": stds, "sharpe": sharpe})
