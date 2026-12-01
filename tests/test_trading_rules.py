from __future__ import annotations

import math
from itertools import product

import numba
import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from quantfalcon.trading_rules import fit_ou, otr_grid, ou_half_life, ou_phi


def test_half_life_round_trip_and_domain():
    assert ou_half_life(0.5) == pytest.approx(1.0)
    assert ou_half_life(ou_phi(12.0)) == pytest.approx(12.0)
    for phi in [0.0, 1.0, -0.5, math.nan]:
        with pytest.raises(ValueError, match="phi"):
            ou_half_life(phi)
    for half_life in [0.0, -1.0, math.inf, True]:
        with pytest.raises(ValueError, match="half_life"):
            ou_phi(half_life)


@pytest.mark.parametrize("method", ["covariance", "fixed"])
def test_fit_matches_independent_least_squares_reference(method):
    prices = np.array([23.0, 21.8, 21.25, 20.9, 20.7, 20.4, 20.55])
    forecast = 19.5
    lag = prices[:-1] - forecast
    next_value = prices[1:] - forecast
    design = np.column_stack((lag, np.ones_like(lag))) if method == "covariance" else lag[:, None]
    coefficients = np.linalg.lstsq(design, next_value, rcond=None)[0]
    residuals = next_value - design @ coefficients

    fit = fit_ou(pl.DataFrame({"close": prices}), forecast, method=method)
    assert fit.phi == pytest.approx(coefficients[0])
    assert fit.sigma == pytest.approx(np.std(residuals, ddof=1))
    assert fit.half_life == pytest.approx(ou_half_life(fit.phi))
    assert fit.n_obs == prices.size - 1


def test_fit_reports_undefined_half_life_and_invalid_inputs():
    assert math.isinf(fit_ou([1.0, 2.0, 4.0, 8.0], forecast=0.0).half_life)
    assert math.isnan(fit_ou([1.0, -1.0, 1.0, -1.0], forecast=0.0).half_life)
    with pytest.raises(ValueError, match="lagged"):
        fit_ou([3.0, 3.0, 5.0], forecast=0.0)
    with pytest.raises(ValueError, match="prices"):
        fit_ou(pl.Series([1.0, None, 2.0]), forecast=0.0)
    with pytest.raises(ValueError, match="prices"):
        fit_ou([1j, 2j, 3j], forecast=0.0)


def _reference_grid(forecast, half_life, sigma, pt, sl, n_iter, max_hp, seed, start):
    phi = 2 ** (-1 / half_life)
    rows = []
    for pair, (take, stop) in enumerate(product(pt, sl)):
        child_seed = np.random.SeedSequence(seed, spawn_key=(pair,)).generate_state(1)[0]
        rng = np.random.RandomState(child_seed)
        exits = []
        for _ in range(n_iter):
            price = start
            holding = 0
            while True:
                price = (1 - phi) * forecast + phi * price + sigma * rng.standard_normal()
                pnl = price - start
                holding += 1
                if pnl > take * sigma or pnl < -stop * sigma or holding > max_hp:
                    exits.append(pnl)
                    break
        mean = float(np.mean(exits))
        std = float(np.std(exits))
        rows.append((take, stop, mean, std, mean / std))
    return np.asarray(rows)


@pytest.mark.parametrize("max_hp", [0, 4])
def test_grid_matches_loop_reference_for_horizontal_and_vertical_barriers(max_hp):
    args = (0.25, 3.0, 1.4, [0.0, 1.5, 1e9], [0.5, 1e9], 40, max_hp, 71, 0.1)
    grid = otr_grid(*args)
    assert isinstance(grid, pl.DataFrame)
    assert grid.columns == ["pt", "sl", "mean", "std", "sharpe"]
    np.testing.assert_allclose(grid.to_numpy(), _reference_grid(*args), rtol=1e-12, atol=1e-12)


def test_grid_is_schedule_independent_and_scales_by_sigma():
    previous_threads = numba.get_num_threads()
    args = dict(
        forecast=0.0, half_life=3.0, profit_taking=pl.Series([0.5, 2.0]),
        stop_loss=[0.6, 1.3], n_iter=50, max_hp=15, seed=5,
    )
    try:
        numba.set_num_threads(1)
        serial = otr_grid(**args)
        numba.set_num_threads(min(2, numba.config.NUMBA_NUM_THREADS))
        parallel = otr_grid(**args)
        larger_sigma = otr_grid(**args, sigma=1e100)
    finally:
        numba.set_num_threads(previous_threads)

    assert_frame_equal(parallel, serial, check_exact=True)
    np.testing.assert_allclose(larger_sigma["mean"] / 1e100, serial["mean"], rtol=1e-12)
    np.testing.assert_allclose(larger_sigma["std"] / 1e100, serial["std"], rtol=1e-12)
    np.testing.assert_allclose(larger_sigma["sharpe"], serial["sharpe"], rtol=1e-12)


@pytest.mark.parametrize(
    "argument, value",
    [
        ("n_iter", True), ("max_hp", -1), ("stop_loss", []),
        ("profit_taking", [-1.0]), ("seed", -1), ("sigma", 0.0),
    ],
)
def test_grid_refuses_invalid_arguments(argument, value):
    args = dict(forecast=0.0, half_life=2.0, n_iter=2, profit_taking=[1.0], stop_loss=[1.0])
    args[argument] = value
    with pytest.raises(ValueError, match=argument):
        otr_grid(**args)
