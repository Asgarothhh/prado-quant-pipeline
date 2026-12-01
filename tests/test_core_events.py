from datetime import datetime, timedelta, timezone
from itertools import combinations
from math import comb

import numpy as np
import polars as pl
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from quantfalcon.bars import (
    dollar_bars,
    imbalance_bars,
    run_bars,
    tick_bars,
    time_bars,
    volume_bars,
)
from quantfalcon.cpcv import CombinatorialPurgedCV, make_t1
from quantfalcon.cross_validation import PurgedKFold
from quantfalcon.cusum import cusum_filter
from quantfalcon.frac_diff import frac_diff, frac_diff_ffd, get_weights, get_weights_ffd
from quantfalcon.labeling import (
    add_vertical_barrier,
    drop_labels,
    get_bins,
    get_daily_vol,
    get_events,
    meta_labels,
    trend_scanning_labels,
)
from quantfalcon.weights import (
    average_uniqueness,
    indicator_matrix,
    num_co_events,
    sample_average_uniqueness,
    sample_weight_by_return,
    sequential_bootstrap,
    time_decay,
)


def timestamps(offsets, *, unit="days"):
    base = datetime(2023, 1, 1, tzinfo=timezone.utc)
    return pl.Series("timestamp", [base + timedelta(**{unit: i}) for i in offsets])


@pytest.mark.parametrize(
    ("constructor", "threshold", "ends", "sums"),
    [
        (tick_bars, 2, [1, 3], [32, 42]),
        (volume_bars, 3, [1, 4], [32, 73]),
        (dollar_bars, 32, [1, 3], [32, 42]),
    ],
)
def test_standard_bars_reset_at_each_threshold(constructor, threshold, ends, sums):
    prices = np.array([10.0, 11.0, 12.0, 30.0, 31.0])
    volumes = np.array([1.0, 2.0, 1.0, 1.0, 1.0])
    ticks = pl.DataFrame({"price": prices, "volume": volumes})
    bars = constructor(ticks, threshold, timestamp_col=None)
    assert bars["position"].to_list() == ends
    assert bars["dollar_value"].to_list() == sums
    starts = [0, ends[0] + 1]
    assert_array_equal(bars["open"], prices[starts])
    assert_array_equal(bars["close"], prices[ends])
    assert_array_equal(bars["ticks"], np.array(ends) - starts + 1)


def test_time_bars_include_boundary_and_exclude_unfinished_window():
    time = timestamps([10, 30, 60, 70], unit="seconds")
    ticks = pl.DataFrame({"timestamp": time, "price": [10, 11, 12, 13], "volume": [1, 2, 3, 4]})
    bars = time_bars(ticks)
    assert bars.rows() == [(time[2], 10.0, 12.0, 10.0, 12.0, 6.0, 68.0, 3)]


@pytest.mark.parametrize("constructor", [imbalance_bars, run_bars])
def test_one_sided_ticks_close_in_pairs(constructor):
    ticks = pl.DataFrame({"price": np.arange(1.0, 10.0)})
    result = constructor(ticks, init_T=2, timestamp_col=None, volume_col=None)
    assert result["position"].to_list() == [1, 3, 5, 7]
    assert result["ticks"].to_list() == [2, 2, 2, 2]


def test_cusum_resets_both_directions_and_preserves_input_time_labels():
    values = [0.0, 0.3, 0.6, 0.4, -0.01, -0.02]
    time = timestamps(range(len(values)))
    data = pl.DataFrame({"timestamp": time, "value": values})
    assert_array_equal(cusum_filter(values, 0.5), [2, 4])
    assert_array_equal(cusum_filter(np.diff(values), 0.5, is_returns=True), [1, 3])
    assert cusum_filter(data.reverse(), 0.5).to_list() == [time[2], time[4]]


def test_daily_vol_uses_past_calendar_match_and_unbiased_ewm():
    time = timestamps([0, 25, 50], unit="hours")
    close = pl.DataFrame({"timestamp": time, "close": [100.0, 110.0, 99.0]})
    result = get_daily_vol(close.reverse(), span=3)
    assert result["timestamp"].to_list() == time.reverse().to_list()
    assert result["daily_vol"][0] == pytest.approx(np.sqrt(0.02))
    assert result["daily_vol"][2] is None


def test_triple_barrier_profit_stop_vertical_and_censoring():
    time = timestamps(range(8))
    close = pl.DataFrame({"timestamp": time, "close": [100, 110, 93, 100, 98, 97, 98, 100]})
    starts = time.gather([0, 1, 3, 7])
    target = pl.DataFrame({"timestamp": starts, "trgt": [0.05] * len(starts)})
    vertical = add_vertical_barrier(starts, close, num_days=2)
    assert vertical["vertical_barrier_time"].to_list() == [time[2], time[3], time[5], None]
    events = get_events(close, starts, (1, 1), target, 0, vertical)
    assert events["barrier"].to_list() == ["pt", "sl", "vertical", "none"]
    assert events["t1"].to_list() == [time[1], time[2], time[5], None]
    bins = get_bins(events.drop("side"), close)
    assert bins["bin"].to_list() == [1, -1, -1]
    assert_allclose(bins["ret"], [0.1, 93 / 110 - 1, -0.03])


def test_meta_label_uses_side_and_strict_barrier_touch():
    time = timestamps(range(4))
    close = pl.DataFrame({"timestamp": time, "close": [100.0, 75.0, 74.0, 50.0]})
    start = time.head(1)
    target = pl.DataFrame({"timestamp": start, "trgt": [0.25]})
    side = pl.DataFrame({"timestamp": start, "side": [-1]})
    events = get_events(close, start, (1, 2), target, 0, side=side)
    assert events["t1"].to_list() == [time[2]]
    assert get_bins(events, close, meta=True)["bin"].to_list() == [1]
    assert meta_labels(events, close, pl.Series([1]))["bin"].to_list() == [0]


def test_get_bins_rejects_reversed_event_lifespan():
    time = timestamps(range(2))
    close = pl.DataFrame({"timestamp": time, "close": [100.0, 105.0]})
    events = pl.DataFrame({"timestamp": [time[1]], "t1": [time[0]]})
    with pytest.raises(ValueError):
        get_bins(events, close)


def test_trend_scanning_tracks_forward_windows_and_drop_labels_keeps_two_classes():
    time = timestamps(range(8))
    trend = [0.0, 0.1, 0.21, 0.3, 0.39, 0.51, 0.6, 0.7]
    close = pl.DataFrame({"timestamp": time, "close": 100 * np.exp(trend)})
    labels = trend_scanning_labels(close, [4, 5])
    assert labels["bin"].head(5).to_list() == [1.0] * 5
    assert labels["window"].drop_nans().is_in([4.0, 5.0]).all()
    assert labels["bin"].tail(3).is_nan().all()
    rare_labels = pl.DataFrame({"bin": [-1] * 5 + [1] * 5 + [0]})
    assert drop_labels(rare_labels, min_pct=0.1)["bin"].to_list() == [-1] * 5 + [1] * 5


def test_fractional_difference_matches_past_only_convolution():
    signal = np.arange(1.0, 10.0) ** 2
    weights = np.array([1.0, -0.5, -0.125])
    assert_allclose(get_weights_ffd(0.5, thres=0.1), weights)
    assert_allclose(get_weights(0.5, 4), [1, -0.5, -0.125, -0.0625])
    expected = np.r_[np.nan, np.nan, np.convolve(signal, weights, mode="valid")]
    assert_allclose(frac_diff_ffd(signal, 0.5, thres=0.1), expected, equal_nan=True)
    revised = np.r_[signal[:-1], 9999]
    for differentiate in (frac_diff_ffd, frac_diff):
        original = differentiate(signal, 0.5, thres=0.1)
        changed = differentiate(revised, 0.5, thres=0.1)
        assert_allclose(changed[:-1], original[:-1], equal_nan=True)
        assert changed[-1] != pytest.approx(original[-1])


def test_purged_kfold_excludes_touching_intervals_and_forward_embargo():
    time = timestamps(range(12))
    ends = time.to_list()
    ends[3] = time[4]
    ends[7] = time[8]
    t1 = pl.DataFrame({"timestamp": time, "t1": ends})
    splitter = PurgedKFold(3, t1=t1, embargo_pct=1 / 12)
    train, test = list(splitter.split(time.to_frame()))[1]
    assert_array_equal(test, [4, 5, 6, 7])
    assert_array_equal(train, [0, 1, 2, 10, 11])


@pytest.mark.parametrize("kind", ["purged_kfold", "cpcv"])
def test_purging_uses_actual_time_on_a_sparse_event_grid(kind):
    time = timestamps(range(0, 12, 2))
    between = time[1] + timedelta(days=1)
    t1 = pl.DataFrame({"timestamp": time, "t1": [time[0], between, *time[2:]]})
    cv = PurgedKFold(3, t1=t1) if kind == "purged_kfold" else CombinatorialPurgedCV(3, 1, t1=t1)
    train, test = list(cv.split(time.to_frame()))[1]
    assert_array_equal(test, [2, 3])
    assert_array_equal(train, [0, 1, 4, 5])


def test_cpcv_embargo_begins_at_each_disjoint_test_blocks_latest_label_end():
    time = timestamps(range(12))
    ends = time.to_list()
    ends[1] = time[2]
    ends[7] = time[8]
    t1 = pl.DataFrame({"timestamp": time, "t1": ends})
    cv = CombinatorialPurgedCV(6, 2, t1=t1, embargo_pct=1 / 12)
    train, test = list(cv.split(time.to_frame()))[2]
    assert_array_equal(test, [0, 1, 6, 7])
    assert_array_equal(train, [4, 5, 10, 11])


def test_cpcv_paths_use_each_test_cell_once_and_stitch_in_order():
    n = 14
    index = np.arange(n)
    t1 = make_t1(index, horizon=1)
    cv = CombinatorialPurgedCV(6, 2, t1=t1)
    paths = cv.build_paths(index)
    assert paths.n_sims == comb(6, 2) == 15
    assert paths.n_paths == comb(5, 1) == 5
    groups = [range(i * 2, (i + 1) * 2) for i in range(5)] + [range(10, n)]
    simulated = np.full((n, paths.n_sims), np.nan)
    for sim, ((train, test), (a, b)) in enumerate(zip(cv.split(index), combinations(range(6), 2))):
        assert_array_equal(test, [*groups[a], *groups[b]])
        assert_array_equal(test, np.flatnonzero(paths.is_test[:, sim]))
        assert all(
            i > min(j + 1, n - 1) or j > min(i + 1, n - 1)
            for i in train for j in test
        )
        simulated[test, sim] = 100 * sim + test
    combined = paths.combine(simulated)
    assert np.isfinite(combined).all()
    for row in index:
        assert_array_equal(np.sort(combined[row]), simulated[row, paths.is_test[row]])
    assert paths.to_frame(simulated).columns == ["position", *(f"path_{i}" for i in range(5))]


def test_inclusive_event_concurrency_and_return_attribution():
    time = timestamps(range(4))
    events = pl.DataFrame({"timestamp": time.gather([0, 2]), "t1": time.gather([2, 3])})
    close = pl.DataFrame({"timestamp": time, "close": np.exp([0.0, 0.1, 0.3, 0.6])})
    counts = num_co_events(time, events)
    assert counts["c_t"].to_list() == [1, 1, 2, 1]
    assert_allclose(average_uniqueness(time, events, counts)["avg_u"], [5 / 6, 3 / 4])
    matrix = indicator_matrix(time, events)
    assert_array_equal(matrix.select("label_0", "label_1").to_numpy(), [[1, 0], [1, 0], [1, 1], [0, 1]])
    assert_allclose(sample_weight_by_return(time, events, close)["w"], [2 / 3, 4 / 3])
    assert_allclose(time_decay(pl.Series([1.0, 2.0, 1.0]), c_last=0), [0.25, 0.75, 1])


def test_sequential_bootstrap_matches_naive_repeated_draw_reference():
    indicators = np.array([[1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1]], dtype=np.int64)
    active = np.zeros(len(indicators), dtype=int)
    draws = []
    rng = np.random.default_rng(42)
    for _ in range(12):
        uniqueness = np.array([
            np.mean(1 / (active[column > 0] + 1)) for column in indicators.T
        ])
        draw = rng.choice(indicators.shape[1], p=uniqueness / uniqueness.sum())
        draws.append(draw)
        active += indicators[:, draw]
    assert_array_equal(sequential_bootstrap(indicators, n_samples=len(draws), seed=42), draws)
    assert sample_average_uniqueness(indicators, [0, 0]) == pytest.approx(0.5)
