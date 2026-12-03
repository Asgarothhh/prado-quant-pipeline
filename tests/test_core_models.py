from datetime import datetime, timedelta, timezone
from itertools import combinations
from math import log, sqrt

import numpy as np
import polars as pl
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from polars.testing import assert_frame_equal

from quantfalcon.bet_sizing import (
    average_active_signals,
    calibrate_sigmoid_width,
    discretize_signal,
    limit_price,
    prob_bet_size,
    sigmoid_bet_size,
    target_position,
)
from quantfalcon.cross_validation import PurgedKFold
from quantfalcon.ensemble import SequentialBootstrapBagging
from quantfalcon.entropy import (
    encode_binary,
    encode_quantile,
    encode_sigma,
    kontoyiannis_entropy,
    lempel_ziv_entropy,
    lempel_ziv_parse,
    plug_in_entropy,
)
from quantfalcon.feature_importance import OrthogonalFeatures, mda, mdi_from_matrix, orthogonal_features, sfi
from quantfalcon.fit import fit_model
from quantfalcon.frac_diff import find_min_d
from quantfalcon.hrp import correlation_distance, distance_of_distances, hrp_weights, quasi_diagonalize
from quantfalcon.microstructure import (
    amihud_illiquidity,
    becker_parkinson_volatility,
    bulk_volume_classification,
    corwin_schultz_spread,
    hasbrouck_lambda,
    hasbrouck_lambda_tstat,
    kyle_lambda,
    kyle_lambda_tstat,
    roll_measure,
    signed_root_dollar_volume,
    tick_rule,
    vpin,
)
from quantfalcon.monte_carlo import bootstrap_uniqueness_mc, random_t1, run_trials
from quantfalcon.onc import onc, silhouette_scores
from quantfalcon.parallel import lin_parts, mp_polars_obj, nested_parts
from quantfalcon.pbo import probability_of_backtest_overfitting
from quantfalcon.stats import (
    bet_timing,
    deflated_sharpe,
    drawdown_time_under_water,
    expected_max_sharpe,
    hhi_concentration,
    holding_period,
    min_track_record_length,
    probabilistic_sharpe_ratio,
    return_concentration,
    sharpe_ratio,
)
from quantfalcon.strategy_risk import (
    binomial_sharpe,
    implied_frequency,
    implied_precision,
    mixture_returns,
    probability_of_failure,
)
from quantfalcon.structural_breaks import (
    adf_stat,
    cadf,
    chow_dfc,
    csw_critical_value,
    chu_stinchcombe_white,
    cusum_test,
    qadf,
    sadf,
    sadf_null_quantiles,
    sdfc,
    smt,
)
from quantfalcon.trials import TrialRegistry
from quantfalcon.tuning import cv_score, grid_search, randomized_search
from quantfalcon.utils import as_datetime_series, index_tz, tz_mismatch_message


def _dates(count):
    start = datetime(2023, 1, 1, tzinfo=timezone.utc)
    return pl.Series("timestamp", [start + timedelta(days=i) for i in range(count)])


def _double_rows(molecule, factor):
    return molecule.with_columns((pl.col("value") * factor).alias("value"))


def _trial_draw(rng, shift):
    return {"draw": shift + rng.normal()}


class _ThresholdClassifier:
    def __init__(self, threshold=0):
        self.threshold = threshold

    def fit(self, X, y, sample_weight=None):
        self.weights = sample_weight
        self.classes_ = np.unique(y)

    def predict(self, X):
        assert X.shape[1] in (1, 2)
        return (X[:, 0] > self.threshold).astype(int)

    def predict_proba(self, X):
        pred = self.predict(X)
        if self.classes_.size == 1:
            return np.ones((len(X), 1))
        return (pred[:, None] == self.classes_).astype(float)


def test_parallel_partition_and_result_order_match_serial():
    atoms = pl.DataFrame({"row": np.arange(11), "value": np.arange(11) ** 2})
    for parts in (lin_parts(11, 3), nested_parts(11, 3), nested_parts(11, 3, True)):
        assert parts[0] == 0 and parts[-1] == 11
        assert np.all(np.diff(parts) > 0)
    expected = atoms.with_columns(pl.col("value") * 2)
    assert_frame_equal(mp_polars_obj(_double_rows, atoms, factor=2), expected)
    assert_frame_equal(mp_polars_obj(_double_rows, atoms, num_threads=2, linear=False, factor=2), expected)
    assert_frame_equal(mp_polars_obj(_double_rows, atoms.clear(), num_threads=2, factor=2), expected.clear())


def test_monte_carlo_seed_and_order_are_invariant_to_worker_count():
    serial = run_trials(_trial_draw, 6, seed=9, shift=2, num_threads=1)
    parallel = run_trials(_trial_draw, 6, seed=9, shift=2, num_threads=2)
    assert_frame_equal(serial, parallel)
    assert serial["trial_id"].to_list() == list(range(6))
    assert serial["draw"].n_unique() == 6
    t1 = random_t1(6, 10, 4, seed=3)
    assert 0 < t1.height <= 6
    assert t1["start"].n_unique() == t1.height
    assert t1.select((pl.col("t1") - pl.col("start")).is_between(1, 3).all()).item()
    uniqueness = bootstrap_uniqueness_mc(5, 10, 3, n_iter=2, seed=4)
    assert uniqueness.shape == (2, 4)
    assert (uniqueness.select(pl.exclude("trial_id", "seed")).to_numpy() > 0).all()


def test_pbo_matches_independent_cscv_rank_reference():
    values = np.random.default_rng(42).normal(size=(16, 5))
    blocks = np.split(values, 4)
    logits = []
    for train_groups in combinations(range(4), 2):
        train = np.concatenate([blocks[i] for i in train_groups])
        test = np.concatenate([blocks[i] for i in range(4) if i not in train_groups])
        selected = np.argmax(train.mean(axis=0) / train.std(axis=0, ddof=1))
        scores = test.mean(axis=0) / test.std(axis=0, ddof=1)
        rank = 1 + np.sum(scores < scores[selected])
        logits.append(log(rank / (values.shape[1] + 1 - rank)))
    frame = pl.DataFrame(values, orient="row").with_columns(_dates(len(values)))
    result = probability_of_backtest_overfitting(frame, n_partitions=4, timestamp_col="timestamp")
    assert result.n_combinations == len(logits) == 6
    assert_allclose(result.logits, logits)
    assert result.pbo == pytest.approx(np.mean(np.asarray(logits) <= 0))


def test_portfolio_weights_align_named_assets_and_use_inverse_variance():
    cov = pl.DataFrame({"asset": ["risk", "safe"], "safe": [0.0, 1.0], "risk": [4.0, 0.0]})
    corr = pl.DataFrame({"asset": ["risk", "safe"], "risk": [1.0, 0.0], "safe": [0.0, 1.0]})
    weights = hrp_weights(cov, corr)
    assert weights["asset"].to_list() == ["safe", "risk"]
    assert_allclose(weights["hrp_weight"], [0.8, 0.2])
    assert_allclose(hrp_weights(np.diag([1, 4])), [0.8, 0.2])
    correlation_distances = correlation_distance([[1, 0.5], [0.5, 1]])
    assert_allclose(correlation_distances, [[0, 0.5], [0.5, 0]])
    assert_allclose(distance_of_distances(correlation_distances), [[0, sqrt(0.5)], [sqrt(0.5), 0]])
    linkage = np.array([[1.0, 2.0, 0.1, 2.0], [0.0, 3.0, 0.9, 3.0]])
    assert quasi_diagonalize(linkage) == [0, 1, 2]


def test_sharpe_probabilities_and_track_record_units():
    assert sharpe_ratio([0, 1, 2], annualize=False) == pytest.approx(1.0)
    assert sharpe_ratio([0, 1, 2], periods_per_year=365) == pytest.approx(sqrt(365))
    assert probabilistic_sharpe_ratio(0.25, 0.25, 20) == pytest.approx(0.5)
    one = deflated_sharpe(0.25, 1, 0.01, 50)
    twenty = deflated_sharpe(0.25, 20, 0.01, 50)
    assert one.sr_star == 0
    assert twenty.sr_star == pytest.approx(expected_max_sharpe(20, 0.01))
    assert 0 < twenty.dsr < one.dsr < 1
    n = min_track_record_length(0.25, 0.0, prob=0.95)
    assert probabilistic_sharpe_ratio(0.25, 0.0, int(np.ceil(n))) >= 0.95


def test_backtest_statistics_use_calendar_recovery_and_exclude_open_bets():
    time = _dates(6)
    pnl = pl.DataFrame({"timestamp": time, "pnl": [100, 80, 110, 120, 90, 110]})
    drawdown, duration = drawdown_time_under_water(pnl)
    assert drawdown["timestamp"].to_list() == [time[0], time[3]]
    assert_allclose(drawdown["dd"], [0.2, 0.25])
    assert duration["timestamp"].to_list() == [time[0]]
    assert duration["tuw"][0] == pytest.approx(2 / 365.25)
    positions = pl.DataFrame({"timestamp": time, "position": [0, 1, 1, 0, -1, 0]})
    assert bet_timing(positions)["timestamp"].to_list() == [time[0], time[3], time[5]]
    assert holding_period(positions) == pytest.approx(1.5)
    open_bet = positions.with_columns(pl.Series("position", [0, 1, 1, 0, 0, 10]))
    assert holding_period(open_bet) == pytest.approx(2.0)
    assert hhi_concentration([1, 1, 1]) == pytest.approx(0.0, abs=1e-14)
    returns = pl.DataFrame({"timestamp": time, "return": np.r_[np.ones(3), -np.ones(3)]})
    concentration = return_concentration(returns, freq="1d")
    assert [concentration.positive, concentration.negative, concentration.time] == pytest.approx(
        [0, 0, 0], abs=1e-14
    )


def test_trial_registry_round_trips_aligned_returns_and_diagnostics():
    rng = np.random.default_rng(7)
    registry = TrialRegistry()
    values = rng.normal(size=(8, 3))
    for col in range(values.shape[1]):
        registry.record(str(col), {"variant": col}, values[:, col])
    restored = TrialRegistry.from_json(registry.to_json())
    assert_array_equal(restored.performance_matrix(), values)
    assert restored.performance_frame().columns == ["0", "1", "2"]
    result = restored.pbo(n_partitions=4)
    assert result.n_combinations == 6
    assert 0 <= restored.deflated_sharpe() <= 1


def test_feature_importance_and_search_use_oos_folds():
    feature = np.tile([-2.0, -1.0, 1.0, 2.0], 4)
    noise = np.tile([-1.0, 1.0, -1.0, 1.0], 4)
    X = pl.DataFrame({"informative": feature, "noise": noise})
    y = (feature > 0).astype(int)
    folds = PurgedKFold(2, t1=np.arange(len(X)), timestamp_col=None)
    scores, sfi_table = sfi(_ThresholdClassifier, X, y, folds)
    assert_allclose(scores, [1.0, 1.0])
    assert_allclose(sfi_table["mean"], [1.0, 0.5])
    assert sfi_table["feature"].to_list() == ["informative", "noise"]
    base, mda_table = mda(_ThresholdClassifier, X, y, folds, n_repeats=5, seed=7)
    assert_allclose(base, 1.0)
    assert mda_table["mean"][0] > 0
    assert mda_table["mean"][1] == 0
    assert_allclose(mdi_from_matrix([[0.5, 0.5], [0.5, 0.5]])["mean"], [0.5, 0.5])
    assert cv_score(_ThresholdClassifier, {"threshold": 0}, X, y, folds) == (1.0, 0.0)
    result = grid_search(_ThresholdClassifier, {"threshold": [-3, 0, 3]}, X, y, folds)
    assert result.best_params == {"threshold": 0}
    assert result.best_score == 1.0
    from quantfalcon.tuning import neg_log_loss

    proba_result = grid_search(
        _ThresholdClassifier, {"threshold": [-3, 0, 3]}, X, y, folds, scoring=neg_log_loss
    )
    assert proba_result.best_params == {"threshold": 0}
    assert proba_result.best_score == pytest.approx(0.0)
    random_result = randomized_search(_ThresholdClassifier, {"threshold": [0]}, 2, X, y, folds)
    assert random_result.results.height == 2
    assert random_result.best_score == 1.0


def test_orthogonal_features_keep_train_fit_and_polars_labels():
    train = pl.DataFrame({"a": [1, 2, 3, 4], "b": [2, 4, 6, 8]})
    model = OrthogonalFeatures(0.95).fit(train)
    assert model.n_components_ == 1
    transformed = model.transform(train)
    assert transformed.columns == ["PC_1"]
    assert transformed["PC_1"].mean() == pytest.approx(0, abs=1e-15)
    projected, eigenvalues, eigenvectors = orthogonal_features(train)
    assert_frame_equal(projected, transformed)
    assert eigenvalues["component"].to_list() == ["PC_1"]
    assert eigenvectors["feature"].to_list() == ["a", "b"]
    shifted = train.with_columns(pl.col("a") + 10, pl.col("b") + 20)
    assert abs(model.transform(shifted)["PC_1"].mean()) > 1
    with pytest.raises(ValueError, match="order"):
        model.transform(train.select("b", "a"))


def test_bootstrap_ensemble_aligns_classes_and_uses_weights():
    time = _dates(12)
    features = np.tile([-1.0, 1.0], 6)
    y = pl.Series((features > 0).astype(int))
    X = pl.DataFrame({"timestamp": time, "feature": features})
    t1 = pl.DataFrame({"timestamp": time, "t1": time})
    weights = np.arange(1, len(X) + 1, dtype=float)
    base = _ThresholdClassifier()
    fit_model(base, features[:, None], y.to_numpy(), sample_weight=weights)
    assert base.weights is weights
    ensemble = SequentialBootstrapBagging(_ThresholdClassifier, n_estimators=5, seed=12)
    ensemble.fit(X, y, t1=t1, sample_weight=weights)
    assert_array_equal(ensemble.classes_, [0, 1])
    assert_allclose(ensemble.predict_proba(X).sum(axis=1), 1)
    assert_array_equal(ensemble.predict(X), y)
    assert ensemble.score(X, y) == 1.0
    assert all(estimator.weights is not None for estimator in ensemble.estimators_)


def test_bet_sizing_is_bounded_and_averages_overlap():
    signals = prob_bet_size(pl.Series([0.5, 0.8, 0.8]), side=[1, 1, -1])
    assert signals[0] == 0 and 0 < signals[1] <= 1
    assert signals[1] == pytest.approx(-signals[2])
    width = calibrate_sigmoid_width(2, 0.5)
    assert sigmoid_bet_size(width, 2) == pytest.approx(0.5)
    assert target_position(width, 12, 10, 10) == 5
    assert limit_price(2, 0, 10, width, 10) < 10
    assert_allclose(discretize_signal([0.24, -0.26, 0.97], 0.1), [0.2, -0.3, 1.0])
    time = _dates(5)
    starts = time.gather([0, 2])
    bets = pl.DataFrame({"timestamp": starts, "signal": [1.0, -1.0]})
    t1 = pl.DataFrame({"timestamp": starts, "t1": time.gather([2, 3])})
    assert_allclose(average_active_signals(bets, t1, time)["signal"], [1, 1, 0, -1, 0])


def test_risk_formulas_invert_precision_and_frequency():
    frequency = 252
    precision = 0.6
    target = binomial_sharpe(precision, frequency)
    assert implied_precision(-1, 1, frequency, target) == pytest.approx(precision)
    assert implied_frequency(-1, 1, precision, target) == pytest.approx(frequency)
    distribution = mixture_returns(-1, 1, 0.2, 0.2, 0.35, n_obs=40, seed=5)
    assert 0 <= probability_of_failure(distribution, frequency, target) <= 1


def test_entropy_encoders_and_simple_symbol_sequences():
    assert plug_in_entropy("01010101") == pytest.approx(1)
    assert plug_in_entropy("00000000", word_length=2) == pytest.approx(0)
    assert lempel_ziv_parse("ababa")[0] == ("a",)
    assert np.isfinite(lempel_ziv_entropy("0010010111010001"))
    assert kontoyiannis_entropy("0010010111010001", window=3) > 0
    assert_array_equal(encode_binary([-3, 0, 5]), [0, 1])
    assert_array_equal(encode_quantile([-10, 10], 2, reference=[-2, -1, 1, 2]), [0, 1])
    assert_array_equal(encode_sigma([-0.5, 0.49, 0.5], sigma=1), [0, 0, 1])


def test_microstructure_matches_constructed_price_impact_and_tick_signs():
    assert_array_equal(tick_rule([10, 10, 9, 9, 10]), [1, 1, -1, -1, 1])
    assert roll_measure([100, 101, 100, 101, 100, 101]) > 0
    assert kyle_lambda([100, 102, 98, 104], [0, 1, -2, 3]) == pytest.approx(2)
    price = [100, 102, 99, 104]
    signed_volume = [0, 1, -2, 3]
    lam, t_stat = kyle_lambda_tstat(price, signed_volume)
    assert lam == pytest.approx((2 + 6 + 15) / (1 + 4 + 9))
    assert t_stat > 0
    close = np.exp([0.0, 0.01, -0.02, 0.04])
    lam, t_stat = hasbrouck_lambda_tstat(close, signed_volume)
    assert lam == pytest.approx(hasbrouck_lambda(close, signed_volume))
    assert t_stat > 0
    assert amihud_illiquidity([-0.01, 0.02], [100, 200], method="ratio") == pytest.approx(1e-4)
    assert_allclose(signed_root_dollar_volume([1, 4, 9], [1, 1, 1], [1, -1, 1], [0, 0, 1]), [-1, 3])
    buy_proportion = bulk_volume_classification([100, 101, 100], [2, 2, 2], sigma=1)
    assert buy_proportion[0] == pytest.approx(0.5)
    assert buy_proportion[1] > 0.5 > buy_proportion[2]
    vpin_values = vpin([100, 101, 100, 102, 101, 104], [1, 1, 1, 1, 1, 1], 2, 1, sigma=1)
    finite = vpin_values[np.isfinite(vpin_values)]
    assert finite.size > 0
    assert np.all((0 <= finite) & (finite <= 1))


def test_range_based_volatility_and_spread_are_scale_invariant():
    for estimator in (becker_parkinson_volatility, corwin_schultz_spread):
        high, low = np.array([101, 102, 105]), np.array([99, 100, 101])
        estimates = estimator(high, low)
        assert np.isnan(estimates[0]) and np.isfinite(estimates[1:]).all()
        assert np.all(estimates[1:] >= 0)
        assert_allclose(estimator(10 * high, 10 * low), estimates, atol=1e-12, equal_nan=True)


def test_structural_break_diagnostics_match_fixed_prefix_reference():
    series = np.random.default_rng(15).normal(size=40)
    assert adf_stat(series, lag=0) < -3
    result = sadf(series, min_length=16, lags=0)
    first = np.flatnonzero(np.isfinite(result))[0]
    assert result[first] == pytest.approx(adf_stat(series[: first + 1], lag=0))
    assert np.isfinite(result[-1])
    assert np.all(np.asarray(chu_stinchcombe_white(series).critical)[1:] > 0)
    selected = find_min_d(series, d_grid=[0.0, 0.5], adf_test=lambda values: 0.01)
    assert selected.d == 0.0
    assert selected.corr == pytest.approx(1.0)


def test_structural_break_total_quantile_and_supremum_order():
    data = np.random.default_rng(16).normal(size=20)
    statistic = cusum_test(data)
    assert statistic.initial_size == 1 and statistic.sigma > 0
    assert np.isnan(statistic.statistic[0]) and np.isfinite(statistic.statistic[1:]).all()
    assert np.diff(csw_critical_value([1, 2, 3])).min() > 0
    low = qadf(data, 12, 0, q=0.7)[11:]
    middle = cadf(data, 12, 0, q=0.7)[11:]
    high = sadf(data, 12, lags=0)[11:]
    assert np.all(low <= middle + 1e-12)
    assert np.all(middle <= high + 1e-12)
    assert np.isfinite(smt(data, 12)[11:]).all()
    observed = sdfc(data)
    assert observed.statistic == pytest.approx(np.max(observed.dfc))
    assert observed.statistic == pytest.approx(chow_dfc(data, observed.break_index / len(data)))
    pointwise, maximum = sadf_null_quantiles(14, 12, lags=0, n_sim=4, seed=5)
    assert pointwise["end"].to_list() == list(range(14))
    assert np.diff(maximum["critical_value"].to_numpy()).min() >= 0


def test_onc_recovers_clear_correlation_blocks():
    corr = np.array([[1, 0.9, 0.1, 0.1], [0.9, 1, 0.1, 0.1],
                     [0.1, 0.1, 1, 0.9], [0.1, 0.1, 0.9, 1]])
    result = onc(corr, max_k=2, n_init=5, seed=6)
    a, b, c, d = result.labels
    assert a == b and c == d and a != c
    scores = silhouette_scores(correlation_distance(corr), result.labels)
    assert np.all(scores > 0)


def test_datetime_conversion_preserves_timezone_and_reports_mismatch():
    expected = _dates(2)
    recovered = as_datetime_series(pl.Series("timestamp", expected.to_list(), dtype=pl.Object))
    assert recovered.to_list() == expected.to_list()
    assert index_tz(recovered) == "UTC"
    naive = expected.dt.replace_time_zone(None)
    assert "tz-naive" in tz_mismatch_message(naive, recovered, "naive", "aware")
