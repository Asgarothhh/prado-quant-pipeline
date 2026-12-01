"""An event-driven, long/flat research workflow for a single Spot market."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Literal

import numpy as np
import polars as pl

from .bars import dollar_bars
from .cpcv import CPCVPaths, CombinatorialPurgedCV
from .cross_validation import PurgedKFold
from .cusum import cusum_filter
from .feature_importance import mda, mdi_from_matrix, sfi
from .frac_diff import frac_diff_ffd
from .labeling import add_vertical_barrier, get_bins, get_daily_vol, get_events
from .stats import sharpe_ratio
from .weights import sample_weight_by_return

__all__ = ["ResearchConfig", "ResearchFeatureImportance", "ResearchResult", "research_feature_importance", "run_research"]

_FEATURES = ("log_return", "momentum", "daily_vol", "ffd")


@dataclass(frozen=True)
class ResearchConfig:
    """Configure a single-market, long/flat research experiment.

    ``holdout_start`` is timezone-aware. ``calibration_days`` and ``horizon_days``
    use 24-hour days, and ``bars_per_day`` sets the calibration target. The
    CUSUM threshold is a log-price increment. ``frac_d`` and ``frac_cutoff``
    select fixed-width fractional differentiation weights. ``vol_span`` is
    the EW volatility span. ``profit_take`` and ``stop_loss`` multiply this
    volatility. CPCV uses ``n_groups``, ``n_test_groups`` and ``embargo_pct``.

    A long entry requires a forecast probability at least
    ``probability_threshold``. ``fee_bps`` and ``slippage_bps`` apply per side.
    The random forest uses ``seed``, ``jobs``, ``criterion`` and ``max_features``.
    For the chapter 8 example use ``criterion="entropy", max_features=1``.
    """

    holdout_start: datetime
    calibration_days: int = 7
    bars_per_day: int = 50
    cusum_threshold: float = 0.003
    frac_d: float = 0.4
    frac_cutoff: float = 1e-3
    vol_span: int = 50
    horizon_days: float = 1.0
    profit_take: float = 1.0
    stop_loss: float = 1.0
    n_groups: int = 4
    n_test_groups: int = 2
    embargo_pct: float = 0.01
    probability_threshold: float = 0.5
    fee_bps: float = 10.0
    slippage_bps: float = 2.0
    seed: int = 42
    jobs: int = 1
    criterion: Literal["gini", "entropy", "log_loss"] = "gini"
    max_features: int | Literal["sqrt", "log2"] = "sqrt"

    def __post_init__(self) -> None:
        if not isinstance(self.holdout_start, datetime) or self.holdout_start.utcoffset() is None:
            raise ValueError("holdout_start must be a timezone-aware datetime")
        for key in ("calibration_days", "bars_per_day", "vol_span", "jobs", "n_groups", "n_test_groups"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        for key in ("cusum_threshold", "horizon_days", "profit_take", "stop_loss"):
            value = getattr(self, key)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{key} must be positive and finite")
        if not 0 <= self.frac_d <= 1 or not 0 < self.frac_cutoff < 1:
            raise ValueError("frac_d must be in [0, 1] and frac_cutoff in (0, 1)")
        if not 0 <= self.embargo_pct < 1 or not 0 <= self.probability_threshold <= 1:
            raise ValueError("embargo_pct must be in [0, 1) and probability_threshold in [0, 1]")
        if not 1 <= self.n_test_groups < self.n_groups:
            raise ValueError("CPCV requires 1 <= n_test_groups < n_groups")
        if not 0 <= self.fee_bps < 10_000 or not 0 <= self.slippage_bps < 10_000:
            raise ValueError("fee_bps and slippage_bps must be in [0, 10000)")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an unsigned 32-bit integer")
        if self.criterion not in ("gini", "entropy", "log_loss"):
            raise ValueError("criterion must be 'gini', 'entropy' or 'log_loss'")
        if self.max_features not in ("sqrt", "log2") and (
            isinstance(self.max_features, bool) or not isinstance(self.max_features, int) or self.max_features < 1
        ):
            raise ValueError("max_features must be a positive integer, 'sqrt' or 'log2'")


@dataclass(frozen=True)
class ResearchResult:
    """Return the data and evaluation outputs from :func:`run_research`.

    ``bar_threshold`` is quote-currency turnover and ``calibration_end`` is
    its UTC cutoff. ``bars`` stores completed OHLCV observations. Event tables
    use ``timestamp`` for the signal, ``entry_time`` for entry, and ``t1`` for
    exit. CPCV outputs describe development-only paths. Holdout outputs contain
    predictions, executions, and mark-to-market equity alongside the primary
    baseline. ``metrics`` summarizes the paths, holdout and baseline.
    """

    bar_threshold: float
    calibration_end: datetime
    bars: pl.DataFrame
    train_events: pl.DataFrame
    holdout_events: pl.DataFrame
    path_map: CPCVPaths
    cpcv_probabilities: pl.DataFrame
    cpcv_equity: pl.DataFrame
    holdout_equity: pl.DataFrame
    holdout_trades: pl.DataFrame
    metrics: pl.DataFrame


@dataclass(frozen=True)
class ResearchFeatureImportance:
    """Chapter 8 diagnostics of the random forest on development data.

    ``mdi``, ``mda`` and ``sfi`` are Polars tables with ``feature``, ``mean``
    and ``std`` (standard error). MDI is a normalized share, MDA is a relative
    negative-log-loss score drop, and SFI is the absolute negative log loss.
    ``baselines`` records full-model scores and row counts per purged fold.
    """

    mdi: pl.DataFrame
    mda: pl.DataFrame
    sfi: pl.DataFrame
    baselines: pl.DataFrame


def _market_bars(
    trades: pl.DataFrame | pl.LazyFrame, config: ResearchConfig
) -> tuple[pl.DataFrame, float, datetime]:
    lazy = trades.lazy() if isinstance(trades, pl.DataFrame) else trades
    lazy = lazy.select("timestamp", "trade_id", "price", "volume")
    schema = lazy.collect_schema()
    if schema["timestamp"].base_type() != pl.Datetime or schema["timestamp"].time_zone != "UTC":
        raise ValueError("timestamp must be a Polars Datetime with UTC timezone")
    if not schema["trade_id"].is_integer():
        raise ValueError("trade_id must contain integer exchange identifiers")
    # Independent CSV scans and projection/filter expressions execute in Polars.
    frame = lazy.sort("timestamp", "trade_id").collect(engine="streaming")
    if frame.is_empty() or any(frame.null_count().row(0)):
        raise ValueError("trade data must be nonempty and contain no nulls in the required columns")
    if frame["trade_id"].n_unique() != frame.height:
        raise ValueError("trade_id must be unique; use non-overlapping archives for one market")
    start = frame["timestamp"][0].replace(hour=0, minute=0, second=0, microsecond=0)
    end = start + timedelta(days=config.calibration_days)
    has_holdout_timeline = frame.select(pl.col("timestamp").max() > config.holdout_start).item()
    if not end < config.holdout_start or not has_holdout_timeline:
        raise ValueError("calibration must end before the holdout starts, within the trade history")
    calibration = frame.filter(pl.col("timestamp") < end)
    if calibration.select(pl.col("timestamp").dt.date().n_unique()).item() != config.calibration_days:
        raise ValueError("each calibration UTC day must have trades")
    threshold = calibration.select((pl.col("price") * pl.col("volume")).sum()).item() / (
        config.calibration_days * config.bars_per_day
    )

    # Dollar bars can end at the same exchange timestamp. Collapse those simultaneous
    # observations before passing them to strictly time-keyed labeling and CV.
    bars = dollar_bars(frame, threshold, timestamp_col=None)
    bars = bars.with_columns(frame["timestamp"].gather(bars["position"])).drop("position")
    if bars["timestamp"].n_unique() != bars.height:
        bars = bars.group_by("timestamp", maintain_order=True).agg(
            pl.col("open").first(), pl.col("high").max(), pl.col("low").min(), pl.col("close").last(),
            pl.col("volume").sum(), pl.col("dollar_value").sum(), pl.col("ticks").sum(),
        )
    if bars.is_empty():
        raise ValueError("the calibrated threshold produced no complete dollar bars")
    return bars.select("timestamp", pl.exclude("timestamp")), threshold, end


def _event_table(bars: pl.DataFrame, config: ResearchConfig, calibration_end: datetime) -> pl.DataFrame:
    close = bars.select("timestamp", "close")
    log_price = close["close"].log().rename("log_price")
    decision_times = cusum_filter(
        close.with_columns(log_price), config.cusum_threshold, value_col="log_price"
    )
    ffd = frac_diff_ffd(log_price, config.frac_d, config.frac_cutoff).rename("ffd")
    features = close.with_columns(
        log_price.diff().alias("log_return"),
        (pl.col("close") / pl.col("close").shift(5) - 1).alias("momentum"),
        pl.col("timestamp").shift(-1).alias("entry_time"),
        ffd,
        get_daily_vol(close, config.vol_span)["daily_vol"],
    )
    decisions = features.filter(
        pl.col("timestamp").is_in(decision_times.implode()),
        pl.col("timestamp") >= calibration_end,
        pl.col("entry_time").is_not_null(),
        pl.col("momentum") > 0,
        pl.col("daily_vol") > 0,
        pl.all_horizontal(pl.col(*_FEATURES).is_finite()),
    ).select("timestamp", "entry_time", *_FEATURES)

    vertical = add_vertical_barrier(decisions["entry_time"], close, config.horizon_days).drop_nulls()
    if vertical.is_empty():
        raise ValueError("no primary signals with valid volatility, features and horizon")
    target = decisions.select(pl.col("entry_time").alias("timestamp"), pl.col("daily_vol").alias("trgt"))
    side = vertical.select("timestamp", pl.lit(1.0).alias("side"))
    events = get_events(close, vertical["timestamp"], (config.profit_take, config.stop_loss), target, 0, vertical, side)
    time_dtype = close.schema["timestamp"]
    outcomes = (
        events.join(get_bins(events, close, meta=True), on="timestamp", validate="1:1")
        .with_columns(pl.col("timestamp").cast(time_dtype))
        .join(vertical, on="timestamp", validate="1:1")
    )
    return decisions.join(
        outcomes.rename({"timestamp": "entry_time"}),
        on="entry_time", validate="1:1",
    ).sort("timestamp")


def _new_forest(config: ResearchConfig):
    try:
        from sklearn.ensemble import RandomForestClassifier
    except ImportError as exc:
        raise ImportError("QuantFalcon research requires scikit-learn. Install quantfalcon[research].") from exc
    return RandomForestClassifier(
        n_estimators=100, max_depth=4, criterion=config.criterion, max_features=config.max_features,
        random_state=config.seed, n_jobs=config.jobs,
    )


def _event_weights(events: pl.DataFrame, closes: pl.DataFrame) -> np.ndarray:
    intervals = events.select(pl.col("entry_time").alias("timestamp"), "t1")
    return sample_weight_by_return(closes["timestamp"], intervals, closes)["w"].to_numpy()


def _fit_forest(events: pl.DataFrame, closes: pl.DataFrame, config: ResearchConfig):
    model = _new_forest(config)
    return model.fit(events.select(_FEATURES).to_numpy(), events["bin"].to_numpy(), sample_weight=_event_weights(events, closes))


def _predict(train: pl.DataFrame, test: pl.DataFrame, closes: pl.DataFrame, config: ResearchConfig) -> np.ndarray:
    model = _fit_forest(train, closes, config)
    if 1 not in model.classes_:
        return np.zeros(test.height)
    return model.predict_proba(test.select(_FEATURES).to_numpy())[:, np.searchsorted(model.classes_, 1)]


def _backtest(
    bars: pl.DataFrame, events: pl.DataFrame, config: ResearchConfig, start: datetime, stop: datetime | None = None
) -> tuple[pl.DataFrame, pl.DataFrame]:
    in_range = pl.col("timestamp") >= start
    if stop is not None:
        in_range &= pl.col("timestamp") < stop
    market = bars.filter(in_range).select("timestamp", "close")
    time = market["timestamp"].cast(pl.Datetime("ns", "UTC")).cast(pl.Int64).to_numpy()
    close = market["close"].to_numpy()
    candidates = events.filter(pl.col("probability") >= config.probability_threshold)
    starts = np.searchsorted(time, candidates["entry_time"].cast(pl.Datetime("ns", "UTC")).cast(pl.Int64).to_numpy())
    ends = np.searchsorted(time, candidates["t1"].cast(pl.Datetime("ns", "UTC")).cast(pl.Int64).to_numpy())
    equity, position = np.ones(time.size), np.zeros(time.size, dtype=np.int8)
    outcomes = []
    capital, last_exit = 1.0, -1
    fee, slippage = config.fee_bps / 10_000, config.slippage_bps / 10_000
    buy_factor, sell_factor = (1 + fee) * (1 + slippage), (1 - fee) * (1 - slippage)
    for row, (entry, exit_) in enumerate(zip(starts, ends)):
        if entry <= last_exit:
            continue
        initial = capital
        equity[last_exit + 1 : entry] = capital
        equity[entry : exit_ + 1] = capital * close[entry : exit_ + 1] / (close[entry] * buy_factor)
        position[entry:exit_] = 1
        equity[exit_] *= sell_factor
        capital = equity[exit_]
        last_exit = exit_
        outcomes.append((row, close[entry], close[exit_], capital / initial - 1))
    equity[last_exit + 1 :] = capital
    trade_schema = {"_row": pl.get_index_type(), "entry_close": pl.Float64, "exit_close": pl.Float64, "net_return": pl.Float64}
    executions = pl.DataFrame(outcomes, schema=trade_schema, orient="row")
    trades = candidates.with_row_index("_row").join(executions, on="_row", maintain_order="left").drop("_row")
    curve = market.with_columns(pl.Series("equity", equity), pl.Series("position", position)).with_columns(
        (pl.col("equity") / pl.col("equity").shift(1).fill_null(1.0) - 1).alias("net_return"),
        (1 - pl.col("equity") / pl.col("equity").cum_max().clip(lower_bound=1)).alias("drawdown"),
    )
    return curve, trades


def _metrics(scope: str, curve: pl.DataFrame, trade_count: int) -> dict:
    daily = (
        curve.set_sorted("timestamp").group_by_dynamic("timestamp", every="1d").agg(pl.col("equity").last())
        .upsample(time_column="timestamp", every="1d").with_columns(pl.col("equity").forward_fill())
    )
    returns = daily.select(pl.col("equity") / pl.col("equity").shift(1).fill_null(1.0) - 1).to_series()
    return {
        "scope": scope,
        "trades": trade_count,
        "total_return": curve["equity"][-1] - 1,
        "max_drawdown": curve["drawdown"].max(),
        "daily_sharpe_365": sharpe_ratio(returns, periods_per_year=365) if daily.height > 1 else float("nan"),
        "days": daily.height,
    }


def run_research(trades: pl.DataFrame | pl.LazyFrame, config: ResearchConfig) -> ResearchResult:
    """Calibrate bars, label events, and evaluate a random forest for one Spot market.

    ``trades`` is a Polars DataFrame or LazyFrame with UTC Datetime
    ``timestamp``, unique integer ``trade_id``, positive ``price`` and
    non-negative ``volume``. Sorted trade IDs break timestamp ties. The bar
    threshold is estimated on the initial UTC days in ``config``. Development
    events have ``t1 < holdout_start``. The final model refits using only those
    events and trades signals dated on or after ``holdout_start``.

    Signals and features use completed bars. Entry occurs at the next bar
    close, exit at the first barrier close, and one long position can be open
    at a time. The result contains CPCV paths, holdout trades and equity,
    and a primary-rule baseline with the same execution assumptions.

    Raises ``ValueError`` for invalid input, insufficient development history
    or an empty holdout. Requires the ``research`` extra for scikit-learn.
    """
    bars, threshold, calibration_end = _market_bars(trades, config)
    labels = _event_table(bars, config, calibration_end)
    holdout_start = config.holdout_start.astimezone(timezone.utc)
    train = labels.filter(pl.col("t1") < holdout_start)
    holdout = labels.filter(pl.col("timestamp") >= holdout_start)
    if train.height < config.n_groups or train["bin"].n_unique() < 2 or holdout.is_empty():
        raise ValueError("need more history: training must cover all CPCV groups and both labels, with a nonempty holdout")

    train_closes = bars.filter(pl.col("timestamp") < holdout_start).select("timestamp", "close")
    cv = CombinatorialPurgedCV(
        config.n_groups, config.n_test_groups, config.embargo_pct, t1=train.select("timestamp", "t1"),
    )
    timeline = train.select("timestamp")
    paths = cv.build_paths(timeline)
    predictions = np.full((train.height, paths.n_sims), np.nan)
    for sim, (fit_rows, test_rows) in enumerate(cv.split(timeline)):
        predictions[test_rows, sim] = _predict(train[fit_rows], train[test_rows], train_closes, config)
    probabilities = paths.to_frame(predictions)
    curves, metrics = [], []
    for name in probabilities.columns[1:]:
        path_events = train.with_columns(probabilities[name].alias("probability"))
        curve, executions = _backtest(bars, path_events, config, calibration_end, holdout_start)
        curves.append(curve.with_columns(pl.lit(name).alias("path")))
        metrics.append(_metrics(name, curve, executions.height))

    holdout = holdout.with_columns(pl.Series("probability", _predict(train, holdout, train_closes, config)))
    equity, executions = _backtest(bars, holdout, config, holdout_start)
    baseline, baseline_trades = _backtest(bars, holdout.with_columns(pl.lit(1.0).alias("probability")), config, holdout_start)
    metrics.extend([_metrics("holdout", equity, executions.height), _metrics("primary_baseline", baseline, baseline_trades.height)])
    return ResearchResult(
        threshold, calibration_end, bars, train, holdout, paths, probabilities, pl.concat(curves),
        equity.with_columns(baseline["equity"].alias("baseline_equity")), executions, pl.DataFrame(metrics),
    )


def research_feature_importance(
    result: ResearchResult,
    config: ResearchConfig,
    *,
    n_splits: int = 4,
    n_repeats: int = 5,
) -> ResearchFeatureImportance:
    """Measure MDI, normalized MDA and SFI on a research run's development data.

    Use the ``config`` that produced ``result``. MDI refits the same final
    forest with return-attribution weights and aggregates its tree
    importances. MDA and SFI use ``n_splits`` contiguous PurgedKFold groups
    with the configured forward embargo. Each side of a fold has its own
    return-attribution weights. MDA uses ``n_repeats`` test-fold permutations
    per feature. SFI fits four one-feature models per fold. Both use negative
    log loss, with missing training classes assigned zero probability before
    clipping. No holdout events or prices enter the calculations.

    Returns the Polars tables in :class:`ResearchFeatureImportance`. Invalid
    training boundaries, too few events or an empty purged fold raise
    ``ValueError``. Requires scikit-learn from the ``research`` extra.
    """
    train = result.train_events
    stop = config.holdout_start.astimezone(timezone.utc)
    if train.is_empty() or train.filter(pl.col("t1").is_null() | (pl.col("t1") >= stop)).height:
        raise ValueError("Feature importance requires resolved development events ending before holdout_start.")
    closes = result.bars.filter(pl.col("timestamp") < stop).select("timestamp", "close")
    X, y = train.select(_FEATURES), train["bin"]
    cv = PurgedKFold(n_splits, train.select("timestamp", "t1"), embargo_pct=config.embargo_pct)
    fold_sizes = [(len(fit_rows), len(test_rows)) for fit_rows, test_rows in cv.split(X)]

    def factory():
        return _new_forest(config)

    def fold_weights(fit_rows, test_rows):
        return _event_weights(train[fit_rows], closes), _event_weights(train[test_rows], closes)

    forest = _fit_forest(train, closes, config)
    tree_importance = np.stack([tree.feature_importances_ for tree in forest.estimators_])
    mdi_table = mdi_from_matrix(tree_importance, _FEATURES)
    mda_scores, mda_table = mda(
        factory, X, y, cv, scoring="neg_log_loss", n_repeats=n_repeats, seed=config.seed,
        fold_sample_weight=fold_weights, relative=True,
    )
    sfi_scores, sfi_table = sfi(factory, X, y, cv, scoring="neg_log_loss", fold_sample_weight=fold_weights)
    baselines = pl.DataFrame(fold_sizes, schema=["train_size", "test_size"], orient="row").with_row_index("fold")
    baselines = baselines.with_columns(
        pl.Series("mda_neg_log_loss", mda_scores), pl.Series("sfi_neg_log_loss", sfi_scores),
    )
    return ResearchFeatureImportance(mdi_table, mda_table, sfi_table, baselines)
