from datetime import datetime, timedelta, timezone

import numpy as np
import polars as pl
import pytest

from quantfalcon.cpcv import CombinatorialPurgedCV
from quantfalcon.frac_diff import MinDResult
from quantfalcon.labeling import get_events
from quantfalcon.stats import drawdown_time_under_water
from quantfalcon.visualization import (
    bar_frequency_plot,
    cpcv_path_plot,
    drawdown_histograms,
    equity_drawdown_plot,
    fractional_order_plot,
    mda_plot,
    mdi_plot,
    sfi_plot,
    triple_barrier_plot,
)

pytest.importorskip("plotly")

EPOCH = datetime(2025, 1, 1, tzinfo=timezone.utc)


def _dates(count):
    return [EPOCH + timedelta(days=index) for index in range(count)]


def test_daily_bar_chart_uses_utc_counts_with_empty_days():
    dates = [
        EPOCH + timedelta(hours=23), EPOCH + timedelta(hours=25),
        EPOCH + timedelta(hours=40), EPOCH + timedelta(days=3),
    ]
    bars = pl.DataFrame({"timestamp": dates}).with_columns(
        pl.col("timestamp").dt.convert_time_zone("America/New_York")
    )
    fig = bar_frequency_plot(bars, span=3)
    assert list(fig.data[0].x) == [date.date() for date in _dates(4)]
    assert list(fig.data[0].y) == [1, 2, 0, 1]
    assert list(fig.data[1].y) == pytest.approx([1.0, 1.5, 0.75, 0.875])


def test_triple_barrier_chart_matches_labeled_short_event():
    dates = _dates(5)
    close = pl.DataFrame({"timestamp": dates, "close": [100.0, 102.0, 94.0, 95.0, 96.0]})
    targets = pl.DataFrame({"timestamp": dates[:1], "trgt": [0.05]})
    side = pl.DataFrame({"timestamp": dates[:1], "side": [-1]})
    vertical = pl.DataFrame({"timestamp": dates[:1], "vertical_barrier_time": [dates[3]]})
    events = get_events(close, close["timestamp"].head(1), (1.0, 2.0), targets, 0.0, vertical, side)

    fig = triple_barrier_plot(close.reverse(), events, (1.0, 2.0), vertical_time=dates[3])
    traces = {trace.name: trace for trace in fig.data}
    assert list(traces["Close"].x) == dates[:4]
    assert list(traces["Profit-taking"].y) == pytest.approx([95.0, 95.0])
    assert list(traces["Stop-loss"].y) == pytest.approx([110.0, 110.0])
    assert list(traces["Exit (pt)"].x) == dates[2:3]
    assert list(traces["Exit (pt)"].y) == [94.0]
    assert fig.layout.shapes[0].x0 == dates[3]


def test_fractional_order_chart_sorts_grid_and_shows_selection():
    frame = pl.DataFrame({"d": [0.5, 0.0, 0.75], "pvalue": [0.03, None, 0.01], "corr": [0.85, 1.0, 0.6]})
    fig = fractional_order_plot(frame, chosen=MinDResult(0.5, 0.03, 0.85))
    assert list(fig.data[0].x) == [0.0, 0.5, 0.75]
    assert list(fig.data[0].y) == [None, 0.03, 0.01]
    assert list(fig.data[1].y) == [1.0, 0.85, 0.6]
    assert fig.data[1].yaxis == "y2"
    assert [(shape.x0, shape.y0) for shape in fig.layout.shapes] == [(0, 0.05), (0.5, 0)]


def test_cpcv_heatmap_matches_untransposed_path_folds():
    paths = CombinatorialPurgedCV(4, 2).build_paths(pl.DataFrame({"timestamp": _dates(12)}))
    fig = cpcv_path_plot(paths)
    np.testing.assert_array_equal(fig.data[0].z, paths.path_folds)
    assert list(fig.data[0].x) == list(range(paths.n_paths))
    assert list(fig.data[0].y) == list(range(paths.path_folds.shape[0]))
    assert fig.layout.yaxis.autorange == "reversed"


def test_equity_chart_preserves_baseline_and_displays_depth_below_zero():
    frame = pl.DataFrame({
        "timestamp": _dates(3), "equity": [1.0, 0.7, 1.1], "drawdown": [0.0, 0.3, 0.0],
        "baseline_equity": [1.0, 1.1, 1.2],
    })
    fig = equity_drawdown_plot(frame.reverse())
    assert list(fig.data[0].y) == [1.0, 0.7, 1.1]
    assert list(fig.data[1].y) == [1.0, 1.1, 1.2]
    assert list(fig.data[2].y) == [0.0, -0.3, 0.0]
    assert len(equity_drawdown_plot(frame.drop("baseline_equity")).data) == 2


def test_drawdown_histograms_match_stats_and_keep_open_episode_depth():
    equity = pl.DataFrame({"timestamp": _dates(4), "pnl": [1.0, 0.75, 1.25, 1.0]})
    dd, tuw = drawdown_time_under_water(equity)
    fig = drawdown_histograms(dd, tuw)
    assert list(fig.data[0].x) == pytest.approx([0.25, 0.2])
    assert list(fig.data[1].x) == pytest.approx([2 / 365.25])


def test_chart_input_errors_identify_invalid_fields():
    with pytest.raises(ValueError, match="positive integer"):
        bar_frequency_plot(pl.DataFrame({"timestamp": _dates(1)}), span=0)
    with pytest.raises(ValueError, match="unique fractional orders"):
        fractional_order_plot(pl.DataFrame({"d": [0.1, 0.1]}))
    with pytest.raises(ValueError, match="drawdown"):
        equity_drawdown_plot(pl.DataFrame({"timestamp": _dates(1), "equity": [1.0], "drawdown": [-0.1]}))


def test_mdi_uses_categorical_integer_labels_and_equal_share_including_missing_features():
    table = pl.DataFrame({
        "feature": [17, 42, 99], "mean": [0.8, 0.2, float("nan")], "std": [0.04, None, 0.01],
    })
    fig = mdi_plot(table, title="Forest impurity")
    trace = fig.data[0]
    assert fig.layout.title.text == "Forest impurity"
    assert fig.layout.yaxis.type == "category"
    assert list(trace.y) == ["99", "42", "17"]
    assert list(trace.x) == [None, 0.2, 0.8]
    assert list(trace.error_x.array) == [None, None, 0.04]
    assert fig.layout.xaxis.tickformat == ".0%"
    assert fig.layout.shapes[0].x0 == pytest.approx(1 / 3)


def test_mda_preserves_signed_drops_and_formats_supplied_relative_scores():
    table = pl.DataFrame({
        "feature": ["good", "bad"], "mean": [0.15, -0.25], "std": [0.03, float("nan")],
    })
    absolute, relative = mda_plot(table), mda_plot(table, relative=True)
    for fig in (absolute, relative):
        assert list(fig.data[0].x) == [-0.25, 0.15]
        assert list(fig.data[0].error_x.array) == [None, 0.03]
        assert fig.layout.shapes[0].x0 == 0
    assert absolute.layout.xaxis.tickformat is None
    assert relative.layout.xaxis.tickformat == ".0%"


def test_sfi_preserves_negative_scorer_units_and_optional_full_model_baseline():
    table = pl.DataFrame({"feature": ["volatility", "flow"], "mean": [-0.85, -1.05], "std": [None, None]})
    fig = sfi_plot(table, baseline=-0.75)
    assert list(fig.data[0].x) == [-1.05, -0.85]
    assert list(fig.data[0].error_x.array) == [None, None]
    assert fig.data[0].error_x.visible is False
    assert fig.layout.shapes[0].x0 == -0.75
    assert not sfi_plot(table).layout.shapes


def test_feature_importance_charts_validate_their_inputs():
    table = pl.DataFrame({"feature": ["x"], "mean": [0.0], "std": [-0.1]})
    with pytest.raises(ValueError, match="non-negative standard errors"):
        mda_plot(table)
    with pytest.raises(ValueError, match="baseline"):
        sfi_plot(table, baseline=float("inf"))
    with pytest.raises(ValueError, match="unique"):
        mdi_plot(pl.concat([table, table]))
