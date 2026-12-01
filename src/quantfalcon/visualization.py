"""Plotly figures for QuantFalcon results (optional extra: ``quantfalcon[plot]``).

The chart functions return a :class:`plotly.graph_objects.Figure`. They take
Polars or QuantFalcon results and prepare them for display. Existing PBO and
deflated Sharpe statistics are shown as supplied.

Plotly is imported inside each function, so this module imports without it.
A missing Plotly installation raises ImportError only when a figure is requested.
The Monte Carlo input is a Polars DataFrame; no Pandas dependency is required.

Functions
---------
pbo_distribution
    Histogram of the CSCV split logits, with the PBO value annotated.
deflated_sharpe_comparison
    Grouped bars of the observed and the benchmark Sharpe ratio per result.
monte_carlo_histogram
    Overlaid histograms of two uniqueness columns from a Monte Carlo run.
"""

from __future__ import annotations

import html
import numbers
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

if TYPE_CHECKING:
    import plotly.graph_objects as go

    from .cpcv import CPCVPaths
    from .frac_diff import MinDResult
    from .pbo import PBOResult
    from .stats import DeflatedSharpeResult


__all__ = [
    "html_table", "format_value", "pbo_distribution", "deflated_sharpe_comparison",
    "monte_carlo_histogram", "bar_frequency_plot", "triple_barrier_plot",
    "fractional_order_plot", "cpcv_path_plot", "equity_drawdown_plot", "drawdown_histograms",
    "mdi_plot", "mda_plot", "sfi_plot",
]
_INSTALL_HINT = "Plotly is required for figures. Install it with: pip install 'quantfalcon[plot]'"

_FLOAT_FORMAT = "%.6g"

_WRAPPER_STYLE = "font-family:sans-serif;font-size:13px;margin:4px 0;"
_TITLE_STYLE = "font-weight:bold;margin-bottom:4px;"
_TABLE_STYLE = "border-collapse:collapse;"
_LABEL_STYLE = "text-align:left;font-weight:normal;padding:2px 16px 2px 0;"
_VALUE_STYLE = "text-align:right;font-family:monospace;padding:2px 0;"


def format_value(value: object) -> str:
    """Format a value for display, using six significant digits for floats.

    Boolean and integer scalars use their usual Python spelling, and a Polars
    Series uses its list representation. Other objects use their string form.
    """
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))

    if isinstance(value, numbers.Integral):
        return str(int(value))

    if isinstance(value, (float, np.floating)):
        return _FLOAT_FORMAT % float(value)

    if isinstance(value, pl.Series):
        return str(value.to_list())

    if isinstance(value, pl.DataFrame):
        return str(value)

    return str(value)


def html_table(title: str, rows: Iterable[tuple[object, object]]) -> str:
    """Return a compact HTML table from an ordered iterable of label-value pairs.

    The title, labels and formatted values are escaped as text. For a mapping,
    pass its ``items()`` as ``rows`` to preserve the mapping's order.
    """
    if isinstance(rows, Mapping):
        raise TypeError(
            "html_table expects (label, value) pairs; got a mapping, which would "
            "yield its keys. Pass mapping.items() instead."
        )
    body = "".join(
        f'<tr><th style="{_LABEL_STYLE}">{html.escape(str(label))}</th>'
        f'<td style="{_VALUE_STYLE}">{html.escape(format_value(value))}</td></tr>'
        for label, value in rows
    )
    return (
        f'<div style="{_WRAPPER_STYLE}">'
        f'<div style="{_TITLE_STYLE}">{html.escape(str(title))}</div>'
        f'<table style="{_TABLE_STYLE}">{body}</table>'
        "</div>"
    )


def _require_plotly() -> Any:
    """Return ``plotly.graph_objects``, or raise ImportError with the install hint."""
    try:
        import plotly.graph_objects as go
    except ImportError as exc:
        raise ImportError(_INSTALL_HINT) from exc
    return go


def pbo_distribution(result: PBOResult, *, title: str | None = None) -> go.Figure:
    """Plot the CSCV split logits and annotate the already-computed PBO value."""
    go = _require_plotly()
    logits = np.asarray(result.logits, dtype=float)
    if logits.ndim != 1:
        raise ValueError(f"result.logits must be one-dimensional, got shape {logits.shape}.")

    fig = go.Figure(go.Histogram(x=logits, name="splits"))
    fig.add_vline(x=0.0, line_dash="dash", line_color="black")
    fig.add_annotation(
        xref="paper",
        yref="paper",
        x=0.99,
        y=0.97,
        xanchor="right",
        yanchor="top",
        showarrow=False,
        text=f"PBO = {result.pbo:.3f}<br>splits = {result.n_combinations}",
    )
    fig.update_layout(
        title=title or "CSCV split logits",
        xaxis_title="logit",
        yaxis_title="splits",
    )
    return fig


def deflated_sharpe_comparison(
    results: DeflatedSharpeResult | Sequence[DeflatedSharpeResult],
    *,
    title: str | None = None,
) -> go.Figure:
    """Compare observed and benchmark Sharpe ratios for one or more results."""
    go = _require_plotly()

    # Result objects are treated as scalars; otherwise consume the supplied sequence.
    if all(hasattr(results, attr) for attr in ("dsr", "sr_hat", "sr_star")):
        items: list[Any] = [results]
    else:
        try:
            items = list(results)
        except TypeError:
            raise TypeError(
                "results must be a DeflatedSharpeResult or a sequence of them."
            ) from None

    if not items:
        raise ValueError("results must contain at least one DeflatedSharpeResult")

    for i, item in enumerate(items):
        if not all(hasattr(item, attr) for attr in ("dsr", "sr_hat", "sr_star")):
            raise TypeError(
                f"results[{i}] must expose dsr, sr_hat and sr_star attributes."
            )

    labels = [f"#{i + 1} (DSR {r.dsr:.3f})" for i, r in enumerate(items)]
    fig = go.Figure(
        [
            go.Bar(x=labels, y=[float(r.sr_hat) for r in items], name="sr_hat"),
            go.Bar(x=labels, y=[float(r.sr_star) for r in items], name="sr_star"),
        ]
    )
    fig.update_layout(
        barmode="group",
        title=title or "Deflated Sharpe ratio: observed vs expected maximum",
        yaxis_title="Sharpe ratio (non-annualised)",
    )
    return fig


def monte_carlo_histogram(
    frame: pl.DataFrame,
    columns: Sequence[str] = ("std_u", "seq_u"),
    *,
    title: str | None = None,
) -> go.Figure:
    """Plot overlaid histograms of uniqueness columns from a Polars DataFrame.

    Parameters
    ----------
    frame : polars.DataFrame
        Output of :func:`quantfalcon.monte_carlo.bootstrap_uniqueness_mc`, one row per
        trial.
    columns : sequence of str, default ("std_u", "seq_u")
        Numeric columns to draw, one histogram each.
    title : str, optional
        Figure title.

    Returns
    -------
    plotly.graph_objects.Figure
        One histogram per requested column, in overlay mode with partial opacity.

    Raises
    ------
    TypeError
        If ``frame`` is not a Polars DataFrame or ``columns`` is not a sequence of names.
    ImportError
        If Plotly is not installed.
    ValueError
        If a requested column is absent or non-numeric, or no columns were supplied.
    """
    try:
        import polars as pl
    except ImportError as exc:
        raise ImportError("Polars is required for monte_carlo_histogram; install it with: pip install polars") from exc

    if not isinstance(frame, pl.DataFrame):
        raise TypeError(
            f"frame must be a polars.DataFrame, got {type(frame).__name__}."
        )
    if isinstance(columns, (str, bytes)):
        raise TypeError("columns must be a sequence of column names, not a string.")
    names = list(columns)
    if not names:
        raise ValueError("columns must contain at least one column name.")
    if any(not isinstance(name, str) for name in names):
        raise TypeError("every item in columns must be a string.")
    if len(set(names)) != len(names):
        raise ValueError("columns must not contain duplicate names.")

    missing = [name for name in names if name not in frame.columns]
    if missing:
        raise ValueError(f"frame has no column(s): {missing}")

    non_numeric = [
        name for name in names if not frame.schema[name].is_numeric()
    ]
    if non_numeric:
        raise ValueError(f"requested column(s) must be numeric: {non_numeric}")

    go = _require_plotly()
    fig = go.Figure()
    for name in names:
        values = frame.get_column(name).cast(pl.Float64).to_numpy()
        fig.add_trace(
            go.Histogram(x=values, name=name, opacity=0.6)
        )

    fig.update_layout(
        barmode="overlay",
        title=title or "Bootstrap uniqueness: standard vs sequential",
        xaxis_title="average uniqueness per bootstrap sample",
        yaxis_title="trials",
    )
    return fig


def _column(frame: pl.DataFrame, name: str) -> pl.Series:
    if not isinstance(frame, pl.DataFrame):
        raise TypeError("chart data must be a Polars DataFrame")
    if name not in frame.columns:
        raise ValueError(f"chart data must contain column {name!r}")
    return frame.get_column(name)


def _timestamp_column(frame: pl.DataFrame, name: str) -> pl.Series:
    series = _column(frame, name)
    if series.dtype.base_type() != pl.Datetime or series.null_count():
        raise ValueError(f"{name!r} must contain non-null Datetime values")
    return series


def _numeric_column(frame: pl.DataFrame, name: str, *, gaps: bool = False) -> pl.Series:
    series = _column(frame, name)
    if not series.dtype.is_numeric() and not (gaps and series.dtype == pl.Null):
        raise ValueError(f"{name!r} must contain numeric values")
    series = series.cast(pl.Float64)
    if series.is_infinite().any() or (not gaps and (series.null_count() or series.is_nan().any())):
        raise ValueError(f"{name!r} contains non-finite values")
    return series


def bar_frequency_plot(
    bars: pl.DataFrame, *, span: int = 20, time_col: str = "timestamp", title: str | None = None
) -> go.Figure:
    """Plot daily bar counts and a recursive EW mean over UTC days (AFML fig. 2.1).

    Timezone-aware timestamps are converted to UTC. Naive timestamps are treated
    as UTC. Missing days between the first and last observed date have zero bars.
    """
    timestamps = _timestamp_column(bars, time_col)
    if timestamps.is_empty():
        raise ValueError("bar frequency requires at least one bar")
    if isinstance(span, (bool, np.bool_)) or not isinstance(span, numbers.Integral) or span < 1:
        raise ValueError("span must be a positive integer number of days")
    if timestamps.dtype.time_zone:
        timestamps = timestamps.dt.convert_time_zone("UTC")
    counts = timestamps.dt.date().alias("day").to_frame().group_by("day").len("bars").sort("day")
    days = pl.date_range(counts["day"][0], counts["day"][-1], eager=True).rename("day")
    counts = days.to_frame().join(counts, on="day", how="left", maintain_order="left")
    values = counts["bars"].fill_null(0)
    smoothed = values.ewm_mean(span=int(span), adjust=False)

    go = _require_plotly()
    fig = go.Figure([
        go.Bar(x=days.to_list(), y=values.to_list(), name="Daily bars", opacity=0.45),
        go.Scatter(x=days.to_list(), y=smoothed.to_list(), name=f"EW mean ({span} days)", mode="lines"),
    ])
    fig.update_layout(title=title or "Daily bar frequency", xaxis_title="UTC day", yaxis_title="Bars")
    return fig


def triple_barrier_plot(
    close: pl.DataFrame,
    event: pl.DataFrame,
    pt_sl: Sequence[float] = (1.0, 1.0),
    *,
    vertical_time: datetime | None = None,
    time_col: str = "timestamp",
    price_col: str = "close",
    title: str | None = None,
) -> go.Figure:
    """Plot one resolved triple-barrier event on its close series (AFML fig. 3.1).

    Pass one row of ``labeling.get_events`` including its start, ``t1``, ``trgt``
    and ``side``. A present ``barrier`` names the plotted exit. ``pt_sl`` is the
    effective pair of multipliers used in labeling. A zero multiplier omits its
    line. Pass the original vertical expiry to show it after a horizontal exit.
    """
    start = _timestamp_column(event, time_col)
    exit_time = _timestamp_column(event, "t1")
    market_times = _timestamp_column(close, time_col)
    if len(start) != 1:
        raise ValueError("event must contain exactly one row")
    tz = market_times.dtype.time_zone
    if start.dtype.time_zone != tz or exit_time.dtype.time_zone != tz:
        raise ValueError("close and event timestamps must have the same timezone")
    multipliers = np.asarray(pt_sl, dtype=float)
    if multipliers.shape != (2,) or not np.all(np.isfinite(multipliers) & (multipliers >= 0)):
        raise ValueError("pt_sl must contain two non-negative finite multipliers")
    target = _numeric_column(event, "trgt").item()
    side = _numeric_column(event, "side").item()
    if target < 0 or side not in (-1, 1):
        raise ValueError("trgt must be non-negative and side must be -1 or +1")

    close = close.sort(time_col)
    market_times = close.get_column(time_col)
    ns = market_times.dt.epoch("ns").to_numpy()
    if np.any(ns[1:] == ns[:-1]):
        raise ValueError("close timestamps must be unique")
    start_ns = start.dt.epoch("ns").item()
    exit_ns = exit_time.dt.epoch("ns").item()
    first, last = np.searchsorted(ns, [start_ns, exit_ns])
    if first > last or last >= len(ns) or ns[first] != start_ns or ns[last] != exit_ns:
        raise ValueError("event start and exit must be ordered timestamps from close")
    window_end = last + 1
    if vertical_time is not None:
        if not isinstance(vertical_time, datetime) or (vertical_time.utcoffset() is None) != (tz is None):
            raise ValueError("vertical_time must be a datetime compatible with the close timezone")
        vertical_ns = pl.Series([vertical_time]).dt.epoch("ns").item()
        if vertical_ns < exit_ns:
            raise ValueError("vertical_time must be at or after the event exit")
        window_end = int(np.searchsorted(ns, vertical_ns, side="right"))

    window = close.slice(int(first), int(window_end - first))
    dates = window[time_col].to_list()
    prices = _numeric_column(window, price_col).to_list()
    entry_price = prices[0]
    exit_price = prices[last - first]
    barrier = event["barrier"].item() if "barrier" in event.columns else None
    if vertical_time is None and barrier == "vertical":
        vertical_time = exit_time.item()
    line_end = vertical_time if vertical_time is not None else dates[-1]

    go = _require_plotly()
    fig = go.Figure(go.Scatter(x=dates, y=prices, mode="lines+markers", name="Close"))
    for level, sign, name, color in zip(multipliers, (1, -1), ("Profit-taking", "Stop-loss"), ("#007f5f", "#b94045")):
        if level > 0:
            price = entry_price * (1 + sign * side * level * target)
            fig.add_trace(go.Scatter(
                x=[dates[0], line_end], y=[price, price], name=name, mode="lines",
                line={"dash": "dash", "color": color},
            ))
    if vertical_time is not None:
        fig.add_vline(x=vertical_time, line_dash="dot", line_color="#596579")
    fig.add_trace(go.Scatter(x=[dates[0]], y=[entry_price], mode="markers", name="Entry"))
    exit_name = f"Exit ({barrier})" if barrier else "Exit"
    fig.add_trace(go.Scatter(x=[exit_time.item()], y=[exit_price], mode="markers", name=exit_name))
    fig.update_layout(title=title or "Triple-barrier event", xaxis_title="Time", yaxis_title="Price")
    return fig


def fractional_order_plot(
    diagnostics: pl.DataFrame,
    *,
    adf_col: str = "pvalue",
    critical_value: float | None = None,
    chosen: MinDResult | None = None,
    title: str | None = None,
) -> go.Figure:
    """Plot ADF results and level correlation over a grid of FFD orders (AFML fig. 5.5).

    Each input row is one order ``d`` with a ``corr`` and the ADF column named by
    ``adf_col``. Missing scores appear as gaps. The caller can supply a threshold
    in the score's units and a selected order from ``find_min_d``. For ``pvalue``
    the threshold defaults to 0.05. Compute the diagnostic on training data.
    """
    orders = _numeric_column(diagnostics, "d")
    if orders.is_empty() or orders.n_unique() != len(orders):
        raise ValueError("diagnostics must contain unique fractional orders")
    diagnostics = diagnostics.sort("d")
    adf = _numeric_column(diagnostics, adf_col, gaps=True)
    corr = _numeric_column(diagnostics, "corr", gaps=True)
    d = diagnostics["d"].to_list()
    go = _require_plotly()
    from plotly.subplots import make_subplots

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=d, y=adf.to_list(), mode="lines+markers", name=f"ADF ({adf_col})"))
    fig.add_trace(go.Scatter(x=d, y=corr.to_list(), mode="lines+markers", name="Correlation"), secondary_y=True)
    threshold = 0.05 if critical_value is None and adf_col == "pvalue" else critical_value
    if threshold is not None:
        if not np.isfinite(threshold):
            raise ValueError("critical_value must be finite")
        fig.add_hline(y=threshold, line_dash="dash", line_color="#596579")
    if chosen is not None and chosen.d is not None:
        fig.add_vline(x=chosen.d, line_dash="dot", line_color="#007f5f")
    fig.update_xaxes(title_text="Fractional order d")
    fig.update_yaxes(title_text=f"ADF ({adf_col})", secondary_y=False)
    fig.update_yaxes(title_text="Correlation with levels", range=[-1.05, 1.05], secondary_y=True)
    fig.update_layout(title=title or "Fractional differentiation diagnostics")
    return fig


def cpcv_path_plot(paths: CPCVPaths, *, title: str | None = None) -> go.Figure:
    """Show which simulation supplies each group of each CPCV path (AFML fig. 12.2)."""
    folds = np.asarray(paths.path_folds)
    if (folds.ndim != 2 or folds.shape[1] != paths.n_paths or folds.size == 0
            or folds.dtype.kind not in "iu" or np.any((folds < 0) | (folds >= paths.n_sims))):
        raise ValueError("path_folds must be a non-empty group-by-path matrix of simulation IDs")
    go = _require_plotly()
    fig = go.Figure(go.Heatmap(
        z=folds, x=list(range(folds.shape[1])), y=list(range(folds.shape[0])),
        colorbar={"title": "Simulation"}, colorscale="Viridis",
        hovertemplate="Path %{x}<br>Group %{y}<br>Simulation %{z}<extra></extra>",
    ))
    fig.update_layout(title=title or "CPCV path assignments", xaxis_title="Path", yaxis_title="Chronological group")
    fig.update_xaxes(type="category")
    fig.update_yaxes(type="category", autorange="reversed")
    return fig


def equity_drawdown_plot(
    curve: pl.DataFrame, *, time_col: str = "timestamp", title: str | None = None
) -> go.Figure:
    """Plot equity and underwater drawdown, with optional ``baseline_equity``.

    ``curve`` includes ``time_col``, ``equity`` and non-negative fractional
    ``drawdown``. Drawdown is displayed below zero as a percentage.
    """
    timestamps = _timestamp_column(curve, time_col)
    if timestamps.is_empty() or timestamps.n_unique() != len(timestamps):
        raise ValueError("equity requires unique timestamps and at least one observation")
    curve = curve.sort(time_col)
    x = curve[time_col].to_list()
    equity = _numeric_column(curve, "equity")
    depth = _numeric_column(curve, "drawdown")
    if (depth < 0).any():
        raise ValueError("drawdown must contain non-negative fractions")

    go = _require_plotly()
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3])
    fig.add_trace(go.Scatter(x=x, y=equity.to_list(), name="Strategy equity"), row=1, col=1)
    if "baseline_equity" in curve.columns:
        baseline = _numeric_column(curve, "baseline_equity")
        fig.add_trace(go.Scatter(x=x, y=baseline.to_list(), name="Baseline equity"), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=(-depth).to_list(), name="Drawdown", fill="tozeroy"), row=2, col=1)
    fig.update_layout(title=title or "Equity and drawdown")
    fig.update_yaxes(title_text="Equity", row=1, col=1)
    fig.update_yaxes(title_text="Drawdown", tickformat=".0%", row=2, col=1)
    fig.update_xaxes(title_text="Time", row=2, col=1)
    return fig


def drawdown_histograms(
    drawdowns: pl.DataFrame,
    time_under_water: pl.DataFrame,
    *,
    dollars: bool = False,
    title: str | None = None,
) -> go.Figure:
    """Plot drawdown depth and recovery times (AFML fig. 14.1).

    Supply the two outputs of ``stats.drawdown_time_under_water``. Recovery
    time is measured in years. The unfinished episode can contribute a depth
    while its duration is absent. Match ``dollars`` to the original calculation.
    """
    depth = _numeric_column(drawdowns, "dd")
    years = _numeric_column(time_under_water, "tuw")
    go = _require_plotly()
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=1, cols=2, subplot_titles=("Depth", "Time under water"))
    fig.add_trace(go.Histogram(x=depth.to_list(), name="Drawdowns"), row=1, col=1)
    fig.add_trace(go.Histogram(x=years.to_list(), name="Recoveries"), row=1, col=2)
    fig.update_layout(title=title or "Drawdown depth and recovery time", showlegend=False)
    if dollars:
        fig.update_xaxes(title_text="Depth (currency units)", row=1, col=1)
    else:
        fig.update_xaxes(title_text="Depth", tickformat=".0%", row=1, col=1)
    fig.update_xaxes(title_text="Years", row=1, col=2)
    fig.update_yaxes(title_text="Episodes", row=1, col=1)
    return fig


def _feature_importance_figure(
    importance: pl.DataFrame, *, title: str, units: str, percent: bool = False,
) -> go.Figure:
    features = _column(importance, "feature")
    if features.is_empty() or features.null_count():
        raise ValueError("feature must contain at least one label and no null values")
    if not (features.dtype.is_integer() or features.dtype.base_type() in (pl.String, pl.Categorical, pl.Enum)):
        raise ValueError("feature labels must be strings or integers")
    labels = features.cast(pl.String)
    if labels.n_unique() != len(labels):
        raise ValueError("feature labels must be unique")

    means = _numeric_column(importance, "mean", gaps=True).fill_nan(None)
    errors = _numeric_column(importance, "std", gaps=True).fill_nan(None)
    if (errors < 0).any():
        raise ValueError("std must contain non-negative standard errors")
    data = pl.DataFrame([labels, means, errors]).sort("mean", maintain_order=True)
    x, y = data["mean"].to_list(), data["feature"].to_list()
    sem = [error if mean is not None else None for mean, error in zip(x, data["std"].to_list())]
    fmt = ".2%" if percent else ".4g"
    error_text = [format(error, fmt) if error is not None else "unavailable" for error in sem]

    go = _require_plotly()
    fig = go.Figure(go.Bar(
        x=x, y=y, orientation="h", marker_color="#257995",
        error_x={"type": "data", "array": sem, "visible": any(e is not None for e in sem)},
        customdata=error_text,
        hovertemplate=f"%{{y}}<br>Mean %{{x:{fmt}}}<br>SEM %{{customdata}}<extra></extra>",
    ))
    fig.update_layout(
        title=title, xaxis_title=units, height=min(1800, max(360, 140 + 25 * len(y))),
    )
    fig.update_yaxes(type="category", categoryorder="array", categoryarray=y, automargin=True)
    if percent:
        fig.update_xaxes(tickformat=".0%")
    return fig


def mdi_plot(importance: pl.DataFrame, *, title: str | None = None) -> go.Figure:
    """Plot AFML chapter 8 mean decrease impurity from ``mdi_from_matrix``.

    ``importance`` contains ``feature`` (name or position), ``mean`` (fraction
    of normalized impurity decrease) and ``std`` (standard error of that
    fraction). The reference at ``1 / p`` uses the total feature count, including
    features with unavailable scores. NaN and null leave gaps in bars or whiskers.
    """
    fig = _feature_importance_figure(
        importance, title=title or "Mean decrease impurity (MDI)",
        units="Normalized impurity decrease", percent=True,
    )
    fig.add_vline(x=1 / importance.height, line_dash="dash", line_color="#596579", annotation_text="Equal share (1/p)")
    return fig


def mda_plot(
    importance: pl.DataFrame, *, title: str | None = None, relative: bool = False,
) -> go.Figure:
    """Plot AFML chapter 8 out-of-sample permutation importance from ``mda``.

    ``importance`` contains ``feature`` (name or position), ``mean`` (signed
    score decrease) and ``std`` (standard error). NaN and null leave gaps in
    bars or whiskers. For a table computed with relative MDA, pass
    ``relative=True`` to display the supplied dimensionless results as
    percentages. Absolute score decreases stay in the scorer's units.
    """
    if not isinstance(relative, (bool, np.bool_)):
        raise TypeError("relative must be a bool")
    units = "Relative score decrease" if relative else "Mean score decrease (score units)"
    fig = _feature_importance_figure(
        importance, title=title or "Mean decrease accuracy (MDA)", units=units, percent=relative,
    )
    fig.add_vline(x=0.0, line_dash="dash", line_color="#596579")
    return fig


def sfi_plot(
    importance: pl.DataFrame, *, title: str | None = None, baseline: float | None = None,
) -> go.Figure:
    """Plot AFML chapter 8 single-feature out-of-sample scores from ``sfi``.

    ``importance`` contains ``feature`` (name or position), ``mean`` (score)
    and ``std`` (standard error). Both numeric columns use the scorer's units.
    NaN and null leave gaps in bars or whiskers. An optional ``baseline`` is the
    full-model score in the same units, such as its mean across the same folds.
    """
    if baseline is not None and (
        isinstance(baseline, (bool, np.bool_)) or not isinstance(baseline, numbers.Real) or not np.isfinite(baseline)
    ):
        raise ValueError("baseline must be a finite score")
    fig = _feature_importance_figure(
        importance, title=title or "Single-feature importance (SFI)", units="Out-of-sample score (score units)",
    )
    if baseline is not None:
        fig.add_vline(x=baseline, line_dash="dash", line_color="#596579", annotation_text="Full-model score")
    return fig
