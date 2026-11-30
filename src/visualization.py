"""Plotly figures for quantowl results (optional extra: ``pip install 'quantowl[plot]'``).

Each function takes a result that quantowl has already computed and returns a
:class:`plotly.graph_objects.Figure`. The functions only bin, group and draw the
numbers they receive. They compute no statistics: a value such as the PBO or the
deflated Sharpe ratio is read from the result object and shown as is.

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
import numpy as np
import polars as pl
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import plotly.graph_objects as go

    from src.pbo import PBOResult
    from src.stats import DeflatedSharpeResult


__all__ = ["html_table", "format_value", "pbo_distribution", "deflated_sharpe_comparison", "monte_carlo_histogram"]
_INSTALL_HINT = "plotly is required for quantowl.plot. Install it with: pip install 'quantowl[plot]'"

_FLOAT_FORMAT = "%.6g"

_WRAPPER_STYLE = "font-family:sans-serif;font-size:13px;margin:4px 0;"
_TITLE_STYLE = "font-weight:bold;margin-bottom:4px;"
_TABLE_STYLE = "border-collapse:collapse;"
_LABEL_STYLE = "text-align:left;font-weight:normal;padding:2px 16px 2px 0;"
_VALUE_STYLE = "text-align:right;font-family:monospace;padding:2px 0;"


def format_value(value: object) -> str:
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
        Output of :func:`quantowl.monte_carlo.bootstrap_uniqueness_mc`, one row per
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
