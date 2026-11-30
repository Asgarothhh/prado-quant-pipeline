"""Sample weights and sequential bootstrap for overlapping labels (AFML Chapter 4).

Polars-native implementation. Timestamps are explicit columns rather than
Pandas indexes. Numerical kernels remain Numba-compiled and operate on NumPy
arrays.

Input conventions
-----------------
* ``index``: a Polars Datetime Series or a sequence of timestamps.
* ``t1``: a Polars DataFrame with ``timestamp`` (label start) and ``t1``
  (label end) columns. A null ``t1`` means the label lasts to the final bar.
* ``close``: a Polars DataFrame with ``timestamp`` and ``close`` columns.
* Indicator matrices contain a ``timestamp`` column followed by ``label_0``,
  ``label_1``, ... in the original row order of ``t1``.

Labels are identified by row position in ``t1``. Returned time-indexed data
are Polars DataFrames with an explicit ``timestamp`` column.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import polars as pl

from numba import prange

from src.jit import jit

__all__ = [
    "num_co_events",
    "average_uniqueness",
    "sample_average_uniqueness",
    "indicator_matrix",
    "sequential_bootstrap",
    "sample_weight_by_return",
    "time_decay",
]

TIMESTAMP_COL = "timestamp"
T1_COL = "t1"
CLOSE_COL = "close"


def _as_time_series(values, name: str = TIMESTAMP_COL) -> pl.Series:
    if isinstance(values, pl.DataFrame):
        if name not in values.columns:
            raise ValueError(f"DataFrame must contain a '{name}' column.")
        series = values.get_column(name)
    elif isinstance(values, pl.Series):
        series = values.rename(name)
    else:
        try:
            series = pl.Series(name, values, strict=False)
        except Exception as exc:
            raise TypeError(f"{name} must be a Polars Datetime Series or timestamp sequence.") from exc

    if series.dtype == pl.Date:
        series = series.cast(pl.Datetime("ns"))
    elif series.dtype.base_type() is not pl.Datetime:
        raise TypeError(f"{name} must have Polars Date or Datetime dtype, got {series.dtype}.")
    if series.null_count():
        raise ValueError(f"{name} contains null timestamps.")
    return series


def _time_ns(series: pl.Series) -> np.ndarray:
    """Convert Datetime values to comparable UTC-epoch nanoseconds."""
    tz = series.dtype.time_zone
    normalized = series.cast(pl.Datetime(time_unit="ns", time_zone=tz))
    return normalized.cast(pl.Int64).to_numpy().astype(np.int64, copy=False)


def _check_timezone_compatibility(left: pl.Series, right: pl.Series, left_name: str, right_name: str) -> None:
    left_tz = left.dtype.time_zone
    right_tz = right.dtype.time_zone
    if (left_tz is None) != (right_tz is None):
        raise ValueError(
            f"{left_name} timezone ({left_tz}) and {right_name} timezone ({right_tz}) "
            "must both be timezone-aware or both timezone-naive."
        )


def _grid(index: pl.Series | pl.DataFrame | Sequence) -> pl.Series:
    grid = _as_time_series(index, TIMESTAMP_COL)
    values = _time_ns(grid)
    if values.size > 1 and np.any(np.diff(values) <= 0):
        raise ValueError("index must be strictly increasing bar times.")
    return grid


def _t1_frame(t1: pl.DataFrame) -> pl.DataFrame:
    if not isinstance(t1, pl.DataFrame):
        raise TypeError("t1 must be a Polars DataFrame with 'timestamp' and 't1' columns.")
    missing = {TIMESTAMP_COL, T1_COL}.difference(t1.columns)
    if missing:
        raise ValueError(f"t1 is missing required columns: {sorted(missing)}.")
    starts = _as_time_series(t1.get_column(TIMESTAMP_COL), TIMESTAMP_COL)
    ends = t1.get_column(T1_COL)
    if ends.dtype == pl.Null:
        ends = ends.cast(starts.dtype)
    elif ends.dtype == pl.Date:
        ends = ends.cast(pl.Datetime("ns"))
    elif ends.dtype.base_type() is not pl.Datetime:
        raise TypeError(f"t1 column must have Polars Date or Datetime dtype, got {ends.dtype}.")
    _check_timezone_compatibility(starts, ends, "t1.timestamp", "t1.t1")
    return pl.DataFrame({TIMESTAMP_COL: starts, T1_COL: ends})


def _require_ends_after_starts(t1: pl.DataFrame) -> None:
    starts = _time_ns(t1.get_column(TIMESTAMP_COL))
    ends_s = t1.get_column(T1_COL)
    valid = ends_s.is_not_null().to_numpy()
    if not valid.any():
        return
    end_ns = np.zeros(len(ends_s), dtype=np.int64)
    end_ns[valid] = _time_ns(ends_s.filter(pl.Series("valid", valid)))
    bad = valid & (end_ns < starts)
    if bad.any():
        labels = t1.get_column(TIMESTAMP_COL).gather(np.flatnonzero(bad)[:3]).to_list()
        raise ValueError(
            f"t1 has {int(bad.sum())} entries whose end is before its start; "
            f"first start times: {', '.join(map(str, labels))}. "
            "Check that t1 holds the end time and timestamp holds the start time."
        )


def _spans(grid: pl.Series, t1: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Map label spans to inclusive bar positions ``[start, end]``."""
    n = len(grid)
    _check_timezone_compatibility(grid, t1.get_column(TIMESTAMP_COL), "index", "t1.timestamp")
    _check_timezone_compatibility(grid, t1.get_column(T1_COL), "index", "t1.t1")
    _require_ends_after_starts(t1)

    grid_ns = _time_ns(grid)
    start_ns = _time_ns(t1.get_column(TIMESTAMP_COL))
    starts = np.searchsorted(grid_ns, start_ns, side="left").astype(np.int64)

    ends_series = t1.get_column(T1_COL)
    valid = ends_series.is_not_null().to_numpy()
    ends = np.full(len(t1), n - 1, dtype=np.int64)
    if valid.any():
        end_ns = _time_ns(ends_series.filter(pl.Series("valid", valid)))
        ends[valid] = np.searchsorted(grid_ns, end_ns, side="right") - 1
    return starts, ends


def _numeric_vector(values, name: str) -> np.ndarray:
    if isinstance(values, pl.DataFrame):
        if name in values.columns:
            values = values.get_column(name)
        elif values.width == 1:
            values = values.to_series()
        else:
            raise ValueError(f"{name} must be a Series or a one-column DataFrame.")
    if isinstance(values, pl.Series):
        if values.null_count():
            raise ValueError(f"{name} contains null values.")
        arr = values.cast(pl.Float64, strict=True).to_numpy()
    else:
        arr = np.asarray(values, dtype=np.float64)
    return np.asarray(arr, dtype=np.float64).reshape(-1)


def _indicator_values(index_matrix: pl.DataFrame | np.ndarray) -> np.ndarray:
    if isinstance(index_matrix, pl.DataFrame):
        cols = [c for c in index_matrix.columns if c != TIMESTAMP_COL]
        if not cols:
            return np.empty((index_matrix.height, 0), dtype=np.float64)
        if any(not index_matrix.schema[c].is_numeric() for c in cols):
            raise TypeError("indicator matrix columns must be numeric.")
        m = index_matrix.select(cols).to_numpy(order="c")
    else:
        m = np.asarray(index_matrix, dtype=np.float64)
    return np.asarray(m, dtype=np.float64)


def _close_frame(close: pl.DataFrame) -> tuple[pl.Series, np.ndarray, np.ndarray]:
    if not isinstance(close, pl.DataFrame):
        raise TypeError("close must be a Polars DataFrame with 'timestamp' and 'close' columns.")
    missing = {TIMESTAMP_COL, CLOSE_COL}.difference(close.columns)
    if missing:
        raise ValueError(f"close is missing required columns: {sorted(missing)}.")
    ts = _as_time_series(close.get_column(TIMESTAMP_COL), TIMESTAMP_COL)
    px_s = close.get_column(CLOSE_COL)
    if px_s.null_count():
        raise ValueError("close contains null prices.")
    px = px_s.cast(pl.Float64, strict=True).to_numpy()
    if not np.all(np.isfinite(px)) or np.any(px <= 0.0):
        raise ValueError("close must contain only finite, strictly positive prices.")
    ts_ns = _time_ns(ts)
    order = np.argsort(ts_ns, kind="stable")
    ts_ns = ts_ns[order]
    px = np.asarray(px[order], dtype=np.float64)
    if ts_ns.size > 1 and np.any(np.diff(ts_ns) == 0):
        raise ValueError("close timestamps must be unique.")
    return ts, ts_ns, px


@jit
def _concurrency_sweep(n_bars: int, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """``c[t] = #{i : starts[i] <= t <= ends[i]}`` via a difference array."""
    diff = np.zeros(n_bars + 1, dtype=np.int64)
    for k in range(starts.shape[0]):
        s = starts[k]
        e = ends[k]
        if e >= s and s >= 0:
            diff[s] += 1
            diff[e + 1] -= 1
    out = np.empty(n_bars, dtype=np.int64)
    run = 0
    for t in range(n_bars):
        run += diff[t]
        out[t] = run
    return out


@jit
def _span_sums(v: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Sum of ``v`` over each label's inclusive span (0 for empty spans)."""
    out = np.zeros(starts.shape[0], dtype=np.float64)
    for k in range(starts.shape[0]):
        acc = 0.0
        for t in range(starts[k], ends[k] + 1):
            acc += v[t]
        out[k] = acc
    return out


@jit
def _indicator(n_bars: int, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Dense ``(n_bars, n_labels)`` 0/1 matrix ``1_{t,i}``."""
    m = np.zeros((n_bars, starts.shape[0]), dtype=np.float64)
    for k in range(starts.shape[0]):
        for t in range(starts[k], ends[k] + 1):
            m[t, k] = 1.0
    return m


@jit
def _seq_bootstrap_kernel(
    n_bars: int,
    ptr: np.ndarray,
    rows: np.ndarray,
    colsum: np.ndarray,
    uniforms: np.ndarray,
) -> np.ndarray:
    """Sequential-bootstrap draws, using a CSC-style sparse indicator matrix.

    Label ``j`` covers bars ``rows[ptr[j]:ptr[j+1]]`` (ascending). For each draw
    the candidate weight is the average uniqueness of ``j`` given the labels
    already drawn (``c[t]`` counts of earlier draws):
    ``avg[j] = (sum_t 1 / (1 + c[t])) / colsum[j]``. The draw is the first ``j``
    whose cumulative weight exceeds ``uniforms[k] * total``.

    This full-recompute kernel is the reference for :func:`_seq_bootstrap_kernel_incremental`,
    which returns the same draws. :mod:`quantowl.monte_carlo` calls this one directly.
    """
    n_ev = ptr.shape[0] - 1
    n_draw = uniforms.shape[0]
    c = np.zeros(n_bars, dtype=np.float64)
    avg = np.zeros(n_ev, dtype=np.float64)
    draws = np.empty(n_draw, dtype=np.int64)
    for k in range(n_draw):
        total = 0.0
        for j in range(n_ev):
            acc = 0.0
            if colsum[j] > 0.0:
                for q in range(ptr[j], ptr[j + 1]):
                    acc += 1.0 / (1.0 + c[rows[q]])
                acc = acc / colsum[j]
            avg[j] = acc
            total += acc
        target = uniforms[k] * total
        acc = 0.0
        pick = -1
        last_pos = -1
        for j in range(n_ev):
            if avg[j] > 0.0:
                last_pos = j
                acc += avg[j]
                if acc > target:
                    pick = j
                    break
        if pick < 0:
            pick = last_pos
        draws[k] = pick
        for q in range(ptr[pick], ptr[pick + 1]):
            c[rows[q]] += 1.0
    return draws


# A draw recomputes every weight when the drawn label's touch count reaches nnz / DIVISOR.
_FULL_RECOMPUTE_DIVISOR = 8


@jit
def _seq_bootstrap_kernel_incremental(
    n_bars: int,
    ptr: np.ndarray,
    rows: np.ndarray,
    colsum: np.ndarray,
    uniforms: np.ndarray,
) -> np.ndarray:
    """Same draws as :func:`_seq_bootstrap_kernel`, recomputing only the weights a draw changes.

    A draw raises the concurrency ``c[t]`` only on the bars of the drawn label. The weight of
    a label depends only on the ``c`` values of its own bars, so only labels sharing a bar with
    the drawn label change. Each draw lists the labels whose weight is stale, and one loop
    recomputes them with the same arithmetic, in the same order, as the full kernel. The total
    and the inverse-CDF scan still run over all labels in index order, because their
    floating-point sums depend on that order.

    When the drawn label touches many (bar, label) entries, marking the stale labels costs about
    as much as recomputing every weight, so the draw lists every label instead. The loop that
    recomputes weights is the same in both cases, so the choice does not change the draws.
    """
    n_ev = ptr.shape[0] - 1
    n_draw = uniforms.shape[0]
    nnz = rows.shape[0]
    # Bar-major index: the labels covering bar t are ev[row_ptr[t]:row_ptr[t + 1]].
    row_ptr = np.zeros(n_bars + 1, dtype=np.int64)
    for q in range(nnz):
        row_ptr[rows[q] + 1] += 1
    for t in range(n_bars):
        row_ptr[t + 1] += row_ptr[t]
    fill = row_ptr[:n_bars].copy()
    ev = np.empty(nnz, dtype=np.int64)
    for j in range(n_ev):
        for q in range(ptr[j], ptr[j + 1]):
            t = rows[q]
            ev[fill[t]] = j
            fill[t] += 1
    # touch[j]: the (bar, label) entries the marking pass visits when label j is drawn.
    touch = np.zeros(n_ev, dtype=np.int64)
    for j in range(n_ev):
        s = 0
        for q in range(ptr[j], ptr[j + 1]):
            t = rows[q]
            s += row_ptr[t + 1] - row_ptr[t]
        touch[j] = s

    all_labels = np.arange(n_ev)
    marked = np.empty(n_ev, dtype=np.int64)
    # mark[j] == k when label j was listed as stale after draw k, so it is listed once.
    mark = np.full(n_ev, -1, dtype=np.int64)
    stale = all_labels
    n_stale = n_ev
    c = np.zeros(n_bars, dtype=np.float64)
    avg = np.zeros(n_ev, dtype=np.float64)
    draws = np.empty(n_draw, dtype=np.int64)
    for k in range(n_draw):
        for i in range(n_stale):
            j = stale[i]
            acc = 0.0
            if colsum[j] > 0.0:
                for q in range(ptr[j], ptr[j + 1]):
                    acc += 1.0 / (1.0 + c[rows[q]])
                acc = acc / colsum[j]
            avg[j] = acc
        total = 0.0
        for j in range(n_ev):
            total += avg[j]
        target = uniforms[k] * total
        acc = 0.0
        pick = -1
        last_pos = -1
        for j in range(n_ev):
            if avg[j] > 0.0:
                last_pos = j
                acc += avg[j]
                if acc > target:
                    pick = j
                    break
        if pick < 0:
            pick = last_pos
        draws[k] = pick
        for q in range(ptr[pick], ptr[pick + 1]):
            c[rows[q]] += 1.0
        if touch[pick] * _FULL_RECOMPUTE_DIVISOR >= nnz:
            stale = all_labels
            n_stale = n_ev
        else:
            n_stale = 0
            for q in range(ptr[pick], ptr[pick + 1]):
                t = rows[q]
                for r in range(row_ptr[t], row_ptr[t + 1]):
                    j = ev[r]
                    if mark[j] != k:
                        mark[j] = k
                        marked[n_stale] = j
                        n_stale += 1
            stale = marked
    return draws


def num_co_events(index: pl.Series | pl.DataFrame | Sequence, t1: pl.DataFrame) -> pl.DataFrame:
    """Count active labels at every bar; return ``timestamp`` and ``c_t``."""
    grid = _grid(index)
    t1 = _t1_frame(t1)
    starts, ends = _spans(grid, t1)
    if ends.size and int(ends.max()) >= len(grid):
        raise ValueError(f"t1 has a span end at bar {int(ends.max())}, but index has only {len(grid)} bars.")
    c = _concurrency_sweep(len(grid), starts, ends)
    return pl.DataFrame({TIMESTAMP_COL: grid, "c_t": pl.Series("c_t", c)})


def _refuse_bad_concurrency_in_spans(
    grid: pl.Series, t1: pl.DataFrame, c: np.ndarray, starts: np.ndarray, ends: np.ndarray
) -> None:
    bad_bars = np.flatnonzero(~(c > 0))
    if bad_bars.size == 0:
        return
    nxt = np.searchsorted(bad_bars, starts, side="left")
    first_bad = bad_bars[np.minimum(nxt, bad_bars.size - 1)]
    hit = (nxt < bad_bars.size) & (starts <= ends) & (first_bad <= ends)
    if hit.any():
        k = int(np.flatnonzero(hit)[0])
        bar = int(first_bad[k])
        label = t1.get_column(TIMESTAMP_COL)[k]
        raise ValueError(
            f"label {label!r} spans bar {grid[bar]!r}, where concurrency c_t is {float(c[bar])!r}; "
            "uniqueness is undefined there. c_t must be positive on every bar inside a label's span."
        )


def average_uniqueness(
    index: pl.Series | pl.DataFrame | Sequence,
    t1: pl.DataFrame,
    c_t: pl.Series | pl.DataFrame | np.ndarray,
) -> pl.DataFrame:
    """Return mean ``1 / c_t`` over each label's inclusive lifespan."""
    grid = _grid(index)
    t1 = _t1_frame(t1)
    starts, ends = _spans(grid, t1)
    c = _numeric_vector(c_t, "c_t")
    if c.shape[0] != len(grid):
        raise ValueError("c_t must have one entry per bar in index.")
    _refuse_bad_concurrency_in_spans(grid, t1, c, starts, ends)
    u = np.zeros_like(c)
    np.divide(1.0, c, out=u, where=c > 0)
    sums = _span_sums(u, starts, ends)
    lengths = (ends - starts + 1).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        avg = np.where(lengths > 0, sums / np.maximum(lengths, 1.0), np.nan)
    return pl.DataFrame({TIMESTAMP_COL: t1.get_column(TIMESTAMP_COL), "avg_u": avg})


def sample_average_uniqueness(
    index_matrix: pl.DataFrame | np.ndarray,
    draws: Sequence[int] | np.ndarray | None = None,
) -> float:
    """Mean uniqueness of a bootstrap sample; repeated draws count repeatedly."""
    m = _indicator_values(index_matrix)
    if m.ndim != 2:
        raise ValueError("index_matrix must be two-dimensional.")
    if np.isnan(m).any():
        raise ValueError("index_matrix contains NaN; NaN would count as an active bar.")
    n_bars, n_ev = m.shape
    if draws is None:
        pos = np.arange(n_ev, dtype=np.int64)
    else:
        pos = np.asarray(draws)
        if pos.ndim != 1:
            raise ValueError("draws must be one-dimensional.")
    if pos.size == 0:
        raise ValueError("draws must not be empty.")
    if draws is not None and not np.issubdtype(pos.dtype, np.integer):
        raise ValueError("draws must contain integer column positions.")
    if pos.min() < 0 or pos.max() >= n_ev:
        raise ValueError("draws contains a position outside the columns of index_matrix.")
    sub = (m[:, pos] != 0.0).astype(np.float64)
    span_len = sub.sum(axis=0)
    if np.any(span_len == 0.0):
        raise ValueError("a drawn label covers no bar.")
    c = sub.sum(axis=1)
    inv = np.zeros(n_bars, dtype=np.float64)
    np.divide(1.0, c, out=inv, where=c > 0)
    u = (inv @ sub) / span_len
    return float(np.mean(u))


def indicator_matrix(index: pl.Series | pl.DataFrame | Sequence, t1: pl.DataFrame) -> pl.DataFrame:
    """Return dense bar-by-label indicators with ``timestamp`` plus ``label_i`` columns.

    ``label_i`` corresponds to row ``i`` in ``t1``. This positional convention
    replaces Pandas column labels, which Polars does not support as an index.
    """
    grid = _grid(index)
    t1 = _t1_frame(t1)
    starts, ends = _spans(grid, t1)
    m = _indicator(len(grid), starts, ends)
    data = {TIMESTAMP_COL: grid}
    for j in range(m.shape[1]):
        data[f"label_{j}"] = m[:, j]
    return pl.DataFrame(data)


def sequential_bootstrap(
    index_matrix: pl.DataFrame | np.ndarray,
    n_samples: int | None = None,
    seed: int | None = None,
) -> np.ndarray:
    """Draw label column positions by sequential bootstrap."""
    m = _indicator_values(index_matrix)
    if m.ndim != 2:
        raise ValueError("index_matrix must be two-dimensional.")
    if np.isnan(m).any():
        raise ValueError("index_matrix contains NaN; NaN would count as an active bar.")
    n_bars, n_ev = m.shape
    if n_ev == 0:
        raise ValueError("index_matrix has no labels.")
    binary = m != 0.0
    if not binary.any():
        raise ValueError("index_matrix has no active entries.")
    n_draw = n_ev if n_samples is None else int(n_samples)
    if n_draw < 1:
        raise ValueError("n_samples must be >= 1.")
    j_idx, t_idx = np.nonzero(binary.T)
    colsum = np.bincount(j_idx, minlength=n_ev).astype(np.float64)
    ptr = np.zeros(n_ev + 1, dtype=np.int64)
    ptr[1:] = np.cumsum(colsum.astype(np.int64))
    rows = t_idx.astype(np.int64)
    rng = np.random.default_rng(seed)
    uniforms = rng.random(n_draw)
    return _seq_bootstrap_kernel_incremental(n_bars, ptr, rows, colsum, uniforms)


def sample_weight_by_return(
    index: pl.Series | pl.DataFrame | Sequence,
    t1: pl.DataFrame,
    close: pl.DataFrame,
) -> pl.DataFrame:
    """Return absolute return-attribution weights, normalised to sum to label count."""
    grid = _grid(index)
    t1 = _t1_frame(t1)
    close_ts, close_ns, close_px = _close_frame(close)
    _check_timezone_compatibility(grid, close_ts, "index", "close.timestamp")
    grid_ns = _time_ns(grid)
    pos = np.searchsorted(close_ns, grid_ns, side="left")
    covered = pos < len(close_ns)
    exact = np.zeros(len(pos), dtype=bool)
    exact[covered] = close_ns[pos[covered]] == grid_ns[covered]
    if not exact.all():
        raise ValueError("close must cover every bar in index with positive prices.")
    px = close_px[pos]

    r = np.zeros(len(grid), dtype=np.float64)
    if len(grid) > 1:
        r[1:] = np.diff(np.log(px))
    c = num_co_events(grid, t1).get_column("c_t").to_numpy().astype(np.float64)
    v = np.zeros_like(r)
    np.divide(r, c, out=v, where=c > 0)
    starts, ends = _spans(grid, t1)
    w_tilde = np.abs(_span_sums(v, starts, ends))
    total = w_tilde.sum()
    if not total > 0.0:
        raise ValueError("all attributed returns are zero; weights are undefined.")
    weights = w_tilde * (len(w_tilde) / total)
    return pl.DataFrame({TIMESTAMP_COL: t1.get_column(TIMESTAMP_COL), "w": weights})


# ---------------------------------------------------------------------------
# Snippet 4.11 -- time decay
# ---------------------------------------------------------------------------


def _decay_values(values: np.ndarray, c_last: float) -> np.ndarray:
    if np.any(values < 0.0) or not np.all(np.isfinite(values)):
        raise ValueError("weights must be finite and non-negative.")
    cum = np.cumsum(values)
    total = cum[-1] if cum.size else 0.0
    if not total > 0.0:
        raise ValueError("weights must have a positive sum.")
    if c_last >= 0.0:
        slope = (1.0 - c_last) / total
    else:
        slope = 1.0 / ((c_last + 1.0) * total)
    const = 1.0 - slope * total
    return np.maximum(const + slope * cum, 0.0)


def time_decay(
    weights: pl.Series | pl.DataFrame | np.ndarray,
    c_last: float = 1.0,
) -> pl.Series | pl.DataFrame | np.ndarray:
    """Apply piecewise-linear decay in chronological order.

    A Polars DataFrame must contain ``timestamp`` and exactly one value column.
    Its original row order is preserved in the returned frame.
    """
    if not (-1.0 < c_last <= 1.0):
        raise ValueError("c_last must lie in (-1, 1].")

    if isinstance(weights, pl.DataFrame):
        value_cols = [c for c in weights.columns if c != TIMESTAMP_COL]
        if TIMESTAMP_COL not in weights.columns or len(value_cols) != 1:
            raise ValueError("weights DataFrame must contain 'timestamp' and exactly one weight column.")
        ts = _as_time_series(weights.get_column(TIMESTAMP_COL), TIMESTAMP_COL)
        value_col = value_cols[0]
        values = _numeric_vector(weights.get_column(value_col), value_col)
        order = np.argsort(_time_ns(ts), kind="stable")
        sorted_decay = _decay_values(values[order], float(c_last))
        decay = np.empty_like(sorted_decay)
        decay[order] = sorted_decay
        return pl.DataFrame({TIMESTAMP_COL: ts, value_col: decay})

    if isinstance(weights, pl.Series):
        values = _numeric_vector(weights, "weights")
        decay = _decay_values(values, float(c_last))
        return pl.Series(weights.name, decay)

    values = np.asarray(weights, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError(f"weights must be 1-D, got shape {values.shape}.")
    return _decay_values(values, float(c_last))
