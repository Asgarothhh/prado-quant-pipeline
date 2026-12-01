"""Time, activity and information-driven bars from trade rows (AFML ch. 2).

Each constructor takes a non-empty Polars frame with positive finite prices.
Volume, when supplied, is finite and non-negative in units of the traded asset.
``timestamp_col`` takes non-null Polars Date or Datetime values. Bars stably
sort chronological rows and preserve input order within equal timestamps.
Use timezone-aware Datetime, such as UTC, for feeds with repeated local times
across a clock change.

Each result contains a bar label followed by :data:`OHLCV_COLUMNS`: open,
high, low, close, summed volume, summed ``price * volume`` as ``dollar_value``
in quote units, and the number of input rows as ``ticks``. For event bars the
label is the closing row's timestamp, or its zero-based ``position`` with
``timestamp_col=None``. Without timestamps, input row order defines chronology.
"""

from __future__ import annotations

import math
import numbers
from typing import Literal

import numpy as np
import polars as pl
from numpy.typing import ArrayLike, NDArray

from .jit import jit


__all__ = [
    "OHLCV_COLUMNS",
    "time_bars",
    "tick_bars",
    "volume_bars",
    "dollar_bars",
    "imbalance_bars",
    "run_bars",
]

OHLCV_COLUMNS: tuple[str, ...] = (
    "open",
    "high",
    "low",
    "close",
    "volume",
    "dollar_value",
    "ticks",
)

Kind = Literal["tick", "volume", "dollar"]
_KINDS: tuple[str, ...] = ("tick", "volume", "dollar")


@jit
def _cum_boundaries(x: NDArray[np.float64], threshold: float) -> NDArray[np.int64]:
    n = x.shape[0]
    ends = np.empty(n, dtype=np.int64)
    k = 0
    acc = 0.0
    for t in range(n):
        acc += x[t]
        if acc >= threshold:
            ends[k] = t
            k += 1
            acc = 0.0
    return ends[:k]


@jit
def _tick_rule(p: NDArray[np.float64], b0: float) -> NDArray[np.float64]:
    n = p.shape[0]
    b = np.empty(n, dtype=np.float64)
    b[0] = b0
    for t in range(1, n):
        dp = p[t] - p[t - 1]
        if dp > 0.0:
            b[t] = 1.0
        elif dp < 0.0:
            b[t] = -1.0
        else:
            b[t] = b[t - 1]
    return b


@jit
def _ewma_update_bar_length(e_t: float, length: int, alpha: float) -> float:
    return alpha * float(length) + (1.0 - alpha) * e_t


@jit
def _imbalance_ends(
    s: NDArray[np.float64],
    init_T: int,
    alpha_bars: float,
    alpha_ticks: float,
) -> NDArray[np.int64]:
    n = s.shape[0]
    m = min(init_T, n)
    e_T = float(init_T)
    e_s = 0.0
    for j in range(m):
        e_s += s[j]
    e_s /= float(m)

    ends = np.empty(n, dtype=np.int64)
    k = 0
    start = 0
    theta = 0.0
    threshold = e_T * abs(e_s)

    for t in range(n):
        theta += s[t]
        if abs(theta) >= threshold:
            ends[k] = t
            k += 1
            e_T = _ewma_update_bar_length(e_T, t - start + 1, alpha_bars)
            for j in range(start, t + 1):
                e_s = alpha_ticks * s[j] + (1.0 - alpha_ticks) * e_s
            start = t + 1
            theta = 0.0
            threshold = e_T * abs(e_s)

    return ends[:k]


@jit
def _runs_ends(
    buy: NDArray[np.float64],
    sell: NDArray[np.float64],
    init_T: int,
    alpha_bars: float,
    alpha_ticks: float,
) -> NDArray[np.int64]:
    n = buy.shape[0]
    m = min(init_T, n)
    e_T = float(init_T)
    e_buy = 0.0
    e_sell = 0.0
    for j in range(m):
        e_buy += buy[j]
        e_sell += sell[j]
    e_buy /= float(m)
    e_sell /= float(m)

    ends = np.empty(n, dtype=np.int64)
    k = 0
    start = 0
    run_buy = 0.0
    run_sell = 0.0
    threshold = e_T * max(e_buy, e_sell)

    for t in range(n):
        run_buy += buy[t]
        run_sell += sell[t]
        if max(run_buy, run_sell) >= threshold:
            ends[k] = t
            k += 1
            e_T = _ewma_update_bar_length(e_T, t - start + 1, alpha_bars)
            for j in range(start, t + 1):
                e_buy = alpha_ticks * buy[j] + (1.0 - alpha_ticks) * e_buy
                e_sell = alpha_ticks * sell[j] + (1.0 - alpha_ticks) * e_sell
            start = t + 1
            run_buy = 0.0
            run_sell = 0.0
            threshold = e_T * max(e_buy, e_sell)

    return ends[:k]


@jit
def _ohlcv(
    p: NDArray[np.float64],
    v: NDArray[np.float64],
    ends: NDArray[np.int64],
) -> NDArray[np.float64]:
    m = ends.shape[0]
    out = np.empty((m, 7), dtype=np.float64)
    start = 0

    for k in range(m):
        end = ends[k]
        high = -np.inf
        low = np.inf
        volume = 0.0
        dollar_value = 0.0

        for t in range(start, end + 1):
            if p[t] > high:
                high = p[t]
            if p[t] < low:
                low = p[t]
            volume += v[t]
            dollar_value += p[t] * v[t]

        out[k, 0] = p[start]
        out[k, 1] = high
        out[k, 2] = low
        out[k, 3] = p[end]
        out[k, 4] = volume
        out[k, 5] = dollar_value
        out[k, 6] = float(end - start + 1)
        start = end + 1

    return out


def _validate_timestamp_series(timestamp: pl.Series, name: str) -> None:
    if timestamp.null_count():
        raise ValueError(f"{name} contains null timestamps.")

    base_type = timestamp.dtype.base_type()
    if base_type not in (pl.Date, pl.Datetime):
        raise TypeError(
            f"{name} must have Polars Date or Datetime dtype; got {timestamp.dtype}. "
            "Parse string timestamps before calling."
        )


def _refuse_ambiguous_naive_timestamps(timestamp: pl.Series) -> None:
    dtype = timestamp.dtype
    if dtype.base_type() is not pl.Datetime or dtype.time_zone is not None:
        return

    values = timestamp.cast(pl.Int64).to_numpy()
    _, first, inverse, counts = np.unique(
        values,
        return_index=True,
        return_inverse=True,
        return_counts=True,
    )
    last = np.zeros(first.shape[0], dtype=np.int64)
    np.maximum.at(last, inverse, np.arange(values.shape[0], dtype=np.int64))
    bad = (counts > 1) & (last - first + 1 != counts)

    if np.any(bad):
        first_bad = int(first[np.flatnonzero(bad)[0]])
        label = timestamp[first_bad]
        raise ValueError(
            f"naive (timezone-less) timestamps repeat non-adjacently; found {label!r}. "
            "The labels may represent two instants during a DST fall-back hour. "
            "Localize using the vendor's DST information or convert to UTC first."
        )


def _float64_column(frame: pl.DataFrame, column: str) -> NDArray[np.float64]:
    series = frame.get_column(column)
    if not series.dtype.is_numeric():
        raise TypeError(f"column {column!r} must be numeric; got {series.dtype}.")
    if series.null_count():
        raise ValueError(f"column {column!r} contains null values.")

    values = series.cast(pl.Float64).to_numpy()
    return np.ascontiguousarray(values, dtype=np.float64)


def _as_arrays(
    ticks: pl.DataFrame,
    *,
    timestamp_col: str | None,
    price_col: str,
    volume_col: str | None,
    need_volume: bool,
) -> tuple[pl.Series | None, NDArray[np.float64], NDArray[np.float64]]:
    """Validate a tick DataFrame and return labels, prices, and volumes.

    If ``timestamp_col`` is None, rows stay in their input order and output bars
    are labelled by their closing row positions.
    """
    if not isinstance(ticks, pl.DataFrame):
        raise TypeError("ticks must be a polars.DataFrame.")
    if ticks.height == 0:
        raise ValueError("ticks is empty.")
    if price_col not in ticks.columns:
        raise ValueError(f"price column {price_col!r} is missing.")

    ordered = ticks
    labels: pl.Series | None = None

    if timestamp_col is not None:
        if timestamp_col not in ticks.columns:
            raise ValueError(f"timestamp column {timestamp_col!r} is missing.")
        if timestamp_col in OHLCV_COLUMNS:
            raise ValueError("timestamp_col cannot use an OHLCV output column name.")
        timestamp = ticks.get_column(timestamp_col)
        _validate_timestamp_series(timestamp, timestamp_col)
        _refuse_ambiguous_naive_timestamps(timestamp)
        ordered = ticks.sort(timestamp_col, maintain_order=True)
        labels = ordered.get_column(timestamp_col)

    p = _float64_column(ordered, price_col)
    if not np.all(np.isfinite(p)) or np.any(p <= 0.0):
        raise ValueError("prices must be finite and strictly positive.")

    if volume_col is None or volume_col not in ordered.columns:
        if need_volume:
            raise ValueError(
                "this bar type requires a volume column; pass volume_col or include it in ticks."
            )
        v = np.full(p.shape[0], np.nan, dtype=np.float64)
    else:
        v = _float64_column(ordered, volume_col)
        if not np.all(np.isfinite(v)) or np.any(v < 0.0):
            raise ValueError("volumes must be finite and non-negative.")

    return labels, p, v


def _check_threshold(threshold: float) -> float:
    if isinstance(threshold, (bool, np.bool_)) or not isinstance(threshold, numbers.Real):
        raise ValueError(
            f"threshold must be a positive finite number, got {threshold!r}."
        )
    value = float(threshold)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(
            f"threshold must be a positive finite number, got {threshold!r}."
        )
    return value


def _check_positive_int(value: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 1 or not numeric.is_integer():
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    return int(numeric)


def _check_init_T(init_T: int) -> int:
    return _check_positive_int(init_T, "init_T")


def _alpha(span: float, name: str) -> float:
    if isinstance(span, (bool, np.bool_)) or not isinstance(span, numbers.Real):
        raise ValueError(f"{name} must be finite and >= 1, got {span!r}.")
    value = float(span)
    if not math.isfinite(value) or value < 1.0:
        raise ValueError(f"{name} must be finite and >= 1, got {span!r}.")
    return 2.0 / (value + 1.0)


def _check_b0(b0: float) -> float:
    if isinstance(b0, (bool, np.bool_)) or not isinstance(b0, numbers.Real):
        raise ValueError("b0 must be either -1.0 or 1.0.")
    value = float(b0)
    if value not in (-1.0, 1.0):
        raise ValueError("b0 must be either -1.0 or 1.0.")
    return value


def _magnitude(
    p: NDArray[np.float64],
    v: NDArray[np.float64],
    kind: str,
) -> NDArray[np.float64]:
    if kind == "tick":
        return np.ones(p.shape[0], dtype=np.float64)
    if kind == "volume":
        return v
    return p * v


def _check_dollar_product(
    p: NDArray[np.float64],
    v: NDArray[np.float64],
    kind: str,
) -> None:
    if kind == "dollar":
        with np.errstate(over="ignore", invalid="ignore"):
            dollars = p * v
        if not np.all(np.isfinite(dollars)):
            raise ValueError(
                "price * volume overflows float64 for some tick; "
                "the dollar value is not representable."
            )


def _check_kind(kind: str) -> None:
    if kind not in _KINDS:
        raise ValueError(f"kind must be one of {_KINDS}, got {kind!r}.")


def _check_bar_sums(
    volume: NDArray[np.float64],
    dollar: NDArray[np.float64] | None,
) -> None:
    if np.isinf(volume).any() or (dollar is not None and np.isinf(dollar).any()):
        raise ValueError(
            "a bar's volume or dollar value overflows float64; "
            "the sum is not representable."
        )


def _bars_frame(
    labels: pl.Series | None,
    p: NDArray[np.float64],
    v: NDArray[np.float64],
    ends: NDArray[np.int64],
    *,
    label_name: str,
    check_dollar: bool = True,
) -> pl.DataFrame:
    ohlcv = _ohlcv(p, v, ends)
    _check_bar_sums(
        ohlcv[:, 4],
        ohlcv[:, 5] if check_dollar else None,
    )

    bars = pl.DataFrame(
        {name: ohlcv[:, i] for i, name in enumerate(OHLCV_COLUMNS)}
    ).with_columns(pl.col("ticks").cast(pl.Int64))

    if labels is None:
        close_labels = pl.Series(
            "position",
            ends.astype(np.int64, copy=False),
            dtype=pl.Int64,
        )
    else:
        close_labels = labels.gather(ends).rename(label_name)

    return pl.DataFrame([close_labels]).hstack(bars)


def time_bars(
    ticks: pl.DataFrame,
    freq: str = "1m",
    *,
    timestamp_col: str = "timestamp",
    price_col: str = "price",
    volume_col: str | None = "volume",
) -> pl.DataFrame:
    """Aggregate trades into populated intervals of Polars duration ``freq``.

    Windows are aligned to the calendar grid, exclude their left boundary and
    include their right boundary. The result uses the right boundary as the
    label and ends at the last complete boundary within the observed data.
    Empty windows are omitted. Missing volume produces NaN for ``volume`` and
    ``dollar_value``. See the module contract for columns and ordering.
    """
    if not isinstance(freq, str) or not freq:
        raise ValueError("freq must be a non-empty Polars duration string.")

    labels, p, v = _as_arrays(
        ticks,
        timestamp_col=timestamp_col,
        price_col=price_col,
        volume_col=volume_col,
        need_volume=False,
    )
    if labels is None:
        raise ValueError("time_bars requires a timestamp column.")

    with np.errstate(over="ignore", invalid="ignore"):
        dollar = p * v

    work = pl.DataFrame(
        [
            labels.rename("__q_timestamp"),
            pl.Series("__q_price", p, dtype=pl.Float64),
            pl.Series("__q_volume", v, dtype=pl.Float64),
            pl.Series("__q_dollar", dollar, dtype=pl.Float64),
        ]
    )

    out = (
        work.group_by_dynamic(
            "__q_timestamp",
            every=freq,
            period=freq,
            closed="right",
            label="right",
            start_by="window",
            include_boundaries=True,
        )
        .agg(
            pl.col("__q_price").first().alias("open"),
            pl.col("__q_price").max().alias("high"),
            pl.col("__q_price").min().alias("low"),
            pl.col("__q_price").last().alias("close"),
            pl.col("__q_volume").sum().alias("volume"),
            pl.col("__q_dollar").sum().alias("dollar_value"),
            pl.len().cast(pl.Int64).alias("ticks"),
        )
    )

    last_timestamp = int(labels.cast(pl.Int64).to_numpy()[-1])
    out = (
        out.filter(
            pl.col("_upper_boundary").cast(pl.Int64) <= last_timestamp
        )
        .drop("_lower_boundary", "_upper_boundary")
        .rename({"__q_timestamp": timestamp_col})
    )

    _check_bar_sums(
        out.get_column("volume").to_numpy(),
        out.get_column("dollar_value").to_numpy(),
    )
    return out


def tick_bars(
    ticks: pl.DataFrame,
    threshold: int,
    *,
    timestamp_col: str | None = "timestamp",
    price_col: str = "price",
    volume_col: str | None = "volume",
) -> pl.DataFrame:
    """Close each bar after ``threshold`` trade rows, a positive integer count.

    The incomplete tail is omitted. Each input row counts as one tick, including
    an aggregated trade row if the feed supplies those. Missing volume produces
    NaN for ``volume`` and ``dollar_value``. See the module contract for the
    remaining columns and timestamp or position labels.
    """
    thr = _check_positive_int(threshold, "threshold")
    labels, p, v = _as_arrays(
        ticks,
        timestamp_col=timestamp_col,
        price_col=price_col,
        volume_col=volume_col,
        need_volume=False,
    )
    ends = _cum_boundaries(np.ones(p.shape[0], dtype=np.float64), float(thr))
    return _bars_frame(
        labels,
        p,
        v,
        ends,
        label_name=timestamp_col or "position",
    )


def volume_bars(
    ticks: pl.DataFrame,
    threshold: float,
    *,
    timestamp_col: str | None = "timestamp",
    price_col: str = "price",
    volume_col: str = "volume",
) -> pl.DataFrame:
    """Close a bar when running volume reaches the positive finite ``threshold``.

    ``volume_col`` is required and the threshold uses its asset units. A trade
    that crosses the threshold belongs entirely to that bar. The next trade
    starts a fresh accumulator and an incomplete tail is omitted. The returned
    frame follows the module's OHLCV and label contract.
    """
    thr = _check_threshold(threshold)
    labels, p, v = _as_arrays(
        ticks,
        timestamp_col=timestamp_col,
        price_col=price_col,
        volume_col=volume_col,
        need_volume=True,
    )
    ends = _cum_boundaries(v, thr)
    return _bars_frame(
        labels,
        p,
        v,
        ends,
        label_name=timestamp_col or "position",
        check_dollar=False,
    )


def dollar_bars(
    ticks: pl.DataFrame,
    threshold: float,
    *,
    timestamp_col: str | None = "timestamp",
    price_col: str = "price",
    volume_col: str = "volume",
) -> pl.DataFrame:
    """Close a bar when cumulative ``price * volume`` reaches ``threshold``.

    The required numeric price and volume columns determine turnover, so the
    positive finite threshold uses the price's quote currency, such as USDT.
    The crossing trade stays whole, the next trade starts a fresh accumulator
    and an incomplete tail is omitted. The result follows the module's OHLCV
    and label contract.
    """
    thr = _check_threshold(threshold)
    labels, p, v = _as_arrays(
        ticks,
        timestamp_col=timestamp_col,
        price_col=price_col,
        volume_col=volume_col,
        need_volume=True,
    )
    _check_dollar_product(p, v, "dollar")
    ends = _cum_boundaries(p * v, thr)
    return _bars_frame(
        labels,
        p,
        v,
        ends,
        label_name=timestamp_col or "position",
    )


def imbalance_bars(
    ticks: pl.DataFrame,
    kind: Kind = "tick",
    *,
    init_T: int = 100,
    span_bars: float = 20,
    span_ticks: float = 1000,
    b0: float = 1.0,
    timestamp_col: str | None = "timestamp",
    price_col: str = "price",
    volume_col: str | None = "volume",
) -> pl.DataFrame:
    """Close a bar when absolute signed activity reaches its adaptive threshold.

    ``kind`` selects activity per tick: one for ``tick``, trade size for
    ``volume``, or price times size for ``dollar``. Volume and dollar modes
    require ``volume_col``. The tick rule takes direction from the price change
    and carries the last sign through equal prices, starting from ``b0`` (±1).

    ``init_T`` sets the starting expected length. The mean signed activity of
    the first ``min(init_T, len(ticks))`` rows sets the initial expectation.
    These rows also build bars, so treat bars that close within that prefix as
    warm-up in causal work. After each completed bar, ``span_bars`` and
    ``span_ticks`` control EW means of bar length and signed activity per tick.
    The expected length times the absolute expected activity sets the next
    threshold. The incomplete tail is omitted and the result follows the
    module's OHLCV and label contract.
    """
    _check_kind(kind)
    init = _check_init_T(init_T)
    alpha_bars = _alpha(span_bars, "span_bars")
    alpha_ticks = _alpha(span_ticks, "span_ticks")
    seed = _check_b0(b0)

    labels, p, v = _as_arrays(
        ticks,
        timestamp_col=timestamp_col,
        price_col=price_col,
        volume_col=volume_col,
        need_volume=kind != "tick",
    )
    _check_dollar_product(p, v, kind)

    signs = _tick_rule(p, seed)
    signed_size = np.ascontiguousarray(signs * _magnitude(p, v, kind))
    ends = _imbalance_ends(signed_size, init, alpha_bars, alpha_ticks)

    return _bars_frame(
        labels,
        p,
        v,
        ends,
        label_name=timestamp_col or "position",
        check_dollar=kind != "volume",
    )


def run_bars(
    ticks: pl.DataFrame,
    kind: Kind = "tick",
    *,
    init_T: int = 100,
    span_bars: float = 20,
    span_ticks: float = 1000,
    b0: float = 1.0,
    timestamp_col: str | None = "timestamp",
    price_col: str = "price",
    volume_col: str | None = "volume",
) -> pl.DataFrame:
    """Close a bar when one direction's accumulated activity reaches a threshold.

    Unlike net imbalance, buy and sell magnitudes accumulate separately. The
    threshold is the expected bar length times the larger expected magnitude
    per tick. The two expectations include zeros from ticks of the opposite
    direction. ``kind``, ``init_T``, EW spans and ``b0`` follow
    :func:`imbalance_bars`, including its prefix initialization. The incomplete
    tail is omitted and the result follows the module's OHLCV and label contract.
    """
    _check_kind(kind)
    init = _check_init_T(init_T)
    alpha_bars = _alpha(span_bars, "span_bars")
    alpha_ticks = _alpha(span_ticks, "span_ticks")
    seed = _check_b0(b0)

    labels, p, v = _as_arrays(
        ticks,
        timestamp_col=timestamp_col,
        price_col=price_col,
        volume_col=volume_col,
        need_volume=kind != "tick",
    )
    _check_dollar_product(p, v, kind)

    signs = _tick_rule(p, seed)
    magnitude = _magnitude(p, v, kind)
    buy = np.ascontiguousarray(np.where(signs > 0.0, magnitude, 0.0))
    sell = np.ascontiguousarray(np.where(signs < 0.0, magnitude, 0.0))
    ends = _runs_ends(buy, sell, init, alpha_bars, alpha_ticks)

    return _bars_frame(
        labels,
        p,
        v,
        ends,
        label_name=timestamp_col or "position",
        check_dollar=kind != "volume",
    )
