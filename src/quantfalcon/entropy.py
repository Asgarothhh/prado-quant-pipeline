"""Entropy estimators and encoding schemes (AFML ch. 18), with Polars support.

Implements:
* plug-in entropy over overlapping words (AFML 18.3, Snippet 18.1);
* the Lempel-Ziv phrase dictionary (AFML 18.4, Snippet 18.2);
* a standard LZ78 dictionary-size normalisation (external to AFML);
* the Kontoyiannis LZ estimator (AFML 18.4, Snippet 18.4);
* binary, quantile and sigma encodings (AFML 18.5.1-18.5.3).

Messages may be strings, NumPy arrays, Python sequences or Polars Series.
Symbols are mapped to dense integer codes, so only symbol equality matters.
Entropies are measured in bits per symbol.

Polars has no implicit row index. Encoding functions therefore return a Polars
Series when given a Polars Series (or a one-column DataFrame); timestamps or
other row identifiers should be kept in a separate column and aligned by the
caller. NumPy inputs continue to produce NumPy outputs.
"""

from __future__ import annotations

import math
import numbers
import warnings
from typing import Any

import numpy as np
import polars as pl
from scipy.special import ndtr

from src.jit import jit

__all__ = [
    "plug_in_entropy",
    "lempel_ziv_parse",
    "lempel_ziv_entropy",
    "kontoyiannis_entropy",
    "encode_binary",
    "encode_quantile",
    "encode_sigma",
]

FloatArray = np.ndarray
_MAX_WORD_CODE = 2**62
_MAX_QUANTILE_BINS = 1_000_000

_NAN_MESSAGE = "message contains NaN or infinite values; remove or encode them first."
_NAT_MESSAGE = "message contains missing values (null or NaT); remove or encode them first."


def _refuse_missing(values: Any) -> None:
    """Reject null, NaN, NaT and infinite symbols before coercion."""
    if isinstance(values, pl.Series):
        if values.null_count():
            raise ValueError(_NAT_MESSAGE)
        values = values.to_list()

    if isinstance(values, np.ndarray):
        if values.dtype.kind in "biuUS":
            return
        if values.dtype.kind in "fc":
            if not np.all(np.isfinite(values)):
                raise ValueError(_NAN_MESSAGE)
            return
        if values.dtype.kind in "mM":
            if np.any(np.isnat(values)):
                raise ValueError(_NAT_MESSAGE)
            return

    for value in np.asarray(values, dtype=object).reshape(-1):
        if value is None:
            raise ValueError(_NAT_MESSAGE)
        if isinstance(value, (float, np.floating)) and not math.isfinite(float(value)):
            raise ValueError(_NAN_MESSAGE)
        if isinstance(value, (np.timedelta64, np.datetime64)) and np.isnat(value):
            raise ValueError(_NAT_MESSAGE)


def _as_codes(message: Any) -> tuple[np.ndarray, int]:
    """Map a 1-D message to contiguous int64 codes in ``0..K-1``."""
    if isinstance(message, str):
        arr = np.asarray(list(message))
    elif isinstance(message, pl.Series):
        _refuse_missing(message)
        arr = np.asarray(message.to_list())
    else:
        _refuse_missing(message)
        arr = np.asarray(message)

    if arr.ndim != 1:
        raise ValueError(f"message must be 1-D, got shape {arr.shape}.")
    if arr.shape[0] == 0:
        raise ValueError("message is empty.")
    try:
        _, inverse = np.unique(arr, return_inverse=True)
    except TypeError as exc:
        raise ValueError("message symbols must be mutually comparable and hashable.") from exc
    codes = np.ascontiguousarray(inverse, dtype=np.int64).reshape(-1)
    return codes, int(codes.max()) + 1


def _positive_integer(value: Any, name: str, *, minimum: int = 1) -> int:
    """Validate an integral real value without accepting bool or truncating."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}.")
    try:
        numeric = float(value)
    except (OverflowError, TypeError, ValueError):
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}.") from None
    if not math.isfinite(numeric) or not numeric.is_integer() or numeric < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}.")
    return int(numeric)


# ---------------------------------------------------------------------------
# Plug-in estimator (AFML 18.3)
# ---------------------------------------------------------------------------


@jit
def _plug_in_kernel(codes: np.ndarray, k: int, w: int) -> float:
    n = codes.shape[0]
    m = n - w + 1
    words = np.empty(m, dtype=np.int64)
    for i in range(m):
        code = 0
        for j in range(w):
            code = code * k + codes[i + j]
        words[i] = code
    words.sort()
    entropy = 0.0
    i = 0
    while i < m:
        j = i
        while j < m and words[j] == words[i]:
            j += 1
        probability = (j - i) / m
        entropy -= probability * np.log2(probability)
        i = j
    return entropy / w


def plug_in_entropy(message: Any, word_length: int = 1) -> float:
    """Plug-in (maximum-likelihood) entropy rate in bits per symbol."""
    codes, alphabet_size = _as_codes(message)
    w = _positive_integer(word_length, "word_length")
    if codes.size < w:
        raise ValueError("message is shorter than word_length.")
    # Compare in log space to avoid constructing an enormous Python integer.
    if alphabet_size > 1 and w * math.log2(alphabet_size) >= 62.0:
        raise ValueError(
            f"{alphabet_size} symbols with word_length={w} overflow the word code; "
            "use a smaller word length or a smaller alphabet."
        )
    return float(_plug_in_kernel(codes, alphabet_size, w))


# ---------------------------------------------------------------------------
# Lempel-Ziv dictionary (AFML 18.4, Snippet 18.2)
# ---------------------------------------------------------------------------


@jit
def _lz_parse_kernel(codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = codes.shape[0]
    starts = np.empty(n + 1, dtype=np.int64)
    lengths = np.empty(n + 1, dtype=np.int64)
    count = 1
    starts[0] = 0
    lengths[0] = 1
    i = 1
    while i < n:
        j = i
        while j < n:
            length = j - i + 1
            in_library = False
            for d in range(count):
                if lengths[d] == length:
                    same = True
                    for t in range(length):
                        if codes[starts[d] + t] != codes[i + t]:
                            same = False
                            break
                    if same:
                        in_library = True
                        break
            if not in_library:
                starts[count] = i
                lengths[count] = length
                count += 1
                break
            j += 1
        i = j + 1
    return starts[:count].copy(), lengths[:count].copy()


def _message_values(message: Any) -> list[Any]:
    if isinstance(message, str):
        return list(message)
    if isinstance(message, pl.Series):
        return message.to_list()
    return np.asarray(message).tolist()


def lempel_ziv_parse(message: Any) -> list[tuple[Any, ...]]:
    """Return the non-redundant LZ dictionary as phrases in input-symbol form."""
    codes, _ = _as_codes(message)
    starts, lengths = _lz_parse_kernel(codes)
    values = _message_values(message)
    return [
        tuple(values[int(start) : int(start) + int(length)])
        for start, length in zip(starts, lengths)
    ]


def lempel_ziv_entropy(message: Any) -> float:
    """LZ78-style dictionary-size estimate, in bits per symbol.

    This normalisation is external to AFML: ``c * log2(c) / n``.
    """
    codes, _ = _as_codes(message)
    starts, _ = _lz_parse_kernel(codes)
    phrase_count = starts.shape[0]
    n = codes.shape[0]
    return float(phrase_count * math.log2(phrase_count) / n) if phrase_count > 1 else 0.0


# ---------------------------------------------------------------------------
# Kontoyiannis / Gao et al. (2008) estimator (AFML 18.4, Snippet 18.4)
# ---------------------------------------------------------------------------


@jit
def _match_length(codes: np.ndarray, i: int, n: int) -> int:
    total = codes.shape[0]
    best = 0
    for length in range(1, n + 1):
        if i + length > total:
            break
        found = False
        for j in range(i - n, i):
            same = True
            for t in range(length):
                if codes[j + t] != codes[i + t]:
                    same = False
                    break
            if same:
                found = True
                break
        if not found:
            break
        best = length
    return best + 1


@jit
def _konto_sum(codes: np.ndarray, first: int, last: int, window: int) -> tuple[float, int]:
    total = 0.0
    count = 0
    for i in range(first, last + 1):
        n = window if window > 0 else i
        length = _match_length(codes, i, n)
        total += np.log2(n + 1.0) / length
        count += 1
    return total, count


def kontoyiannis_entropy(message: Any, window: int | None = None) -> float:
    """Kontoyiannis LZ entropy estimate in bits per symbol."""
    codes, _ = _as_codes(message)
    n_total = codes.shape[0]
    if window is None:
        first, last, win = 1, n_total // 2, 0
    else:
        win = min(_positive_integer(window, "window"), n_total // 2)
        if win < 1:
            raise ValueError("message is too short for the requested window.")
        first, last = win, n_total - win
    if last < first:
        raise ValueError("message is too short for the Kontoyiannis estimator.")
    total, count = _konto_sum(codes, first, last, win)
    return float(total / count)


# ---------------------------------------------------------------------------
# Encoding schemes (AFML 18.5)
# ---------------------------------------------------------------------------


def _returns_array(returns: Any) -> tuple[np.ndarray, str | None]:
    """Convert returns to float64 and remember a Polars Series name if present.

    A Polars DataFrame is accepted only when it has exactly one column. Its
    single column is treated like a Series; Polars has no implicit index to keep.
    """
    name: str | None = None
    if isinstance(returns, pl.DataFrame):
        if returns.width != 1:
            raise ValueError(
                f"returns DataFrame must have exactly one column, got {returns.width}."
            )
        series = returns.to_series()
        name = series.name
        if series.null_count():
            raise ValueError("returns contain null values.")
        raw = series.to_list()
    elif isinstance(returns, pl.Series):
        name = returns.name
        if returns.null_count():
            raise ValueError("returns contain null values.")
        raw = returns.to_list()
    else:
        raw = returns

    try:
        arr = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("returns must contain real numeric values.") from exc
    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr[:, 0]
    if arr.ndim != 1:
        raise ValueError(f"returns must be 1-D, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("returns contain NaN or infinite values.")
    return arr, name


def _maybe_series(values: np.ndarray, name: str | None) -> np.ndarray | pl.Series:
    if name is None:
        return values
    return pl.Series(name=name, values=values, dtype=pl.Int64)


def encode_binary(returns: Any) -> np.ndarray | pl.Series:
    """Encode positive returns as 1, negative returns as 0 and drop zero returns."""
    arr, name = _returns_array(returns)
    keep = arr != 0.0
    codes = (arr[keep] > 0.0).astype(np.int64)
    return _maybe_series(codes, name)


def _warn_split_ties(reference: np.ndarray, n_bins: int) -> None:
    """Warn when equal reference values straddle quantile ranks."""
    n = reference.shape[0]
    values, first, counts = np.unique(
        np.sort(reference), return_index=True, return_counts=True
    )
    last = first + counts - 1
    lo = (first.astype(np.int64) * n_bins) // n
    hi = (last.astype(np.int64) * n_bins) // n
    split = (counts > 1) & (lo != hi)
    if not split.any():
        return
    k = int(np.flatnonzero(split)[np.argmax(counts[split])])
    warnings.warn(
        f"{int(split.sum())} tied value(s) in the reference straddle a bin edge. The largest "
        f"tie is {float(values[k])!r} ({int(counts[k])} of {n} values), which spans bins "
        f"{int(lo[k])} to {int(hi[k])} of {n_bins}. The tie is sent to one code: bins "
        "between are empty, and equal values are not guaranteed the same code across references.",
        UserWarning,
        stacklevel=3,
    )


def encode_quantile(
    returns: Any,
    n_bins: int,
    reference: Any = None,
) -> np.ndarray | pl.Series:
    """Quantile-encode returns using edges estimated from ``reference``."""
    n_bins = _positive_integer(n_bins, "n_bins", minimum=2)
    if n_bins > _MAX_QUANTILE_BINS:
        raise ValueError(f"n_bins must be <= {_MAX_QUANTILE_BINS}, got {n_bins}.")

    arr, name = _returns_array(returns)
    if reference is None:
        ref = arr
    else:
        ref, _ = _returns_array(reference)
    if ref.shape[0] == 0:
        raise ValueError("reference is empty.")

    edges = np.quantile(ref, np.arange(1, n_bins) / n_bins)
    _warn_split_ties(ref, n_bins)
    codes = np.searchsorted(edges, arr, side="right").astype(np.int64)
    return _maybe_series(codes, name)


def encode_sigma(returns: Any, sigma: float) -> np.ndarray | pl.Series:
    """Encode returns into fixed-width bins of size ``sigma``."""
    if isinstance(sigma, (bool, np.bool_)) or not isinstance(sigma, numbers.Real):
        raise ValueError("sigma must be > 0 and finite.")
    sigma = float(sigma)
    if not (math.isfinite(sigma) and sigma > 0.0):
        raise ValueError("sigma must be > 0 and finite.")

    arr, name = _returns_array(returns)
    if arr.size == 0:
        raise ValueError("returns is empty")
    lo = float(arr.min())
    span = (float(arr.max()) - lo) / sigma
    if not math.isfinite(span) or span >= 2.0**53:
        raise ValueError(
            f"encode_sigma: (max - min) / sigma = {span!r} is too large; the code alphabet "
            "exceeds the exact range (2**53). Use a larger sigma."
        )

    tol = 1e-9
    n_codes = math.floor(span + tol) + 1
    codes = np.floor((arr - lo) / sigma + tol).astype(np.int64)
    codes = np.clip(codes, 0, n_codes - 1)
    return _maybe_series(codes, name)
