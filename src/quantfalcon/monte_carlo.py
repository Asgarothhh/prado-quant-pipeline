"""Seeded Monte Carlo trial runner with Polars results.

Each trial receives its own NumPy Generator derived from ``(seed, trial_id)``.
Results are returned as a Polars DataFrame with explicit ``trial_id`` and
``seed`` columns; unlike pandas, Polars has no DataFrame index or ``attrs``.

The bootstrap-uniqueness experiment follows AFML section 4.5.4 and Snippets
4.7-4.9. Its random stream is seeded and independent of worker count.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from typing import Any, Callable

import numpy as np

from src.jit import jit
from src.weights import _concurrency_sweep, _seq_bootstrap_kernel, _span_sums

__all__ = ["run_trials", "random_t1", "bootstrap_uniqueness_trial", "bootstrap_uniqueness_mc"]

TrialFunction = Callable[..., Mapping[str, float]]
_RESERVED_COLUMNS = {"trial_id", "seed"}


def _require_polars():
    """Import Polars only when a Polars result is requested."""
    try:
        import polars as pl
    except ImportError as exc:
        raise ImportError(
            "Polars is required by quantowl.monte_carlo_polars; install it with `pip install polars`."
        ) from exc
    return pl


def _is_int(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _check_positive_int(name: str, value: Any) -> None:
    if not _is_int(value) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")


def _resolve_seed(seed: int | None) -> int:
    if seed is None:
        entropy = np.random.SeedSequence().entropy
        if not isinstance(entropy, (int, np.integer)):
            raise TypeError("SeedSequence did not return an integer entropy value")
        return int(entropy)
    if not _is_int(seed) or seed < 0:
        raise ValueError(f"seed must be None or a non-negative integer, got {seed!r}.")
    return int(seed)


def _trial_rng(seed: int, i: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(i,)))


def _normalise_trial_result(
    result: Any,
    trial_id: int,
    columns: Sequence[str] | None,
) -> tuple[list[str], list[float]]:
    if not isinstance(result, Mapping):
        raise TypeError(
            f"trial {trial_id} must return a mapping of result names to scalars; "
            f"got {type(result).__name__}."
        )
    keys = list(result.keys())
    if any(not isinstance(key, str) or not key for key in keys):
        raise ValueError(f"trial {trial_id} result keys must be non-empty strings.")
    if len(set(keys)) != len(keys):
        raise ValueError(f"trial {trial_id} returned duplicate result keys.")
    if _RESERVED_COLUMNS.intersection(keys):
        clash = sorted(_RESERVED_COLUMNS.intersection(keys))[0]
        raise ValueError(
            f"trial result key {clash!r} is reserved for Monte Carlo metadata; rename it."
        )
    if columns is not None and set(keys) != set(columns):
        raise ValueError(
            f"trial {trial_id} returned keys {sorted(keys)}, expected {sorted(columns)} "
            "(the keys of trial 0)."
        )
    ordered = list(columns) if columns is not None else keys
    values: list[float] = []
    for key in ordered:
        value = result[key]
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
            raise ValueError(
                f"trial {trial_id} result {key!r} must be a real scalar, got {value!r}."
            )
        values.append(float(value))
    return ordered, values


def _run_one(
    i: int,
    func: TrialFunction,
    seed: int,
    kwargs: dict[str, Any],
    columns: Sequence[str] | None,
) -> tuple[list[str], list[float]]:
    result = func(_trial_rng(seed, i), **kwargs)
    return _normalise_trial_result(result, i, columns)


def _run_trial_batch(
    ids: Sequence[int],
    func: TrialFunction,
    seed: int,
    kwargs: dict[str, Any],
    columns: Sequence[str],
) -> list[tuple[int, list[float]]]:
    out: list[tuple[int, list[float]]] = []
    for i in ids:
        _, values = _run_one(int(i), func, seed, kwargs, columns)
        out.append((int(i), values))
    return out


def _make_chunks(start: int, stop: int, n_workers: int) -> list[list[int]]:
    count = stop - start
    if count <= 0:
        return []
    chunk_size = max(1, math.ceil(count / (n_workers * 4)))
    return [list(range(i, min(i + chunk_size, stop))) for i in range(start, stop, chunk_size)]


def run_trials(
    func: TrialFunction,
    n_iter: int,
    seed: int | None = 0,
    num_threads: int = 1,
    **kwargs: Any,
):
    """Run ``func(rng, **kwargs)`` once per trial and return a Polars DataFrame.

    ``trial_id`` preserves trial order and ``seed`` records the resolved seed as
    a decimal string (so arbitrarily large valid NumPy seeds are preserved).
    Result columns follow the key order returned by trial 0.

    For ``num_threads > 1``, trials 1..n_iter-1 run in a process pool, so
    ``func`` and its arguments must be picklable and ``func`` should be defined
    at module level. Trial 0 is evaluated once in the parent to establish the
    result schema; unlike the original implementation, it is not evaluated a
    second time.
    """
    _check_positive_int("n_iter", n_iter)
    _check_positive_int("num_threads", num_threads)
    if not callable(func):
        raise TypeError("func must be callable.")
    seed_value = _resolve_seed(seed)

    columns, first_values = _run_one(0, func, seed_value, kwargs, None)
    if not columns:
        raise ValueError("func must return at least one result key.")

    rows: list[list[float] | None] = [None] * n_iter
    rows[0] = first_values

    if n_iter > 1:
        n_workers = min(num_threads, n_iter - 1)
        chunks = _make_chunks(1, n_iter, n_workers)
        worker = partial(
            _run_trial_batch,
            func=func,
            seed=seed_value,
            kwargs=kwargs,
            columns=columns,
        )
        if num_threads == 1:
            batches = map(worker, chunks)
            for batch in batches:
                for i, values in batch:
                    rows[i] = values
        else:
            with ProcessPoolExecutor(max_workers=n_workers) as executor:
                for batch in executor.map(worker, chunks):
                    for i, values in batch:
                        rows[i] = values

    if any(row is None for row in rows):
        raise RuntimeError("internal error: one or more Monte Carlo trials were not returned.")

    pl = _require_polars()
    data: dict[str, Any] = {
        "trial_id": pl.Series("trial_id", np.arange(n_iter, dtype=np.int64)),
        "seed": pl.Series("seed", [str(seed_value)] * n_iter, dtype=pl.String),
    }
    for j, name in enumerate(columns):
        data[name] = pl.Series(name, [row[j] for row in rows], dtype=pl.Float64)  # type: ignore[index]
    return pl.DataFrame(data)


# ---------------------------------------------------------------------------
# Bootstrap uniqueness experiment
# ---------------------------------------------------------------------------


def _check_label_args(n_obs: int, n_bars: int, max_h: int) -> None:
    if not (_is_int(n_obs) and _is_int(n_bars) and _is_int(max_h)):
        raise ValueError("n_obs, n_bars and max_h must be integers.")
    if n_obs < 1 or n_bars < 1:
        raise ValueError(f"n_obs and n_bars must be at least 1, got {n_obs}, {n_bars}.")
    if max_h < 2:
        raise ValueError(f"max_h must be at least 2 (lengths are 1..max_h-1), got {max_h}.")


def _random_labels(
    n_obs: int, n_bars: int, max_h: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Generate distinct sorted start bars and their last-drawn event ends."""
    starts = rng.integers(0, n_bars, size=n_obs).astype(np.int64)
    lengths = rng.integers(1, max_h, size=n_obs).astype(np.int64)
    uniq, first_in_reversed = np.unique(starts[::-1], return_index=True)
    last_draw = n_obs - 1 - first_in_reversed
    return uniq, uniq + lengths[last_draw]


def random_t1(
    n_obs: int,
    n_bars: int,
    max_h: int,
    seed: int | np.random.Generator | None = None,
):
    """Return random event spans as Polars columns ``start`` and ``t1``.

    Repeated start bars collapse to one row; the last generated horizon wins,
    matching the overwrite behaviour of AFML Snippet 4.7.
    """
    _check_label_args(n_obs, n_bars, max_h)
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    starts, ends = _random_labels(n_obs, n_bars, max_h, rng)
    pl = _require_polars()
    return pl.DataFrame(
        {
            "start": pl.Series("start", starts, dtype=pl.Int64),
            "t1": pl.Series("t1", ends, dtype=pl.Int64),
        }
    )


@jit
def _spans_to_csc(starts: np.ndarray, ends: np.ndarray) -> tuple:
    """CSC layout of the indicator matrix: label j covers rows[ptr[j]:ptr[j+1]]."""
    n_ev = starts.shape[0]
    ptr = np.zeros(n_ev + 1, dtype=np.int64)
    for j in range(n_ev):
        length = ends[j] - starts[j] + 1
        if length < 0:
            length = 0
        ptr[j + 1] = ptr[j] + length
    rows = np.empty(ptr[n_ev], dtype=np.int64)
    colsum = np.empty(n_ev, dtype=np.float64)
    for j in range(n_ev):
        q = ptr[j]
        for t in range(starts[j], ends[j] + 1):
            rows[q] = t
            q += 1
        colsum[j] = float(ptr[j + 1] - ptr[j])
    return ptr, rows, colsum


@jit
def _sample_uniqueness(n_bars: int, starts: np.ndarray, ends: np.ndarray) -> float:
    """Average uniqueness of a bootstrap sample; repeated draws remain repeated."""
    n = starts.shape[0]
    c = _concurrency_sweep(n_bars, starts, ends)
    u = np.zeros(n_bars, dtype=np.float64)
    for t in range(n_bars):
        if c[t] > 0:
            u[t] = 1.0 / c[t]
    sums = _span_sums(u, starts, ends)
    acc = 0.0
    for k in range(n):
        acc += sums[k] / float(ends[k] - starts[k] + 1)
    return acc / n


@jit
def _trial_uniqueness(
    n_bars: int,
    starts: np.ndarray,
    ends: np.ndarray,
    std_draws: np.ndarray,
    uniforms: np.ndarray,
) -> tuple:
    """Return standard and sequential bootstrap average uniqueness."""
    if std_draws.shape[0] == 0:
        raise ValueError("std_draws must not be empty.")
    if uniforms.shape[0] == 0:
        raise ValueError("uniforms must not be empty.")
    ptr, rows, colsum = _spans_to_csc(starts, ends)
    seq_draws = _seq_bootstrap_kernel(n_bars, ptr, rows, colsum, uniforms)
    std_u = _sample_uniqueness(n_bars, starts[std_draws], ends[std_draws])
    seq_u = _sample_uniqueness(n_bars, starts[seq_draws], ends[seq_draws])
    return std_u, seq_u


def bootstrap_uniqueness_trial(
    rng: np.random.Generator, n_obs: int, n_bars: int, max_h: int
) -> dict[str, float]:
    """One AFML 4.5.4 trial comparing standard and sequential bootstrap."""
    _check_label_args(n_obs, n_bars, max_h)
    starts, ends = _random_labels(n_obs, n_bars, max_h, rng)
    m = len(starts)
    grid = int(ends.max()) + 1
    std_draws = rng.integers(0, m, size=m)
    uniforms = rng.random(m)
    std_u, seq_u = _trial_uniqueness(grid, starts, ends, std_draws, uniforms)
    return {"std_u": float(std_u), "seq_u": float(seq_u)}


def bootstrap_uniqueness_mc(
    n_obs: int = 10,
    n_bars: int = 100,
    max_h: int = 5,
    n_iter: int = 10_000,
    seed: int | None = 0,
    num_threads: int = 1,
):
    """Monte Carlo comparison of standard and sequential bootstrap uniqueness.

    Returns a Polars DataFrame with ``trial_id``, ``seed``, ``std_u`` and
    ``seq_u``. Each trial's random stream depends only on the resolved seed and
    its trial id, not on worker count or chunking.
    """
    _check_label_args(n_obs, n_bars, max_h)
    return run_trials(
        bootstrap_uniqueness_trial,
        n_iter,
        seed=seed,
        num_threads=num_threads,
        n_obs=n_obs,
        n_bars=n_bars,
        max_h=max_h,
    )
