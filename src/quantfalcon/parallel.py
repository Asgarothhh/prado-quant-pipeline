"""Multiprocessing and partitioning helpers for Polars (AFML ch. 20).

``mp_polars_obj`` applies a function to contiguous row chunks (molecules) of a
Polars Series or DataFrame, optionally in parallel with a process pool, and
concatenates the returned Polars objects in input-chunk order.

Two partition schemes from the book balance work across workers:

* :func:`lin_parts` -- approximately equal-size chunks, for work linear in the
  number of atoms.
* :func:`nested_parts` -- chunks balanced for work that grows quadratically
  (pairs of atoms), following AFML Snippet 20.6.

Scope
-----
Uses :mod:`concurrent.futures` from the standard library. The worker function
must be picklable (normally defined at module level) when ``num_threads > 1``.
Workers use ``forkserver`` where available and otherwise ``spawn``. A script
that makes a parallel call must guard its entry point with
``if __name__ == "__main__":``.

Polars has no row index analogous to a pandas Index. Therefore the input
``molecule`` is an explicit Polars Series or DataFrame slice. A Series result
must contain one value per input atom. A DataFrame result may contain a subset
of rows, but should retain an explicit identifier column (for example a
 timestamp or event id) if the relationship to input atoms must be preserved.
"""

from __future__ import annotations

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from numbers import Integral
from typing import Any, Callable

import numpy as np
import numpy.typing as npt
try:
    import polars as pl
except ImportError:  # partition helpers remain usable without the optional table dependency
    pl = None  # type: ignore[assignment]

__all__ = ["lin_parts", "nested_parts", "mp_polars_obj"]

_START_METHOD = (
    "forkserver"
    if "forkserver" in multiprocessing.get_all_start_methods()
    else "spawn"
)
_MP_CONTEXT = multiprocessing.get_context(_START_METHOD)


def _integer(name: str, value: Any, *, minimum: int) -> int:
    """Validate an integer argument without accepting bool or truncating floats."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}.")
    result = int(value)
    if result < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}.")
    return result


def lin_parts(num_atoms: int, num_threads: int) -> npt.NDArray[np.int64]:
    """Return boundaries for approximately equal contiguous chunks.

    The returned array starts at 0 and ends at ``num_atoms``. Chunk ``j`` is
    ``[parts[j], parts[j + 1])``. The number of non-empty chunks is at most
    ``min(num_threads, num_atoms)``. For ``num_atoms == 0`` the result is
    ``[0, 0]``.
    """
    num_atoms = _integer("num_atoms", num_atoms, minimum=0)
    num_threads = _integer("num_threads", num_threads, minimum=1)
    n_chunks = min(num_threads, max(num_atoms, 1))
    parts = np.ceil(np.linspace(0, num_atoms, n_chunks + 1)).astype(np.int64)
    return parts


def nested_parts(
    num_atoms: int,
    num_threads: int,
    upper_triangle: bool = False,
) -> npt.NDArray[np.int64]:
    """Return boundaries balancing approximately quadratic work.

    With ``upper_triangle=False``, the cost assigned to atom ``i`` is
    proportional to ``i + 1``. With ``upper_triangle=True``, it is proportional
    to ``num_atoms - i`` (the number of entries in an upper-triangle row).
    Some requested chunks may collapse when integer boundaries coincide; the
    returned boundaries are unique and every atom is covered exactly once.
    """
    num_atoms = _integer("num_atoms", num_atoms, minimum=0)
    num_threads = _integer("num_threads", num_threads, minimum=1)
    if not isinstance(upper_triangle, (bool, np.bool_)):
        raise ValueError("upper_triangle must be a bool.")
    if num_atoms == 0:
        return np.array([0], dtype=np.int64)

    n_chunks = min(num_threads, num_atoms)
    if upper_triangle:
        weights = np.arange(num_atoms, 0, -1, dtype=np.float64)
    else:
        weights = np.arange(1, num_atoms + 1, dtype=np.float64)
    cumulative = np.cumsum(weights)
    total = float(cumulative[-1])

    parts = [0]
    for k in range(1, n_chunks):
        target = total * k / n_chunks
        boundary = int(np.searchsorted(cumulative, target, side="left")) + 1
        parts.append(boundary)
    parts.append(num_atoms)
    return np.unique(np.clip(np.asarray(parts, dtype=np.int64), 0, num_atoms))


def _require_polars():
    if pl is None:
        raise ImportError(
            "Polars is required for mp_polars_obj. Install it with: pip install polars"
        )
    return pl


def _as_atoms(atoms: Any) -> pl.Series | pl.DataFrame:
    """Convert a one-dimensional array-like to a Polars Series; preserve Polars input."""
    polars = _require_polars()
    if isinstance(atoms, (polars.Series, polars.DataFrame)):
        return atoms
    try:
        arr = np.asarray(atoms)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            "atoms must be a Polars Series/DataFrame or a one-dimensional array-like"
        ) from exc
    if arr.ndim != 1:
        raise ValueError(f"atoms must be one-dimensional, got shape {arr.shape}.")
    try:
        return polars.Series("molecule", arr)
    except Exception as exc:
        raise TypeError(
            f"atoms cannot be represented as a Polars Series ({type(atoms).__name__})."
        ) from exc


def _height(molecule: pl.Series | pl.DataFrame) -> int:
    return len(molecule) if isinstance(molecule, pl.Series) else molecule.height


def _slice_molecule(
    atoms: pl.Series | pl.DataFrame, start: int, stop: int
) -> pl.Series | pl.DataFrame:
    return atoms.slice(start, stop - start)


def _run_molecule(
    func: Callable[..., Any],
    molecule: pl.Series | pl.DataFrame,
    kwargs: dict[str, Any],
) -> Any:
    return func(molecule=molecule, **kwargs)


def _validate_piece(
    piece: Any,
    molecule: pl.Series | pl.DataFrame,
    *,
    chunk_number: int,
) -> pl.Series | pl.DataFrame:
    if not isinstance(piece, (pl.Series, pl.DataFrame)):
        raise TypeError(
            f"func must return a Polars Series or DataFrame; chunk {chunk_number} "
            f"returned {type(piece).__name__}."
        )
    if isinstance(piece, pl.Series) and len(piece) != _height(molecule):
        raise ValueError(
            f"func returned {len(piece)} values for chunk {chunk_number}, "
            f"which contains {_height(molecule)} atoms. A Series result must "
            "have one value per atom; return a DataFrame with an explicit "
            "identifier column when filtering rows."
        )
    return piece


def _concat_pieces(
    pieces: list[pl.Series | pl.DataFrame],
) -> pl.Series | pl.DataFrame:
    if not pieces:
        raise ValueError("internal error: no result pieces to concatenate")
    first = pieces[0]
    if isinstance(first, pl.Series):
        for i, piece in enumerate(pieces[1:], start=1):
            if not isinstance(piece, pl.Series):
                raise TypeError(
                    f"func returned mixed Polars types: chunk 0 returned Series, "
                    f"chunk {i} returned {type(piece).__name__}."
                )
            if piece.name != first.name or piece.dtype != first.dtype:
                raise ValueError(
                    "all Series results must have the same name and dtype; "
                    f"chunk 0 has ({first.name!r}, {first.dtype}), chunk {i} "
                    f"has ({piece.name!r}, {piece.dtype})."
                )
        return pl.concat(pieces, rechunk=False)  # type: ignore[arg-type]

    schema = first.schema
    for i, piece in enumerate(pieces[1:], start=1):
        if not isinstance(piece, pl.DataFrame):
            raise TypeError(
                f"func returned mixed Polars types: chunk 0 returned DataFrame, "
                f"chunk {i} returned {type(piece).__name__}."
            )
        if piece.schema != schema:
            raise ValueError(
                f"all DataFrame results must have the same schema; chunk 0 has "
                f"{schema!r}, chunk {i} has {piece.schema!r}."
            )
    return pl.concat(pieces, how="vertical", rechunk=False)  # type: ignore[arg-type]


def mp_polars_obj(
    func: Callable[..., pl.Series | pl.DataFrame],
    atoms: pl.Series | pl.DataFrame | npt.ArrayLike,
    num_threads: int = 1,
    linear: bool = True,
    **kwargs: Any,
) -> pl.Series | pl.DataFrame:
    """Apply ``func`` to contiguous Polars chunks and concatenate its results.

    ``func`` is called as ``func(molecule=<chunk>, **kwargs)``. ``molecule`` is
    a Polars Series or DataFrame slice with the same type as ``atoms``. The
    worker must return a Polars Series or DataFrame.

    Parameters
    ----------
    func : callable
        Worker function. It must be defined at module level when using multiple
        processes so that it can be pickled.
    atoms : Polars Series, Polars DataFrame or one-dimensional array-like
        Ordered observations to partition. A DataFrame is partitioned by rows;
        a Series or array-like is partitioned by elements. Array-like input is
        converted to a Polars Series named ``"molecule"``.
    num_threads : int, default 1
        Number of worker processes. ``0`` or a negative integer selects
        ``os.cpu_count()``. A single worker executes in the current process.
    linear : bool, default True
        Use :func:`lin_parts` when true and :func:`nested_parts` otherwise.
    **kwargs
        Additional keyword arguments passed to ``func``. The name
        ``molecule`` is reserved for the chunk supplied by this helper.

    Returns
    -------
    Polars Series or DataFrame
        Results concatenated in input-chunk order, regardless of worker
        completion order. Series results must have one value per input atom.
        DataFrame workers may filter rows; retain an explicit identifier
        column if the output must be traceable to individual input atoms.

    Notes
    -----
    With empty input, ``func`` is called once with an empty molecule so that
    it can return an empty result with a known schema. Multiple-process calls
    require the usual ``if __name__ == "__main__":`` guard on spawn/forkserver
    platforms.
    """
    if not callable(func):
        raise TypeError(f"func must be callable, got {type(func).__name__}.")
    if "molecule" in kwargs:
        raise ValueError("'molecule' is reserved; pass the input through atoms.")
    if not isinstance(linear, (bool, np.bool_)):
        raise ValueError("linear must be a bool.")
    if isinstance(num_threads, (bool, np.bool_)) or not isinstance(num_threads, Integral):
        raise ValueError(f"num_threads must be an integer, got {num_threads!r}.")

    _require_polars()
    requested_threads = int(num_threads)
    workers = (os.cpu_count() or 1) if requested_threads <= 0 else requested_threads
    source = _as_atoms(atoms)
    n_atoms = _height(source)

    parts = (
        lin_parts(n_atoms, workers)
        if linear
        else nested_parts(n_atoms, workers)
    )
    molecules = [
        _slice_molecule(source, int(parts[i]), int(parts[i + 1]))
        for i in range(len(parts) - 1)
        if parts[i + 1] > parts[i]
    ]

    if not molecules:
        empty_molecule = _slice_molecule(source, 0, 0)
        result = _run_molecule(func, empty_molecule, kwargs)
        return _validate_piece(result, empty_molecule, chunk_number=0)

    if workers == 1 or len(molecules) == 1:
        pieces = [
            _validate_piece(
                _run_molecule(func, molecule, kwargs),
                molecule,
                chunk_number=i,
            )
            for i, molecule in enumerate(molecules)
        ]
    else:
        max_workers = min(workers, len(molecules))
        with ProcessPoolExecutor(
            max_workers=max_workers,
            mp_context=_MP_CONTEXT,
        ) as pool:
            futures = [
                pool.submit(_run_molecule, func, molecule, kwargs)
                for molecule in molecules
            ]
            # Resolving futures in submission order preserves input-chunk order.
            pieces = [
                _validate_piece(future.result(), molecule, chunk_number=i)
                for i, (future, molecule) in enumerate(zip(futures, molecules))
            ]

    return _concat_pieces(pieces)
