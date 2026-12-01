"""Hierarchical Risk Parity (HRP) portfolio weights (Polars-compatible).

Implements the AFML chapter 16 workflow:

1. Correlation distance: D_ij = sqrt(0.5 * (1 - rho_ij)).
2. Hierarchical clustering using scipy.cluster.hierarchy.linkage.
3. Quasi-diagonalization (leaf ordering).
4. Recursive bisection with inverse-variance allocation inside each cluster.

The numerical algorithms use NumPy/SciPy. Polars DataFrames are accepted at the
boundary and converted to NumPy for the matrix calculations. No covariance
matrix is inverted; it may be singular, but it must be finite, symmetric,
positive semidefinite (within tolerance), and have a strictly positive diagonal.

Polars matrix format
--------------------
A labelled square matrix is represented as a DataFrame whose first label
column (default ``asset``) contains row asset names and whose remaining columns
are the assets. The row labels must match the value-column names. Rows are
reordered to the value-column order when necessary.

Example::

    cov = pl.DataFrame({
        "asset": ["A", "B", "C"],
        "A": [0.04, 0.01, 0.00],
        "B": [0.01, 0.09, 0.02],
        "C": [0.00, 0.02, 0.16],
    })

An unlabelled Polars matrix may also be supplied as an N x N DataFrame; its
row order is assumed to match its column order. For a Polars input,
:func:`hrp_weights` returns a DataFrame with ``asset`` and ``hrp_weight``
columns (or the supplied ``asset_col`` name).

NumPy array inputs and outputs remain supported.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Union

import numpy as np
import scipy.cluster.hierarchy as sch
from scipy.spatial.distance import pdist, squareform

from .jit import jit

__all__ = ["correlation_distance", "distance_of_distances", "quasi_diagonalize", "hrp_weights"]

_ALLOWED_METHODS = ("single", "complete", "average", "weighted")
_ALLOWED_CLUSTER_ON = ("distance", "distance_of_distances")

MatrixLike = Union[np.ndarray, Any]


@dataclass(frozen=True)
class _MatrixInfo:
    values: np.ndarray
    is_polars: bool
    columns: tuple[str, ...] | None
    asset_col: str | None
    has_asset_col: bool


def _require_real_values(name: str, values: np.ndarray) -> None:
    if values.dtype.kind in "USbcmM" or (
        values.dtype.kind == "O"
        and any(isinstance(v, (str, bytes, complex, np.complexfloating, bool, np.bool_)) or v is None for v in values.flat)
    ):
        raise ValueError(f"{name} must contain real numbers")


def _is_polars_dataframe(value: Any) -> bool:
    """Detect Polars DataFrame without importing Polars for NumPy-only use."""
    cls = type(value)
    return cls.__name__ == "DataFrame" and cls.__module__.startswith("polars.")


def _require_polars():
    try:
        import polars as pl
    except ImportError as exc:
        raise ImportError(
            "Polars input requires Polars. Install it with: pip install polars"
        ) from exc
    return pl


def _matrix_info(matrix: Any, name: str, asset_col: str | None = "asset") -> _MatrixInfo:
    """Convert a square NumPy/Polars matrix to float64 and retain label metadata."""
    if _is_polars_dataframe(matrix):
        pl = _require_polars()
        columns = list(matrix.columns)
        has_asset_col = asset_col is not None and asset_col in columns
        value_columns = [c for c in columns if not (has_asset_col and c == asset_col)]

        if not value_columns:
            raise ValueError(f"{name} must contain at least one numeric matrix column")
        if matrix.height != len(value_columns):
            raise ValueError(
                f"{name} must be square: got {matrix.height} rows and "
                f"{len(value_columns)} matrix columns"
            )

        non_numeric = [c for c in value_columns if not matrix.schema[c].is_numeric()]
        if non_numeric:
            raise TypeError(f"{name} matrix columns must be numeric; invalid: {non_numeric}")

        try:
            values = matrix.select(value_columns).to_numpy()
        except Exception as exc:
            raise ValueError(f"could not convert {name} to a NumPy matrix") from exc

        if has_asset_col:
            labels = matrix.get_column(asset_col).to_list()
            if any(label is None for label in labels):
                raise ValueError(f"{name}.{asset_col} contains null asset labels")
            if not all(isinstance(label, str) for label in labels):
                raise TypeError(
                    f"{name}.{asset_col} must contain string labels matching the matrix column names"
                )
            if len(set(labels)) != len(labels):
                raise ValueError(f"{name}.{asset_col} must contain unique asset labels")
            if set(labels) != set(value_columns):
                missing_rows = sorted(set(value_columns) - set(labels))
                extra_rows = sorted(set(labels) - set(value_columns))
                raise ValueError(
                    f"{name} row labels must match matrix column names; "
                    f"missing={missing_rows[:5]!r}, extra={extra_rows[:5]!r}"
                )
            row_position = {label: i for i, label in enumerate(labels)}
            order = np.asarray([row_position[col] for col in value_columns], dtype=np.int64)
            values = values[order]

        raw = np.asarray(values)
        _require_real_values(name, raw)
        arr = np.asarray(raw, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
            raise ValueError(f"{name} must be square, got shape {arr.shape}")
        return _MatrixInfo(
            values=arr,
            is_polars=True,
            columns=tuple(value_columns),
            asset_col=asset_col,
            has_asset_col=has_asset_col,
        )

    raw = np.asarray(matrix)
    _require_real_values(name, raw)
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"{name} must be square, got shape {arr.shape}")
    return _MatrixInfo(
        values=arr,
        is_polars=False,
        columns=None,
        asset_col=None,
        has_asset_col=False,
    )


def _matrix_output(values: np.ndarray, info: _MatrixInfo):
    """Return a matrix in the same broad representation as its input."""
    if not info.is_polars:
        return values
    pl = _require_polars()
    columns = list(info.columns or ())
    data = {col: values[:, i] for i, col in enumerate(columns)}
    if info.has_asset_col:
        data = {info.asset_col: columns, **data}
    return pl.DataFrame(data)


def correlation_distance(corr: MatrixLike, *, asset_col: str | None = "asset") -> MatrixLike:
    """Map a correlation matrix to ``d = sqrt(0.5 * (1 - rho))``.

    Accepts a NumPy matrix or a Polars DataFrame. For Polars, a labelled matrix
    may use ``asset_col`` as its row-label column; otherwise rows are assumed to
    be in the same order as the columns.
    """
    info = _matrix_info(corr, "corr", asset_col)
    arr = info.values
    if not np.all(np.isfinite(arr)):
        raise ValueError("corr must contain only finite values")
    if not np.allclose(np.diag(arr), 1.0, rtol=0.0, atol=1e-6):
        raise ValueError("corr must have a unit diagonal")
    if np.any(np.abs(arr) > 1.0 + 1e-6):
        raise ValueError("corr entries must lie in [-1, 1]")
    rho = np.clip(arr, -1.0, 1.0)
    dist = np.sqrt(0.5 * (1.0 - rho))
    return _matrix_output(dist, info)


def distance_of_distances(dist: MatrixLike, *, asset_col: str | None = "asset") -> MatrixLike:
    """Euclidean distance between columns of a square distance matrix.

    The output keeps the same NumPy/Polars representation and, for a labelled
    Polars matrix, preserves the asset label column.
    """
    info = _matrix_info(dist, "dist", asset_col)
    arr = info.values
    if not np.all(np.isfinite(arr)):
        raise ValueError("dist must contain only finite values")
    if not np.allclose(arr, arr.T, rtol=0.0, atol=1e-6):
        raise ValueError("dist must be symmetric")
    out = squareform(pdist(arr), checks=False)
    return _matrix_output(out, info)


def quasi_diagonalize(link: np.ndarray) -> list[int]:
    """Return the leaf ordering of a SciPy hierarchical-clustering linkage matrix."""
    z = np.asarray(link, dtype=np.float64)
    if z.ndim != 2 or z.shape[1] != 4:
        raise ValueError(f"link must have shape (N-1, 4), got {z.shape}")
    if not np.all(np.isfinite(z)):
        raise ValueError("link must contain only finite values")
    n = int(z.shape[0]) + 1
    if n == 1:
        return [0]

    children = z[:, :2]
    if not np.all(children == np.floor(children)):
        raise ValueError("link child ids must be integers")
    ids = children.astype(np.int64)
    limit = n + np.arange(n - 1)[:, None]
    bad_rows = np.flatnonzero(np.any((ids < 0) | (ids >= limit), axis=1))
    if bad_rows.size:
        raise ValueError(
            f"link rows {bad_rows.tolist()} have a child id that is not a leaf or an earlier row"
        )
    if np.unique(ids.ravel()).size != ids.size:
        raise ValueError("link uses a child id more than once")

    order: list[int] = []
    stack = [2 * n - 2]
    while stack:
        node = stack.pop()
        if node < n:
            order.append(int(node))
        else:
            row = node - n
            stack.append(int(z[row, 1]))
            stack.append(int(z[row, 0]))
    if len(order) != n or len(set(order)) != n:
        raise ValueError("link does not produce a permutation of all leaves")
    return order


@jit
def _cluster_variance(cov: np.ndarray, s: int, e: int) -> float:
    """Variance of the inverse-variance portfolio for covariance block [s, e)."""
    k = e - s
    inv_sum = 0.0
    for i in range(s, e):
        inv_sum += 1.0 / cov[i, i]
    wt = np.empty(k, dtype=np.float64)
    for i in range(k):
        wt[i] = (1.0 / cov[s + i, s + i]) / inv_sum
    var = 0.0
    for i in range(k):
        for j in range(k):
            var += wt[i] * cov[s + i, s + j] * wt[j]
    return var


@jit
def _recursive_bisection(cov: np.ndarray) -> np.ndarray:
    """Recursive bisection on a quasi-diagonal covariance matrix."""
    n = cov.shape[0]
    w = np.ones(n, dtype=np.float64)
    stack_s = np.empty(n + 1, dtype=np.int64)
    stack_e = np.empty(n + 1, dtype=np.int64)
    stack_s[0] = 0
    stack_e[0] = n
    top = 1
    while top > 0:
        top -= 1
        s = stack_s[top]
        e = stack_e[top]
        if e - s < 2:
            continue
        m = s + (e - s) // 2
        v1 = _cluster_variance(cov, s, m)
        v2 = _cluster_variance(cov, m, e)
        tot = v1 + v2
        if tot == np.inf and v1 < np.inf and v2 < np.inf:
            big = max(v1, v2)
            alpha = 1.0 - (v1 / big) / (v1 / big + v2 / big)
        elif tot > 0.0:
            alpha = min(max(1.0 - v1 / tot, 0.0), 1.0)
        else:
            alpha = 0.5
        for i in range(s, m):
            w[i] *= alpha
        for i in range(m, e):
            w[i] *= 1.0 - alpha
        stack_s[top] = s
        stack_e[top] = m
        top += 1
        stack_s[top] = m
        stack_e[top] = e
        top += 1
    return w


def _align_polars_corr(
    corr_info: _MatrixInfo,
    cov_info: _MatrixInfo,
) -> np.ndarray:
    """Align a labelled Polars correlation matrix to covariance asset order."""
    R = corr_info.values
    if corr_info.columns is None or cov_info.columns is None:
        return R
    corr_cols = list(corr_info.columns)
    cov_cols = list(cov_info.columns)
    if set(corr_cols) != set(cov_cols):
        missing = sorted(set(cov_cols) - set(corr_cols))
        extra = sorted(set(corr_cols) - set(cov_cols))
        raise ValueError(f"corr and cov asset labels differ; missing={missing[:5]!r}, extra={extra[:5]!r}")
    positions = [corr_cols.index(name) for name in cov_cols]
    return R[np.ix_(positions, positions)]


def hrp_weights(
    cov: MatrixLike,
    corr: Optional[MatrixLike] = None,
    method: str = "single",
    cluster_on: str = "distance",
    *,
    asset_col: str | None = "asset",
) -> Union[np.ndarray, Any]:
    """Calculate long-only Hierarchical Risk Parity portfolio weights.

    Parameters
    ----------
    cov : square NumPy matrix or Polars DataFrame
        Covariance matrix with a strictly positive diagonal. A Polars matrix may
        include an ``asset`` row-label column (see the module docstring).
    corr : square NumPy matrix or Polars DataFrame, optional
        Correlation matrix used for clustering. If omitted, it is derived from
        covariance. Labelled Polars correlation matrices are aligned by asset name.
    method : {'single', 'complete', 'average', 'weighted'}
        SciPy linkage method. The book uses single linkage.
    cluster_on : {'distance', 'distance_of_distances'}
        Select the matrix used for hierarchical clustering.
    asset_col : str or None, keyword-only
        Row-label column for Polars matrices. Set to None when no explicit row
        labels are present or when a matrix asset is literally named ``asset``.

    Returns
    -------
    numpy.ndarray
        For NumPy input: weights in the original asset order.
    polars.DataFrame
        For Polars input: columns ``asset`` (or ``asset_col``) and ``hrp_weight``.
    """
    if method not in _ALLOWED_METHODS:
        raise ValueError(f"method must be one of {_ALLOWED_METHODS}, got {method!r}")
    if cluster_on not in _ALLOWED_CLUSTER_ON:
        raise ValueError(f"cluster_on must be one of {_ALLOWED_CLUSTER_ON}, got {cluster_on!r}")

    cov_info = _matrix_info(cov, "cov", asset_col)
    C = cov_info.values
    n = C.shape[0]
    if n == 0:
        raise ValueError("cov is empty")
    diag = np.diag(C)
    if not np.all(np.isfinite(C)):
        raise ValueError("cov contains non-finite values")
    if np.any(diag <= 0.0):
        raise ValueError("cov must have a strictly positive diagonal")

    scale = float(np.max(np.abs(C)))
    if not np.allclose(C, C.T, rtol=1e-6, atol=1e-12 * scale):
        raise ValueError("cov must be symmetric")
    sd_c = np.sqrt(diag)
    Z = 0.5 * (C + C.T) / np.outer(sd_c, sd_c)
    lam_min = float(np.linalg.eigvalsh(0.5 * (Z + Z.T))[0])
    if lam_min < -1e-6:
        raise ValueError(
            f"cov must be positive semidefinite; its smallest eigenvalue is {lam_min!r}"
        )

    if corr is None:
        R = C / np.outer(sd_c, sd_c)
    else:
        corr_info = _matrix_info(corr, "corr", asset_col)
        if corr_info.values.shape != C.shape:
            raise ValueError("corr and cov must have the same shape")
        R = corr_info.values
        # When both matrices carry named Polars assets, align rows and columns by name.
        if cov_info.is_polars and corr_info.is_polars:
            R = _align_polars_corr(corr_info, cov_info)
        if not np.all(np.isfinite(R)):
            raise ValueError("corr must contain only finite values")
        if not np.allclose(R, R.T, rtol=1e-6, atol=1e-6):
            raise ValueError("corr must be symmetric")
        if np.any(np.abs(R) > 1.0 + 1e-6):
            raise ValueError("corr entries must lie in [-1, 1]")
        if not np.allclose(np.diag(R), 1.0, rtol=0.0, atol=1e-6):
            raise ValueError("corr must have a unit diagonal")

    if n == 1:
        weights = np.ones(1, dtype=np.float64)
    else:
        D = np.asarray(correlation_distance(R), dtype=np.float64)
        np.fill_diagonal(D, 0.0)
        if cluster_on == "distance_of_distances":
            D = np.asarray(distance_of_distances(0.5 * (D + D.T)), dtype=np.float64)
        link = sch.linkage(squareform(D, checks=False), method=method)
        order = np.asarray(quasi_diagonalize(link), dtype=np.int64)
        C_ordered = np.ascontiguousarray(C[np.ix_(order, order)])
        ordered_weights = _recursive_bisection(C_ordered)
        weights = np.empty(n, dtype=np.float64)
        weights[order] = ordered_weights

    if cov_info.is_polars:
        pl = _require_polars()
        labels = list(cov_info.columns or ())
        out_asset_col = asset_col if asset_col is not None else "asset"
        return pl.DataFrame({out_asset_col: labels, "hrp_weight": weights})
    return weights
