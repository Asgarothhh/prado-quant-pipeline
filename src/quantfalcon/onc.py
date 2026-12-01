"""Optimal Number of Clusters (ONC) for a correlation matrix.

This implementation accepts NumPy arrays and Polars DataFrames. Polars is used
only at the input/output boundary; k-means and silhouette calculations operate
on NumPy arrays.

Method (López de Prado, Lewis and Boudt, 2019; simplified ONC):
1. Convert correlations to d_ij = sqrt(0.5 * (1 - rho_ij)).
2. For each k in [2, max_k], run k-means on the rows of the correlation matrix.
3. Score the labels by mean silhouette on the correlation-distance matrix.
4. Return the candidate k with the highest mean silhouette.

The paper's cluster-repair step and quality-ratio ranking are not implemented.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numbers
from typing import Any

import numpy as np
import numpy.typing as npt

__all__ = ["ONCResult", "onc", "silhouette_scores"]


@dataclass(frozen=True)
class ONCResult:
    """Result of :func:`onc`.

    ``labels`` follows the input variable order. For a Polars matrix with an
    asset-name column, ``assets`` records that order; otherwise it is ``None``.
    ``scores`` maps each requested candidate k to its mean silhouette score.
    """

    labels: npt.NDArray[np.int64]
    n_clusters: int
    silhouette: float
    scores: dict[int, float]
    assets: tuple[str, ...] | None = None

    def to_frame(
        self,
        asset_col: str = "asset",
        label_col: str = "cluster",
    ):
        """Return cluster assignments as a Polars DataFrame."""
        try:
            import polars as pl
        except ImportError as exc:  # pragma: no cover - depends on optional environment
            raise ImportError("Polars is required for ONCResult.to_frame(). Install it with: pip install polars") from exc
        if not isinstance(asset_col, str) or not asset_col:
            raise ValueError("asset_col must be a non-empty string")
        if not isinstance(label_col, str) or not label_col:
            raise ValueError("label_col must be a non-empty string")
        if asset_col == label_col:
            raise ValueError("asset_col and label_col must be different")
        assets: list[Any] = list(self.assets) if self.assets is not None else list(range(len(self.labels)))
        return pl.DataFrame({asset_col: assets, label_col: self.labels})


def _is_polars_frame(value: Any) -> bool:
    try:
        import polars as pl
    except ImportError:
        return False
    return isinstance(value, pl.DataFrame)


def _as_corr_array(
    corr: Any,
    asset_col: str | None,
) -> tuple[npt.NDArray[np.float64], tuple[str, ...] | None]:
    """Convert a numeric square matrix or Polars matrix table to NumPy.

    A Polars table may be either a numeric N x N matrix, or have an additional
    ``asset_col`` containing row labels and N numeric asset columns. In the
    labelled form, rows are reordered to the same order as the asset columns.
    """
    assets: tuple[str, ...] | None = None

    if _is_polars_frame(corr):
        import polars as pl

        frame = corr
        row_labels: list[str] | None = None
        if asset_col is not None and asset_col in frame.columns:
            raw_labels = frame.get_column(asset_col).to_list()
            if any(not isinstance(value, str) or not value for value in raw_labels):
                raise ValueError(f"{asset_col!r} must contain non-empty asset-name strings")
            row_labels = raw_labels
            matrix_frame = frame.drop(asset_col)
        else:
            matrix_frame = frame

        columns = list(matrix_frame.columns)
        if not columns:
            raise ValueError("corr must contain a non-empty square numeric matrix")
        for name, dtype in zip(columns, matrix_frame.dtypes):
            is_numeric = getattr(dtype, "is_numeric", None)
            if is_numeric is None or not is_numeric():
                raise ValueError(f"corr column {name!r} must be numeric, got {dtype}")

        n = len(columns)
        if matrix_frame.height != n:
            raise ValueError(
                f"corr must be square, got shape ({matrix_frame.height}, {n})"
            )
        if row_labels is not None:
            if len(row_labels) != n or len(set(row_labels)) != n:
                raise ValueError("asset row labels must be unique and match the number of columns")
            if set(row_labels) != set(columns):
                missing = [name for name in columns if name not in set(row_labels)]
                extra = [name for name in row_labels if name not in set(columns)]
                raise ValueError(
                    "asset row labels must match correlation column names; "
                    f"missing={missing[:5]!r}, extra={extra[:5]!r}"
                )
            row_pos = {name: i for i, name in enumerate(row_labels)}
            order = [row_pos[name] for name in columns]
            assets = tuple(columns)
        else:
            order = None
            assets = tuple(columns)

        try:
            arr = matrix_frame.cast({name: pl.Float64 for name in columns}).to_numpy()
        except Exception as exc:
            raise ValueError("corr must contain only real numeric values") from exc
        arr = np.asarray(arr, dtype=np.float64)
        if order is not None:
            arr = arr[np.asarray(order, dtype=np.int64)]
    else:
        raw = np.asarray(corr)
        if raw.dtype.kind == "b":
            raise ValueError("corr must contain real numeric values, not booleans")
        try:
            arr = np.asarray(raw, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("corr must contain only real numeric values") from exc

    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"corr must be a square matrix, got shape {arr.shape}")
    if arr.shape[0] == 0:
        raise ValueError("corr must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("corr must contain only finite values")
    return np.ascontiguousarray(arr), assets


def _distance(corr: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    # Validation allows tiny floating-point excursions beyond [-1, 1]. Clip
    # those before sqrt so round-off cannot produce an invalid distance.
    rho = np.clip(corr, -1.0, 1.0)
    dist = np.sqrt(np.clip(0.5 * (1.0 - rho), 0.0, 1.0))
    np.fill_diagonal(dist, 0.0)
    return dist


def silhouette_scores(
    dist: npt.NDArray[np.float64], labels: npt.ArrayLike
) -> npt.NDArray[np.float64]:
    """Return one silhouette score per observation.

    ``a_i`` is the mean distance to the other members of the same cluster;
    ``b_i`` is the smallest mean distance to another cluster. Singleton
    observations receive zero silhouette by convention.
    """
    d = np.asarray(dist, dtype=np.float64)
    lab = np.asarray(labels)
    if d.ndim != 2 or d.shape[0] != d.shape[1]:
        raise ValueError(f"dist must be a square matrix, got shape {d.shape}")
    n = d.shape[0]
    if n == 0:
        raise ValueError("dist must not be empty")
    if lab.ndim != 1 or lab.shape[0] != n:
        raise ValueError(f"labels must be one-dimensional with length {n}, got shape {lab.shape}")
    if not np.all(np.isfinite(d)):
        raise ValueError("dist must contain only finite values")
    if np.any(d < -1e-12):
        raise ValueError("dist must be non-negative")
    if not np.allclose(d, d.T, rtol=0.0, atol=1e-8):
        raise ValueError("dist must be symmetric")
    if not np.allclose(np.diag(d), 0.0, rtol=0.0, atol=1e-8):
        raise ValueError("dist must have a zero diagonal")
    try:
        uniq = np.unique(lab)
    except TypeError as exc:
        raise ValueError("labels must contain mutually comparable values") from exc
    if uniq.size < 2:
        return np.zeros(n, dtype=np.float64)

    # Mean distance from each observation to each cluster.
    onehot = (lab[:, None] == uniq[None, :]).astype(np.float64)
    sizes = onehot.sum(axis=0)
    sums = d @ onehot
    own = onehot.argmax(axis=1)
    own_size = sizes[own]
    a = np.where(
        own_size > 1,
        sums[np.arange(n), own] / np.maximum(own_size - 1.0, 1.0),
        0.0,
    )
    means = sums / sizes[None, :]
    means[np.arange(n), own] = np.inf
    b = means.min(axis=1)
    denom = np.maximum(a, b)
    scores = np.where(denom > 0.0, (b - a) / np.where(denom > 0.0, denom, 1.0), 0.0)
    scores = np.where(own_size > 1, scores, 0.0)
    return scores


def _kmeans(
    x: npt.NDArray[np.float64],
    k: int,
    n_init: int,
    rng: np.random.Generator,
    max_iter: int = 300,
) -> npt.NDArray[np.int64]:
    """Lloyd's algorithm with k-means++ seeding; return the lowest-inertia run."""
    n = x.shape[0]
    best_labels: npt.NDArray[np.int64] | None = None
    best_inertia = np.inf

    for _ in range(n_init):
        centres = np.empty((k, x.shape[1]), dtype=np.float64)
        centres[0] = x[rng.integers(n)]
        closest = ((x - centres[0]) ** 2).sum(axis=1)
        for c in range(1, k):
            total = float(closest.sum())
            if total <= 0.0:
                centres[c] = x[rng.integers(n)]
            else:
                centres[c] = x[rng.choice(n, p=closest / total)]
            closest = np.minimum(closest, ((x - centres[c]) ** 2).sum(axis=1))

        labels = np.full(n, -1, dtype=np.int64)
        for _it in range(max_iter):
            dist2 = ((x[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
            new_labels = dist2.argmin(axis=1).astype(np.int64)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for c in range(k):
                members = x[labels == c]
                if members.shape[0]:
                    centres[c] = members.mean(axis=0)

        inertia = float(((x - centres[labels]) ** 2).sum())
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels.copy()

    assert best_labels is not None
    return best_labels


def _positive_int(name: str, value: Any, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}.")
    value = int(value)
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}.")
    return value


def onc(
    corr: Any,
    max_k: int | None = None,
    n_init: int = 10,
    seed: int | None = 0,
    *,
    asset_col: str | None = "asset",
) -> ONCResult:
    """Cluster correlation-matrix variables and choose k by mean silhouette.

    Parameters
    ----------
    corr : Polars DataFrame or 2-D array
        Symmetric correlation matrix with unit diagonal and entries in [-1, 1].
        A Polars DataFrame may contain only the numeric N x N matrix, or an
        additional ``asset_col`` with row labels matching the matrix columns.
    max_k : int, optional
        Largest candidate k. Defaults to N - 1; must be in [2, N - 1].
    n_init : int, default 10
        Number of k-means++ restarts for each candidate k.
    seed : int or None, default 0
        Seed for reproducible restarts.
    asset_col : str or None, default "asset"
        Optional row-label column in Polars input. Set to None to treat every
        column as a matrix column, even if one is named ``asset``.

    Returns
    -------
    ONCResult
        Labels are in the input matrix's column order. ``assets`` is populated
        for Polars input, preserving the asset names.
    """
    c, assets = _as_corr_array(corr, asset_col)
    n = c.shape[0]
    if n < 3:
        raise ValueError("need at least three variables to choose k in [2, N-1].")
    if not np.allclose(c, c.T, rtol=0.0, atol=1e-6):
        raise ValueError("corr must be symmetric.")
    if not np.allclose(np.diag(c), 1.0, rtol=0.0, atol=1e-6):
        raise ValueError("corr must have a unit diagonal.")
    if np.any(c < -1.0 - 1e-6) or np.any(c > 1.0 + 1e-6):
        raise ValueError("corr entries must lie in [-1, 1].")

    if max_k is None:
        top = n - 1
    else:
        top = _positive_int("max_k", max_k, 2)
    if not 2 <= top <= n - 1:
        raise ValueError(f"max_k must be in [2, N-1] = [2, {n - 1}], got {max_k!r}.")
    n_init = _positive_int("n_init", n_init, 1)
    if seed is not None:
        if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, numbers.Integral) or int(seed) < 0:
            raise ValueError(f"seed must be None or a non-negative integer, got {seed!r}.")
        seed = int(seed)

    dist = _distance(c)
    rng = np.random.default_rng(seed)
    scores: dict[int, float] = {}
    best: tuple[float, int, npt.NDArray[np.int64]] | None = None

    for k in range(2, top + 1):
        labels = _kmeans(c, k, n_init, rng)
        mean_s = float(silhouette_scores(dist, labels).mean())
        scores[k] = mean_s
        # Strict improvement: ties retain the smaller k.
        if best is None or mean_s > best[0]:
            best = (mean_s, k, labels)

    assert best is not None
    mean_s, k, labels = best
    labels = np.asarray(labels, dtype=np.int64)
    labels.setflags(write=False)
    return ONCResult(
        labels=labels,
        n_clusters=k,
        silhouette=mean_s,
        scores=scores,
        assets=assets,
    )
