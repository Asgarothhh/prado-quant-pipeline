"""Feature importance: MDI, MDA, SFI and orthogonal features (Polars API).

Implements the methods from AFML chapter 8:

* ``mdi_from_matrix``: mean decrease impurity from a per-tree importance matrix.
* ``mda``: out-of-sample mean decrease accuracy using a supplied CV splitter.
* ``sfi``: out-of-sample single-feature importance using the same CV splitter.
* ``OrthogonalFeatures`` / ``orthogonal_features``: standardize features and
  retain the smallest number of PCA components explaining the requested
  fraction of variance.

Polars DataFrames are accepted as tabular input and returned for tabular
results. At the estimator boundary, feature matrices, labels and sample weights
are converted to NumPy arrays. This keeps the estimator protocol compatible
with scikit-learn and other NumPy-based estimators.

Polars has no row index. When X, y and sample_weight are supplied separately,
they are aligned by row position; callers are responsible for ensuring that
their row orders match. For time-series CV, pass a splitter whose ``split``
method accepts the supplied X object and returns integer row positions.

The returned ``std`` column is the standard error of the mean, not the sample
standard deviation: sample_std / sqrt(number_of_folds). For MDI, zero and NaN
per-tree values are excluded from each feature's estimate.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Callable, Iterator, Protocol, Sequence

import numpy as np
import numpy.typing as npt
import polars as pl

from .fit import fit_model
from .jit import jit

__all__ = [
    "Estimator",
    "OrthogonalFeatures",
    "mda",
    "mdi_from_matrix",
    "orthogonal_features",
    "sfi",
]

Scorer = Callable[..., float]
FoldWeights = Callable[[npt.NDArray[np.intp], npt.NDArray[np.intp]], tuple[Any, Any]]


class Estimator(Protocol):
    """Minimal estimator protocol used by MDA and SFI."""

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Any:
        """Fit on the supplied feature matrix, labels and optional row weights."""
        ...

    def predict(self, X: Any) -> Any:
        """Return one predicted label per row for label-based scoring."""
        ...


def _matrix_values(X: Any) -> npt.NDArray[Any]:
    """Convert a 2-D Polars/array-like feature table to a NumPy matrix."""
    if isinstance(X, pl.DataFrame):
        arr = X.to_numpy(order="c")
    else:
        arr = np.asarray(X)
    if arr.ndim != 2:
        raise ValueError(f"X must be 2-dimensional, got shape {arr.shape}.")
    if arr.shape[1] == 0:
        raise ValueError("X must contain at least one feature column.")
    return arr


def _feature_names(X: Any, p: int) -> list[Any]:
    if isinstance(X, pl.DataFrame):
        return list(X.columns)
    return list(range(p))


def _vector_values(value: Any, name: str, *, dtype: Any = None) -> npt.NDArray[Any]:
    """Convert a Polars Series or one-column DataFrame to a 1-D NumPy array."""
    if isinstance(value, pl.DataFrame):
        if value.width != 1:
            raise ValueError(f"{name} must be a Series or one-column DataFrame; got {value.width} columns.")
        arr = value.to_series().to_numpy()
    elif isinstance(value, pl.Series):
        arr = value.to_numpy()
    else:
        arr = np.asarray(value)

    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr[:, 0]
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {arr.shape}.")
    if dtype is not None:
        try:
            arr = arr.astype(dtype, copy=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} cannot be converted to {np.dtype(dtype)}.") from exc
    return arr


def _take_rows(arr: npt.NDArray[Any], idx: npt.NDArray[np.intp]) -> npt.NDArray[Any]:
    return arr[idx]


def _select_column(X: npt.NDArray[Any], j: int) -> npt.NDArray[Any]:
    return X[:, [j]]


def _permute_column(
    X_test: npt.NDArray[Any], j: int, perm: npt.NDArray[np.intp]
) -> npt.NDArray[Any]:
    """Return a copy with only feature j permuted across test observations."""
    out = np.array(X_test, copy=True)
    out[:, j] = X_test[perm, j]
    return out


def _prediction_vector(y_pred: Any, n: int) -> npt.NDArray[Any]:
    pred = np.asarray(y_pred)
    if pred.ndim == 2 and pred.shape[1] == 1:
        pred = pred[:, 0]
    if pred.shape != (n,):
        raise ValueError(
            f"model.predict returned a prediction of shape {pred.shape}; expected ({n},)."
        )
    return pred


def _score(
    scoring: str | Scorer,
    y_true: npt.NDArray[Any],
    y_pred: Any,
    sample_weight: npt.NDArray[np.float64] | None,
) -> float:
    pred = _prediction_vector(y_pred, len(y_true))
    if isinstance(scoring, str):
        if scoring != "accuracy":
            raise ValueError(
                f"Unknown scoring {scoring!r}; use 'accuracy', 'neg_log_loss' or a callable "
                "scoring(y_true, y_pred, sample_weight) -> float."
            )
        hit = (y_true == pred).astype(np.float64)
        if sample_weight is None:
            return float(hit.mean())
        denominator = float(sample_weight.sum())
        if denominator <= 0.0:
            return float("nan")
        return float(np.sum(sample_weight * hit) / denominator)
    return float(scoring(y_true, pred, sample_weight))


def _evaluate(
    model: Estimator,
    X: npt.NDArray[Any],
    y: npt.NDArray[Any],
    weights: npt.NDArray[np.float64] | None,
    scoring: str | Scorer,
) -> float:
    if scoring != "neg_log_loss":
        return _score(scoring, y, model.predict(X), weights)

    predict_proba = getattr(model, "predict_proba", None)
    classes = np.asarray(getattr(model, "classes_", None))
    if not callable(predict_proba) or classes.ndim != 1 or classes.size == 0:
        raise ValueError("neg_log_loss requires an estimator with predict_proba and classes_.")
    probabilities = np.asarray(predict_proba(X), dtype=np.float64)
    if probabilities.shape != (len(y), len(classes)) or not np.all(
        np.isfinite(probabilities) & (probabilities >= 0.0) & (probabilities <= 1.0)
    ) or not np.allclose(probabilities.sum(axis=1), 1.0):
        raise ValueError("predict_proba must return one normalized probability row per sample in classes_ order.")
    # A class absent from the training fold has zero assigned probability.
    correct = np.sum(probabilities * (y[:, None] == classes[None, :]), axis=1)
    epsilon = np.finfo(np.float64).eps
    log_likelihood = np.log(np.clip(correct, epsilon, 1.0 - epsilon))
    if weights is not None and weights.sum() == 0.0:
        return float("nan")
    return float(np.average(log_likelihood, weights=weights))


def _fold_weights(
    weights: npt.NDArray[np.float64] | None,
    provider: FoldWeights | None,
    train: npt.NDArray[np.intp],
    test: npt.NDArray[np.intp],
) -> tuple[npt.NDArray[np.float64] | None, npt.NDArray[np.float64] | None]:
    if provider is None:
        return (None, None) if weights is None else (weights[train], weights[test])
    train_weights, test_weights = provider(train, test)
    checked = []
    for role, value, rows in (("train", train_weights, train), ("test", test_weights, test)):
        array = None if value is None else _vector_values(value, f"{role} weights", dtype=np.float64)
        if array is not None and (len(array) != len(rows) or not np.all(np.isfinite(array) & (array >= 0))):
            raise ValueError(f"fold_sample_weight must return {len(rows)} finite non-negative {role} weights.")
        checked.append(array)
    return checked[0], checked[1]


def _fit(
    model_factory: Callable[[], Estimator],
    X: npt.NDArray[Any],
    y: npt.NDArray[Any],
    sample_weight: npt.NDArray[np.float64] | None,
) -> Estimator:
    model = model_factory()
    fit_model(model, X, y, sample_weight)
    return model


def _positions(idx: Any, n: int, name: str) -> npt.NDArray[np.intp]:
    arr = np.asarray(idx)
    if arr.dtype == np.bool_:
        if arr.shape != (n,):
            raise ValueError(f"{name} boolean mask must have shape ({n},), got {arr.shape}.")
        pos = np.flatnonzero(arr).astype(np.intp)
    else:
        if arr.ndim != 1 or not np.issubdtype(arr.dtype, np.integer):
            raise ValueError(f"{name} must contain integer positions or a boolean mask.")
        pos = arr.astype(np.intp, copy=False)
    if np.any(pos < 0) or np.any(pos >= n):
        raise ValueError(f"{name} contains positions outside [0, {n}).")
    return pos


def _folds(cv: Any, X: Any, n: int) -> Iterator[tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]]:
    for train, test in cv.split(X):
        train_pos = _positions(train, n, "train indices")
        test_pos = _positions(test, n, "test indices")
        if train_pos.size == 0:
            raise ValueError("CV produced an empty training fold.")
        if test_pos.size == 0:
            raise ValueError("CV produced an empty test fold.")
        if np.intersect1d(train_pos, test_pos).size:
            raise ValueError("CV train and test positions overlap.")
        yield train_pos, test_pos


def _warn_if_zero_weight(
    w_te: npt.NDArray[np.float64] | None, fold: int
) -> None:
    if w_te is not None and float(w_te.sum()) <= 0.0:
        warnings.warn(
            f"fold {fold} has zero total sample weight in its test rows; its score is NaN.",
            UserWarning,
            stacklevel=3,
        )


def _feature_table(
    names: Sequence[Any], mean: npt.NDArray[np.float64], se: npt.NDArray[np.float64]
) -> pl.DataFrame:
    # Polars columns are homogeneous; stringify names so arbitrary NumPy feature
    # positions and user-supplied names have one stable output representation.
    return pl.DataFrame(
        {
            "feature": [str(name) for name in names],
            "mean": mean,
            "std": se,
        }
    )


def _summarize(per_fold: npt.NDArray[np.float64], names: list[Any]) -> pl.DataFrame:
    """Mean and standard error across folds for every feature."""
    n = per_fold.shape[0]
    mean = per_fold.mean(axis=0)
    if n > 1:
        se = per_fold.std(axis=0, ddof=1) / math.sqrt(n)
    else:
        se = np.full(per_fold.shape[1], np.nan, dtype=np.float64)
    return _feature_table(names, mean, se)


def _check_xy(
    X: Any, y: Any, sample_weight: Any = None
) -> tuple[npt.NDArray[Any], npt.NDArray[Any], npt.NDArray[np.float64] | None]:
    X_arr = _matrix_values(X)
    n = X_arr.shape[0]
    y_arr = _vector_values(y, "y")
    if y_arr.shape[0] != n:
        raise ValueError(
            f"X and y disagree on the number of samples: {n} vs {y_arr.shape[0]}."
        )

    w_arr: npt.NDArray[np.float64] | None = None
    if sample_weight is not None:
        w_arr = _vector_values(sample_weight, "sample_weight", dtype=np.float64)
        if w_arr.shape != (n,):
            raise ValueError(
                f"sample_weight has shape {w_arr.shape} but X has {n} rows; expected ({n},)."
            )
        if not np.all(np.isfinite(w_arr)):
            raise ValueError("sample_weight must contain only finite values.")
        if np.any(w_arr < 0.0):
            raise ValueError("sample_weight must be non-negative.")
    return X_arr, y_arr, w_arr


@jit
def _mdi_column_stats(
    imp: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Column mean and standard error, excluding zeros and NaNs."""
    n, p = imp.shape
    mean = np.empty(p, dtype=np.float64)
    se = np.empty(p, dtype=np.float64)
    for j in range(p):
        total = 0.0
        count = 0
        for i in range(n):
            value = imp[i, j]
            if value != 0.0 and not np.isnan(value):
                total += value
                count += 1
        if count == 0:
            mean[j] = np.nan
            se[j] = np.nan
            continue
        avg = total / count
        ss = 0.0
        for i in range(n):
            value = imp[i, j]
            if value != 0.0 and not np.isnan(value):
                delta = value - avg
                ss += delta * delta
        mean[j] = avg
        if count > 1:
            se[j] = math.sqrt(ss / (count - 1)) / math.sqrt(count)
        else:
            se[j] = np.nan
    return mean, se


def mdi_from_matrix(imp: Any, names: Sequence[Any] | None = None) -> pl.DataFrame:
    """Calculate normalized MDI from a (n_trees, n_features) importance matrix.

    Supply numeric impurity decreases with one row per fitted tree. ``names``
    overrides DataFrame column names or positional array names. Zero and NaN
    entries are omitted following AFML Snippet 8.2. The remaining feature means
    and their standard errors are divided by the sum of the feature means.

    Returns ``feature``, ``mean`` and ``std`` as a Polars DataFrame. ``std`` is
    a standard error across trees. A feature with no drawn value has NaN
    importance. Invalid shapes, negative decreases and a matrix without any
    positive importance raise ``ValueError``. MDI describes a fitted ensemble.
    """
    if isinstance(imp, pl.DataFrame):
        if names is None:
            names = list(imp.columns)
        try:
            arr = imp.select(pl.all().cast(pl.Float64)).to_numpy(order="c")
        except Exception as exc:
            raise ValueError("imp DataFrame must contain only numeric columns.") from exc
    else:
        arr = np.asarray(imp, dtype=np.float64)

    if arr.ndim != 2:
        raise ValueError(f"imp must be 2-dimensional (n_trees, n_features), got {arr.shape}.")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError("imp must contain at least one tree and one feature.")

    p = arr.shape[1]
    names = list(range(p)) if names is None else list(names)
    if len(names) != p:
        raise ValueError(f"Got {len(names)} names for {p} features.")
    if np.isinf(arr).any():
        raise ValueError("imp contains infinite values; impurity decreases must be finite.")

    finite_vals = arr[~np.isnan(arr)]
    absmax = float(np.max(np.abs(finite_vals))) if finite_vals.size else 0.0
    rounding = (arr < 0.0) & (arr >= -1e-14 * absmax)
    if ((arr < 0.0) & ~rounding).any():
        raise ValueError("imp contains negative impurity decreases; they must be >= 0.")

    scale = absmax if absmax > 0.0 else 1.0
    scaled = np.where(rounding, np.finfo(np.float64).tiny, arr / scale)
    drawn = (arr != 0.0) & ~np.isnan(arr)
    scaled = np.where(drawn & (scaled == 0.0), np.finfo(np.float64).tiny, scaled)

    mean, se = _mdi_column_stats(np.ascontiguousarray(scaled, dtype=np.float64))
    finite_mean = mean[np.isfinite(mean)]
    peak = float(finite_mean.max()) if finite_mean.size else 0.0
    if not peak > 0.0:
        raise ValueError("No positive MDI importance found; cannot normalize.")

    unit = mean / peak
    total = float(np.nansum(unit))
    normalized_mean = unit / total
    normalized_se = (se / peak) / total
    return _feature_table(names, normalized_mean, normalized_se)


def mda(
    model_factory: Callable[[], Estimator],
    X: Any,
    y: Any,
    cv: Any,
    sample_weight: Any = None,
    scoring: str | Scorer = "accuracy",
    n_repeats: int = 1,
    seed: int = 0,
    *,
    fold_sample_weight: FoldWeights | None = None,
    relative: bool = False,
) -> tuple[npt.NDArray[np.float64], pl.DataFrame]:
    """Measure mean decrease in out-of-sample score after permuting each feature.

    ``model_factory`` returns a fresh estimator for each fold. Supply a Polars
    DataFrame or two-dimensional array ``X``, row-aligned labels ``y`` and a CV
    object with ``split(X)``. Each repetition shuffles one feature within the
    test fold using ``seed``. The trained model and other features stay fixed.

    ``scoring`` accepts ``"accuracy"``, ``"neg_log_loss"`` or a callable taking
    true labels, predicted labels and weights. Negative log loss uses
    ``predict_proba`` and ``classes_``. ``relative=True`` requires this scorer
    and divides each score drop by the permuted loss (AFML Snippet 8.3).
    Otherwise the drop is in score units. Positive drops favor the feature.

    Supply row-aligned ``sample_weight`` or a ``fold_sample_weight`` callable.
    The callable receives train and test row positions and returns a pair of
    weight vectors in those orders. Either vector may be ``None`` for uniform
    weights. For overlapping labels, compute the train weights from train
    events only. Both inputs together raise ``ValueError``.

    Returns the full-model baseline scores in fold order and a Polars table
    ``feature``, ``mean``, ``std``. Repetitions are averaged within each fold.
    ``std`` is the standard error across folds and is NaN for a single fold.
    """
    if isinstance(n_repeats, (bool, np.bool_)) or not isinstance(n_repeats, (int, np.integer)) or n_repeats < 1:
        raise ValueError(f"n_repeats must be a positive integer, got {n_repeats!r}.")
    if sample_weight is not None and fold_sample_weight is not None:
        raise ValueError("Pass either sample_weight or fold_sample_weight.")
    if relative and scoring != "neg_log_loss":
        raise ValueError("relative=True requires scoring='neg_log_loss'.")

    X_arr, y_arr, w_arr = _check_xy(X, y, sample_weight)
    p = X_arr.shape[1]
    names = _feature_names(X, p)
    rng = np.random.default_rng(seed)

    baseline: list[float] = []
    drops: list[npt.NDArray[np.float64]] = []
    for fold, (train, test) in enumerate(_folds(cv, X, X_arr.shape[0])):
        X_tr, y_tr = _take_rows(X_arr, train), y_arr[train]
        X_te, y_te = _take_rows(X_arr, test), y_arr[test]
        w_tr, w_te = _fold_weights(w_arr, fold_sample_weight, train, test)
        _warn_if_zero_weight(w_te, fold)

        model = _fit(model_factory, X_tr, y_tr, w_tr)
        base = _evaluate(model, X_te, y_te, w_te, scoring)
        baseline.append(base)

        fold_drop = np.zeros(p, dtype=np.float64)
        for _ in range(int(n_repeats)):
            for j in range(p):
                perm = rng.permutation(len(test)).astype(np.intp, copy=False)
                X_perm = _permute_column(X_te, j, perm)
                permuted = _evaluate(model, X_perm, y_te, w_te, scoring)
                drop = base - permuted
                fold_drop[j] += drop / -permuted if relative else drop
        drops.append(fold_drop / float(n_repeats))

    if not drops:
        raise ValueError("cv produced no folds.")
    return np.asarray(baseline, dtype=np.float64), _summarize(np.vstack(drops), names)


def sfi(
    model_factory: Callable[[], Estimator],
    X: Any,
    y: Any,
    cv: Any,
    sample_weight: Any = None,
    scoring: str | Scorer = "accuracy",
    *,
    fold_sample_weight: FoldWeights | None = None,
) -> tuple[npt.NDArray[np.float64], pl.DataFrame]:
    """Score a separately trained one-feature estimator on each test fold.

    Supply a fresh-estimator factory, a Polars or NumPy feature matrix ``X``,
    row-aligned labels ``y`` and a CV object with ``split(X)``. Fit a full
    feature model for the reference score and a separate model per feature
    on the same train rows. SFI stores each feature's absolute test score.

    ``scoring``, ``sample_weight`` and ``fold_sample_weight`` follow :func:`mda`.
    Use one weighting input. With ``"neg_log_loss"`` scores closer to zero
    are better. Probability columns are interpreted through ``classes_``.

    Returns full-model baseline scores and a Polars table with ``feature``,
    ``mean`` and ``std`` (standard error across folds, NaN for one fold).
    """
    if sample_weight is not None and fold_sample_weight is not None:
        raise ValueError("Pass either sample_weight or fold_sample_weight.")
    X_arr, y_arr, w_arr = _check_xy(X, y, sample_weight)
    p = X_arr.shape[1]
    names = _feature_names(X, p)

    baseline: list[float] = []
    per_feature: list[npt.NDArray[np.float64]] = []
    for fold, (train, test) in enumerate(_folds(cv, X, X_arr.shape[0])):
        y_tr, y_te = y_arr[train], y_arr[test]
        w_tr, w_te = _fold_weights(w_arr, fold_sample_weight, train, test)
        _warn_if_zero_weight(w_te, fold)

        X_tr_all, X_te_all = X_arr[train], X_arr[test]
        full = _fit(model_factory, X_tr_all, y_tr, w_tr)
        baseline.append(_evaluate(full, X_te_all, y_te, w_te, scoring))

        row = np.empty(p, dtype=np.float64)
        for j in range(p):
            X_tr_j = _select_column(X_tr_all, j)
            X_te_j = _select_column(X_te_all, j)
            model = _fit(model_factory, X_tr_j, y_tr, w_tr)
            row[j] = _evaluate(model, X_te_j, y_te, w_te, scoring)
        per_feature.append(row)

    if not per_feature:
        raise ValueError("cv produced no folds.")
    return np.asarray(baseline, dtype=np.float64), _summarize(np.vstack(per_feature), names)


def _float_values(X: Any) -> npt.NDArray[np.float64]:
    """Convert a numeric Polars DataFrame or array-like to float64."""
    try:
        if isinstance(X, pl.DataFrame):
            arr = X.select(pl.all().cast(pl.Float64)).to_numpy(order="c")
        else:
            arr = np.asarray(X, dtype=np.float64)
    except Exception as exc:
        raise ValueError("X must contain only values convertible to float64.") from exc
    return np.asarray(arr, dtype=np.float64)


class OrthogonalFeatures:
    """PCA orthogonalization fit on one sample and applied to another.

    Input may be a Polars DataFrame or a 2-D array. A Polars input produces a
    Polars DataFrame with ``PC_1`` ... ``PC_k`` columns. The model stores the
    training mean and sample standard deviation and reuses them in transform.
    """

    def __init__(self, variance_threshold: float = 0.95) -> None:
        if (
            isinstance(variance_threshold, (bool, np.bool_))
            or not np.isfinite(variance_threshold)
            or not 0.0 < variance_threshold <= 1.0
        ):
            raise ValueError(
                f"variance_threshold must be in (0, 1], got {variance_threshold!r}."
            )
        self.variance_threshold = float(variance_threshold)

    def fit(self, X: Any, y: Any = None) -> OrthogonalFeatures:
        """Fit scaling and PCA on a finite training matrix and return ``self``.

        ``X`` accepts a 2-D array or numeric Polars DataFrame. At least two
        rows and a non-constant value range in each column are required.
        ``y`` is accepted for estimator compatibility. Fit separately inside
        each training fold when evaluating time-series predictions.
        """
        arr = _float_values(X)
        if arr.ndim != 2 or arr.shape[1] == 0:
            raise ValueError(f"X must be a non-empty 2-D matrix, got shape {arr.shape}.")
        n, p = arr.shape
        if n < 2:
            raise ValueError("At least 2 samples are required.")
        if not np.all(np.isfinite(arr)):
            raise ValueError("X contains NaN or infinite values; handle them before PCA.")

        mean = arr.mean(axis=0)
        std = arr.std(axis=0, ddof=1)
        if not np.all(np.isfinite(std)) or np.any(std <= 0.0):
            raise ValueError("Constant or non-finite feature columns cannot be standardized.")

        Z = (arr - mean) / std
        gram = Z.T @ Z
        eigval, eigvec = np.linalg.eigh(gram)
        order = np.argsort(eigval)[::-1]
        eigval = eigval[order]
        eigvec = eigvec[:, order]

        clipped = np.clip(eigval, 0.0, None)
        total = float(clipped.sum())
        if not total > 0.0 or not np.isfinite(total):
            raise ValueError("PCA found no finite positive variance to explain.")
        cumulative = np.cumsum(clipped) / total
        k = min(
            int(np.searchsorted(cumulative, self.variance_threshold, side="left")) + 1,
            p,
        )

        self.mean_ = mean
        self.std_ = std
        self.eigenvalues_ = eigval[:k].copy()
        self.eigenvectors_ = eigvec[:, :k].copy()
        self.explained_variance_ratio_ = clipped[:k] / total
        self.n_components_ = k
        self.feature_names_in_ = _feature_names(X, p)
        self._names_from_frame = isinstance(X, pl.DataFrame)
        return self

    def transform(self, X: Any) -> Any:
        """Project rows onto the fitted components using the fitted scaling.

        Pass the same number and order of columns as at fit time. Polars input
        returns a Polars table with ``PC_1`` through ``PC_k``. Array-like input
        returns an array. An unfitted transform raises ``RuntimeError``.
        """
        if not hasattr(self, "eigenvectors_"):
            raise RuntimeError("OrthogonalFeatures is not fitted; call fit first.")
        arr = _float_values(X)
        if arr.ndim != 2 or arr.shape[1] != self.mean_.shape[0]:
            raise ValueError(
                f"Expected {self.mean_.shape[0]} features, got shape {arr.shape}."
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("X contains NaN or infinite values; handle them before PCA.")
        if isinstance(X, pl.DataFrame) and self._names_from_frame:
            if list(X.columns) != list(self.feature_names_in_):
                raise ValueError(
                    "X columns must match the fitted feature names, in the same order."
                )

        projected = ((arr - self.mean_) / self.std_) @ self.eigenvectors_
        if isinstance(X, pl.DataFrame):
            columns = [f"PC_{i + 1}" for i in range(projected.shape[1])]
            return pl.DataFrame(projected, schema=columns, orient="row")
        return projected

    def fit_transform(self, X: Any, y: Any = None) -> Any:
        """Fit on ``X`` and return the projection of those same training rows."""
        return self.fit(X, y).transform(X)


def orthogonal_features(
    X: Any, variance_threshold: float = 0.95
) -> tuple[Any, pl.DataFrame, pl.DataFrame]:
    """PCA orthogonalization; return projected data and component diagnostics.

    For Polars input, P, eigenvalues and eigenvectors are Polars DataFrames.
    For NumPy input, P remains an ndarray while the two diagnostic tables are
    Polars DataFrames. Diagnostic tables use explicit ``component`` and
    ``feature`` columns instead of an implicit pandas index.
    """
    model = OrthogonalFeatures(variance_threshold).fit(X)
    projected = model.transform(X)
    k = model.n_components_
    pcs = [f"PC_{i + 1}" for i in range(k)]
    names = _feature_names(X, model.mean_.shape[0])

    eigenvalues = pl.DataFrame(
        {
            "component": pcs,
            "eigenvalue": model.eigenvalues_,
            "explained_variance_ratio": model.explained_variance_ratio_,
        }
    )
    eigenvectors = pl.DataFrame(
        {
            "feature": [str(name) for name in names],
            **{
                pc: model.eigenvectors_[:, i]
                for i, pc in enumerate(pcs)
            },
        }
    )
    return projected, eigenvalues, eigenvectors
