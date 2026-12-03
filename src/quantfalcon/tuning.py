"""Hyper-parameter tuning with purged cross-validation (AFML ch. 9).

Grid and randomized search over a model factory. Every candidate is evaluated
on the same materialized splits from a purged, embargoed cross-validator.

Polars tables use an explicit timestamp column (by default ``timestamp``)
instead of a Pandas index. That column is used for alignment and is excluded
from the feature matrix passed to estimators. Set ``timestamp_col=None`` when
there is no timestamp column or when it is intentionally a model feature.

The model protocol is duck-typed: ``model_factory(**params)`` returns a fresh
object with ``fit(X, y, sample_weight=None)`` and ``predict(X)``. Scoring
accepts ``scoring(y_true, y_pred, sample_weight) -> float``. Mark a scorer
with ``needs_proba=True`` to receive ``predict_proba`` output instead of
labels; :data:`neg_log_loss` is the AFML meta-labeling default.

Scope
-----
Each candidate is evaluated over every CV split and its mean and population
standard deviation are reported. Sample weights are passed to both fitting
and scoring. The cross-validator itself is responsible for purging overlapping
labels and applying an embargo.

Not covered
-----------
Nested CV for an unbiased estimate of tuned-model performance, and Bayesian
search. Use an outer purged splitter for nested evaluation.
"""

from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import numpy.typing as npt
import polars as pl

from .fit import fit_model
from .feature_importance import _prediction_vector

__all__ = ["cv_score", "grid_search", "randomized_search", "SearchResult", "neg_log_loss"]

Scorer = Callable[[npt.NDArray, npt.NDArray, npt.NDArray | None], float]


def _accuracy(
    y_true: npt.NDArray,
    y_pred: npt.NDArray,
    sample_weight: npt.NDArray | None = None,
) -> float:
    """Weighted or unweighted classification accuracy."""
    pred = _prediction_vector(y_pred, len(y_true))
    hit = (np.asarray(y_true) == pred).astype(float)
    if sample_weight is None:
        return float(hit.mean())
    weights = np.asarray(sample_weight, dtype=float)
    total = float(weights.sum())
    if total == 0.0:
        return float("nan")
    return float(np.dot(hit, weights) / total)


def neg_log_loss(
    y_true: npt.NDArray,
    y_proba: npt.NDArray,
    sample_weight: npt.NDArray | None = None,
    classes: npt.NDArray | None = None,
) -> float:
    """Mean log-likelihood of the true class (higher is better).

    ``y_proba`` is the matrix from ``predict_proba``, columns in ``classes``
    order. A class missing from the training fold contributes probability 0.
    """
    y = np.asarray(y_true)
    proba = np.asarray(y_proba, dtype=np.float64)
    if classes is None:
        raise ValueError("neg_log_loss requires classes from the fitted estimator.")
    labels = np.asarray(classes)
    if proba.ndim != 2 or proba.shape[0] != len(y) or proba.shape[1] != len(labels):
        raise ValueError("y_proba must have shape (n_samples, n_classes).")
    correct = np.sum(proba * (y[:, None] == labels[None, :]), axis=1)
    epsilon = np.finfo(np.float64).eps
    log_likelihood = np.log(np.clip(correct, epsilon, 1.0 - epsilon))
    if sample_weight is not None:
        weights = np.asarray(sample_weight, dtype=float)
        if not np.any(weights):
            return float("nan")
        return float(np.average(log_likelihood, weights=weights))
    return float(np.mean(log_likelihood))


neg_log_loss.needs_proba = True  # type: ignore[attr-defined]


@dataclass(frozen=True)
class SearchResult:
    """Outcome of a hyper-parameter search.

    Attributes
    ----------
    best_params : dict
        Parameters of the highest mean-scoring candidate.
    best_score : float
        Its mean score over the CV splits.
    results : pl.DataFrame
        One row per candidate: parameters, ``mean_score`` and ``std_score``.
    """

    best_params: dict[str, Any]
    best_score: float
    results: pl.DataFrame


def _as_2d_features(X: Any, timestamp_col: str | None) -> tuple[np.ndarray, Any, pl.Series | None]:
    """Return the model matrix, splitter input, and optional X timestamps."""
    if isinstance(X, pl.DataFrame):
        x_timestamps: pl.Series | None = None
        feature_frame = X
        if timestamp_col is not None and timestamp_col in X.columns:
            x_timestamps = X.get_column(timestamp_col)
            if x_timestamps.null_count():
                raise ValueError(f"X[{timestamp_col!r}] contains null timestamps.")
            feature_names = [name for name in X.columns if name != timestamp_col]
            if not feature_names:
                raise ValueError("X has no feature columns after removing the timestamp column.")
            feature_frame = X.select(feature_names)
        array = feature_frame.to_numpy()
        splitter_input = X  # Keep timestamp metadata available to time-series splitters.
    elif isinstance(X, pl.Series):
        array = X.to_numpy().reshape(-1, 1)
        splitter_input = X
        x_timestamps = None
    else:
        array = np.asarray(X)
        splitter_input = array
        x_timestamps = None
        if array.ndim == 1:
            array = array.reshape(-1, 1)

    if array.ndim != 2:
        raise ValueError(f"X must be two-dimensional, got shape {array.shape}.")
    if array.shape[0] == 0:
        raise ValueError("X must contain at least one row.")
    if array.shape[1] == 0:
        raise ValueError("X must contain at least one feature column.")
    return array, splitter_input, x_timestamps


def _timestamp_values_equal(left: pl.Series, right: pl.Series) -> bool:
    """Compare timestamp columns by value, allowing equivalent Python datetimes."""
    if len(left) != len(right):
        return False
    if left.null_count() or right.null_count():
        return False
    # to_list() compares timezone-aware Python datetimes by instant, even when
    # their displayed timezone names differ. Timestamp columns are metadata,
    # so this conversion does not enter the estimator's numeric feature matrix.
    return left.to_list() == right.to_list()


def _polars_vector(
    value: Any,
    name: str,
    n_rows: int,
    x_timestamps: pl.Series | None,
    timestamp_col: str | None,
    *,
    dtype: Any | None = None,
) -> np.ndarray:
    """Extract a 1-D vector and, when labelled, verify its timestamp alignment."""
    if isinstance(value, pl.DataFrame):
        frame = value
        if timestamp_col is not None and timestamp_col in frame.columns:
            if x_timestamps is None:
                raise ValueError(
                    f"{name} contains {timestamp_col!r}, but X has no matching timestamp column."
                )
            candidate_times = frame.get_column(timestamp_col)
            if not _timestamp_values_equal(candidate_times, x_timestamps):
                raise ValueError(
                    f"{name} timestamps do not match X timestamps in value or row order."
                )
            columns = [column for column in frame.columns if column != timestamp_col]
        else:
            columns = frame.columns
        if len(columns) != 1:
            raise ValueError(
                f"{name} must contain exactly one value column (plus optional {timestamp_col!r}); "
                f"found {len(columns)}."
            )
        series = frame.get_column(columns[0])
        array = series.to_numpy()
    elif isinstance(value, pl.Series):
        # A Series has no row index in Polars; it is aligned positionally.
        array = value.to_numpy()
    else:
        array = np.asarray(value, dtype=dtype)

    if array.ndim == 2 and array.shape[1] == 1:
        array = array[:, 0]
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {array.shape}.")
    if array.shape[0] != n_rows:
        raise ValueError(
            f"{name} has {array.shape[0]} values but X has {n_rows} rows; expected length {n_rows}."
        )
    return np.asarray(array, dtype=dtype) if dtype is not None else array


def _as_arrays(
    X: Any,
    y: Any,
    sample_weight: Any,
    timestamp_col: str | None = "timestamp",
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, Any]:
    """Validate inputs and convert them to arrays for estimator fitting."""
    Xa, splitter_input, x_timestamps = _as_2d_features(X, timestamp_col)
    ya = _polars_vector(
        y,
        "y",
        Xa.shape[0],
        x_timestamps,
        timestamp_col,
    )
    if ya.ndim == 0:
        raise ValueError("y must be array-like with one label per row.")

    weights: np.ndarray | None = None
    if sample_weight is not None:
        weights = _polars_vector(
            sample_weight,
            "sample_weight",
            Xa.shape[0],
            x_timestamps,
            timestamp_col,
            dtype=float,
        )
        if np.isnan(weights).any():
            raise ValueError("sample_weight contains NaN; drop or fill those rows before calling.")

    return Xa, ya, weights, splitter_input


def _materialize_splits(cv: Any, splitter_input: Any, n_rows: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Materialize and validate folds so generators can be reused by all candidates."""
    raw_splits = cv.split(splitter_input) if hasattr(cv, "split") else cv
    splits: list[tuple[np.ndarray, np.ndarray]] = []

    for fold, pair in enumerate(raw_splits):
        try:
            train_raw, test_raw = pair
        except (TypeError, ValueError):
            raise ValueError(f"CV split {fold} must contain (train_idx, test_idx).") from None

        train = np.asarray(train_raw)
        test = np.asarray(test_raw)
        if train.ndim != 1 or test.ndim != 1:
            raise ValueError(f"CV split {fold} indices must be one-dimensional.")
        if not np.issubdtype(train.dtype, np.integer) or not np.issubdtype(test.dtype, np.integer):
            raise ValueError(f"CV split {fold} indices must be integers.")
        train = train.astype(np.intp, copy=False)
        test = test.astype(np.intp, copy=False)
        if train.size == 0 or test.size == 0:
            raise ValueError(f"CV split {fold} has an empty train or test set.")
        if (train < 0).any() or (train >= n_rows).any() or (test < 0).any() or (test >= n_rows).any():
            raise ValueError(f"CV split {fold} contains an index outside [0, {n_rows}).")
        splits.append((train, test))

    return splits


def _fold_score(value: Any, fold: int) -> float:
    """Validate that a scorer returns exactly one numeric value per fold."""
    if isinstance(value, (str, bytes)):
        raise ValueError(
            f"the scorer must return one number per fold; fold {fold} returned {type(value).__name__}"
        )
    try:
        arr = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(
            f"the scorer must return one number per fold; fold {fold} returned {type(value).__name__}"
        ) from None
    if arr.ndim != 0:
        raise ValueError(
            f"the scorer must return one number per fold; fold {fold} returned an array of shape {arr.shape}"
        )
    if np.isinf(arr):
        raise ValueError(
            f"the scorer must return one finite number or NaN per fold; fold {fold} returned {float(arr)}"
        )
    return float(arr)


def _score_splits(
    model_factory: Callable[..., Any],
    params: Mapping[str, Any],
    Xa: np.ndarray,
    ya: np.ndarray,
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
    weights: np.ndarray | None,
    scoring: Scorer | None,
) -> tuple[float, float]:
    score_fn = scoring or _accuracy
    scores: list[float] = []

    for fold, (train_idx, test_idx) in enumerate(splits):
        model = model_factory(**params)
        w_train = None if weights is None else weights[train_idx]
        fit_model(model, Xa[train_idx], ya[train_idx], w_train)

        w_test = None if weights is None else weights[test_idx]
        if w_test is not None and not np.any(w_test):
            warnings.warn(
                f"fold {fold} has zero total sample weight in its test rows; its score is NaN.",
                UserWarning,
                stacklevel=3,
            )
        if getattr(score_fn, "needs_proba", False):
            predict_proba = getattr(model, "predict_proba", None)
            classes = getattr(model, "classes_", None)
            if not callable(predict_proba) or classes is None:
                raise ValueError("this scorer requires an estimator with predict_proba and classes_.")
            proba = predict_proba(Xa[test_idx])
            scores.append(
                _fold_score(score_fn(ya[test_idx], proba, w_test, classes=np.asarray(classes)), fold)
            )
        else:
            predictions = model.predict(Xa[test_idx])
            scores.append(_fold_score(score_fn(ya[test_idx], predictions, w_test), fold))

    score_array = np.asarray(scores, dtype=float)
    if score_array.size == 0:
        raise ValueError("the cross-validator yielded no splits.")
    return float(score_array.mean()), float(score_array.std(ddof=0))


def cv_score(
    model_factory: Callable[..., Any],
    params: Mapping[str, Any],
    X: Any,
    y: Any,
    cv: Any,
    sample_weight: Any = None,
    scoring: Scorer | None = None,
    *,
    timestamp_col: str | None = "timestamp",
) -> tuple[float, float]:
    """Return mean and population standard deviation of one candidate's CV score.

    ``X`` may be a Polars DataFrame, Polars Series, or array-like. For a Polars
    DataFrame, ``timestamp_col`` is treated as metadata and excluded from model
    features. A Polars ``y`` or ``sample_weight`` DataFrame may contain the same
    timestamp column plus exactly one value column; a Polars Series is aligned
    positionally.
    """
    Xa, ya, weights, splitter_input = _as_arrays(X, y, sample_weight, timestamp_col)
    splits = _materialize_splits(cv, splitter_input, Xa.shape[0])
    return _score_splits(model_factory, params, Xa, ya, splits, weights, scoring)


def _improves(mean: float, incumbent: float) -> bool:
    """NaN never replaces a finite score; ties keep the earlier candidate."""
    if np.isnan(mean):
        return False
    if np.isnan(incumbent):
        return True
    return mean > incumbent


def _result_frame(rows: list[dict[str, Any]]) -> pl.DataFrame:
    """Build a Polars result table, falling back to repr for unsupported objects."""
    try:
        return pl.DataFrame(rows, infer_schema_length=None, strict=False)
    except (TypeError, ValueError, pl.exceptions.PolarsError):
        if not rows:
            return pl.DataFrame()
        column_names = list(dict.fromkeys(key for row in rows for key in row))
        columns: dict[str, pl.Series] = {}
        for name in column_names:
            values = [row.get(name) for row in rows]
            try:
                columns[name] = pl.Series(name, values, strict=False)
            except (TypeError, ValueError, pl.exceptions.PolarsError):
                columns[name] = pl.Series(name, [repr(value) for value in values], dtype=pl.String)
        return pl.DataFrame(columns)


def _search(
    model_factory: Callable[..., Any],
    candidates: Iterable[dict[str, Any]],
    X: Any,
    y: Any,
    cv: Any,
    sample_weight: Any,
    scoring: Scorer | None,
    timestamp_col: str | None,
) -> SearchResult:
    # Convert data and materialize the CV iterator once. Every parameter
    # candidate is then evaluated on exactly the same folds.
    Xa, ya, weights, splitter_input = _as_arrays(X, y, sample_weight, timestamp_col)
    splits = _materialize_splits(cv, splitter_input, Xa.shape[0])

    rows: list[dict[str, Any]] = []
    best: tuple[float, dict[str, Any]] | None = None
    for params in candidates:
        clash = sorted({"mean_score", "std_score"} & set(params))
        if clash:
            raise ValueError(
                f"parameter name {clash[0]!r} collides with a result column; rename it."
            )
        mean, std = _score_splits(model_factory, params, Xa, ya, splits, weights, scoring)
        rows.append({**params, "mean_score": mean, "std_score": std})
        if best is None or _improves(mean, best[0]):
            best = (mean, dict(params))

    if best is None:
        raise ValueError("the parameter space is empty.")
    if np.isnan(best[0]):
        raise ValueError("no candidate has a finite mean score; check the scoring and the folds.")

    return SearchResult(
        best_params=best[1],
        best_score=best[0],
        results=_result_frame(rows),
    )


def _check_value_lists(mapping: Mapping[str, Any]) -> None:
    """Reject strings, bytes, and empty candidate collections."""
    for key, values in mapping.items():
        if isinstance(values, (str, bytes)):
            raise TypeError(
                f"values for {key!r} must be a non-string sequence, not {type(values).__name__}; "
                f"wrap a single string as [{values!r}]."
            )
        try:
            size = len(values)
        except TypeError:
            raise TypeError(f"values for {key!r} must be a sized sequence.") from None
        if size == 0:
            raise ValueError(f"values for {key!r} must not be empty.")


def grid_search(
    model_factory: Callable[..., Any],
    param_grid: Mapping[str, Sequence[Any]],
    X: Any,
    y: Any,
    cv: Any,
    sample_weight: Any = None,
    scoring: Scorer | None = None,
    *,
    timestamp_col: str | None = "timestamp",
) -> SearchResult:
    """Exhaustively evaluate the Cartesian product of ``param_grid``.

    Ties are resolved in favour of the candidate that appears first in the grid.
    """
    if not param_grid:
        raise ValueError("param_grid must not be empty.")
    _check_value_lists(param_grid)
    keys = list(param_grid)
    candidates = (
        dict(zip(keys, values))
        for values in itertools.product(*(param_grid[key] for key in keys))
    )
    return _search(
        model_factory, candidates, X, y, cv, sample_weight, scoring, timestamp_col
    )


def randomized_search(
    model_factory: Callable[..., Any],
    param_distributions: Mapping[str, Sequence[Any]],
    n_iter: int,
    X: Any,
    y: Any,
    cv: Any,
    sample_weight: Any = None,
    scoring: Scorer | None = None,
    seed: int | None = 0,
    *,
    timestamp_col: str | None = "timestamp",
) -> SearchResult:
    """Sample ``n_iter`` candidates uniformly with replacement from value lists."""
    if isinstance(n_iter, (bool, np.bool_)) or not isinstance(n_iter, (int, np.integer)) or n_iter < 1:
        raise ValueError(f"n_iter must be a positive integer, got {n_iter!r}.")
    if not param_distributions:
        raise ValueError("param_distributions must not be empty.")
    _check_value_lists(param_distributions)

    rng = np.random.default_rng(seed)
    keys = list(param_distributions)

    def draws() -> Iterable[dict[str, Any]]:
        for _ in range(int(n_iter)):
            yield {
                key: param_distributions[key][int(rng.integers(len(param_distributions[key])))]
                for key in keys
            }

    return _search(
        model_factory, draws(), X, y, cv, sample_weight, scoring, timestamp_col
    )
