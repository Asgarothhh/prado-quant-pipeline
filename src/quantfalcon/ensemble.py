"""Bagging with sequential bootstrap for overlapping labels (AFML ch. 6).

Polars-first implementation. Feature tables are Polars DataFrames; labels and
sample weights may be Polars Series or one-column DataFrames. Event spans are
passed as a Polars DataFrame with ``timestamp`` (event start) and ``t1`` (event
end) columns. A ``timestamp`` column in X is used for alignment and excluded
from model features by default.

The base estimators receive NumPy arrays because scikit-learn estimators use
that interface. Sequential sampling is delegated to ``weights_polars``.
"""

from __future__ import annotations

import inspect
import numbers
import warnings
from typing import Any, Callable

import numpy as np
import numpy.typing as npt
import polars as pl

from .fit import fit_model
from .weights import indicator_matrix, sequential_bootstrap

__all__ = ["SequentialBootstrapBagging"]

_TIMESTAMP_COL = "timestamp"
_T1_COL = "t1"


def _datetime_ns(series: pl.Series, name: str) -> np.ndarray:
    """Convert a Polars Date/Datetime column to epoch nanoseconds."""
    dtype = series.dtype
    if dtype == pl.Date:
        series = series.cast(pl.Datetime("ns"))
    elif dtype.base_type() is not pl.Datetime:
        raise TypeError(f"{name} must have Date or Datetime dtype, got {dtype}.")

    if series.null_count():
        raise ValueError(f"{name} contains null timestamps.")

    timezone = series.dtype.time_zone
    normalized = series.cast(pl.Datetime(time_unit="ns", time_zone=timezone))
    return normalized.cast(pl.Int64).to_numpy().astype(np.int64, copy=False)


def _validate_t1(t1: pl.DataFrame, n: int) -> pl.DataFrame:
    """Validate event starts/ends and return the two required columns."""
    if not isinstance(t1, pl.DataFrame):
        raise TypeError(
            "t1 must be a Polars DataFrame with 'timestamp' and 't1' columns. "
            "A Series has no index to identify event start times."
        )
    missing = {_TIMESTAMP_COL, _T1_COL}.difference(t1.columns)
    if missing:
        raise ValueError(f"t1 is missing required columns: {sorted(missing)}.")
    if t1.height != n:
        raise ValueError(f"t1 must have one row per X row; got {t1.height} and {n}.")

    starts = t1.get_column(_TIMESTAMP_COL)
    ends = t1.get_column(_T1_COL)
    starts_ns = _datetime_ns(starts, "t1.timestamp")

    if starts_ns.size > 1 and np.any(np.diff(starts_ns) <= 0):
        raise ValueError("t1 event start timestamps must be unique and strictly increasing.")
    if ends.null_count():
        raise ValueError("t1 contains null event end times; drop unresolved events before fitting.")

    integer_dtypes = {
        pl.Int8, pl.Int16, pl.Int32, pl.Int64,
        pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64,
    }
    if ends.dtype in integer_dtypes:
        # Integer ends are interpreted as positional bar offsets on the ordered
        # event-start grid, matching the original API's positional-end option.
        raw_positions = ends.to_numpy()
        if np.any(raw_positions < 0) or np.any(raw_positions >= n):
            raise ValueError("integer t1 end positions must lie in [0, len(t1) - 1].")
        end_positions = raw_positions.astype(np.int64, copy=False)
        expected_positions = np.arange(n, dtype=np.int64)
        bad = end_positions < expected_positions
        if bad.any():
            positions = np.flatnonzero(bad)[:3]
            examples = [f"{starts[i]} -> {int(end_positions[i])}" for i in positions]
            raise ValueError(
                f"t1 end position precedes the event start for {int(bad.sum())} rows; "
                f"first: {', '.join(examples)}."
            )
        ends = starts.gather(pl.Series("_end_position", end_positions))
        return pl.DataFrame({_TIMESTAMP_COL: starts, _T1_COL: ends})

    ends_ns = _datetime_ns(ends, "t1.t1")
    starts_tz = starts.dtype.time_zone if starts.dtype.base_type() is pl.Datetime else None
    ends_tz = ends.dtype.time_zone if ends.dtype.base_type() is pl.Datetime else None
    if (starts_tz is None) != (ends_tz is None):
        raise ValueError(
            f"t1 timestamp timezone ({starts_tz}) and end timezone ({ends_tz}) "
            "must both be timezone-aware or both timezone-naive."
        )

    bad = ends_ns < starts_ns
    if bad.any():
        positions = np.flatnonzero(bad)[:3]
        examples = [f"{starts[i]} -> {ends[i]}" for i in positions]
        raise ValueError(
            f"t1 precedes the event start for {int(bad.sum())} rows; first: "
            f"{', '.join(examples)}."
        )

    return pl.DataFrame({_TIMESTAMP_COL: starts, _T1_COL: ends})


def _frame_values(X: pl.DataFrame, feature_columns: list[str] | None = None) -> np.ndarray:
    """Convert Polars features to a writable NumPy matrix, preserving column order."""
    if not isinstance(X, pl.DataFrame):
        raise TypeError("X must be a Polars DataFrame or a two-dimensional array-like object.")

    if feature_columns is None:
        columns = list(X.columns)
    else:
        missing = [c for c in feature_columns if c not in X.columns]
        if missing:
            raise ValueError(f"X is missing fitted feature columns: {missing}.")
        columns = feature_columns

    if not columns:
        raise ValueError("X has no feature columns after removing the timestamp column.")

    values = X.select(columns).to_numpy()
    # Arrow nulls in mixed/object tables may become Python None. Convert those
    # missing values to NaN so estimators receive a consistent missing marker.
    values = np.array(values, copy=True)
    if values.dtype == object:
        for pos in np.ndindex(values.shape):
            if values[pos] is None:
                values[pos] = np.nan
    if values.ndim != 2:
        raise ValueError(f"X must be two-dimensional, got shape {values.shape}.")
    return np.ascontiguousarray(values)


def _as_X(
    X: npt.ArrayLike | pl.DataFrame,
    timestamp_col: str | None,
) -> tuple[np.ndarray, list[str] | None, pl.Series | None]:
    if isinstance(X, pl.DataFrame):
        ts = None
        if timestamp_col is not None and timestamp_col in X.columns:
            ts = X.get_column(timestamp_col)
            _datetime_ns(ts, timestamp_col)
            feature_columns = [c for c in X.columns if c != timestamp_col]
        else:
            feature_columns = list(X.columns)
        values = _frame_values(X, feature_columns)
        return values, feature_columns, ts

    values = np.asarray(X)
    if values.ndim != 2:
        raise ValueError(f"X must be two-dimensional, got shape {values.shape}.")
    if values.shape[1] == 0:
        raise ValueError("X must contain at least one feature.")
    return np.ascontiguousarray(values), None, None


def _as_vector(
    values: npt.ArrayLike | pl.Series | pl.DataFrame,
    name: str,
    *,
    allow_null: bool = False,
    timestamps: pl.Series | None = None,
    timestamp_col: str = _TIMESTAMP_COL,
) -> np.ndarray:
    if isinstance(values, pl.DataFrame):
        value_columns = [c for c in values.columns if c != timestamp_col]
        if len(value_columns) != 1:
            raise ValueError(
                f"{name} must contain exactly one value column, optionally alongside "
                f"'{timestamp_col}'."
            )
        if timestamp_col in values.columns and timestamps is not None:
            if not _timestamp_values_equal(values.get_column(timestamp_col), timestamps):
                raise ValueError(f"{name} timestamps do not match X timestamps in row order.")
        values = values.get_column(value_columns[0])
    if isinstance(values, pl.Series):
        if values.null_count() and not allow_null:
            raise ValueError(f"{name} contains null values.")
        arr = values.to_numpy()
    else:
        arr = np.asarray(values)

    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr[:, 0]
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {arr.shape}.")
    return arr


def _check_labels(y: np.ndarray) -> None:
    if y.size == 0:
        raise ValueError("y must contain at least one label.")

    if y.dtype.kind in "fc":
        if not np.all(np.isfinite(y)):
            raise ValueError("y contains NaN or infinite labels.")
        fractional = y != np.trunc(y)
        if fractional.any():
            raise ValueError(
                "SequentialBootstrapBagging supports classification labels only, but y has "
                f"non-integer values (first: {y[fractional][0]!r}). Bin a continuous target "
                "into class labels before fitting."
            )
    elif y.dtype == object:
        for value in y:
            if value is None or (
                isinstance(value, (float, np.floating)) and not np.isfinite(value)
            ):
                raise ValueError("y contains a missing or non-finite class label.")


def _check_sample_weight(
    sample_weight: npt.ArrayLike | pl.Series | pl.DataFrame | None,
    n: int,
    timestamps: pl.Series | None = None,
    timestamp_col: str = _TIMESTAMP_COL,
) -> np.ndarray | None:
    if sample_weight is None:
        return None
    weights = _as_vector(
        sample_weight,
        "sample_weight",
        timestamps=timestamps,
        timestamp_col=timestamp_col,
    ).astype(np.float64, copy=False)
    if weights.shape != (n,):
        raise ValueError(
            f"sample_weight has shape {weights.shape} but X has {n} rows; expected length {n}."
        )
    if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
        raise ValueError("sample_weight must contain finite, non-negative values.")
    if not np.sum(weights) > 0.0:
        raise ValueError("sample_weight must have a positive sum.")
    return weights


def _timestamp_values_equal(left: pl.Series, right: pl.Series) -> bool:
    left_tz = left.dtype.time_zone if left.dtype.base_type() is pl.Datetime else None
    right_tz = right.dtype.time_zone if right.dtype.base_type() is pl.Datetime else None
    if (left_tz is None) != (right_tz is None):
        return False
    return np.array_equal(
        _datetime_ns(left, "X timestamp"),
        _datetime_ns(right, "t1.timestamp"),
    )


class SequentialBootstrapBagging:
    """Classifier ensemble whose bags are drawn by sequential bootstrap.

    ``X`` may be a Polars DataFrame or a 2-D NumPy-compatible array. For Polars,
    a column named ``timestamp`` is treated as row identity, used to validate
    alignment with ``t1``, and excluded from features. ``t1`` is a Polars
    DataFrame with ``timestamp`` (event start) and ``t1`` (event end).

    Base estimators receive NumPy arrays. The wrapper does not depend on
    scikit-learn at import time, but exposes its estimator parameter protocol
    and tags for compatibility when scikit-learn is installed.
    """

    _estimator_type = "classifier"

    def __init__(
        self,
        base_factory: Callable[[], Any],
        n_estimators: int = 10,
        sequential: bool = True,
        max_samples: int | None = None,
        seed: int | None = 0,
        oob_score: bool = False,
        timestamp_col: str | None = _TIMESTAMP_COL,
    ) -> None:
        # Keep constructor values unchanged: sklearn.clone expects this behavior.
        self.base_factory = base_factory
        self.n_estimators = n_estimators
        self.sequential = sequential
        self.max_samples = max_samples
        self.seed = seed
        self.oob_score = oob_score
        self.timestamp_col = timestamp_col

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Return a new mapping of constructor parameter names to current values.

        ``deep`` is accepted for the scikit-learn estimator protocol. Both
        values return the same flat mapping with references to parameter values.
        """
        return {name: getattr(self, name) for name in self._param_names()}

    def set_params(self, **params: Any) -> "SequentialBootstrapBagging":
        """Set declared constructor parameters and return this estimator.

        Unknown names raise ``ValueError`` before assignments. Use ``fit`` to
        train an ensemble with the new parameters.
        """
        valid = self._param_names()
        unknown = [name for name in params if name not in valid]
        if unknown:
            raise ValueError(
                f"Invalid parameter(s) {unknown} for SequentialBootstrapBagging; "
                f"valid parameters are {valid}."
            )
        for name, value in params.items():
            setattr(self, name, value)
        return self

    @classmethod
    def _param_names(cls) -> list[str]:
        return [name for name in inspect.signature(cls.__init__).parameters if name != "self"]

    def __sklearn_tags__(self) -> Any:
        from sklearn.base import BaseEstimator
        from sklearn.utils import ClassifierTags

        tags = BaseEstimator.__sklearn_tags__(self)
        tags.estimator_type = "classifier"
        tags.classifier_tags = ClassifierTags()
        tags.target_tags.required = True
        return tags

    def score(
        self,
        X: npt.ArrayLike | pl.DataFrame,
        y: npt.ArrayLike | pl.Series | pl.DataFrame,
        sample_weight: npt.ArrayLike | pl.Series | pl.DataFrame | None = None,
    ) -> float:
        """Return accuracy on ``X``, optionally weighted by observation.

        Supply one class in ``y`` and, when used, one finite non-negative
        ``sample_weight`` per row of ``X``. Weights must have a positive sum.
        Inputs are compared in row order. When both frames supply timestamps,
        the label or weight timestamps must match those of ``X`` in that order.
        """
        pred = np.asarray(self.predict(X))
        x_timestamps = (
            X.get_column(self.timestamp_col)
            if isinstance(X, pl.DataFrame)
            and self.timestamp_col is not None
            and self.timestamp_col in X.columns
            else None
        )
        y_true = _as_vector(
            y,
            "y",
            timestamps=x_timestamps,
            timestamp_col=self.timestamp_col or _TIMESTAMP_COL,
        )
        if y_true.ndim > 1 and y_true.size == pred.size:
            y_true = y_true.reshape(pred.shape)
        if y_true.shape != pred.shape:
            raise ValueError(
                f"y has shape {y_true.shape} but predict gives {pred.shape}; pass one label per row of X."
            )
        correct = pred == y_true
        if sample_weight is None:
            return float(correct.mean())
        weights = _check_sample_weight(
            sample_weight,
            correct.shape[0],
            timestamps=x_timestamps,
            timestamp_col=self.timestamp_col or _TIMESTAMP_COL,
        )
        assert weights is not None
        return float(np.average(correct, weights=weights))

    def fit(
        self,
        X: npt.ArrayLike | pl.DataFrame,
        y: npt.ArrayLike | pl.Series | pl.DataFrame,
        t1: pl.DataFrame | None = None,
        sample_weight: npt.ArrayLike | pl.Series | pl.DataFrame | None = None,
    ) -> "SequentialBootstrapBagging":
        """Fit the ensemble.

        ``t1`` is required for sequential sampling and must contain sorted,
        unique event starts in ``timestamp`` and corresponding end times in
        ``t1``. End times may be Date/Datetime values or integer positions on
        the event-start grid. If X has the configured timestamp column, its values must match
        ``t1.timestamp`` exactly. Otherwise alignment is positional.
        """
        if (
            isinstance(self.n_estimators, (bool, np.bool_))
            or not isinstance(self.n_estimators, numbers.Integral)
            or self.n_estimators < 1
        ):
            raise ValueError(f"n_estimators must be a positive integer, got {self.n_estimators!r}.")
        if not isinstance(self.sequential, (bool, np.bool_)):
            raise TypeError(f"sequential must be a bool, got {self.sequential!r}.")
        if not isinstance(self.oob_score, (bool, np.bool_)):
            raise TypeError(f"oob_score must be a bool, got {self.oob_score!r}.")
        if not callable(self.base_factory):
            raise TypeError("base_factory must be callable and return a fresh estimator.")
        if self.timestamp_col is not None and not isinstance(self.timestamp_col, str):
            raise TypeError("timestamp_col must be a column name or None.")

        Xa, feature_columns, x_timestamps = _as_X(X, self.timestamp_col)
        n = Xa.shape[0]
        if n == 0:
            raise ValueError("X must contain at least one row.")

        ya = _as_vector(
            y,
            "y",
            timestamps=x_timestamps,
            timestamp_col=self.timestamp_col or _TIMESTAMP_COL,
        )
        if ya.shape[0] != n:
            raise ValueError("X and y must have the same number of rows.")
        _check_labels(ya)
        w = _check_sample_weight(
            sample_weight,
            n,
            timestamps=x_timestamps,
            timestamp_col=self.timestamp_col or _TIMESTAMP_COL,
        )

        if self.max_samples is None:
            size = n
        else:
            ms = self.max_samples
            if (
                isinstance(ms, (str, bytes, bool, np.bool_))
                or not isinstance(ms, numbers.Real)
                or not np.isfinite(float(ms))
                or not float(ms).is_integer()
            ):
                raise ValueError(f"max_samples must be an integer >= 1, got {ms!r}.")
            size = int(ms)
        if size < 1:
            raise ValueError("max_samples must be >= 1.")

        ind = None
        if self.sequential:
            if t1 is None:
                raise ValueError("t1 is required for sequential bootstrap.")
            t1_frame = _validate_t1(t1, n)
            starts = t1_frame.get_column(_TIMESTAMP_COL)
            if x_timestamps is not None and not _timestamp_values_equal(x_timestamps, starts):
                raise ValueError(
                    "X timestamp column does not match t1.timestamp in row order; "
                    "align the tables before fitting."
                )
            ind = indicator_matrix(starts, t1_frame)

        try:
            classes = np.unique(ya)
        except TypeError as exc:
            raise ValueError("y labels must be mutually sortable for deterministic class ordering.") from exc
        if classes.size < 2:
            warnings.warn("y contains only one class; every fitted bag will be a one-class classifier.", UserWarning, stacklevel=2)

        # Keep fitted metadata local until the complete fit succeeds.
        rng = np.random.default_rng(self.seed)
        estimators: list[Any] = []
        draws_list: list[np.ndarray] = []

        try:
            for _ in range(int(self.n_estimators)):
                bag_seed = int(rng.integers(0, 2**31 - 1))
                if self.sequential:
                    assert ind is not None
                    draws = sequential_bootstrap(ind, n_samples=size, seed=bag_seed)
                else:
                    draws = np.random.default_rng(bag_seed).integers(0, n, size=size)

                estimator = self.base_factory()
                if self.oob_score and not hasattr(estimator, "predict_proba"):
                    raise ValueError(
                        "oob_score=True needs predict_proba on the base estimator; "
                        f"{type(estimator).__name__} has none."
                    )

                fit_model(
                    estimator,
                    Xa[draws],
                    ya[draws],
                    None if w is None else w[draws],
                )

                if hasattr(estimator, "predict_proba") and not hasattr(estimator, "classes_"):
                    if not np.array_equal(np.unique(ya[draws]), classes):
                        raise ValueError(
                            "a bootstrap bag saw only some classes, and the base estimator has "
                            "predict_proba but no classes_ attribute. Expose classes_ on the estimator."
                        )
                estimators.append(estimator)
                draws_list.append(np.asarray(draws, dtype=np.int64))

            # Commit fitted state only after all bags have trained successfully.
            self.estimators_ = estimators
            self.draws_ = draws_list
            self.classes_ = classes
            self.columns_ = feature_columns
            self.n_features_in_ = Xa.shape[1]
            if feature_columns is not None and all(isinstance(c, str) for c in feature_columns):
                self.feature_names_in_ = np.asarray(feature_columns, dtype=object)
            else:
                self.__dict__.pop("feature_names_in_", None)
            self.__dict__.pop("oob_decision_function_", None)
            self.__dict__.pop("oob_score_", None)

            if self.oob_score:
                self._compute_oob(Xa, ya, w)
        except Exception:
            for name in (
                "classes_",
                "estimators_",
                "draws_",
                "columns_",
                "n_features_in_",
                "feature_names_in_",
                "oob_decision_function_",
                "oob_score_",
            ):
                self.__dict__.pop(name, None)
            raise
        return self

    def _compute_oob(self, Xa: np.ndarray, ya: np.ndarray, w: np.ndarray | None) -> None:
        n = Xa.shape[0]
        n_classes = self.classes_.shape[0]
        total = np.zeros((n, n_classes), dtype=np.float64)
        n_bags = np.zeros(n, dtype=np.int64)

        for bag_no, (estimator, draws) in enumerate(zip(self.estimators_, self.draws_)):
            in_bag = np.zeros(n, dtype=bool)
            in_bag[draws] = True
            oob = np.flatnonzero(~in_bag)
            if oob.size == 0:
                continue

            probabilities = np.asarray(estimator.predict_proba(Xa[oob]), dtype=np.float64)
            columns = self._proba_columns(estimator)
            if probabilities.ndim != 2 or probabilities.shape != (oob.size, columns.size):
                raise ValueError(
                    f"bag {bag_no} predict_proba returned shape {probabilities.shape}; "
                    f"expected {(oob.size, columns.size)}."
                )
            bad = ~np.isfinite(probabilities).all(axis=1)
            if bad.any():
                raise ValueError(
                    f"bag {bag_no} returned non-finite probabilities for {int(bad.sum())} "
                    "out-of-bag rows."
                )
            block = np.zeros((oob.size, n_classes), dtype=np.float64)
            block[:, columns] = probabilities
            total[oob] += block
            n_bags[oob] += 1

        has_oob = n_bags > 0
        decision = np.full((n, n_classes), np.nan, dtype=np.float64)
        decision[has_oob] = total[has_oob] / n_bags[has_oob, None]

        missing = int((~has_oob).sum())
        if missing:
            warnings.warn(
                f"{missing} of {n} samples were in every bag and have no OOB estimate; "
                "their decision rows are NaN and they are excluded from oob_score_.",
                UserWarning,
                stacklevel=3,
            )

        predicted = self.classes_[decision[has_oob].argmax(axis=1)]
        correct = (predicted == ya[has_oob]).astype(np.float64)
        weights = np.ones(correct.shape[0], dtype=np.float64) if w is None else w[has_oob]
        denominator = weights.sum()
        if denominator > 0.0:
            score = float(np.dot(weights, correct) / denominator)
        else:
            score = float("nan")
            warnings.warn(
                "oob_score_ is NaN: no out-of-bag sample has positive weight.",
                UserWarning,
                stacklevel=3,
            )

        self.oob_decision_function_ = decision
        self.oob_score_ = score

    def _proba_columns(self, estimator: Any) -> np.ndarray:
        estimator_classes = np.asarray(getattr(estimator, "classes_", self.classes_))
        positions = np.searchsorted(self.classes_, estimator_classes)
        if np.any(positions >= self.classes_.size) or not np.array_equal(
            self.classes_[positions], estimator_classes
        ):
            raise ValueError("base estimator exposes classes_ not present in the fitted target labels.")
        return positions.astype(np.int64, copy=False)

    def _check_fitted(self) -> None:
        if not getattr(self, "estimators_", None):
            raise RuntimeError("SequentialBootstrapBagging is not fitted; call fit first.")

    def _predict_array(self, X: npt.ArrayLike | pl.DataFrame) -> np.ndarray:
        if isinstance(X, pl.DataFrame):
            timestamp_col = self.timestamp_col
            feature_frame = X.drop(timestamp_col) if timestamp_col is not None and timestamp_col in X.columns else X
            fitted_columns = getattr(self, "columns_", None)
            if fitted_columns is not None:
                missing = [c for c in fitted_columns if c not in feature_frame.columns]
                extra = [c for c in feature_frame.columns if c not in fitted_columns]
                if missing or extra:
                    raise ValueError(
                        f"X columns do not match the fitted features: missing {missing}, extra {extra}."
                    )
                feature_frame = feature_frame.select(fitted_columns)
            elif feature_frame.columns != [str(i) for i in range(feature_frame.width)]:
                warnings.warn(
                    "X has named Polars columns but the model was fitted without feature names; "
                    "column order is taken as given.",
                    UserWarning,
                    stacklevel=3,
                )
            return _frame_values(feature_frame, list(feature_frame.columns))

        values = np.asarray(X)
        if values.ndim != 2:
            raise ValueError(f"X must be two-dimensional, got shape {values.shape}.")
        if hasattr(self, "n_features_in_") and values.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {values.shape[1]} features; the estimator was fitted with {self.n_features_in_}."
            )
        return np.ascontiguousarray(values)

    def predict_proba(self, X: npt.ArrayLike | pl.DataFrame) -> np.ndarray:
        """Average class probabilities; columns follow ``classes_``."""
        self._check_fitted()
        values = self._predict_array(X)
        total = np.zeros((values.shape[0], self.classes_.shape[0]), dtype=np.float64)

        for estimator in self.estimators_:
            if not hasattr(estimator, "predict_proba"):
                raise AttributeError("at least one base estimator has no predict_proba.")
            probabilities = np.asarray(estimator.predict_proba(values), dtype=np.float64)
            columns = self._proba_columns(estimator)
            if probabilities.ndim != 2 or probabilities.shape != (values.shape[0], columns.size):
                raise ValueError(
                    f"{type(estimator).__name__}.predict_proba returned shape {probabilities.shape}; "
                    f"expected {(values.shape[0], columns.size)}."
                )
            if not np.all(np.isfinite(probabilities)):
                raise ValueError("a base estimator returned non-finite class probabilities.")
            total[:, columns] += probabilities

        return total / len(self.estimators_)

    def predict(self, X: npt.ArrayLike | pl.DataFrame) -> np.ndarray:
        """Predict by averaged probabilities or, if unavailable, majority vote."""
        self._check_fitted()
        if all(hasattr(estimator, "predict_proba") for estimator in self.estimators_):
            probabilities = self.predict_proba(X)
            return self.classes_[probabilities.argmax(axis=1)]

        values = self._predict_array(X)
        votes = np.stack([np.asarray(estimator.predict(values)) for estimator in self.estimators_])
        out = np.empty(values.shape[0], dtype=self.classes_.dtype)
        for i in range(values.shape[0]):
            labels, counts = np.unique(votes[:, i], return_counts=True)
            out[i] = labels[counts.argmax()]
        return out
