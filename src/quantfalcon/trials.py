"""Trial registry for recording strategy trials and computing PBO/DSR.

Each trial is registered with its parameters and a one-dimensional series of
per-period returns. Returns may be supplied as a NumPy array, a Python numeric
sequence, or a Polars Series. The registry stores an immutable float64 NumPy
copy; PBO and DSR calculations therefore keep the same NumPy-based numerical
interface as the underlying quantowl implementations.

Polars is optional and is imported only by :meth:`TrialRegistry.performance_frame`.
The return series of different trials are aligned by POSITION, not by timestamp.
Callers must align them to the same observation grid before registering them.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, Union, cast

import numpy as np
from scipy.stats import kurtosis, skew

from .pbo import PBOResult, probability_of_backtest_overfitting
from .stats import deflated_sharpe_ratio, sharpe_ratio

__all__ = ["TrialRecord", "TrialRegistry"]

ParamValue = Union[str, int, float, bool, None]
ParamsInput = Union[Mapping[str, ParamValue], Sequence[tuple[str, ParamValue]]]


class PolarsSeriesLike(Protocol):
    """Minimal structural interface used for an optional Polars Series input."""

    dtype: Any

    def null_count(self) -> int:
        """Return the number of missing entries in the return series."""
        ...

    def to_numpy(self) -> np.ndarray:
        """Return the underlying one-dimensional observations in row order as a NumPy array."""
        ...


ReturnsInput = Union[np.ndarray, Sequence[float], PolarsSeriesLike]

_FORMAT_VERSION = 1


@dataclass(frozen=True, eq=False)
class TrialRecord:
    """One registered trial: a name, its parameters and its return series.

    ``returns`` is converted to a private, read-only 1-D float64 array during
    construction. A Polars Series is accepted as input but is not retained.
    """

    name: str
    params: ParamsInput
    returns: ReturnsInput

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _check_name(self.name))
        object.__setattr__(self, "params", _check_params(self.params))
        object.__setattr__(self, "returns", _check_returns(self.returns, self.name))

    @property
    def params_dict(self) -> dict[str, ParamValue]:
        """Parameters as a new dict. Mutating it does not change the record."""
        return dict(cast(tuple[tuple[str, ParamValue], ...], self.params))

    def _key(self) -> tuple[str, tuple[tuple[str, str, ParamValue], ...], bytes]:
        # Python considers 1, 1.0 and True equal; the type name preserves the
        # distinction between parameter values supplied by the researcher.
        pairs = cast(tuple[tuple[str, ParamValue], ...], self.params)
        params = tuple((key, type(value).__name__, value) for key, value in pairs)
        return self.name, params, _returns_key(cast(np.ndarray, self.returns))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TrialRecord):
            return NotImplemented
        return self._key() == other._key()

    def __hash__(self) -> int:
        return hash(self._key())

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible dictionary using format version 1."""
        return {
            "format": _FORMAT_VERSION,
            "name": self.name,
            "params": self.params_dict,
            "returns": [float(value) for value in cast(np.ndarray, self.returns)],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TrialRecord:
        """Rebuild a record from :meth:`to_dict` output, validating all fields."""
        data = _require_mapping(data, "trial record")
        _check_format(data, "trial record")
        return cls(
            name=_get(data, "name", "trial record"),
            params=_get(data, "params", "trial record"),
            returns=_get(data, "returns", "trial record"),
        )


class TrialRegistry:
    """Ordered registry of trials used to build PBO and DSR inputs.

    Return observations are aligned by row position. Equal lengths are checked
    when a performance matrix is built, but timestamps are not stored or aligned.
    """

    def __init__(self) -> None:
        self._records: list[TrialRecord] = []
        self._names: set[str] = set()

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TrialRegistry):
            return NotImplemented
        return self._records == other._records

    @property
    def n_trials(self) -> int:
        """Number of registered trials; this is N in PBO and DSR."""
        return len(self._records)

    @property
    def records(self) -> tuple[TrialRecord, ...]:
        """Snapshot of registered trials in registration order."""
        return tuple(self._records)

    def record(self, name: str, params: ParamsInput, returns: ReturnsInput) -> TrialRecord:
        """Validate and register one trial, then return its immutable record.

        ``returns`` may be a NumPy array, a Python numeric sequence, or a
        one-dimensional Polars Series. A Polars Series is converted to NumPy
        immediately, so no Polars object is retained in the registry.
        """
        rec = TrialRecord(name=name, params=params, returns=returns)
        self._add(rec)
        return rec

    def _add(self, rec: TrialRecord) -> None:
        if rec.name in self._names:
            raise ValueError(f"trial name {rec.name!r} is already registered")
        self._records.append(rec)
        self._names.add(rec.name)

    def _return_length(self) -> int:
        if not self._records:
            raise ValueError("the registry contains no trials")
        first = self._records[0]
        length = cast(np.ndarray, first.returns).size
        for rec in self._records[1:]:
            current = cast(np.ndarray, rec.returns).size
            if current != length:
                raise ValueError(
                    f"trial {rec.name!r} has {current} returns, but trial {first.name!r} "
                    f"has {length}; all trials must have the same length"
                )
        return length

    def performance_matrix(self) -> np.ndarray:
        """Return the finite ``(T, N)`` float64 matrix in registration order.

        Requires at least two trials and equal return-series lengths. Columns
        are positionally aligned; the registry cannot verify timestamp equality.
        """
        if self.n_trials < 2:
            raise ValueError(
                f"performance_matrix needs at least 2 trials, have {self.n_trials}"
            )
        self._return_length()
        return np.column_stack(
            [cast(np.ndarray, rec.returns) for rec in self._records]
        )

    def performance_frame(self) -> Any:
        """Return the performance matrix as a Polars DataFrame.

        Each trial name becomes a column. Polars is imported lazily; this method
        raises ImportError when the optional dependency is unavailable.
        """
        try:
            import polars as pl
        except ImportError as exc:
            raise ImportError(
                "Polars is required for performance_frame(); install it with: pip install polars"
            ) from exc

        matrix = self.performance_matrix()
        return pl.DataFrame(
            {
                rec.name: matrix[:, i]
                for i, rec in enumerate(self._records)
            }
        )

    def pbo(self, n_partitions: int = 16) -> PBOResult:
        """Compute PBO from the registered return matrix; N is registry.n_trials."""
        return probability_of_backtest_overfitting(
            self.performance_matrix(), n_partitions=n_partitions
        )

    def deflated_sharpe(self, n_obs: int | None = None) -> float:
        """Compute the deflated Sharpe ratio of the best registered trial.

        The best trial maximises non-annualised Sharpe ratio; ties favour the
        earlier registration. The variance of Sharpe ratios uses ``ddof=1``.
        Skewness and non-excess kurtosis are computed on the selected returns.
        An all-zero return series uses the normal reference values (0, 3).
        """
        if self.n_trials == 0:
            raise ValueError("deflated_sharpe needs at least one registered trial")

        sharpe_values = np.array(
            [
                sharpe_ratio(cast(np.ndarray, rec.returns), annualize=False)
                for rec in self._records
            ],
            dtype=np.float64,
        )
        not_finite = np.flatnonzero(~np.isfinite(sharpe_values))
        if not_finite.size:
            name = self._records[int(not_finite[0])].name
            raise ValueError(
                f"trial {name!r} has zero return variance, so its Sharpe ratio is not "
                "finite and the deflated Sharpe ratio is undefined"
            )

        best = int(np.argmax(sharpe_values))
        selected = cast(np.ndarray, self._records[best].returns)
        var_sr = float(np.var(sharpe_values, ddof=1)) if self.n_trials > 1 else 0.0

        if np.all(selected == 0.0):
            skewness, non_excess_kurtosis = 0.0, 3.0
        else:
            skewness = float(skew(selected))
            non_excess_kurtosis = float(kurtosis(selected, fisher=False))

        observations = selected.size if n_obs is None else n_obs
        return deflated_sharpe_ratio(
            float(sharpe_values[best]),
            self.n_trials,
            var_sr,
            observations,
            skewness,
            non_excess_kurtosis,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible dictionary with trials in registration order."""
        return {
            "format": _FORMAT_VERSION,
            "trials": [rec.to_dict() for rec in self._records],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TrialRegistry:
        """Rebuild a registry, rejecting malformed records and duplicate names."""
        data = _require_mapping(data, "trial registry")
        _check_format(data, "trial registry")
        trials = _get(data, "trials", "trial registry")
        if not isinstance(trials, list):
            raise ValueError("trial registry 'trials' must be a list")
        registry = cls()
        for item in trials:
            registry._add(TrialRecord.from_dict(item))
        return registry

    def to_json(self) -> str:
        """Serialise to JSON; Python's float representation preserves round trips."""
        return json.dumps(self.to_dict(), indent=2, allow_nan=False)

    @classmethod
    def from_json(cls, text: str) -> TrialRegistry:
        """Parse JSON produced by :meth:`to_json`."""
        return cls.from_dict(json.loads(text))


def _returns_key(returns: np.ndarray) -> bytes:
    # Normalise -0.0 to +0.0. Returns are finite, so NaN canonicalisation is
    # not needed, but retaining the expression also makes the key robust if
    # the storage policy is ever deliberately widened.
    canonical = np.where(np.isnan(returns), np.nan, returns + 0.0)
    return canonical.tobytes()


def _check_name(name: Any) -> str:
    if not isinstance(name, str):
        raise ValueError(f"trial name must be a str, got {type(name).__name__}")
    stripped = name.strip()
    if not stripped:
        raise ValueError("trial name must be non-empty")
    return stripped


def _check_params(params: Any) -> tuple[tuple[str, ParamValue], ...]:
    if isinstance(params, Mapping):
        pairs = list(params.items())
    else:
        try:
            items = list(params)
        except TypeError as exc:
            raise ValueError(
                "params must be a mapping or an iterable of (key, value) pairs"
            ) from exc
        pairs = []
        for item in items:
            # Strings of length two must not be interpreted as (key, value).
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise ValueError(
                    "params must be a mapping or an iterable of (key, value) pairs; "
                    f"got item {item!r}"
                )
            pairs.append((item[0], item[1]))

    checked: list[tuple[str, ParamValue]] = []
    seen: set[str] = set()
    for key, value in pairs:
        if not isinstance(key, str) or not key:
            raise ValueError(f"param keys must be non-empty str, got {key!r}")
        if key in seen:
            raise ValueError(f"duplicate param key {key!r}")
        seen.add(key)
        checked.append((key, _check_param_value(key, value)))
    checked.sort(key=lambda pair: pair[0])
    return tuple(checked)


def _check_param_value(key: str, value: Any) -> ParamValue:
    if value is None:
        return None
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"param {key!r} must be finite, got {value!r}")
        return float(value)
    if isinstance(value, str):
        return str(value)
    raise ValueError(
        f"param {key!r} must be str, int, float, bool or None, got {type(value).__name__}"
    )


def _is_polars_series(value: Any) -> bool:
    """Recognise Polars Series without importing Polars for ordinary inputs."""
    cls = type(value)
    return cls.__name__ == "Series" and cls.__module__.split(".", 1)[0] == "polars"


def _check_returns(returns: Any, name: str) -> np.ndarray:
    """Return a validated private, read-only float64 copy of one return series."""
    if _is_polars_series(returns):
        dtype = returns.dtype
        is_numeric = getattr(dtype, "is_numeric", None)
        if not callable(is_numeric) or not is_numeric():
            raise ValueError(
                f"trial {name!r}: Polars returns must have a numeric dtype, got {dtype}"
            )
        if returns.null_count() > 0:
            raise ValueError(f"trial {name!r}: returns contain null values")
        try:
            arr = np.asarray(returns.to_numpy(), dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                f"trial {name!r}: returns must be a sequence of real numbers"
            ) from exc
    else:
        ndim = getattr(returns, "ndim", None)
        if ndim is not None and ndim != 1:
            raise ValueError(f"returns must be 1-D, got shape {tuple(returns.shape)}")
        try:
            items = list(returns)
        except TypeError as exc:
            raise ValueError(
                f"trial {name!r}: returns must be a sequence of real numbers"
            ) from exc
        for item in items:
            # Avoid silently converting strings and booleans to numeric returns.
            if isinstance(item, (str, bytes, bool, np.bool_)):
                raise ValueError(
                    f"trial {name!r}: returns must be real numbers, got "
                    f"{type(item).__name__} {item!r}"
                )
        try:
            arr = np.asarray(returns, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                "returns must be a sequence of real numbers"
            ) from exc

    if arr.ndim != 1:
        raise ValueError(f"returns must be 1-D, got shape {arr.shape}")
    if arr.size < 2:
        raise ValueError(f"returns must have at least 2 observations, got {arr.size}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("returns must contain only finite values")

    # Always copy: the registry must not retain a view of caller-owned memory.
    stored = np.array(arr, dtype=np.float64, copy=True)
    stored.setflags(write=False)
    return stored


def _require_mapping(data: Any, what: str) -> Mapping[str, Any]:
    if not isinstance(data, Mapping):
        raise ValueError(f"{what} must be a mapping, got {type(data).__name__}")
    return data


def _check_format(data: Mapping[str, Any], what: str) -> None:
    fmt = data.get("format")
    if type(fmt) is not int or fmt != _FORMAT_VERSION:
        raise ValueError(
            f"unsupported {what} format {fmt!r}; this version reads format {_FORMAT_VERSION}"
        )


def _get(data: Mapping[str, Any], key: str, what: str) -> Any:
    if key not in data:
        raise ValueError(f"{what} is missing key {key!r}")
    return data[key]
