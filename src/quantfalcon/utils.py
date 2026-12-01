from __future__ import annotations

import datetime
import numbers
from decimal import Decimal
from typing import Any

import numpy as np
import polars as pl


def _require_type(value: Any, name: str, kind: type) -> None:
    if not isinstance(value, kind):
        raise TypeError(
            f"{name} must be a Polars {kind.__name__}, "
            f"got {type(value).__name__}."
        )


def _require_real_values(name: str, raw: pl.Series) -> None:
    _require_type(raw, name, pl.Series)

    if raw.dtype.is_numeric() and raw.dtype != pl.Boolean:
        if raw.null_count():
            raise ValueError(
                f"{name} must be real numbers, got NoneType None."
            )
        return

    for value in raw.to_list():
        if (
            value is None
            or isinstance(value, (str, bytes, bool, np.bool_))
            or not isinstance(value, (numbers.Real, Decimal))
        ):
            raise ValueError(
                f"{name} must be real numbers, "
                f"got {type(value).__name__} {value!r}."
            )


def _holds_datetimes(index: pl.Series) -> bool:
    if index.dtype != pl.Object or len(index) == 0:
        return False

    return all(
        value is None or isinstance(value, datetime.datetime)
        for value in index.to_list()
    )


def _is_aware_datetime(value: datetime.datetime) -> bool:
    return (
        value.tzinfo is not None
        and value.utcoffset() is not None
    )


def _is_datetime_series(series: pl.Series) -> bool:
    return series.dtype.base_type() is pl.Datetime


def as_datetime_series(index: pl.Series) -> pl.Series:
    """Normalize a Polars Object series of Python datetimes when possible.

    Datetime columns are returned as supplied. Object-dtype Python datetimes
    convert to nanosecond Datetime, retaining nulls and a common timezone when representable.
    All-aware datetimes with different zones are converted to UTC. Mixed aware
    and naive datetimes and other unsupported inputs retain their original dtype.
    """
    if _is_datetime_series(index) or not _holds_datetimes(index):
        return index

    values = index.to_list()

    non_null = [
        value for value in values
        if value is not None
    ]

    if non_null and all(
        _is_aware_datetime(value)
        for value in non_null
    ):
        tz = non_null[0].tzinfo

        if all(value.tzinfo == tz for value in non_null):
            try:
                return pl.Series(
                    index.name,
                    values,
                    dtype=pl.Datetime("ns", time_zone=tz)
                )
            except (TypeError, ValueError):
                pass

        values = [
            value.astimezone(datetime.timezone.utc)
            if value is not None else None
            for value in values
        ]

        return pl.Series(
            index.name,
            values,
            dtype=pl.Datetime("ns", time_zone="UTC")
        )

    if any(
        _is_aware_datetime(value)
        for value in non_null
    ):
        return index

    try:
        return pl.Series(
            index.name,
            values,
            dtype=pl.Datetime("ns")
        )
    except (TypeError, ValueError):
        return index


def index_tz(index: pl.Series) -> str | None:
    """Return the timezone name after :func:`as_datetime_series`, or ``None`` without one."""
    index = as_datetime_series(index)

    if _is_datetime_series(index):
        return index.dtype.time_zone

    return None


def _same_index(a: pl.Series, b: pl.Series) -> bool:
    a = as_datetime_series(a)
    b = as_datetime_series(b)

    if _is_datetime_series(a) and _is_datetime_series(b):
        a_tz = a.dtype.time_zone
        b_tz = b.dtype.time_zone

        if (a_tz is None) != (b_tz is None):
            return False

        if a_tz is not None and b_tz is not None:
            a = a.dt.convert_time_zone("UTC")
            b = b.dt.convert_time_zone("UTC")

        a = a.dt.cast_time_unit("ns")
        b = b.dt.cast_time_unit("ns")

        return a.equals(
            b,
            check_dtypes=True,
            check_names=False,
            null_equal=True
        )

    return a.equals(
        b,
        check_dtypes=False,
        check_names=False,
        null_equal=True
    )


def tz_mismatch_message(
    a: pl.Series,
    b: pl.Series,
    a_name: str,
    b_name: str
) -> str | None:
    """Explain a mismatch between timezone-aware and timezone-less inputs.

    ``a_name`` and ``b_name`` identify the two series in the message. Matching
    awareness returns ``None``, including aware series with different timezones.
    """
    a_tz = index_tz(a)
    b_tz = index_tz(b)

    if (a_tz is None) == (b_tz is None):
        return None

    if a_tz is None:
        return (
            f"{a_name} is tz-naive and {b_name} is tz-aware ({b_tz}); "
            f"localize or convert {a_name} before calling."
        )

    return (
        f"{a_name} is tz-aware ({a_tz}) and {b_name} is tz-naive; "
        f"localize or convert {b_name} before calling."
    )
