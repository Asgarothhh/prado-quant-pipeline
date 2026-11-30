from __future__ import annotations

from typing import Callable, TypeVar

import numba


F = TypeVar("F", bound=Callable)

_all__ = ["jit", "pjit"]


def jit(func: F) -> F:
    return numba.njit(cache=True, nogil=True)(func)


def pjit(func: F) -> F:
    return numba.njit(cache=True, nogil=True, parallel=True)(func)
    