from __future__ import annotations

from typing import Callable, TypeVar

import numba


F = TypeVar("F", bound=Callable)

__all__ = ["jit", "pjit"]


def jit(func: F) -> F:
    """Decorate a Numba-compatible function for cached nopython execution without the GIL."""
    return numba.njit(cache=True, nogil=True)(func)


def pjit(func: F) -> F:
    """Decorate as :func:`jit` with Numba parallel transforms enabled, including ``prange`` loops."""
    return numba.njit(cache=True, nogil=True, parallel=True)(func)
