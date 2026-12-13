"""Numeric parsing helpers shared by the SFT, RL, and evaluation builders."""

from __future__ import annotations

import math
from numbers import Real


def finite_float(value: object, *, numbers_only: bool = False) -> float | None:
    """Return ``float(value)`` if it is finite, otherwise ``None``.

    By default anything ``float()`` accepts is converted, including booleans
    and numeric strings. With ``numbers_only=True``, booleans and values that
    are not ``numbers.Real`` instances (e.g. strings) also return ``None``.
    """

    if numbers_only and (isinstance(value, bool) or not isinstance(value, Real)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def finite_integer(value: object, *, numbers_only: bool = False) -> int | None:
    """Return ``finite_float(value)`` as an ``int`` if it is integer-valued, otherwise ``None``."""

    number = finite_float(value, numbers_only=numbers_only)
    if number is None or not number.is_integer():
        return None
    return int(number)


def require_finite(value: object, label: str, *, numbers_only: bool = False) -> float:
    """Return ``finite_float(value)`` or raise ``ValueError`` naming ``label``."""

    number = finite_float(value, numbers_only=numbers_only)
    if number is None:
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    return number
