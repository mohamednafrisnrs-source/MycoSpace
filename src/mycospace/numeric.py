"""Decimal helpers. Floats are rejected to keep volume arithmetic exact."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation

DecimalLike = Decimal | int | str


def to_decimal(value: DecimalLike, field: str = "value") -> Decimal:
    """Convert ``value`` to a finite Decimal.

    ``float`` is rejected on purpose: ``Decimal(0.1)`` is not ``0.1``.
    ``bool`` is rejected because it is an ``int`` subclass and almost always a bug.
    """
    if isinstance(value, bool) or isinstance(value, float):
        raise TypeError(f"{field} must be Decimal, int or str, not {type(value).__name__}")
    if isinstance(value, Decimal):
        result = value
    elif isinstance(value, (int, str)):
        try:
            result = Decimal(value)
        except InvalidOperation as exc:
            raise ValueError(f"{field} is not a valid decimal: {value!r}") from exc
    else:
        raise TypeError(f"{field} must be Decimal, int or str, not {type(value).__name__}")
    if not result.is_finite():
        raise ValueError(f"{field} must be finite, got {value!r}")
    return result
