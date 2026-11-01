"""Measured inputs for numerical radio calls.

A template only speaks a number that arrives as a Reading from validated telemetry
or an approved prediction. Bare floats are refused so nothing is invented here.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from .numbers import NumberError, to_decimal

PRODUCTION_SOURCES = frozenset({"telemetry", "prediction"})
PREVIEW_SOURCE = "preview"


class ReadingError(ValueError):
    pass


@dataclass(frozen=True)
class Reading:
    quantity: str
    value: int | float | Decimal
    unit: str
    source: str
    validated: bool
    reference: str | None = None


@dataclass(frozen=True)
class Slot:
    name: str
    quantity: str
    unit: str
    minimum: Decimal
    maximum: Decimal
    integer: bool = False


def checked_value(reading, slot: Slot, *, allow_preview: bool) -> Decimal:
    if not isinstance(reading, Reading):
        raise ReadingError(
            f"{slot.name} must be a Reading from validated telemetry or an approved prediction, "
            f"not a bare {type(reading).__name__}."
        )
    allowed = PRODUCTION_SOURCES | ({PREVIEW_SOURCE} if allow_preview else set())
    if reading.source not in allowed:
        if reading.source == PREVIEW_SOURCE:
            raise ReadingError(f"{slot.name} is a preview value. Preview values are refused outside preview mode.")
        raise ReadingError(f"{slot.name} source {reading.source!r} is not telemetry or an approved prediction.")
    if reading.validated is not True:
        raise ReadingError(f"{slot.name} has not been validated upstream, so it is not spoken.")
    if reading.quantity != slot.quantity:
        raise ReadingError(f"{slot.name} expects {slot.quantity}, got {reading.quantity}.")
    if reading.unit != slot.unit:
        raise ReadingError(f"{slot.name} expects {slot.unit}, got {reading.unit}.")
    try:
        value = to_decimal(reading.value)
    except NumberError as exc:
        raise ReadingError(f"{slot.name}: {exc}") from exc
    if slot.integer and value != value.to_integral_value():
        raise ReadingError(f"{slot.name} must be a whole number, got {reading.value}.")
    if value < slot.minimum or value > slot.maximum:
        raise ReadingError(
            f"{slot.name} value {reading.value} is outside the plausible range "
            f"{slot.minimum} to {slot.maximum} {slot.unit}."
        )
    return value
