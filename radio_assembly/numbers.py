"""Deterministic number formatting for spoken British English radio calls."""

from __future__ import annotations

import math
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

ONES = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
)
TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")


class NumberError(ValueError):
    pass


def to_decimal(value) -> Decimal:
    """Exact decimal for a measured value. Floats use their shortest repr, so 2.4 stays 2.4."""
    if isinstance(value, bool):
        raise NumberError("A boolean is not a measurement.")
    if isinstance(value, Decimal):
        result = value
    elif isinstance(value, int):
        result = Decimal(value)
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise NumberError("The value is not finite.")
        result = Decimal(repr(value))
    else:
        raise NumberError(f"{type(value).__name__} is not a numeric measurement.")
    if not result.is_finite():
        raise NumberError("The value is not finite.")
    return result


def round_to(value: Decimal, places: int) -> Decimal:
    quantum = Decimal(1).scaleb(-places)
    try:
        return value.quantize(quantum, rounding=ROUND_HALF_UP)
    except InvalidOperation as exc:
        raise NumberError(f"{value} cannot be rounded to {places} places.") from exc


def integer_words(number: int) -> str:
    """British wording, e.g. 23 -> twenty-three, 105 -> one hundred and five."""
    if isinstance(number, bool) or not isinstance(number, int):
        raise NumberError("integer_words needs an int.")
    if number < 0:
        return "minus " + integer_words(-number)
    if number < 20:
        return ONES[number]
    if number < 100:
        tens, ones = divmod(number, 10)
        return TENS[tens] + ("-" + ONES[ones] if ones else "")
    if number < 1000:
        hundreds, rest = divmod(number, 100)
        head = ONES[hundreds] + " hundred"
        return head + (" and " + integer_words(rest) if rest else "")
    if number < 1_000_000:
        thousands, rest = divmod(number, 1000)
        head = integer_words(thousands) + " thousand"
        if not rest:
            return head
        joiner = " and " if rest < 100 else " "
        return head + joiner + integer_words(rest)
    raise NumberError("Numbers of a million or more are not spoken by this library.")


def decimal_words(value: Decimal, places: int = 1) -> str:
    """2.4 -> two point four. Digits after the point are read one by one."""
    rounded = round_to(value, places)
    sign = "minus " if rounded < 0 else ""
    text = format(abs(rounded), "f")
    whole, _, fraction = text.partition(".")
    fraction = fraction.ljust(places, "0")[:places]
    spoken = integer_words(int(whole))
    if places:
        spoken += " point " + " ".join(ONES[int(digit)] for digit in fraction)
    return sign + spoken


def display_integer(number: int) -> str:
    """Written style for transcripts: words below ten, digits from ten."""
    if 0 <= number < 10:
        return ONES[number]
    return str(number)


def display_decimal(value: Decimal, places: int = 1) -> str:
    return format(round_to(value, places), "f")
