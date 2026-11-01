"""Numerical radio templates.

A template turns validated readings into an ordered list of fragment ids plus the
exact sentence they speak. It does not decide whether the call should be made.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_FLOOR, Decimal
from typing import Callable

from .numbers import display_decimal, display_integer, integer_words, round_to
from .readings import Reading, ReadingError, Slot, checked_value
from .vocabulary import (
    fuel_laps_id,
    fuel_laps_text,
    fuel_margin_id,
    fuel_margin_text,
    fuel_short_id,
    fuel_short_text,
    int_end_id,
    laps_remaining_id,
    laps_remaining_text,
    percent_id,
    percent_text,
    seconds_id,
    seconds_per_lap_id,
    seconds_per_lap_text,
    seconds_text,
    spoken_join,
    tenths_per_lap_id,
    tenths_per_lap_text,
    window_id,
    window_text,
)

D = Decimal


@dataclass(frozen=True)
class Token:
    fragment_id: str
    text: str


@dataclass(frozen=True)
class SentencePlan:
    template_id: str
    tokens: tuple[Token, ...]
    display_text: str
    spoken_text: str
    values: tuple[tuple[str, dict], ...]

    @property
    def fragment_ids(self) -> tuple[str, ...]:
        return tuple(token.fragment_id for token in self.tokens)


@dataclass(frozen=True)
class Template:
    id: str
    description: str
    slots: tuple[Slot, ...]
    build: Callable[[dict[str, Decimal]], tuple[list[Token], str, dict[str, Decimal]]]


def _amount(value: Decimal, *, slot: str, allow_zero: bool) -> tuple[Decimal, str]:
    """One decimal below ten, whole numbers from ten, e.g. 2.4 or 12."""
    tenths = round_to(value, 1)
    if tenths == 0 and not allow_zero:
        raise ReadingError(f"{slot} rounds to zero at 0.1 resolution, so it is not spoken.")
    if tenths < 10:
        return tenths, display_decimal(tenths, 1)
    whole = round_to(value, 0)
    return whole, str(int(whole))


def _gap(prefix_id: str, prefix_text: str):
    def build(values):
        spoken, shown = _amount(values["gap"], slot="gap", allow_zero=False)
        tokens = [Token(prefix_id, prefix_text), Token(seconds_id(spoken), seconds_text(spoken))]
        return tokens, f"{prefix_text} {shown} seconds.", {"gap": spoken}

    return build


def _rate(prefix_id: str, prefix_text: str):
    def build(values):
        tenths = round_to(values["rate"], 1)
        if tenths == 0:
            raise ReadingError("rate rounds to zero at 0.1 resolution, so it is not spoken.")
        if tenths < 1:
            count = int(tenths * 10)
            text = tenths_per_lap_text(count)
            tokens = [Token(prefix_id, prefix_text), Token(tenths_per_lap_id(count), text)]
            return tokens, f"{prefix_text} {text}", {"rate": tenths}
        tokens = [Token(prefix_id, prefix_text), Token(seconds_per_lap_id(tenths), seconds_per_lap_text(tenths))]
        return tokens, f"{prefix_text} {display_decimal(tenths)} seconds per lap.", {"rate": tenths}

    return build


def _over_laps(verb_id: str, verb_text: str):
    def build(values):
        spoken, shown = _amount(values["time"], slot="time", allow_zero=False)
        laps = int(values["laps"])
        window = window_text(laps)
        tokens = [
            Token(window_id(laps), window),
            Token(verb_id, verb_text),
            Token(seconds_id(spoken), seconds_text(spoken)),
        ]
        display = f"Over the last {display_integer(laps)} laps, {verb_text} {shown} seconds."
        return tokens, display, {"time": spoken, "laps": D(laps)}

    return build


def _fuel_laps_left(values):
    """Rounded down: telling the driver there is more fuel than measured is never acceptable.

    Below one lap the existing FUEL_007 message is used, not a kilogram figure and not "zero more laps".
    """
    laps = int(values["laps"].to_integral_value(rounding=ROUND_FLOOR))
    if laps < 1:
        text = "Fuel is critical. Save fuel now."
        return [Token("FUEL_007", text)], text, {"laps": D(0)}
    text = fuel_laps_text(laps)
    display = f"We have fuel for {display_integer(laps)} more {'lap' if laps == 1 else 'laps'}."
    return [Token("P_FUEL_FOR", "We have fuel for"), Token(fuel_laps_id(laps), text)], display, {"laps": D(laps)}


def _fuel_margin(values):
    """Rounded toward less fuel, so a surplus is never overstated and a deficit never understated."""
    margin = values["margin"].quantize(D("0.1"), rounding=ROUND_FLOOR)
    if margin == 0:
        return [Token("P_FUEL_ON_TARGET", "Fuel is right on target.")], "Fuel is right on target.", {"margin": margin}
    size = abs(margin)
    if margin > 0:
        tokens = [Token("P_FUEL_MARGIN_PLUS", "Fuel margin is plus"), Token(fuel_margin_id(size), fuel_margin_text(size))]
        return tokens, f"Fuel margin is plus {display_decimal(size)} laps.", {"margin": margin}
    tokens = [Token("P_WE_ARE", "We are"), Token(fuel_short_id(size), fuel_short_text(size))]
    return tokens, f"We are {display_decimal(size)} laps short on fuel.", {"margin": margin}


def _tyre_wear(values):
    whole = round_to(values["wear"], 0)
    number = int(whole)
    tokens = [Token("P_TYRE_WEAR_IS", "Tyre wear is"), Token(percent_id(number), percent_text(number))]
    return tokens, f"Tyre wear is {number} percent.", {"wear": whole}


def _pit_window(values):
    lap = int(values["lap"])
    tokens = [
        Token("P_PIT_WINDOW_OPENS_ON_LAP", "Pit window opens on lap"),
        Token(int_end_id(lap), integer_words(lap) + "."),
    ]
    return tokens, f"Pit window opens on lap {lap}.", {"lap": D(lap)}


def _laps_remaining(values):
    laps = int(values["laps"])
    shown = display_integer(laps)
    display = f"{shown[:1].upper()}{shown[1:]} {'lap' if laps == 1 else 'laps'} remaining."
    return [Token(laps_remaining_id(laps), laps_remaining_text(laps))], display, {"laps": D(laps)}


def _slot(name, quantity, unit, minimum, maximum, integer=False) -> Slot:
    return Slot(name, quantity, unit, D(str(minimum)), D(str(maximum)), integer)


TEMPLATES: dict[str, Template] = {
    template.id: template
    for template in (
        Template(
            "GAP_AHEAD",
            "Gap to the car ahead.",
            (_slot("gap", "gap_ahead", "s", 0, 600),),
            _gap("P_GAP_AHEAD_IS", "Gap ahead is"),
        ),
        Template(
            "GAP_BEHIND",
            "Gap to the car behind.",
            (_slot("gap", "gap_behind", "s", 0, 600),),
            _gap("P_GAP_BEHIND_IS", "Gap behind is"),
        ),
        Template(
            "PACE_GAIN_RATE",
            "Time gained per lap on the reference car.",
            (_slot("rate", "time_gained_per_lap", "s/lap", 0, 5),),
            _rate("P_YOURE_GAINING", "You're gaining"),
        ),
        Template(
            "PACE_LOSS_RATE",
            "Time lost per lap to the reference car.",
            (_slot("rate", "time_lost_per_lap", "s/lap", 0, 5),),
            _rate("P_YOURE_LOSING", "You're losing"),
        ),
        Template(
            "GAINED_OVER_LAPS",
            "Time gained over a window of recent laps.",
            (
                _slot("time", "time_gained_over_window", "s", 0, 600),
                _slot("laps", "window_laps", "laps", 2, 100, integer=True),
            ),
            _over_laps("P_YOUVE_GAINED_AFTER", "you've gained"),
        ),
        Template(
            "LOST_OVER_LAPS",
            "Time lost over a window of recent laps.",
            (
                _slot("time", "time_lost_over_window", "s", 0, 600),
                _slot("laps", "window_laps", "laps", 2, 100, integer=True),
            ),
            _over_laps("P_YOUVE_LOST_AFTER", "you've lost"),
        ),
        Template(
            "FUEL_LAPS_LEFT",
            "Laps the fuel in the tank lasts at the measured burn rate (strategy_sim fuel_laps_left).",
            (_slot("laps", "fuel_laps_left", "laps", 0, 100),),
            _fuel_laps_left,
        ),
        Template(
            "FUEL_MARGIN",
            "Fuel laps left minus race laps remaining (strategy_sim fuel_margin_laps).",
            (_slot("margin", "fuel_margin_laps", "laps", -50, 50),),
            _fuel_margin,
        ),
        Template(
            "TYRE_WEAR",
            "Tyre wear percentage.",
            (_slot("wear", "tyre_wear", "percent", 0, 100),),
            _tyre_wear,
        ),
        Template(
            "PIT_WINDOW_OPENS",
            "Lap on which the pit window opens.",
            (_slot("lap", "pit_window_open_lap", "lap", 1, 200, integer=True),),
            _pit_window,
        ),
        Template(
            "LAPS_REMAINING",
            "Race laps remaining.",
            (_slot("laps", "laps_remaining", "laps", 1, 200, integer=True),),
            _laps_remaining,
        ),
    )
}


def render_template(template_id: str, readings: dict, *, allow_preview: bool = False) -> SentencePlan:
    template = TEMPLATES.get(template_id)
    if template is None:
        raise ReadingError(f"Unknown template {template_id}.")
    if not isinstance(readings, dict):
        raise ReadingError("Readings must be a mapping of slot name to Reading.")
    names = {slot.name for slot in template.slots}
    missing = sorted(names - set(readings))
    extra = sorted(set(readings) - names)
    if missing:
        raise ReadingError(f"{template_id} is missing {', '.join(missing)}.")
    if extra:
        raise ReadingError(f"{template_id} does not use {', '.join(extra)}.")
    values = {slot.name: checked_value(readings[slot.name], slot, allow_preview=allow_preview) for slot in template.slots}
    tokens, display, spoken_values = template.build(values)
    provenance = []
    for slot in template.slots:
        reading: Reading = readings[slot.name]
        provenance.append(
            (
                slot.name,
                {
                    "quantity": reading.quantity,
                    "unit": reading.unit,
                    "source": reading.source,
                    "reference": reading.reference,
                    "measured": format(values[slot.name], "f"),
                    "spoken": format(spoken_values[slot.name], "f"),
                },
            )
        )
    return SentencePlan(
        template_id,
        tuple(tokens),
        display,
        spoken_join([token.text for token in tokens]),
        tuple(provenance),
    )


EXAMPLES: tuple[tuple[str, dict[str, tuple[str, str, object]]], ...] = (
    ("GAP_AHEAD", {"gap": ("gap_ahead", "s", 2.4)}),
    ("GAP_BEHIND", {"gap": ("gap_behind", "s", 1.7)}),
    ("PACE_GAIN_RATE", {"rate": ("time_gained_per_lap", "s/lap", 0.3)}),
    ("GAINED_OVER_LAPS", {"time": ("time_gained_over_window", "s", 3.5), "laps": ("window_laps", "laps", 5)}),
    ("FUEL_LAPS_LEFT", {"laps": ("fuel_laps_left", "laps", 12.8)}),
    ("FUEL_MARGIN", {"margin": ("fuel_margin_laps", "laps", 0.38)}),
    ("TYRE_WEAR", {"wear": ("tyre_wear", "percent", 48)}),
    ("PIT_WINDOW_OPENS", {"lap": ("pit_window_open_lap", "lap", 23)}),
    ("LAPS_REMAINING", {"laps": ("laps_remaining", "laps", 5)}),
)


def example_readings(source: str = "preview") -> list[tuple[str, dict[str, Reading]]]:
    """The eight requested examples as preview readings. They are refused outside preview mode."""
    result = []
    for template_id, slots in EXAMPLES:
        readings = {
            name: Reading(quantity, value, unit, source, True, reference="example")
            for name, (quantity, unit, value) in slots.items()
        }
        result.append((template_id, readings))
    return result
