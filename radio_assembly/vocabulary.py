"""Fragment vocabulary for assembled numerical radio calls.

Base fragments are built here so the list is deterministic. ``fragments.json`` is a
written copy for review. Overrides live in ``overrides.json`` and replace a run of
base fragments with one prerecorded clip.

A number is recorded together with its unit and ends its sentence, for example
"two point four seconds.". Clips that end a sentence keep their natural ending;
clips recorded to run into a following word were cut short by the model.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from decimal import Decimal
from pathlib import Path

from .numbers import decimal_words, integer_words

INT_END_RANGE = range(1, 81)
DECIMAL_RANGE = range(0, 100)
SECONDS_WHOLE_RANGE = range(10, 101)
KILOGRAMS_WHOLE_RANGE = range(10, 111)
PERCENT_RANGE = range(0, 101)
TENTHS_RANGE = range(1, 10)
SECONDS_PER_LAP_RANGE = range(10, 51)
LAPS_REMAINING_RANGE = range(1, 81)
WINDOW_RANGE = range(2, 21)
FUEL_LAPS_RANGE = range(1, 81)
FUEL_MARGIN_RANGE = range(1, 31)

FRAGMENT_ROOT = "FRAGMENTS"
ID_RE = re.compile(r"^[NPUO]_[A-Z0-9_]+$")
KINDS = ("number", "phrase", "unit", "override")


@dataclass(frozen=True)
class Fragment:
    id: str
    kind: str
    text: str
    previous_text: str | None
    next_text: str | None
    filename: str
    replaces: tuple[str, ...] = field(default=())

    def as_json(self) -> dict:
        data = asdict(self)
        data["replaces"] = list(self.replaces)
        return data


def _number(fragment_id: str, text: str, previous_text: str | None) -> Fragment:
    return Fragment(fragment_id, "number", text, previous_text, None, f"{FRAGMENT_ROOT}/NUM/{fragment_id}.mp3")


def _phrase(fragment_id: str, text: str, previous_text: str | None) -> Fragment:
    return Fragment(fragment_id, "phrase", text, previous_text, None, f"{FRAGMENT_ROOT}/PHRASE/{fragment_id}.mp3")


def _tenths_key(value: Decimal) -> str:
    whole, _, fraction = format(value, "f").partition(".")
    return f"{int(whole)}_{fraction[:1] or '0'}"


def _amount_key(value: Decimal) -> str:
    """2_4 below ten, 012 for whole numbers from ten."""
    return _tenths_key(value) if value < 10 else f"{int(value):03d}"


def _amount_words(value: Decimal) -> str:
    return decimal_words(value, 1) if value < 10 else integer_words(int(value))


def int_end_id(number: int) -> str:
    return f"N_INT_{number:03d}_END"


def seconds_id(value: Decimal) -> str:
    return f"N_SEC_{_amount_key(value)}"


def kilograms_id(value: Decimal) -> str:
    return f"N_KG_{_amount_key(value)}"


def percent_id(number: int) -> str:
    return f"N_PCT_{number:03d}"


def tenths_per_lap_id(count: int) -> str:
    return f"N_TENTHS_LAP_{count}"


def seconds_per_lap_id(value: Decimal) -> str:
    return f"N_SEC_LAP_{_tenths_key(value)}"


def laps_remaining_id(number: int) -> str:
    return f"N_LAPS_REM_{number:03d}"


def window_id(number: int) -> str:
    return f"N_WINDOW_{number:03d}"


def fuel_laps_id(number: int) -> str:
    return f"N_FUEL_LAPS_{number:03d}"


def fuel_margin_id(value: Decimal) -> str:
    return f"N_FUEL_PLUS_{_tenths_key(value)}"


def fuel_short_id(value: Decimal) -> str:
    return f"N_FUEL_SHORT_{_tenths_key(value)}"


def fuel_laps_text(number: int) -> str:
    return f"{integer_words(number)} more {'lap' if number == 1 else 'laps'}."


def fuel_margin_text(value: Decimal) -> str:
    return f"{decimal_words(value, 1)} laps."


def fuel_short_text(value: Decimal) -> str:
    return f"{decimal_words(value, 1)} laps short on fuel."


def seconds_text(value: Decimal) -> str:
    return f"{_amount_words(value)} seconds."


def kilograms_text(value: Decimal) -> str:
    return f"{_amount_words(value)} kilograms."


def percent_text(number: int) -> str:
    return f"{integer_words(number)} percent."


def tenths_per_lap_text(count: int) -> str:
    return f"{integer_words(count)} {'tenth' if count == 1 else 'tenths'} per lap."


def seconds_per_lap_text(value: Decimal) -> str:
    return f"{decimal_words(value, 1)} seconds per lap."


def laps_remaining_text(number: int) -> str:
    words = integer_words(number)
    return f"{words[:1].upper()}{words[1:]} {'lap' if number == 1 else 'laps'} remaining."


def window_text(number: int) -> str:
    return f"Over the last {integer_words(number)} laps,"


PHRASES = (
    ("P_GAP_AHEAD_IS", "Gap ahead is", None),
    ("P_GAP_BEHIND_IS", "Gap behind is", None),
    ("P_YOURE_GAINING", "You're gaining", None),
    ("P_YOURE_LOSING", "You're losing", None),
    ("P_YOUVE_GAINED_AFTER", "you've gained", "Over the last five laps,"),
    ("P_YOUVE_LOST_AFTER", "you've lost", "Over the last five laps,"),
    ("P_FUEL_REMAINING_IS", "Fuel remaining is", None),
    ("P_TYRE_WEAR_IS", "Tyre wear is", None),
    ("P_PIT_WINDOW_OPENS_ON_LAP", "Pit window opens on lap", None),
    ("P_FUEL_FOR", "We have fuel for", None),
    ("P_FUEL_MARGIN_PLUS", "Fuel margin is plus", None),
    ("P_WE_ARE", "We are", None),
    ("P_FUEL_ON_TARGET", "Fuel is right on target.", None),
)

# Below one measured lap, FUEL_LAPS_LEFT plays the existing FUEL_007 message instead of a fragment.


# Eleven v4 read "Fuel remaining is" aloud before these numbers, so they are recorded without context.
NO_CONTEXT = frozenset({"N_KG_051", "N_KG_056", "N_KG_058"})


def _tenths(index: int) -> Decimal:
    return Decimal(index).scaleb(-1)


def build_vocabulary() -> list[Fragment]:
    fragments: list[Fragment] = [_phrase(*row) for row in PHRASES]
    for index in DECIMAL_RANGE[1:]:
        value = _tenths(index)
        fragments.append(_number(seconds_id(value), seconds_text(value), "Gap ahead is"))
    for number in SECONDS_WHOLE_RANGE:
        fragments.append(_number(seconds_id(Decimal(number)), seconds_text(Decimal(number)), "Gap ahead is"))
    for index in DECIMAL_RANGE:
        value = _tenths(index)
        fragments.append(_number(kilograms_id(value), kilograms_text(value), "Fuel remaining is"))
    for number in KILOGRAMS_WHOLE_RANGE:
        fragments.append(_number(kilograms_id(Decimal(number)), kilograms_text(Decimal(number)), "Fuel remaining is"))
    for number in PERCENT_RANGE:
        fragments.append(_number(percent_id(number), percent_text(number), "Tyre wear is"))
    for count in TENTHS_RANGE:
        fragments.append(_number(tenths_per_lap_id(count), tenths_per_lap_text(count), "You're gaining"))
    for index in SECONDS_PER_LAP_RANGE:
        value = _tenths(index)
        fragments.append(_number(seconds_per_lap_id(value), seconds_per_lap_text(value), "You're gaining"))
    for number in LAPS_REMAINING_RANGE:
        fragments.append(_number(laps_remaining_id(number), laps_remaining_text(number), None))
    for number in WINDOW_RANGE:
        fragments.append(_number(window_id(number), window_text(number), None))
    for number in INT_END_RANGE:
        fragments.append(_number(int_end_id(number), integer_words(number) + ".", "Pit window opens on lap"))
    for number in FUEL_LAPS_RANGE:
        fragments.append(_number(fuel_laps_id(number), fuel_laps_text(number), "We have fuel for"))
    for index in FUEL_MARGIN_RANGE:
        value = _tenths(index)
        fragments.append(_number(fuel_margin_id(value), fuel_margin_text(value), "Fuel margin is plus"))
    for index in FUEL_MARGIN_RANGE:
        value = _tenths(index)
        fragments.append(_number(fuel_short_id(value), fuel_short_text(value), "We are"))
    return [
        Fragment(f.id, f.kind, f.text, None, f.next_text, f.filename, f.replaces) if f.id in NO_CONTEXT else f
        for f in fragments
    ]


def fragment_tts_text(fragment: Fragment, tag: str) -> str:
    return f"{tag} {fragment.text}" if tag else fragment.text


def normalise_spoken(text: str) -> str:
    return " ".join(text.lower().split())


def spoken_join(texts: list[str]) -> str:
    joined = " ".join(part.strip() for part in texts if part.strip())
    return joined[:1].upper() + joined[1:]


class VocabularyError(ValueError):
    pass


def load_overrides(path: Path, base: list[Fragment]) -> list[Fragment]:
    if not path.is_file():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise VocabularyError(f"{path.name} must be a JSON list.")
    by_id = {fragment.id: fragment for fragment in base}
    overrides: list[Fragment] = []
    seen: set[str] = set(by_id)
    errors: list[str] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            errors.append(f"Override {index} is not an object.")
            continue
        fragment_id = item.get("id")
        text = item.get("text")
        replaces = item.get("replaces")
        if not isinstance(fragment_id, str) or not fragment_id.startswith("O_") or not ID_RE.fullmatch(fragment_id):
            errors.append(f"Override {index} id must start with O_ and use A-Z, 0-9 and underscores.")
            continue
        if fragment_id in seen:
            errors.append(f"Duplicate fragment id {fragment_id}.")
            continue
        if not isinstance(text, str) or not text.strip():
            errors.append(f"{fragment_id} needs text.")
            continue
        if not isinstance(replaces, list) or len(replaces) < 2 or not all(isinstance(r, str) for r in replaces):
            errors.append(f"{fragment_id} must replace at least two base fragment ids.")
            continue
        unknown = [r for r in replaces if r not in by_id]
        if unknown:
            errors.append(f"{fragment_id} replaces unknown fragments: {', '.join(unknown)}.")
            continue
        expected = spoken_join([by_id[r].text for r in replaces])
        if normalise_spoken(expected) != normalise_spoken(text):
            errors.append(f"{fragment_id} text {text!r} does not match the fragments it replaces ({expected!r}).")
            continue
        seen.add(fragment_id)
        overrides.append(
            Fragment(
                fragment_id,
                "override",
                text.strip(),
                item.get("previous_text"),
                item.get("next_text"),
                f"{FRAGMENT_ROOT}/OVERRIDE/{fragment_id}.mp3",
                tuple(replaces),
            )
        )
    if errors:
        raise VocabularyError("\n".join(errors))
    return overrides


def vocabulary_document(fragments: list[Fragment]) -> list[dict]:
    return [fragment.as_json() for fragment in fragments]


def write_vocabulary(path: Path) -> None:
    path.write_text(
        json.dumps(vocabulary_document(build_vocabulary()), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
