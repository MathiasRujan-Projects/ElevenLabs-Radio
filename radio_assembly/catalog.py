"""Catalog of radio lines GPT is allowed to choose.

GPT sees complete messages and numerical templates, never the fragment MP3s.
It returns a plan of message ids and template ids. The engine fills numbers from
validated telemetry or approved predictions and assembles the audio.
"""

from __future__ import annotations

import json
from pathlib import Path

from .engine import MessageCall, TemplateCall
from .readings import Reading
from .templates import EXAMPLES, TEMPLATES, render_template

STANDBY = ("COMMS_001", "COMMS_003", "COMMS_004")
NO_DATA = "COMMS_008"
URGENT_MIN_PRIORITY = 5

RULES = [
    "Choose only ids from messages and templates. Never name a fragment file or a raw number clip.",
    "Never invent a measurement. Template slots must name a field that is present in the ML snapshot.",
    "Never mention kilograms. Fuel is spoken in laps via FUEL_LAPS_LEFT or FUEL_MARGIN.",
    "If the snapshot has no value for the question, play COMMS_008.",
    "Play a standby line first when the answer will take time: COMMS_001, COMMS_003 or COMMS_004.",
    "Urgent pit, flag and damage lines (priority 5) should come from race rules, not from a delayed GPT answer.",
    "Return JSON only: {\"plan\": [{\"message\": \"COMMS_004\"}, {\"template\": \"FUEL_LAPS_LEFT\", \"from\": {\"laps\": \"fuel_laps_left\"}}]}.",
]

TEMPLATE_NOTES = {
    "FUEL_LAPS_LEFT": "Uses fuel_laps_left. Rounds down. Below one lap the engine plays FUEL_007 automatically.",
    "FUEL_MARGIN": "Uses fuel_margin_laps. Positive surplus, negative shortfall, near zero plays 'Fuel is right on target.'",
    "TYRE_WEAR": "Uses tyre_wear as a whole percent 0-100.",
    "PIT_WINDOW_OPENS": "Uses pit_window_open_lap as a whole lap number.",
    "LAPS_REMAINING": "Uses laps_remaining as a whole number of race laps left.",
}


class PlanError(ValueError):
    pass


def _template_example(template_id: str) -> dict | None:
    for example_id, slots in EXAMPLES:
        if example_id == template_id:
            readings = {
                name: Reading(quantity, value, unit, "preview", True, reference="catalog")
                for name, (quantity, unit, value) in slots.items()
            }
            sentence = render_template(template_id, readings, allow_preview=True)
            return {
                "display": sentence.display_text,
                "spoken": sentence.spoken_text,
                "values": {name: value for name, (_quantity, _unit, value) in slots.items()},
            }
    return None


def _templates() -> list[dict]:
    rows = []
    for template in TEMPLATES.values():
        rows.append(
            {
                "id": template.id,
                "says": template.description,
                "example": _template_example(template.id),
                "note": TEMPLATE_NOTES.get(template.id),
                "slots": [
                    {
                        "name": slot.name,
                        "from": slot.quantity,
                        "unit": slot.unit,
                        "minimum": format(slot.minimum, "f"),
                        "maximum": format(slot.maximum, "f"),
                        "integer": slot.integer,
                    }
                    for slot in template.slots
                ],
            }
        )
    return rows


def _messages(messages: list[dict]) -> list[dict]:
    return [
        {
            "id": row["id"],
            "category": row["category"],
            "text": row["text"],
            "priority": row["priority"],
        }
        for row in messages
    ]


def build_catalog(messages: list[dict]) -> dict:
    """GPT-facing index: 96 messages plus numerical templates. Fragments are omitted on purpose."""
    message_ids = [row["id"] for row in messages]
    urgent = [row["id"] for row in messages if int(row.get("priority") or 0) >= URGENT_MIN_PRIORITY]
    return {
        "project": "f1-26-race-engineer-radio",
        "role": (
            "You are the race engineer radio planner. You choose which recorded lines to play. "
            "You do not write a spoken script and you do not pick individual number clips."
        ),
        "rules": RULES,
        "standby": list(STANDBY),
        "no_data": NO_DATA,
        "urgent": urgent,
        "messages": _messages(messages),
        "templates": _templates(),
        "output": {
            "plan": [
                {"message": "COMMS_004"},
                {"template": "FUEL_LAPS_LEFT", "from": {"laps": "fuel_laps_left"}},
            ]
        },
        "counts": {
            "messages": len(message_ids),
            "templates": len(TEMPLATES),
            "fragments_hidden": True,
        },
    }


def load_messages(path: Path) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_catalog(path: Path, messages_path: Path) -> dict:
    catalog = build_catalog(load_messages(messages_path))
    Path(path).write_text(json.dumps(catalog, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return catalog


def calls_from_plan(plan, snapshot: dict[str, Reading], *, message_ids: set[str] | None = None) -> list:
    """Turn a GPT plan into engine calls. Numbers come only from the snapshot, never from the plan."""
    if not isinstance(plan, list) or not plan:
        raise PlanError("The plan must be a non-empty JSON list.")
    allowed_messages = message_ids if message_ids is not None else None
    allowed_templates = set(TEMPLATES)
    calls = []
    for index, item in enumerate(plan):
        if not isinstance(item, dict):
            raise PlanError(f"Plan item {index} must be an object.")
        extra = set(item) - {"message", "template", "from"}
        if extra:
            raise PlanError(f"Plan item {index} has unknown keys: {', '.join(sorted(extra))}.")
        if "message" in item:
            if "template" in item or "from" in item:
                raise PlanError(f"Plan item {index} mixes a message with a template.")
            message_id = item["message"]
            if not isinstance(message_id, str):
                raise PlanError(f"Plan item {index} message id must be a string.")
            if allowed_messages is not None and message_id not in allowed_messages:
                raise PlanError(f"Unknown message {message_id}.")
            calls.append(MessageCall(message_id))
            continue
        if "template" not in item:
            raise PlanError(f"Plan item {index} needs message or template.")
        template_id = item["template"]
        if template_id not in allowed_templates:
            raise PlanError(f"Unknown template {template_id}.")
        template = TEMPLATES[template_id]
        mapping = item.get("from") or {}
        if not isinstance(mapping, dict):
            raise PlanError(f"{template_id} from must be an object of slot name to snapshot field.")
        readings = {}
        for slot in template.slots:
            field = mapping.get(slot.name, slot.quantity)
            if not isinstance(field, str):
                raise PlanError(f"{template_id} slot {slot.name} must name a snapshot field, not a number.")
            if field not in snapshot:
                raise PlanError(f"{template_id} needs snapshot field {field!r}. Play {NO_DATA} instead of inventing it.")
            reading = snapshot[field]
            if not isinstance(reading, Reading):
                raise PlanError(f"Snapshot {field!r} is not a validated Reading.")
            readings[slot.name] = reading
        extra_slots = set(mapping) - {slot.name for slot in template.slots}
        if extra_slots:
            raise PlanError(f"{template_id} does not use {', '.join(sorted(extra_slots))}.")
        calls.append(TemplateCall(template_id, readings))
    return calls
