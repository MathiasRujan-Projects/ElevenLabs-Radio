"""Render radio transmissions locally. Never calls ElevenLabs.

Each transmission is OPENING, the spoken segments in order, then CLOSING. If any
segment lacks recorded audio, nothing is written and the segment is reported as
needing dynamic TTS.

  python preview.py --examples
  python preview.py --say PIT_001
  python preview.py --say GAP_AHEAD:gap=2.4 --say PIT_002
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path

from radio_assembly import audio
from radio_assembly.engine import MessageCall, NotReady, RadioEngine, TemplateCall
from radio_assembly.readings import PREVIEW_SOURCE, Reading
from radio_assembly.templates import TEMPLATES, example_readings

ROOT = Path(__file__).resolve().parent


class PreviewError(ValueError):
    pass


def parse_say(spec: str):
    """PIT_001 is a prerecorded message. GAP_AHEAD:gap=2.4 is a template with preview values."""
    if ":" not in spec:
        return MessageCall(spec.strip())
    template_id, _, assignments = spec.partition(":")
    template = TEMPLATES.get(template_id.strip())
    if template is None:
        raise PreviewError(f"Unknown template {template_id}. Templates: {', '.join(TEMPLATES)}.")
    slots = {slot.name: slot for slot in template.slots}
    readings = {}
    for assignment in filter(None, (part.strip() for part in assignments.split(","))):
        name, equals, raw = assignment.partition("=")
        if not equals or name not in slots:
            raise PreviewError(f"{template.id} slots are: {', '.join(slots)}. Got {assignment!r}.")
        try:
            value = Decimal(raw)
        except InvalidOperation as exc:
            raise PreviewError(f"{name}={raw!r} is not a number.") from exc
        slot = slots[name]
        readings[name] = Reading(slot.quantity, value, slot.unit, PREVIEW_SOURCE, True, reference="preview")
    return TemplateCall(template.id, readings)


def safe_name(specs: list[str]) -> str:
    return re.sub(r"[^A-Za-z0-9_.=-]+", "_", "__".join(specs))[:120]


def render_one(engine: RadioEngine, calls: list, name: str, out_dir: Path, fmt: str) -> dict:
    plan = engine.plan(calls)
    target = out_dir / f"{name}.{fmt}"
    report_path = out_dir / f"{name}.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    rendered = None
    if plan.status == "ready":
        rendered = engine.render(plan)
        audio.write_audio(rendered.samples, target)
    else:
        target.unlink(missing_ok=True)
    report = engine.report(plan, rendered)
    report["preview_values"] = True
    report["audio_file"] = target.name if rendered is not None else None
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def describe(name: str, report: dict) -> list[str]:
    lines = [f"{name}: {report['status']}"]
    for segment in report["segments"]:
        text = segment.get("display_text") or segment.get("request")
        lines.append(f"  {segment['status']:<18} {text}")
        if segment["status"] == "needs_dynamic_tts":
            missing = ", ".join(f"{item['id']} ({item['reason']})" for item in segment["missing"])
            lines.append(f"    dynamic TTS text: {segment['tts_text']}")
            lines.append(f"    missing: {missing}")
        if segment["status"] == "rejected":
            lines.append(f"    reason: {segment['reason']}")
        if segment.get("overrides_used"):
            lines.append(f"    overrides: {', '.join(segment['overrides_used'])}")
    if report.get("audio_file"):
        lines.append(f"  wrote {report['audio_file']}  {report['duration_s']} s")
        for join in report.get("joins", []):
            if join["verdict"] != "ok":
                lines.append(
                    f"    review join {join['left']} -> {join['right']} ({join['transition']}): {'; '.join(join['flags'])}"
                )
        for unit, flags in report.get("clip_flags", {}).items():
            lines.append(f"    review clip {unit}: {'; '.join(flags)}")
    return lines


def main(argv: list[str] | None = None, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(description="Render radio transmissions locally without ElevenLabs.")
    parser.add_argument("--examples", action="store_true", help="Render the eight numerical examples and PIT_001.")
    parser.add_argument("--say", action="append", default=[], metavar="SEGMENT", help="MESSAGE_ID or TEMPLATE:slot=value")
    parser.add_argument("--out", type=Path, default=None, help="Output folder (default previews/).")
    parser.add_argument("--format", choices=("mp3", "wav"), default="mp3")
    args = parser.parse_args(argv)
    out_dir = args.out or (root / "previews")
    if not args.examples and not args.say:
        parser.print_help()
        return 2
    engine = RadioEngine.from_project(root, allow_preview_values=True)
    jobs: list[tuple[str, list]] = []
    try:
        if args.examples:
            jobs.append(("PIT_001", [MessageCall("PIT_001")]))
            for template_id, readings in example_readings():
                jobs.append((template_id, [TemplateCall(template_id, readings)]))
        if args.say:
            jobs.append((safe_name(args.say), [parse_say(spec) for spec in args.say]))
    except PreviewError as exc:
        print(exc)
        return 2
    print("Preview values are sample inputs, not telemetry. No ElevenLabs request is made.")
    print(f"Recorded fragments available: {len(engine.fragments)}. Prerecorded messages available: {len(engine.messages)}.")
    worst = 0
    for name, calls in jobs:
        try:
            report = render_one(engine, calls, name, out_dir, args.format)
        except (NotReady, audio.AudioError) as exc:
            print(f"{name}: {exc}")
            worst = 2
            continue
        print("\n".join(describe(name, report)))
        if report["status"] != "ready":
            worst = max(worst, 1)
    print(f"Output folder: {out_dir}")
    return worst


if __name__ == "__main__":
    sys.exit(main())
