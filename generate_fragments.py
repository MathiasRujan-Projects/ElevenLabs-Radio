"""Generate the numerical fragment library with the same voice, model and settings as the 96 messages.

Each fragment is a separate request. Surrounding sentence text is sent as
previous_text / next_text so numbers are voiced as if they sit inside a sentence.
No speech request is made without a printed estimate and explicit confirmation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable

from dotenv import dotenv_values

from config import MissingCredentials, Settings, load_settings, malformed_env_warnings
from generate import (
    ElevenLabsSpeechClient,
    SpeechError,
    UsageError,
    _format_amount,
    _utc_now,
    ask_confirmation,
    backoff_delay,
    build_convert_kwargs,
    classify_error,
    inspect_audio,
    live_credit_factor,
    looks_like_mp3,
    public_error_message,
    redact,
    require_model,
    save_manifest,
    write_mp3,
)
from radio_assembly.catalog import build_catalog, write_catalog
from radio_assembly.engine import RadioEngine
from radio_assembly.templates import example_readings, render_template
from radio_assembly.vocabulary import (
    Fragment,
    build_vocabulary,
    fragment_tts_text,
    load_overrides,
    vocabulary_document,
    write_vocabulary,
)

ROOT = Path(__file__).resolve().parent
SCHEMA_VERSION = 1
CONTROLLED_TAG = "[focused, concise]"
GROUPS = ("NUM", "PHRASE", "UNIT", "OVERRIDE")
ACTUAL_COST_TOLERANCE = 1.25


@dataclass(frozen=True)
class FragmentPaths:
    root: Path
    audio_root: Path
    manifest: Path
    vocabulary_file: Path
    catalog_file: Path
    overrides_file: Path
    messages_file: Path
    messages_manifest: Path


def project_paths(root: Path = ROOT) -> FragmentPaths:
    return FragmentPaths(
        root=root,
        audio_root=root / "audio",
        manifest=root / "metadata" / "fragments_manifest.json",
        vocabulary_file=root / "fragments.json",
        catalog_file=root / "radio_catalog.json",
        overrides_file=root / "overrides.json",
        messages_file=root / "messages.json",
        messages_manifest=root / "metadata" / "manifest.json",
    )


def fragment_tag(root: Path = ROOT) -> str:
    values = dotenv_values(root / ".env") if (root / ".env").is_file() else {}
    tag = (values.get("FRAGMENT_AUDIO_TAG") or "").strip()
    if tag and tag != CONTROLLED_TAG:
        raise ValueError(f"FRAGMENT_AUDIO_TAG must be empty or {CONTROLLED_TAG}.")
    return tag


def all_fragments(paths: FragmentPaths) -> list[Fragment]:
    base = build_vocabulary()
    return base + load_overrides(paths.overrides_file, base)


def pilot_ids(fragments: list[Fragment]) -> list[str]:
    """Every fragment, and any override, needed by the eight example messages."""
    needed: list[str] = []
    overrides = [fragment for fragment in fragments if fragment.kind == "override"]
    for template_id, readings in example_readings():
        sentence = render_template(template_id, readings, allow_preview=True)
        ids = sentence.fragment_ids
        for fragment_id in ids:
            if fragment_id not in needed:
                needed.append(fragment_id)
        for override in overrides:
            span = len(override.replaces)
            if any(tuple(ids[i : i + span]) == override.replaces for i in range(len(ids) - span + 1)):
                if override.id not in needed:
                    needed.append(override.id)
    return needed


def group_of(fragment: Fragment) -> str:
    return fragment.filename.split("/")[1]


@dataclass
class FragmentPlan:
    fragment: Fragment
    tts_text: str
    action: str
    reason: str


@dataclass
class FragmentBatch:
    plans: list[FragmentPlan]
    estimated_credits: float
    send_characters: int
    refused: str | None = None
    outcomes: list[tuple[str, str, str]] = field(default_factory=list)
    actual_credits: int = 0
    unknown_cost_requests: int = 0


def load_fragment_manifest(path: Path) -> dict:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def entry_for(fragment: Fragment, tts_text: str, prior: dict | None) -> dict:
    prior = prior or {}
    return {
        "id": fragment.id,
        "kind": fragment.kind,
        "text": fragment.text,
        "tts_text": tts_text,
        "previous_text": fragment.previous_text,
        "next_text": fragment.next_text,
        "filename": fragment.filename,
        "replaces": list(fragment.replaces),
        "character_count": len(tts_text),
        "status": prior.get("status", "pending"),
        "available": bool(prior.get("available")),
        "voice_id": prior.get("voice_id"),
        "model_id": prior.get("model_id"),
        "settings_signature": prior.get("settings_signature"),
        "generated_tts_text": prior.get("generated_tts_text"),
        "generated_previous_text": prior.get("generated_previous_text"),
        "generated_next_text": prior.get("generated_next_text"),
        "bytes": prior.get("bytes"),
        "sha256": prior.get("sha256"),
        "request_id": prior.get("request_id"),
        "character_cost": prior.get("character_cost"),
        "generated_at": prior.get("generated_at"),
        "error": prior.get("error"),
    }


def classify(fragment: Fragment, entry: dict, path: Path, settings: Settings) -> str:
    file_ok, digest, _size = inspect_audio(path)
    recorded = bool(entry.get("generated_tts_text"))
    matches = (
        file_ok
        and recorded
        and entry["generated_tts_text"] == entry["tts_text"]
        and entry.get("generated_previous_text") == fragment.previous_text
        and entry.get("generated_next_text") == fragment.next_text
        and entry.get("voice_id") == settings.voice_id
        and entry.get("model_id") == settings.model_id
        and entry.get("settings_signature") == settings.settings_signature()
        and entry.get("sha256") == digest
    )
    if matches:
        return "generated"
    if file_ok and not recorded:
        return "unverified"
    if recorded and not file_ok:
        return "missing"
    if file_ok and recorded:
        return "stale"
    if entry.get("status") == "failed":
        return "failed"
    return "pending"


def set_status(entry: dict, status: str) -> None:
    entry["status"] = status
    entry["available"] = status == "generated"
    if status == "stale":
        entry["error"] = "Local audio does not match the current text, context, voice, model or settings."
    elif status == "missing":
        entry["error"] = "Recorded audio is missing or empty."
    elif status == "unverified":
        entry["error"] = "An MP3 is on disk without generation metadata."
    elif status in {"generated", "pending"}:
        entry["error"] = None


ACTIONS = {
    "generated": ("skip", "already matches text, context, voice, model and settings"),
    "unverified": ("hold", "an MP3 exists without metadata, so it was not replaced"),
    "missing": ("generate", "recorded file is missing"),
    "failed": ("generate", "previous attempt failed"),
    "stale": ("generate", "text, context, voice, model or settings changed"),
    "pending": ("generate", "not generated yet"),
}


def prepare(settings: Settings, paths: FragmentPaths, fragments: list[Fragment], tag: str) -> dict[str, dict]:
    stored = load_fragment_manifest(paths.manifest).get("fragments", {})
    entries = {}
    for fragment in fragments:
        entry = entry_for(fragment, fragment_tts_text(fragment, tag), stored.get(fragment.id))
        set_status(entry, classify(fragment, entry, paths.audio_root / fragment.filename, settings))
        entries[fragment.id] = entry
    return entries


def plan_batch(entries: dict[str, dict], selected: list[Fragment], *, force: bool) -> list[FragmentPlan]:
    plans = []
    for fragment in selected:
        entry = entries[fragment.id]
        action, reason = ACTIONS[entry["status"]]
        if force and action in {"skip", "hold"}:
            action, reason = "generate", "regenerate requested"
        plans.append(FragmentPlan(fragment, entry["tts_text"], action, reason))
    return plans


def manifest_document(settings: Settings, tag: str, entries: dict[str, dict], updated_at: str) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "project": "f1-26-race-engineer-radio-fragments",
        "audio_root": "audio",
        "voice_id": settings.voice_id,
        "model_id": settings.model_id,
        "settings": settings.generation_settings(),
        "settings_signature": settings.settings_signature(),
        "fragment_audio_tag": tag,
        "updated_at": updated_at,
        "fragments": entries,
    }


class FragmentSpeechClient(ElevenLabsSpeechClient):
    """Adds sentence context and returns the request id and billed character cost."""

    def convert_fragment(
        self, settings: Settings, text: str, previous_text: str | None, next_text: str | None
    ) -> tuple[bytes, str | None, int | None]:
        kwargs = build_convert_kwargs(settings, text)
        voice_settings = self._voice_settings(**kwargs.pop("voice_settings"))
        if previous_text:
            kwargs["previous_text"] = previous_text
        if next_text:
            kwargs["next_text"] = next_text
        try:
            with self._client.text_to_speech.with_raw_response.convert(voice_settings=voice_settings, **kwargs) as response:
                headers = {str(key).lower(): value for key, value in response.headers.items()}
                data = b"".join(response.data)
        except Exception as exc:
            raise classify_error(exc, self._api_key) from None
        cost = headers.get("character-cost")
        try:
            billed = int(cost) if cost is not None else None
        except ValueError:
            billed = None
        return data, headers.get("request-id"), billed


def synthesize(client, settings: Settings, plan: FragmentPlan, sleeper: Callable[[float], None]):
    attempts = settings.max_retries + 1
    last: SpeechError | None = None
    for attempt in range(1, attempts + 1):
        try:
            data, request_id, cost = client.convert_fragment(
                settings, plan.tts_text, plan.fragment.previous_text, plan.fragment.next_text
            )
            if not data:
                raise SpeechError("ElevenLabs returned empty audio.", retryable=True)
            if not looks_like_mp3(data):
                raise SpeechError("ElevenLabs returned data that is not an MP3.", retryable=False)
            return data, request_id, cost
        except SpeechError as exc:
            last = exc
        except Exception as exc:
            last = classify_error(exc, settings.api_key)
        if attempt >= attempts or not last.retryable:
            raise last
        sleeper(backoff_delay(attempt, settings, last.retry_after))
    raise SpeechError("Generation failed.")


def run_fragments(
    settings: Settings,
    paths: FragmentPaths,
    fragments: list[Fragment],
    selected: list[Fragment],
    tag: str,
    *,
    force: bool,
    dry_run: bool,
    confirmed: bool,
    client=None,
    check_account: bool = False,
    sleeper: Callable[[float], None] = time.sleep,
    clock: Callable[[], str] = _utc_now,
    printer: Callable[[str], None] = print,
    reported_cap: float | None = None,
) -> FragmentBatch:
    entries = prepare(settings, paths, fragments, tag)
    plans = plan_batch(entries, selected, force=force)
    sending = [plan for plan in plans if plan.action == "generate"]
    characters = sum(len(plan.tts_text) for plan in sending)
    batch = FragmentBatch(plans, characters * settings.credit_per_character, characters)
    if sending and batch.estimated_credits > settings.max_batch_credits:
        batch.refused = (
            f"Estimated credits {_format_amount(batch.estimated_credits)} exceed the budget "
            f"{_format_amount(settings.max_batch_credits)}. No speech request was made."
        )
    elif sending and not dry_run and not confirmed:
        batch.refused = "Paid generation was not confirmed. No speech request was made."
    if dry_run or batch.refused or not sending:
        return batch
    if client is None:
        batch.refused = "No speech client was provided. No speech request was made."
        return batch
    if check_account:
        try:
            model = require_model(client.list_tts_models(), settings.model_id)
            client.get_voice(settings.voice_id)
        except Exception as exc:
            batch.refused = public_error_message(exc, settings.api_key)
            return batch
        factor = live_credit_factor(model)
        if factor is not None and factor > settings.credit_per_character + 1e-9:
            batch.refused = (
                f"The account reports a cost factor of {factor:g}, above the estimate. "
                "No speech request was made and no other model was selected."
            )
            return batch
    for partial in paths.audio_root.glob("FRAGMENTS/*/*.partial"):
        partial.unlink(missing_ok=True)
    stop_reason: str | None = None
    for index, plan in enumerate(sending):
        fragment = plan.fragment
        entry = entries[fragment.id]
        if not stop_reason and reported_cap is not None and batch.actual_credits + len(plan.tts_text) > reported_cap:
            stop_reason = f"the next request could take reported credits past the cap of {_format_amount(reported_cap)}"
        if stop_reason:
            batch.outcomes.append((fragment.id, "not_attempted", stop_reason))
            continue
        if index and settings.request_interval_seconds:
            sleeper(settings.request_interval_seconds)
        printer(f"Generating {fragment.id} ({index + 1}/{len(sending)})")
        try:
            data, request_id, cost = synthesize(client, settings, plan, sleeper)
        except SpeechError as exc:
            note = redact(str(exc), settings.api_key)
            if entry["status"] != "generated":
                entry.update({"status": "failed", "available": False, "error": note})
            else:
                entry["error"] = f"Regeneration failed; previous recording kept. {note}"
            batch.outcomes.append((fragment.id, "failed", note))
            if exc.status_code in {401, 403}:
                stop_reason = "stopped after an authentication error"
        else:
            path = paths.audio_root / fragment.filename
            write_mp3(path, data)
            entry.update(
                {
                    "status": "generated",
                    "available": True,
                    "voice_id": settings.voice_id,
                    "model_id": settings.model_id,
                    "settings_signature": settings.settings_signature(),
                    "generated_tts_text": plan.tts_text,
                    "generated_previous_text": fragment.previous_text,
                    "generated_next_text": fragment.next_text,
                    "bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "request_id": request_id,
                    "character_cost": cost,
                    "generated_at": clock(),
                    "error": None,
                }
            )
            batch.outcomes.append((fragment.id, "generated", fragment.filename))
            if cost is None:
                batch.unknown_cost_requests += 1
            else:
                batch.actual_credits += cost
                expected = len(plan.tts_text) * settings.credit_per_character
                if cost > expected * ACTUAL_COST_TOLERANCE + 2:
                    stop_reason = (
                        f"{fragment.id} was billed {cost} characters against an estimate of "
                        f"{_format_amount(expected)}. The batch stopped so the estimate can be reviewed."
                    )
                elif batch.actual_credits > settings.max_batch_credits:
                    stop_reason = "the reported credits reached the batch budget"
        save_manifest(paths.manifest, manifest_document(settings, tag, entries, clock()))
    for plan in plans:
        if plan.action == "skip":
            batch.outcomes.append((plan.fragment.id, "skipped", plan.reason))
        elif plan.action == "hold":
            batch.outcomes.append((plan.fragment.id, "held", plan.reason))
    return batch


def credit_options(selected: list[Fragment], settings: Settings) -> list[tuple[str, int, float]]:
    rows = []
    for label, tag in (("untagged", ""), (CONTROLLED_TAG, CONTROLLED_TAG)):
        characters = sum(len(fragment_tts_text(fragment, tag)) for fragment in selected)
        rows.append((label, characters, characters * settings.credit_per_character))
    return rows


def format_batch(batch: FragmentBatch, settings: Settings, tag: str, selected: list[Fragment], *, listing: bool, dry_run: bool) -> str:
    groups: dict[str, int] = {}
    for fragment in selected:
        groups[group_of(fragment)] = groups.get(group_of(fragment), 0) + 1
    counts = {"skip": 0, "hold": 0, "generate": 0}
    for plan in batch.plans:
        counts[plan.action] += 1
    lines = [
        "F1 26 numerical fragment library",
        f"Model: {settings.model_id}",
        f"Voice: {settings.voice_id or '(not set)'}",
        f"Stability: {settings.stability:.2f}  Similarity: {settings.similarity_boost:.2f}  Seed: {settings.seed}",
        f"Settings signature: {settings.settings_signature()[:12]} (must match the 96 messages)",
        f"Fragment delivery tag: {tag or '(none)'}",
        "Sentence context: previous_text and next_text are sent with each fragment. They are context only.",
        "",
        f"Selected fragments: {len(selected)}  ("
        + ", ".join(f"{name} {groups[name]}" for name in GROUPS if name in groups)
        + ")",
        f"Already current: {counts['skip']}   Held: {counts['hold']}   Need generation: {counts['generate']}",
        f"Characters that would be submitted: {batch.send_characters}",
        f"Estimated credits: {_format_amount(batch.estimated_credits)}",
        f"Batch credit budget: {_format_amount(settings.max_batch_credits)}",
        "Credit options for the whole selection:",
    ]
    for label, characters, credits in credit_options(selected, settings):
        lines.append(f"  {label}: {characters} characters, about {_format_amount(credits)} credits")
    lines.append(
        "Estimates count only the fragment text. ElevenLabs bills per character of text; the "
        "character-cost header from each response is recorded so the real cost is reported."
    )
    if listing:
        lines.append("")
        for plan in batch.plans:
            context = f"  [before: {plan.fragment.previous_text!r}]" if plan.fragment.previous_text else ""
            after = f"  [after: {plan.fragment.next_text!r}]" if plan.fragment.next_text else ""
            lines.append(f"  {plan.fragment.id:<30} {plan.action:<8} {plan.tts_text!r}{context}{after}")
    if batch.refused:
        prefix = "A paid run would stop before any speech request" if dry_run else "Stopped before any speech request"
        lines.extend(["", f"{prefix}: {batch.refused}"])
    if dry_run:
        lines.extend(["", "Dry-run: no ElevenLabs request was made."])
    if batch.outcomes:
        tally: dict[str, int] = {}
        for _fid, status, _detail in batch.outcomes:
            tally[status] = tally.get(status, 0) + 1
        lines.extend(["", "Result: " + ", ".join(f"{tally[key]} {key}" for key in sorted(tally)) + "."])
        lines.append(
            f"Credits reported by ElevenLabs: {batch.actual_credits}"
            + (f" (+{batch.unknown_cost_requests} requests without a cost header)" if batch.unknown_cost_requests else "")
        )
        for fragment_id, status, detail in batch.outcomes:
            if status in {"failed", "not_attempted"}:
                lines.append(f"  {fragment_id}  {status}  {detail}")
    return "\n".join(lines)


def cmd_validate(paths: FragmentPaths, settings: Settings, tag: str) -> int:
    errors = []
    expected = vocabulary_document(build_vocabulary())
    if not paths.vocabulary_file.is_file():
        errors.append("fragments.json is missing. Run --write-vocabulary.")
    elif json.loads(paths.vocabulary_file.read_text(encoding="utf-8")) != expected:
        errors.append("fragments.json differs from radio_assembly/vocabulary.py. Run --write-vocabulary.")
    expected_catalog = build_catalog(json.loads(paths.messages_file.read_text(encoding="utf-8")))
    if not paths.catalog_file.is_file():
        errors.append("radio_catalog.json is missing. Run --write-vocabulary.")
    elif json.loads(paths.catalog_file.read_text(encoding="utf-8")) != expected_catalog:
        errors.append("radio_catalog.json is out of date. Run --write-vocabulary.")
    try:
        fragments = all_fragments(paths)
    except Exception as exc:
        errors.append(f"overrides.json: {exc}")
        fragments = build_vocabulary()
    ids = [fragment.id for fragment in fragments]
    if len(ids) != len(set(ids)):
        errors.append("Fragment ids are not unique.")
    messages = load_fragment_manifest(paths.messages_manifest).get("messages", {})
    clash = sorted(set(ids) & set(messages))
    if clash:
        errors.append("Fragment ids clash with message ids: " + ", ".join(clash))
    entries = prepare(settings, paths, fragments, tag)
    tally: dict[str, int] = {}
    for entry in entries.values():
        tally[entry["status"]] = tally.get(entry["status"], 0) + 1
    engine = RadioEngine.from_project(paths.root)
    print(f"Fragments in vocabulary: {len(fragments)}")
    print("Fragment status: " + ", ".join(f"{tally[key]} {key}" for key in sorted(tally)))
    print(f"Fragments the engine will play: {len(engine.fragments)}")
    for fragment_id, problem in sorted(engine.fragment_problems.items()):
        print(f"  {fragment_id}: {problem}")
    print(f"Prerecorded messages the engine will play: {len(engine.messages)}")
    if errors:
        print("Validation failed:")
        for error in errors:
            print(f"- {error}")
        return 2
    print("Validation passed.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate numerical radio fragments with ElevenLabs.")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--pilot", action="store_true", help="Fragments needed by the eight example messages.")
    selection.add_argument("--all", action="store_true", help="Every fragment and override.")
    selection.add_argument("--ids", nargs="+", metavar="FRAGMENT_ID")
    selection.add_argument("--group", choices=GROUPS)
    parser.add_argument("--dry-run", action="store_true", help="Show the plan and estimate. Makes no API request.")
    parser.add_argument("--generate", action="store_true", help="Generate the selected fragments.")
    parser.add_argument("--regenerate", action="store_true", help="Generate even if a matching file exists.")
    parser.add_argument("--validate", action="store_true", help="Check vocabulary, overrides and fragment files.")
    parser.add_argument("--write-vocabulary", action="store_true", help="Write fragments.json from vocabulary.py.")
    parser.add_argument("--list", action="store_true", help="List every selected fragment with its context.")
    parser.add_argument("--confirm", action="store_true", help="Approve the printed estimate without the prompt.")
    parser.add_argument("--budget", type=float, help="Override MAX_BATCH_CREDITS for this process.")
    parser.add_argument(
        "--reported-cap",
        type=float,
        help="Stop before the credits reported by ElevenLabs could pass this amount.",
    )
    return parser


def select(fragments: list[Fragment], args) -> list[Fragment]:
    by_id = {fragment.id: fragment for fragment in fragments}
    if args.pilot:
        return [by_id[fragment_id] for fragment_id in pilot_ids(fragments)]
    if args.ids:
        unknown = [fragment_id for fragment_id in args.ids if fragment_id not in by_id]
        if unknown:
            raise UsageError("Unknown fragment id: " + ", ".join(unknown))
        return [by_id[fragment_id] for fragment_id in dict.fromkeys(args.ids)]
    if args.group:
        return [fragment for fragment in fragments if group_of(fragment) == args.group]
    if args.all:
        return list(fragments)
    raise UsageError("Choose --pilot, --all, --ids or --group.")


def main(argv: list[str] | None = None, root: Path = ROOT) -> int:
    args = build_parser().parse_args(argv)
    paths = project_paths(root)
    try:
        settings = load_settings(root=root)
        tag = fragment_tag(root)
    except ValueError as exc:
        print(exc)
        return 2
    if args.budget is not None:
        if args.budget < 0:
            print("Budget cannot be negative.")
            return 2
        settings = replace(settings, max_batch_credits=args.budget)
    for warning in malformed_env_warnings(root / ".env"):
        print(warning)
    if args.write_vocabulary:
        write_vocabulary(paths.vocabulary_file)
        catalog = write_catalog(paths.catalog_file, paths.messages_file)
        print(f"Wrote {paths.vocabulary_file.name} with {len(build_vocabulary())} base fragments.")
        print(
            f"Wrote {paths.catalog_file.name} with {catalog['counts']['messages']} messages "
            f"and {catalog['counts']['templates']} templates. Fragments are not listed."
        )
        return 0
    if args.validate:
        return cmd_validate(paths, settings, tag)
    if args.generate and args.dry_run:
        print("Choose --dry-run or --generate, not both.")
        return 2
    if not args.generate and not args.dry_run and not args.regenerate:
        print("Choose --dry-run, --generate, --regenerate, --validate or --write-vocabulary.")
        return 2
    try:
        fragments = all_fragments(paths)
        selected = select(fragments, args)
    except (UsageError, ValueError) as exc:
        print(exc)
        return 2
    force = bool(args.regenerate)
    preview = run_fragments(settings, paths, fragments, selected, tag, force=force, dry_run=True, confirmed=False)
    print(format_batch(preview, settings, tag, selected, listing=args.list, dry_run=True))
    if args.dry_run:
        return 0
    if preview.refused:
        return 2
    if not any(plan.action == "generate" for plan in preview.plans):
        print("Nothing needs generation.")
        return 0
    try:
        settings.require_credentials()
    except MissingCredentials as exc:
        print(exc)
        return 2
    confirmed, how = ask_confirmation(args.confirm, sys.stdin.isatty(), input)
    if not confirmed:
        print(f"Paid generation cancelled ({how}). No speech request was made.")
        return 2
    client = FragmentSpeechClient(settings.api_key)
    batch = run_fragments(
        settings, paths, fragments, selected, tag,
        force=force, dry_run=False, confirmed=True, client=client, check_account=True,
        reported_cap=args.reported_cap,
    )
    print(format_batch(batch, settings, tag, selected, listing=False, dry_run=False))
    if batch.refused:
        return 2
    return 1 if any(status == "failed" for _fid, status, _detail in batch.outcomes) else 0


if __name__ == "__main__":
    sys.exit(main())
