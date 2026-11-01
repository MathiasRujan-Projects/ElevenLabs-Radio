"""Generate the F1 26 race-engineer radio library as separate MP3 files.

This tool does not read telemetry, choose strategy, or play audio.
A message priority does not authorize playback.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from config import (
    CATEGORIES,
    MESSAGES_PER_CATEGORY,
    ROOT,
    TAG_CAPABLE_MODELS,
    TAG_INCOMPATIBLE_MODELS,
    MissingCredentials,
    Settings,
    load_settings,
    malformed_env_warnings,
)

LISTENING_TEST = ("PIT_001", "TYRE_001", "FUEL_004")
SCHEMA_VERSION = 1
PROJECT_NAME = "f1-26-race-engineer-radio"
PLAYBACK_RULE = (
    "Priority does not authorize playback. "
    "Validate the triggering condition before playing a message."
)
REQUIRED_FIELDS = ("id", "category", "text", "audio_tag", "tts_text", "filename", "priority")
ID_RE = re.compile(rf"^({'|'.join(CATEGORIES)})_(\d{{3}})$")
TAG_RE = re.compile(r"^\[[a-z]+(?:, [a-z]+)*\]$")
APPROVED_TAGS = frozenset(
    {
        "[calm, measured]",
        "[focused, concise]",
        "[firm, controlled]",
        "[firm, decisive, controlled]",
        "[neutral, brief]",
    }
)
SECRET_RE = re.compile(r"sk_[A-Za-z0-9]+")
RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}
SOUND_EFFECT_TAGS = frozenset(
    {"gunshot", "applause", "clapping", "explosion", "static", "radio", "thunder"}
)

TAG_NOTES = {
    "excited": (
        "documented",
        "Listed in ElevenLabs' published audio-tag examples. It can turn theatrical on TRAFFIC_006 and FLAG_008.",
        "[pleased, controlled]",
    ),
    "focused": (
        "pattern_compatible",
        "Not in the published example list. Eleven v4 treats brackets as freeform delivery direction, like [casual] or [measured].",
        "[focused, concise]",
    ),
    "calm": (
        "pattern_compatible",
        "Not in the published example list. It matches the documented adjective pattern.",
        "[calm, measured]",
    ),
    "firm": (
        "pattern_compatible",
        "Not in the published example list. It can sound sharp if the voice follows it too strongly.",
        "[firm, controlled]",
    ),
    "urgent": (
        "pattern_compatible",
        "Not in the published example list. This is the tag most likely to push the voice toward shouting. Listen to PIT_001 first.",
        "[urgent, controlled, not shouting]",
    ),
    "confident": (
        "pattern_compatible",
        "Not in the published example list. It matches the documented adjective pattern.",
        "[confident, steady]",
    ),
    "reassuring": (
        "pattern_compatible",
        "Not in the published example list. It matches the documented adjective pattern.",
        "[reassuring, calm]",
    ),
    "serious": (
        "pattern_compatible",
        "Not in the published example list. It matches the documented adjective pattern.",
        "[serious, controlled]",
    ),
}

PRICING_NOTE = (
    "Estimate only, not a quote. "
    "Credits use CREDIT_PER_CHARACTER (default 1 per submitted character, including the audio tag). "
    "ElevenLabs' published API list price for eleven_v4 is $0.08 per 1,000 characters "
    "(pricing page checked 14 October 2026). "
    "Subscription credits and API dollar billing are different units. "
    "A Voice Library multiplier is not included unless CREDIT_PER_CHARACTER is changed, "
    "or the account model metadata reports one during --verify-account."
)


class LibraryError(Exception):
    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("\n".join(errors))


class UsageError(Exception):
    pass


class ModelNotAvailable(RuntimeError):
    pass


class SpeechError(Exception):
    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retryable: bool = False,
        retry_after: float | None = None,
    ):
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable
        self.retry_after = retry_after


@dataclass(frozen=True)
class Message:
    id: str
    category: str
    text: str
    audio_tag: str
    tts_text: str
    filename: str
    priority: int

    @property
    def character_count(self) -> int:
        return len(self.tts_text)


@dataclass(frozen=True)
class RemoteModel:
    model_id: str
    name: str
    can_do_text_to_speech: bool
    token_cost_factor: float | None
    character_cost_multiplier: float | None
    languages: tuple[str, ...]


@dataclass(frozen=True)
class TagFinding:
    tag: str
    status: str
    detail: str
    alternative: str


@dataclass(frozen=True)
class TagAudit:
    blocking: bool
    summary: str
    findings: tuple[TagFinding, ...]


@dataclass(frozen=True)
class Plan:
    message: Message
    action: str
    reason: str


@dataclass
class CreditEstimate:
    selected_count: int
    selected_characters: int
    send_count: int
    send_characters: int
    estimated_credits: float
    estimated_usd: float
    assumption: str


@dataclass
class BatchResult:
    plans: list[Plan]
    estimate: CreditEstimate
    audit: TagAudit
    dry_run: bool
    refused: str | None = None
    outcomes: list[tuple[str, str, str]] = field(default_factory=list)
    voice_name: str | None = None


def redact(text: str, secret: str = "") -> str:
    cleaned = text.replace(secret, "[REDACTED]") if secret else text
    return SECRET_RE.sub("[REDACTED]", cleaned)


def expected_ids() -> list[str]:
    return [f"{category}_{index:03d}" for category in CATEGORIES for index in range(1, MESSAGES_PER_CATEGORY + 1)]


def audio_path(settings: Settings, message: Message) -> Path:
    return settings.audio_root / message.category / f"{message.id}.mp3"


def looks_like_mp3(data: bytes) -> bool:
    if len(data) < 128:
        return False
    if data.startswith(b"ID3"):
        return True
    return data[0] == 0xFF and (data[1] & 0xE0) == 0xE0


def load_messages(path: Path) -> list[Message]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise LibraryError([f"{path.name} is not valid JSON: {exc}"]) from exc
    if not isinstance(raw, list):
        raise LibraryError([f"{path.name} must be a JSON list of message objects."])
    messages, errors = parse_message_list(raw, expect_complete=True)
    if errors:
        raise LibraryError(errors)
    return messages


def parse_message_list(raw: list, *, expect_complete: bool) -> tuple[list[Message], list[str]]:
    errors: list[str] = []
    messages: list[Message] = []
    seen_ids: set[str] = set()
    seen_files: set[str] = set()
    if not isinstance(raw, list):
        return [], ["Message library must be a list."]
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            errors.append(f"Item {index} is not an object.")
            continue
        extra = sorted(set(item) - set(REQUIRED_FIELDS))
        missing = [name for name in REQUIRED_FIELDS if name not in item]
        if missing or extra:
            label = item.get("id", f"item {index}")
            if missing:
                errors.append(f"{label} is missing {', '.join(missing)}.")
            if extra:
                errors.append(f"{label} has unexpected fields: {', '.join(extra)}.")
            continue
        built, item_errors = _build_message(item)
        errors.extend(item_errors)
        if built is None:
            continue
        if built.id in seen_ids:
            errors.append(f"Duplicate message id {built.id}.")
        if built.filename in seen_files:
            errors.append(f"Duplicate filename {built.filename}.")
        seen_ids.add(built.id)
        seen_files.add(built.filename)
        messages.append(built)
    if expect_complete:
        expected = expected_ids()
        actual = {message.id for message in messages}
        for message_id in expected:
            if message_id not in actual:
                errors.append(f"Missing message {message_id}.")
        for message_id in sorted(actual - set(expected)):
            errors.append(f"Unexpected message id {message_id}.")
        if len(messages) != len(expected):
            errors.append(f"Expected {len(expected)} messages, found {len(messages)}.")
        for category in CATEGORIES:
            count = sum(1 for message in messages if message.category == category)
            if count != MESSAGES_PER_CATEGORY:
                errors.append(f"{category} has {count} messages; expected {MESSAGES_PER_CATEGORY}.")
    return messages, errors


def _build_message(item: dict) -> tuple[Message | None, list[str]]:
    errors: list[str] = []
    message_id = item["id"]
    if not isinstance(message_id, str) or ID_RE.fullmatch(message_id) is None:
        errors.append(f"{message_id!r} is not a valid message id.")
        return None, errors
    category = item["category"]
    prefix = message_id.split("_", 1)[0]
    if category != prefix:
        errors.append(f"{message_id} category {category!r} does not match its id.")
    text = item["text"]
    tag = item["audio_tag"]
    filename = item["filename"]
    if not isinstance(text, str) or text.strip() != text or not text:
        errors.append(f"{message_id} text must be a non-empty string without surrounding whitespace.")
    elif "[" in text or "]" in text:
        errors.append(f"{message_id} text must not contain the audio tag.")
    if not isinstance(tag, str) or tag not in APPROVED_TAGS:
        allowed = ", ".join(sorted(APPROVED_TAGS))
        errors.append(f"{message_id} audio_tag must be one of: {allowed}.")
    expected_tts = f"{tag} {text}" if isinstance(tag, str) and isinstance(text, str) else ""
    if item["tts_text"] != expected_tts:
        errors.append(f"{message_id} tts_text must be the tag, a space, then the spoken text.")
    expected_filename = f"{prefix}/{message_id}.mp3"
    if filename != expected_filename or "\\" in str(filename):
        errors.append(f"{message_id} filename must be {expected_filename}.")
    priority = item["priority"]
    if isinstance(priority, bool) or not isinstance(priority, int) or not 1 <= priority <= 5:
        errors.append(f"{message_id} priority must be an integer from 1 to 5.")
    if errors:
        return None, errors
    return Message(message_id, category, text, tag, item["tts_text"], filename, priority), []


def audit_tags(model_id: str, tags: set[str]) -> TagAudit:
    findings: list[TagFinding] = []
    bare_tags = sorted(tag.strip("[]") for tag in tags)
    for bare in bare_tags:
        full = f"[{bare}]"
        if full in APPROVED_TAGS:
            findings.append(
                TagFinding(
                    full,
                    "approved",
                    "Controlled pit-wall direction used by this library.",
                    "Remove the tag if a clip speaks the brackets aloud.",
                )
            )
        elif bare in TAG_NOTES:
            status, detail, alternative = TAG_NOTES[bare]
            findings.append(TagFinding(full, status, detail, alternative))
        else:
            findings.append(
                TagFinding(
                    f"[{bare}]",
                    "unlisted",
                    "This tag is not part of the reviewed library guidance.",
                    "Remove the tag if a test clip speaks the brackets aloud.",
                )
            )
    effect_tags = sorted(bare for bare in bare_tags if bare in SOUND_EFFECT_TAGS)
    if model_id in TAG_CAPABLE_MODELS and effect_tags:
        names = ", ".join(f"[{tag}]" for tag in effect_tags)
        return TagAudit(
            True,
            f"{names} can be performed as sound effects. Source recordings must stay free of effects. "
            "Remove those tags before generation. No other model was selected.",
            tuple(findings),
        )
    if model_id in TAG_CAPABLE_MODELS:
        summary = (
            f"{model_id} accepts freeform audio tags as delivery direction. "
            "Eleven v4 has no style or speed control, and this generator does not send those fields or audio effects. "
            "The library uses five controlled directions. Combined tags follow the same pattern as published "
            "directions such as [quietly curious]. They are not a guaranteed menu. "
            "If a clip speaks the brackets aloud, remove the tag from that line and regenerate it."
        )
        return TagAudit(False, summary, tuple(findings))
    if model_id in TAG_INCOMPATIBLE_MODELS:
        summary = (
            f"{model_id} does not support ElevenLabs audio tags. "
            "The square brackets would likely be spoken aloud. "
            "Generation with this model is refused. "
            "Set ELEVENLABS_MODEL_ID=eleven_v4 if this account can use it. "
            "No substitute model was selected."
        )
        return TagAudit(True, summary, tuple(findings))
    summary = (
        f"{model_id} is not a documented audio-tag model. "
        "ElevenLabs documents tags for eleven_v4, eleven_v4_turbo, and eleven_v3. "
        "Generation is refused so a tag is not spoken literally. "
        "No substitute model was selected."
    )
    return TagAudit(True, summary, tuple(findings))


def build_convert_kwargs(settings: Settings, text: str) -> dict:
    kwargs = {
        "voice_id": settings.voice_id,
        "text": text,
        "model_id": settings.model_id,
        "output_format": settings.output_format,
        "language_code": settings.language_code,
        "voice_settings": {
            "stability": settings.stability,
            "similarity_boost": settings.similarity_boost,
        },
        "apply_text_normalization": settings.apply_text_normalization,
    }
    if settings.seed is not None:
        kwargs["seed"] = settings.seed
    if not kwargs["language_code"]:
        del kwargs["language_code"]
    return kwargs


def inspect_audio(path: Path) -> tuple[bool, str | None, int | None]:
    if not path.is_file():
        return False, None, None
    data = path.read_bytes()
    if not looks_like_mp3(data):
        return False, None, len(data)
    return True, hashlib.sha256(data).hexdigest(), len(data)


def blank_entry(message: Message, prior: dict | None) -> dict:
    prior = prior or {}
    return {
        "id": message.id,
        "category": message.category,
        "text": message.text,
        "audio_tag": message.audio_tag,
        "tts_text": message.tts_text,
        "filename": message.filename,
        "priority": message.priority,
        "character_count": message.character_count,
        "status": prior.get("status", "pending"),
        "available": False,
        "voice_id": prior.get("voice_id"),
        "model_id": prior.get("model_id"),
        "settings_signature": prior.get("settings_signature"),
        "generated_tts_text": prior.get("generated_tts_text"),
        "bytes": prior.get("bytes"),
        "sha256": prior.get("sha256"),
        "generated_at": prior.get("generated_at"),
        "error": prior.get("error"),
    }


def classify_local(message: Message, entry: dict, path: Path, settings: Settings) -> str:
    file_ok, digest, _size = inspect_audio(path)
    has_record = bool(entry.get("generated_tts_text"))
    matches = (
        file_ok
        and has_record
        and entry.get("generated_tts_text") == message.tts_text
        and entry.get("voice_id") == settings.voice_id
        and entry.get("model_id") == settings.model_id
        and entry.get("settings_signature") == settings.settings_signature()
        and entry.get("sha256") == digest
    )
    if matches:
        return "generated"
    if file_ok and not has_record:
        return "unverified"
    if has_record and not file_ok:
        return "missing"
    if file_ok and has_record:
        return "stale"
    if entry.get("error") and entry.get("status") == "failed":
        return "failed"
    return "pending"


def apply_status(entry: dict, status: str) -> None:
    entry["status"] = status
    entry["available"] = status == "generated"
    if status == "generated":
        if not str(entry.get("error") or "").startswith("Regeneration failed"):
            entry["error"] = None
    elif status == "pending":
        entry["error"] = None
    elif status == "stale":
        entry["error"] = "Local audio does not match the current text, voice, model, or settings."
    elif status == "missing":
        entry["error"] = "Recorded audio is missing or empty."
    elif status == "unverified":
        entry["error"] = "An MP3 is on disk without generation metadata."
    elif status == "failed":
        entry["error"] = entry.get("error") or "Generation failed."


def action_for(status: str, *, force: bool) -> tuple[str, str]:
    if status == "generated" and not force:
        return "skip", "metadata matches the current text, voice, model, and settings"
    if status == "generated" and force:
        return "generate", "regenerate requested"
    if status == "unverified" and not force:
        return "hold", "a local MP3 exists without generation metadata, so it was not replaced"
    if status == "unverified" and force:
        return "generate", "regenerate requested for an unverified file"
    if status == "missing":
        return "generate", "recorded file is missing or empty"
    if status == "failed":
        return "generate", "previous attempt failed"
    if status == "stale":
        return "generate", "text, voice, model, or settings differ from the local file"
    return "generate", "not generated yet"


def load_manifest(path: Path) -> dict | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def save_manifest(path: Path, manifest: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def manifest_document(settings: Settings, entries: dict[str, dict], updated_at: str) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "project": PROJECT_NAME,
        "audio_root": "audio",
        "playback_rule": PLAYBACK_RULE,
        "voice_id": settings.voice_id,
        "model_id": settings.model_id,
        "settings": settings.generation_settings(),
        "settings_signature": settings.settings_signature(),
        "updated_at": updated_at,
        "messages": entries,
    }


def lookup_message(manifest: dict, message_id: str) -> dict:
    messages = manifest.get("messages") or {}
    if message_id not in messages:
        raise KeyError(message_id)
    return messages[message_id]


def available_audio_path(manifest: dict, message_id: str, project_root: Path) -> Path | None:
    entry = lookup_message(manifest, message_id)
    if not entry.get("available"):
        return None
    return project_root / manifest.get("audio_root", "audio") / Path(entry["filename"])


def validate_manifest(manifest: dict, messages: list[Message], settings: Settings) -> list[str]:
    errors: list[str] = []
    if not isinstance(manifest, dict):
        return ["Manifest is not an object."]
    if manifest.get("schema_version") != SCHEMA_VERSION:
        errors.append("Manifest schema_version is not 1.")
    if manifest.get("playback_rule") != PLAYBACK_RULE:
        errors.append("Manifest is missing the playback rule.")
    stored = manifest.get("messages")
    if not isinstance(stored, dict):
        return errors + ["Manifest messages must be an object keyed by message id."]
    expected = {message.id for message in messages}
    for message_id in sorted(expected - set(stored)):
        errors.append(f"Manifest is missing {message_id}.")
    for message_id in sorted(set(stored) - expected):
        errors.append(f"Manifest has unknown message {message_id}.")
    by_id = {message.id: message for message in messages}
    for message_id, entry in stored.items():
        message = by_id.get(message_id)
        if message is None or not isinstance(entry, dict):
            continue
        for field_name in ("text", "audio_tag", "tts_text", "filename", "priority", "category"):
            if entry.get(field_name) != getattr(message, field_name):
                errors.append(f"{message_id} manifest {field_name} does not match messages.json.")
        path = audio_path(settings, message)
        if entry.get("available"):
            file_ok, digest, _size = inspect_audio(path)
            if not file_ok:
                errors.append(f"{message_id} is marked available but the MP3 is missing or invalid.")
            elif entry.get("sha256") != digest:
                errors.append(f"{message_id} checksum does not match the MP3.")
            if entry.get("generated_tts_text") != message.tts_text:
                errors.append(f"{message_id} was marked available for different text.")
            if not entry.get("voice_id") or not entry.get("model_id") or not entry.get("settings_signature"):
                errors.append(f"{message_id} is missing voice, model, or settings metadata.")
            if entry.get("status") != "generated":
                errors.append(f"{message_id} is available but its status is {entry.get('status')}.")
        elif entry.get("status") == "generated":
            errors.append(f"{message_id} says generated but available is false.")
    return errors


def _format_amount(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.2f}"


def build_estimate(selected: list[Message], generating: list[Message], settings: Settings) -> CreditEstimate:
    send_characters = sum(message.character_count for message in generating)
    credits = send_characters * settings.credit_per_character
    return CreditEstimate(
        selected_count=len(selected),
        selected_characters=sum(message.character_count for message in selected),
        send_count=len(generating),
        send_characters=send_characters,
        estimated_credits=credits,
        estimated_usd=(send_characters / 1000) * settings.usd_per_1k_characters,
        assumption=(
            f"Estimated at {settings.credit_per_character:g} subscription credit "
            "per character submitted in tts_text, including the audio tag."
        ),
    )


def budget_refusal(estimate: CreditEstimate, settings: Settings) -> str:
    return (
        f"Estimated credits {_format_amount(estimate.estimated_credits)} exceed "
        f"the batch budget {_format_amount(settings.max_batch_credits)}. "
        "No speech request was made. Raise MAX_BATCH_CREDITS or select fewer messages."
    )


def prepare_entries(settings: Settings, messages: list[Message]) -> dict[str, dict]:
    previous = load_manifest(settings.manifest_path)
    stored = (previous or {}).get("messages", {})
    entries: dict[str, dict] = {}
    for message in messages:
        entry = blank_entry(message, stored.get(message.id))
        apply_status(entry, classify_local(message, entry, audio_path(settings, message), settings))
        entries[message.id] = entry
    return entries


def plan_selection(entries: dict[str, dict], selected: list[Message], *, force: bool) -> list[Plan]:
    plans = []
    for message in selected:
        action, reason = action_for(entries[message.id]["status"], force=force)
        plans.append(Plan(message, action, reason))
    return plans


def mark_success(entry: dict, message: Message, settings: Settings, data: bytes, generated_at: str) -> None:
    entry.update(
        {
            "status": "generated",
            "available": True,
            "voice_id": settings.voice_id,
            "model_id": settings.model_id,
            "settings_signature": settings.settings_signature(),
            "generated_tts_text": message.tts_text,
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "generated_at": generated_at,
            "error": None,
        }
    )


def write_mp3(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    try:
        partial.write_bytes(data)
        os.replace(partial, path)
    finally:
        if partial.exists():
            partial.unlink()


def cleanup_partials(audio_root: Path) -> None:
    if not audio_root.exists():
        return
    for partial in audio_root.glob("*/*.mp3.partial"):
        partial.unlink(missing_ok=True)


def status_of(exc: BaseException) -> int | None:
    for owner in (exc, getattr(exc, "response", None)):
        if owner is None:
            continue
        for attr in ("status_code", "status"):
            value = getattr(owner, attr, None)
            if value is None:
                continue
            try:
                return int(value)
            except (TypeError, ValueError):
                continue
    return None


def retry_after_of(exc: BaseException) -> float | None:
    headers = getattr(exc, "headers", None) or getattr(getattr(exc, "response", None), "headers", None)
    if headers is None or not hasattr(headers, "get"):
        return None
    value = None
    for key in headers:
        if str(key).lower() == "retry-after":
            value = headers[key]
            break
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def is_network_error(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    return type(exc).__name__.lower() in {
        "connecterror",
        "readtimeout",
        "writetimeout",
        "connecttimeout",
        "pooltimeout",
        "networkerror",
        "remoteprotocolerror",
        "timeoutexception",
    }


def public_error_message(exc: BaseException, secret: str = "") -> str:
    body = getattr(exc, "body", None)
    message = None
    if isinstance(body, dict):
        detail = body.get("detail")
        if isinstance(detail, dict):
            message = detail.get("message")
        elif isinstance(detail, str):
            message = detail
    status = status_of(exc)
    if message:
        prefix = f"HTTP {status}: " if status else ""
        return redact(f"{prefix}{message}", secret)
    return redact(str(exc), secret) or exc.__class__.__name__


def classify_error(exc: BaseException, secret: str = "") -> SpeechError:
    if isinstance(exc, SpeechError):
        return exc
    status = status_of(exc)
    retryable = status in RETRYABLE_STATUS or (status is None and is_network_error(exc))
    return SpeechError(
        public_error_message(exc, secret),
        status_code=status,
        retryable=retryable,
        retry_after=retry_after_of(exc),
    )


def backoff_delay(failed_attempt: int, settings: Settings, retry_after: float | None) -> float:
    delay = settings.retry_base_delay_seconds * (2 ** (failed_attempt - 1))
    if retry_after is not None:
        delay = max(delay, retry_after)
    return min(settings.retry_max_delay_seconds, delay)


def synthesize_with_retries(client, settings: Settings, text: str, sleeper: Callable[[float], None]) -> bytes:
    attempts = settings.max_retries + 1
    last: SpeechError | None = None
    for attempt in range(1, attempts + 1):
        try:
            data = client.convert(settings, text)
            if not isinstance(data, (bytes, bytearray)) or len(data) == 0:
                raise SpeechError("ElevenLabs returned empty audio.", retryable=True)
            if not looks_like_mp3(bytes(data)):
                raise SpeechError("ElevenLabs returned data that is not an MP3.", retryable=False)
            return bytes(data)
        except SpeechError as exc:
            last = exc
        except Exception as exc:
            last = classify_error(exc, settings.api_key)
        if last is None or attempt >= attempts or not last.retryable:
            if last is None:
                raise SpeechError("Generation failed.", retryable=False)
            raise last
        sleeper(backoff_delay(attempt, settings, last.retry_after))
    raise SpeechError("Generation failed.", retryable=False)


def require_model(models: list[RemoteModel], model_id: str) -> RemoteModel:
    found = next((model for model in models if model.model_id == model_id), None)
    available = ", ".join(sorted(model.model_id for model in models if model.can_do_text_to_speech)) or "(none)"
    if found is None:
        raise ModelNotAvailable(
            f"The configured model {model_id} is not in this account's model list. "
            "No other model was selected. "
            f"Text-to-speech models reported by the account: {available}."
        )
    if not found.can_do_text_to_speech:
        raise ModelNotAvailable(
            f"{model_id} is listed for this account but can_do_text_to_speech is false. "
            "No speech was requested and no substitute model was selected. "
            f"Text-to-speech models reported by the account: {available}."
        )
    return found


def live_credit_factor(model: RemoteModel) -> float | None:
    if model.character_cost_multiplier is not None:
        return model.character_cost_multiplier
    return model.token_cost_factor


class ElevenLabsSpeechClient:
    """Thin adapter around the official SDK. Constructing it does not generate speech."""

    def __init__(self, api_key: str):
        from elevenlabs import VoiceSettings
        from elevenlabs.client import ElevenLabs

        self._api_key = api_key
        self._client = ElevenLabs(api_key=api_key)
        self._voice_settings = VoiceSettings

    def convert(self, settings: Settings, text: str) -> bytes:
        kwargs = build_convert_kwargs(settings, text)
        voice_settings = self._voice_settings(**kwargs.pop("voice_settings"))
        try:
            stream = self._client.text_to_speech.convert(voice_settings=voice_settings, **kwargs)
            return b"".join(stream)
        except Exception as exc:
            raise classify_error(exc, self._api_key) from None

    def list_tts_models(self) -> list[RemoteModel]:
        remote: list[RemoteModel] = []
        for model in self._client.models.list():
            rates = getattr(model, "model_rates", None)
            multiplier = getattr(rates, "character_cost_multiplier", None) if rates is not None else None
            languages = tuple(
                getattr(lang, "language_id", None) or str(lang)
                for lang in (getattr(model, "languages", None) or [])
            )
            remote.append(
                RemoteModel(
                    model_id=str(model.model_id),
                    name=str(getattr(model, "name", model.model_id) or model.model_id),
                    can_do_text_to_speech=bool(getattr(model, "can_do_text_to_speech", False)),
                    token_cost_factor=_optional_float(getattr(model, "token_cost_factor", None)),
                    character_cost_multiplier=_optional_float(multiplier),
                    languages=languages,
                )
            )
        return remote

    def get_voice(self, voice_id: str) -> dict:
        voice = self._client.voices.get(voice_id)
        labels = getattr(voice, "labels", None) or {}
        if not isinstance(labels, dict):
            dump = getattr(labels, "model_dump", None) or getattr(labels, "dict", None)
            labels = dump() if dump else {}
        sharing = getattr(voice, "sharing", None)
        return {
            "voice_id": getattr(voice, "voice_id", voice_id),
            "name": getattr(voice, "name", None),
            "category": getattr(voice, "category", None),
            "labels": labels if isinstance(labels, dict) else {},
            "sharing_rate": getattr(sharing, "rate", None) if sharing is not None else None,
        }

    def subscription_snapshot(self) -> dict:
        sub = self._client.user.subscription.get()
        limit = getattr(sub, "character_limit", None)
        count = getattr(sub, "character_count", None)
        remaining = limit - count if isinstance(limit, int) and isinstance(count, int) else None
        return {
            "tier": getattr(sub, "tier", None),
            "status": getattr(sub, "status", None),
            "character_count": count,
            "character_limit": limit,
            "characters_remaining": remaining,
            "next_character_count_reset_unix": getattr(sub, "next_character_count_reset_unix", None),
        }


def _optional_float(value) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def run_batch(
    settings: Settings,
    messages: list[Message],
    selected: list[Message],
    *,
    force: bool,
    dry_run: bool,
    confirmed: bool,
    client=None,
    check_account: bool = False,
    sleeper: Callable[[float], None] = time.sleep,
    clock: Callable[[], str] | None = None,
    printer: Callable[[str], None] = print,
) -> BatchResult:
    clock = clock or _utc_now
    audit = audit_tags(settings.model_id, {message.audio_tag for message in messages})
    entries = prepare_entries(settings, messages)
    plans = plan_selection(entries, selected, force=force)
    generating = [plan.message for plan in plans if plan.action == "generate"]
    estimate = build_estimate(selected, generating, settings)
    refused = None
    if audit.blocking:
        refused = audit.summary
    elif generating and estimate.estimated_credits > settings.max_batch_credits:
        refused = budget_refusal(estimate, settings)
    elif generating and not dry_run and not confirmed:
        refused = "Paid generation was not confirmed. No speech request was made."
    result = BatchResult(plans, estimate, audit, dry_run, refused)
    if dry_run or refused or not generating:
        result.outcomes = _idle_outcomes(plans)
        return result
    if client is None:
        result.refused = "No speech client was provided. No speech request was made."
        return result
    if check_account:
        try:
            remote = require_model(client.list_tts_models(), settings.model_id)
            voice = client.get_voice(settings.voice_id)
            result.voice_name = voice.get("name")
            factor = live_credit_factor(remote)
            if factor is not None:
                live_credits = estimate.send_characters * factor
                if live_credits > settings.max_batch_credits:
                    result.refused = (
                        f"The account reports a cost factor of {factor:g}, "
                        f"so this batch is about {_format_amount(live_credits)} credits. "
                        f"That exceeds the budget {_format_amount(settings.max_batch_credits)}. "
                        "No speech request was made."
                    )
                    return result
                if live_credits > estimate.estimated_credits + 1e-9:
                    result.refused = (
                        f"The account reports a cost factor of {factor:g}, "
                        f"above the estimate of {_format_amount(estimate.estimated_credits)} credits. "
                        "Set CREDIT_PER_CHARACTER to that factor and confirm the higher estimate. "
                        "No speech request was made and no other model was selected."
                    )
                    return result
        except Exception as exc:
            result.refused = public_error_message(exc, settings.api_key)
            return result
    cleanup_partials(settings.audio_root)
    outcomes: list[tuple[str, str, str]] = []
    stop = False
    for index, message in enumerate(generating):
        if stop:
            outcomes.append((message.id, "not_attempted", "stopped after an authentication error"))
            continue
        if index and settings.request_interval_seconds:
            sleeper(settings.request_interval_seconds)
        printer(f"Generating {message.id} ({index + 1}/{len(generating)})")
        try:
            data = synthesize_with_retries(client, settings, message.tts_text, sleeper)
            write_mp3(audio_path(settings, message), data)
            mark_success(entries[message.id], message, settings, data, clock())
            outcomes.append((message.id, "generated", message.filename))
        except SpeechError as exc:
            note = redact(str(exc), settings.api_key)
            current = classify_local(message, entries[message.id], audio_path(settings, message), settings)
            if current == "generated":
                entries[message.id]["error"] = f"Regeneration failed; previous recording kept. {note}"
                entries[message.id]["status"] = "generated"
                entries[message.id]["available"] = True
            else:
                entries[message.id]["status"] = "failed"
                entries[message.id]["available"] = False
                entries[message.id]["error"] = note
            outcomes.append((message.id, "failed", note))
            if exc.status_code in {401, 403}:
                stop = True
        save_manifest(settings.manifest_path, manifest_document(settings, entries, clock()))
    outcomes.extend(_idle_outcomes(plans))
    result.outcomes = outcomes
    return result


def _idle_outcomes(plans: list[Plan]) -> list[tuple[str, str, str]]:
    outcomes = []
    for plan in plans:
        if plan.action == "skip":
            outcomes.append((plan.message.id, "skipped", plan.reason))
        elif plan.action == "hold":
            outcomes.append((plan.message.id, "held", plan.reason))
    return outcomes


def _utc_now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def format_audit(audit: TagAudit) -> str:
    lines = ["Audio tag check:", audit.summary]
    for finding in audit.findings:
        lines.append(f"  {finding.tag} ({finding.status}): {finding.detail}")
        lines.append(f"    Alternative if the listening test sounds wrong: {finding.alternative}")
    lines.append(
        "Listening test before any larger batch: "
        + ", ".join(LISTENING_TEST)
        + ". Urgent, calm, and firm delivery."
    )
    return "\n".join(lines)


def format_report(result: BatchResult, settings: Settings) -> str:
    voice = settings.voice_id or "(not set)"
    lines = [
        "F1 26 race engineer radio",
        f"Model: {settings.model_id or '(not set)'}",
        f"Voice: {voice}",
        f"Stability: {settings.stability:.2f}",
        f"Similarity: {settings.similarity_boost:.2f}",
        f"Output: {settings.output_format}",
        f"Text normalization: {settings.apply_text_normalization}",
        f"Seed: {settings.seed if settings.seed is not None else 'none'}",
        f"Settings signature: {settings.settings_signature()[:12]}",
        "",
        format_audit(result.audit),
        "",
        f"Selected messages: {result.estimate.selected_count}",
        f"Characters in the selection, including tags: {result.estimate.selected_characters}",
        f"Messages that would call the API: {result.estimate.send_count}",
        f"Characters that would be submitted: {result.estimate.send_characters}",
        f"Estimated credits: {_format_amount(result.estimate.estimated_credits)}",
        f"Estimated API list price: ${result.estimate.estimated_usd:.6f}",
        result.estimate.assumption,
        PRICING_NOTE,
        f"Batch credit budget: {_format_amount(settings.max_batch_credits)}",
        "",
    ]
    grouped = {"skip": [], "hold": [], "generate": []}
    for plan in result.plans:
        grouped[plan.action].append(plan)
    lines.append(f"Already current: {len(grouped['skip'])}")
    for plan in grouped["skip"]:
        lines.append(f"  {plan.message.id}  {plan.message.filename}")
    if not grouped["skip"]:
        lines.append("  (none)")
    lines.append(f"Held locally, not sent: {len(grouped['hold'])}")
    for plan in grouped["hold"]:
        lines.append(f"  {plan.message.id}  {plan.reason}")
    if not grouped["hold"]:
        lines.append("  (none)")
    lines.append(f"Need generation: {len(grouped['generate'])}")
    for plan in grouped["generate"]:
        lines.append(
            f"  {plan.message.id}  priority {plan.message.priority}  "
            f"{plan.message.character_count} characters  {plan.message.filename}  {plan.reason}"
        )
    if not grouped["generate"]:
        lines.append("  (none)")
    if result.refused:
        prefix = "A paid run would stop before any speech request" if result.dry_run else "Stopped before any speech request"
        lines.extend(["", f"{prefix}: {result.refused}"])
    if result.dry_run:
        lines.extend(["", "Dry-run: no ElevenLabs request was made."])
    if result.outcomes:
        counts: dict[str, int] = {}
        for _message_id, status, _detail in result.outcomes:
            counts[status] = counts.get(status, 0) + 1
        summary = ", ".join(f"{counts[key]} {key}" for key in sorted(counts))
        lines.extend(["", f"Result: {summary}."])
        for message_id, status, detail in result.outcomes:
            if status in {"failed", "not_attempted"}:
                lines.append(f"  {message_id}  {status}  {detail}")
    return "\n".join(lines)


def select_messages(messages: list[Message], *, ids: tuple[str, ...] | None, category: str | None) -> list[Message]:
    by_id = {message.id: message for message in messages}
    if ids is not None:
        if len(ids) != len(set(ids)):
            raise UsageError("The command repeats a message id. No speech request was made.")
        missing = [message_id for message_id in ids if message_id not in by_id]
        if missing:
            raise UsageError(
                "Unknown message id: " + ", ".join(missing) + ". No speech request was made."
            )
        return [by_id[message_id] for message_id in ids]
    if category is not None:
        chosen = [message for message in messages if message.category == category]
        if not chosen:
            known = ", ".join(CATEGORIES)
            raise UsageError(f"Unknown category {category}. Categories: {known}.")
        return chosen
    return list(messages)


def ask_confirmation(explicit: bool, interactive: bool, reader: Callable[[str], str]) -> tuple[bool, str]:
    if explicit:
        return True, "--confirm"
    if not interactive:
        return False, "stdin is not interactive. Re-run with --confirm after reading the estimate."
    answer = reader("Type yes to spend ElevenLabs credits on this batch: ")
    if answer.strip() == "yes":
        return True, "typed yes"
    return False, "confirmation was not exactly yes"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate individual F1 26 race-engineer radio MP3s with ElevenLabs.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  python generate.py --dry-run\n"
            "  python generate.py --dry-run --generate PIT_001 TYRE_001 FUEL_004\n"
            "  python generate.py --generate PIT_001 TYRE_001 FUEL_004\n"
            "  python generate.py --generate-category PIT\n"
            "  python generate.py --generate-all\n"
            "  python generate.py --regenerate PIT_001\n"
            "  python generate.py --validate\n"
            "  python generate.py --verify-account\n"
        ),
    )
    parser.add_argument("--dry-run", action="store_true", help="Show the plan and credit estimate. Makes no API request.")
    parser.add_argument("--generate", nargs="+", metavar="MESSAGE_ID", help="Generate one or more message ids.")
    parser.add_argument("--generate-category", metavar="CATEGORY", help="Generate every message in one category.")
    parser.add_argument("--generate-all", action="store_true", help="Generate every message that is not already current.")
    parser.add_argument("--regenerate", nargs="+", metavar="MESSAGE_ID", help="Generate again even if a matching MP3 exists.")
    parser.add_argument("--validate", action="store_true", help="Check the library and manifest. Makes no API request.")
    parser.add_argument("--verify-account", action="store_true", help="Read models, voice, and subscription. Does not generate speech.")
    parser.add_argument("--confirm", action="store_true", help="Approve the printed estimate without the interactive prompt.")
    parser.add_argument("--budget", type=float, help="Override MAX_BATCH_CREDITS for this process.")
    return parser


@dataclass(frozen=True)
class Request:
    kind: str
    ids: tuple[str, ...] | None = None
    category: str | None = None
    force: bool = False


def parse_request(args: argparse.Namespace) -> Request:
    chosen = []
    if args.generate:
        chosen.append("generate")
    if args.generate_category:
        chosen.append("category")
    if args.generate_all:
        chosen.append("all")
    if args.regenerate:
        chosen.append("regenerate")
    if args.validate:
        chosen.append("validate")
    if args.verify_account:
        chosen.append("verify")
    if args.dry_run and not chosen:
        return Request("dry-run")
    if len(chosen) != 1:
        raise UsageError(
            "Choose one of --dry-run, --generate, --generate-category, --generate-all, "
            "--regenerate, --validate, or --verify-account."
        )
    operation = chosen[0]
    if args.dry_run and operation in {"validate", "verify"}:
        raise UsageError("--dry-run cannot be combined with --validate or --verify-account.")
    if operation == "validate":
        return Request("validate")
    if operation == "verify":
        return Request("verify")
    kind = "dry-run" if args.dry_run else ("regenerate" if operation == "regenerate" else "generate")
    if operation == "generate":
        return Request(kind, ids=tuple(args.generate))
    if operation == "category":
        return Request(kind, category=args.generate_category)
    if operation == "all":
        return Request(kind)
    return Request(kind, ids=tuple(args.regenerate), force=True)


def _configure_output() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            continue


def cmd_validate(settings: Settings, messages: list[Message]) -> int:
    audit = audit_tags(settings.model_id, {message.audio_tag for message in messages})
    print(format_audit(audit))
    print(f"Messages: {len(messages)}")
    present = sum(1 for message in messages if audio_path(settings, message).is_file())
    print(f"Audio files on disk: {present} of {len(messages)}")
    errors: list[str] = []
    if audit.blocking:
        errors.append(audit.summary)
    if settings.manifest_path.is_file():
        try:
            manifest = load_manifest(settings.manifest_path)
        except json.JSONDecodeError as exc:
            errors.append(f"Manifest is not valid JSON: {exc}")
        else:
            errors.extend(validate_manifest(manifest or {}, messages, settings))
    else:
        print("Manifest: not created yet. That is expected before the first generation.")
    if errors:
        print("Validation failed:")
        for error in errors:
            print(f"- {error}")
        return 2
    print("Validation passed.")
    return 0


def cmd_verify(settings: Settings, messages: list[Message]) -> int:
    settings.require_credentials()
    client = ElevenLabsSpeechClient(settings.api_key)
    print(f"Configured model: {settings.model_id}")
    print(f"Configured voice id: {settings.voice_id}")
    try:
        models = client.list_tts_models()
    except Exception as exc:
        print(public_error_message(exc, settings.api_key))
        return 2
    print("Account text-to-speech models:")
    for model in models:
        if model.can_do_text_to_speech or model.model_id == settings.model_id:
            print(
                f"  {model.model_id}  name={model.name}  tts={model.can_do_text_to_speech}  "
                f"token_cost_factor={model.token_cost_factor}  "
                f"character_cost_multiplier={model.character_cost_multiplier}"
            )
    try:
        chosen = require_model(models, settings.model_id)
    except ModelNotAvailable as exc:
        print(redact(str(exc), settings.api_key))
        print("No substitute model was selected.")
        return 2
    print(f"{chosen.model_id} is available for text to speech on this account.")
    english = "en" in chosen.languages
    print(f"English language code listed for this model: {english}.")
    try:
        voice = client.get_voice(settings.voice_id)
    except Exception as exc:
        print("Voice lookup failed: " + public_error_message(exc, settings.api_key))
        return 2
    labels = voice.get("labels") or {}
    print(f"Voice name: {redact(str(voice.get('name')), settings.api_key)}")
    print(f"Voice category: {voice.get('category')}")
    print(f"Voice labels: {redact(json.dumps(labels, ensure_ascii=False), settings.api_key)}")
    if voice.get("sharing_rate") not in (None, 1, 1.0):
        print(
            f"Voice sharing rate: {voice.get('sharing_rate')}. "
            "This can multiply credit use. Set CREDIT_PER_CHARACTER before generating."
        )
    accent = str(labels.get("accent") or labels.get("accent_label") or "")
    if accent and not any(word in accent.lower() for word in ("british", "england", "united kingdom", "rp")):
        print(
            f"Accent label is {accent!r}. British pronunciation comes from the voice, not from language code en. "
            "Choose a British voice before the listening test."
        )
    elif accent:
        print(f"Accent label: {accent}.")
    else:
        print("No accent label was returned. Confirm the accent by listening to the three test clips.")
    try:
        subscription = client.subscription_snapshot()
        print(
            "Subscription character counter "
            f"(this can differ from API dollar billing): tier={subscription['tier']} "
            f"status={subscription['status']} "
            f"used={subscription['character_count']} "
            f"limit={subscription['character_limit']} "
            f"remaining={subscription['characters_remaining']}"
        )
    except Exception as exc:
        print("Subscription could not be read: " + public_error_message(exc, settings.api_key))
    print(format_audit(audit_tags(settings.model_id, {message.audio_tag for message in messages})))
    print("No speech was generated.")
    return 0


def main(argv: list[str] | None = None) -> int:
    _configure_output()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        settings = load_settings()
    except ValueError as exc:
        print(exc)
        return 2
    if args.budget is not None:
        if args.budget < 0:
            print("Budget cannot be negative.")
            return 2
        from dataclasses import replace

        settings = replace(settings, max_batch_credits=args.budget)
    for warning in malformed_env_warnings(settings.messages_path.parent / ".env"):
        print(warning)
    try:
        request = parse_request(args)
    except UsageError as exc:
        print(exc)
        return 2
    try:
        messages = load_messages(settings.messages_path)
    except (OSError, LibraryError) as exc:
        print(exc)
        return 2
    if request.kind == "validate":
        if args.confirm:
            print("--confirm was ignored because validation does not generate audio.")
        return cmd_validate(settings, messages)
    if request.kind == "verify":
        try:
            return cmd_verify(settings, messages)
        except MissingCredentials as exc:
            print(exc)
            return 2
    try:
        selected = select_messages(messages, ids=request.ids, category=request.category)
    except UsageError as exc:
        print(exc)
        return 2
    preview = run_batch(
        settings,
        messages,
        selected,
        force=request.force,
        dry_run=True,
        confirmed=False,
        client=None,
        printer=lambda _message: None,
    )
    print(format_report(preview, settings))
    if request.kind == "dry-run":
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
    print(f"Confirmation accepted ({how}).")
    client = ElevenLabsSpeechClient(settings.api_key)
    result = run_batch(
        settings,
        messages,
        selected,
        force=request.force,
        dry_run=False,
        confirmed=True,
        client=client,
        check_account=True,
    )
    print(format_report(result, settings))
    if result.refused:
        return 2
    if any(status == "failed" for _message_id, status, _detail in result.outcomes):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
