"""Hybrid radio engine.

Resolution order for every segment of a transmission:
1. A complete prerecorded message, or a prerecorded override covering a fragment run.
2. Assembled fragments.
3. Otherwise the segment is reported as needing dynamic TTS, and no audio is produced.

The engine does not decide whether a call should be made, and it never fills in a
number that did not arrive as a validated Reading.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import audio
from .assembler import AssemblyConfig, SentenceAudio, TransmissionAudio, assemble_transmission, prepare_sentence
from .readings import ReadingError
from .templates import render_template
from .vocabulary import Fragment, build_vocabulary, fragment_tts_text, load_overrides

DYNAMIC_TTS_TAG = "[focused, concise]"
EFFECT_DIR = "RADIOEFFECT"
OPENING_FILE = "OPENING.mp3"
CLOSING_FILE = "CLOSING.mp3"


@dataclass(frozen=True)
class MessageCall:
    message_id: str


@dataclass(frozen=True)
class TemplateCall:
    template_id: str
    readings: dict


@dataclass
class SegmentPlan:
    kind: str
    request: str
    status: str
    display_text: str | None = None
    spoken_text: str | None = None
    units: list[str] = field(default_factory=list)
    files: list[Path] = field(default_factory=list)
    overrides_used: list[str] = field(default_factory=list)
    missing: list[dict] = field(default_factory=list)
    tts_text: str | None = None
    reason: str | None = None
    values: dict = field(default_factory=dict)

    def as_json(self, audio_root: Path | None = None) -> dict:
        def show(path: Path) -> str:
            if audio_root is not None:
                try:
                    return path.relative_to(audio_root).as_posix()
                except ValueError:
                    pass
            return path.as_posix()

        return {
            "kind": self.kind,
            "request": self.request,
            "status": self.status,
            "display_text": self.display_text,
            "spoken_text": self.spoken_text,
            "units": list(self.units),
            "files": [show(path) for path in self.files],
            "overrides_used": list(self.overrides_used),
            "missing": list(self.missing),
            "tts_text": self.tts_text,
            "reason": self.reason,
            "values": self.values,
        }


@dataclass
class TransmissionPlan:
    segments: list[SegmentPlan]

    @property
    def status(self) -> str:
        if any(segment.status == "rejected" for segment in self.segments):
            return "rejected"
        if any(segment.status == "needs_dynamic_tts" for segment in self.segments):
            return "needs_dynamic_tts"
        return "ready"

    @property
    def dynamic_requests(self) -> list[dict]:
        return [
            {"segment": index, "tts_text": segment.tts_text, "missing": segment.missing}
            for index, segment in enumerate(self.segments)
            if segment.status == "needs_dynamic_tts"
        ]


class NotReady(RuntimeError):
    pass


def _sha256(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _load_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def verified_messages(audio_root: Path, manifest: dict | None) -> tuple[dict[str, Path], dict[str, dict]]:
    """Message id to MP3 path, for messages whose file still matches the manifest checksum."""
    if not manifest:
        return {}, {}
    entries = manifest.get("messages") or {}
    available: dict[str, Path] = {}
    for message_id, entry in entries.items():
        if not entry.get("available"):
            continue
        path = audio_root / Path(entry["filename"])
        if entry.get("sha256") and _sha256(path) == entry["sha256"]:
            available[message_id] = path
    return available, entries


def verified_fragments(
    audio_root: Path,
    fragments_manifest: dict | None,
    messages_manifest: dict | None,
    vocabulary: dict[str, Fragment],
) -> tuple[dict[str, Path], dict[str, str]]:
    """Fragment id to MP3 path. A fragment counts only if its text, context, voice, model,
    settings and checksum all match. Anything else is listed with the reason."""
    available: dict[str, Path] = {}
    problems: dict[str, str] = {}
    if not fragments_manifest:
        return available, problems
    tag = fragments_manifest.get("fragment_audio_tag", "")
    reference = messages_manifest or {}
    for fragment_id, entry in (fragments_manifest.get("fragments") or {}).items():
        fragment = vocabulary.get(fragment_id)
        if fragment is None:
            problems[fragment_id] = "not in the current vocabulary"
            continue
        if not entry.get("available"):
            continue
        if entry.get("generated_tts_text") != fragment_tts_text(fragment, tag):
            problems[fragment_id] = "recorded text differs from the current vocabulary"
            continue
        if entry.get("generated_previous_text") != fragment.previous_text or entry.get(
            "generated_next_text"
        ) != fragment.next_text:
            problems[fragment_id] = "recorded context differs from the current vocabulary"
            continue
        if reference:
            for key in ("voice_id", "model_id", "settings_signature"):
                if entry.get(key) != reference.get(key):
                    problems[fragment_id] = f"{key} differs from the 96 prerecorded messages"
                    break
            if fragment_id in problems:
                continue
        path = audio_root / Path(fragment.filename)
        if not entry.get("sha256") or _sha256(path) != entry["sha256"]:
            problems[fragment_id] = "audio file is missing or its checksum changed"
            continue
        available[fragment_id] = path
    return available, problems


class RadioEngine:
    def __init__(
        self,
        *,
        audio_root: Path,
        messages: dict[str, Path],
        message_entries: dict[str, dict],
        fragments: dict[str, Path],
        vocabulary: dict[str, Fragment],
        overrides: list[Fragment],
        opening: Path,
        closing: Path,
        config: AssemblyConfig | None = None,
        allow_preview_values: bool = False,
        fragment_problems: dict[str, str] | None = None,
    ):
        self.audio_root = Path(audio_root)
        self.messages = dict(messages)
        self.message_entries = dict(message_entries)
        self.fragments = dict(fragments)
        self.vocabulary = dict(vocabulary)
        self.overrides = sorted(overrides, key=lambda item: (-len(item.replaces), item.id))
        self.opening = Path(opening)
        self.closing = Path(closing)
        self.config = config or AssemblyConfig()
        self.allow_preview_values = allow_preview_values
        self.fragment_problems = dict(fragment_problems or {})
        self._decoded: dict[Path, np.ndarray] = {}

    @classmethod
    def from_project(cls, root: Path, *, allow_preview_values: bool = False, config: AssemblyConfig | None = None):
        root = Path(root)
        audio_root = root / "audio"
        base = build_vocabulary()
        overrides = load_overrides(root / "overrides.json", base)
        vocabulary = {fragment.id: fragment for fragment in base + overrides}
        messages_manifest = _load_json(root / "metadata" / "manifest.json")
        messages, entries = verified_messages(audio_root, messages_manifest)
        fragments_manifest = _load_json(root / "metadata" / "fragments_manifest.json")
        fragments, problems = verified_fragments(audio_root, fragments_manifest, messages_manifest, vocabulary)
        return cls(
            audio_root=audio_root,
            messages=messages,
            message_entries=entries,
            fragments=fragments,
            vocabulary=vocabulary,
            overrides=overrides,
            opening=audio_root / EFFECT_DIR / OPENING_FILE,
            closing=audio_root / EFFECT_DIR / CLOSING_FILE,
            config=config,
            allow_preview_values=allow_preview_values,
            fragment_problems=problems,
        )

    def apply_overrides(self, fragment_ids: tuple[str, ...]) -> tuple[list[str], list[str]]:
        units: list[str] = []
        used: list[str] = []
        index = 0
        while index < len(fragment_ids):
            for override in self.overrides:
                span = len(override.replaces)
                if override.id in self.fragments and tuple(fragment_ids[index : index + span]) == override.replaces:
                    units.append(override.id)
                    used.append(override.id)
                    index += span
                    break
            else:
                units.append(fragment_ids[index])
                index += 1
        return units, used

    def _unit_path(self, unit_id: str) -> Path | None:
        return self.fragments.get(unit_id) or self.messages.get(unit_id)

    def _missing(self, unit_id: str) -> dict:
        if unit_id in self.vocabulary:
            return {"id": unit_id, "reason": self.fragment_problems.get(unit_id, "not generated yet")}
        if unit_id in self.message_entries:
            return {"id": unit_id, "reason": "prerecorded MP3 is missing or changed"}
        return {"id": unit_id, "reason": "outside the recorded vocabulary"}

    def plan_segment(self, call) -> SegmentPlan:
        if isinstance(call, MessageCall):
            entry = self.message_entries.get(call.message_id)
            if entry is None:
                return SegmentPlan("message", call.message_id, "rejected", reason=f"Unknown message id {call.message_id}.")
            if call.message_id in self.messages:
                return SegmentPlan(
                    "message",
                    call.message_id,
                    "prerecorded",
                    display_text=entry.get("text"),
                    spoken_text=entry.get("text"),
                    units=[call.message_id],
                    files=[self.messages[call.message_id]],
                )
            return SegmentPlan(
                "message",
                call.message_id,
                "needs_dynamic_tts",
                display_text=entry.get("text"),
                spoken_text=entry.get("text"),
                missing=[{"id": call.message_id, "reason": "prerecorded MP3 is missing or changed"}],
                tts_text=entry.get("tts_text"),
            )
        if isinstance(call, TemplateCall):
            try:
                sentence = render_template(call.template_id, call.readings, allow_preview=self.allow_preview_values)
            except ReadingError as exc:
                return SegmentPlan("template", call.template_id, "rejected", reason=str(exc))
            units, used = self.apply_overrides(sentence.fragment_ids)
            values = {name: data for name, data in sentence.values}
            files = [self._unit_path(unit) for unit in units]
            missing = [self._missing(unit) for unit, path in zip(units, files) if path is None]
            if missing:
                return SegmentPlan(
                    "template",
                    call.template_id,
                    "needs_dynamic_tts",
                    display_text=sentence.display_text,
                    spoken_text=sentence.spoken_text,
                    units=units,
                    overrides_used=used,
                    missing=missing,
                    tts_text=f"{DYNAMIC_TTS_TAG} {sentence.spoken_text}",
                    values=values,
                )
            from_messages = bool(units) and all(unit in self.messages for unit in units)
            return SegmentPlan(
                "template",
                call.template_id,
                "prerecorded" if from_messages else "assembled",
                display_text=sentence.display_text,
                spoken_text=sentence.spoken_text,
                units=units,
                files=[path for path in files if path is not None],
                overrides_used=used,
                values=values,
            )
        return SegmentPlan("unknown", type(call).__name__, "rejected", reason="Use MessageCall or TemplateCall.")

    def plan(self, calls: list) -> TransmissionPlan:
        if not calls:
            return TransmissionPlan([SegmentPlan("empty", "", "rejected", reason="A transmission needs at least one segment.")])
        return TransmissionPlan([self.plan_segment(call) for call in calls])

    def _decode(self, path: Path) -> np.ndarray:
        if path not in self._decoded:
            self._decoded[path] = audio.decode(path)
        return self._decoded[path]

    def render(self, plan: TransmissionPlan) -> TransmissionAudio:
        if plan.status != "ready":
            raise NotReady(
                f"Transmission status is {plan.status}. No audio was produced, so no incomplete speech is played."
            )
        for effect in (self.opening, self.closing):
            if not effect.is_file():
                raise NotReady(f"Radio effect {effect.name} is missing.")
        sentences: list[SentenceAudio] = []
        for segment in plan.segments:
            units = [(unit, self._decode(path)) for unit, path in zip(segment.units, segment.files)]
            from_messages = all(unit in self.messages for unit in segment.units)
            sentences.append(
                prepare_sentence(
                    units,
                    self.config,
                    strip_stray=segment.kind == "template" and not from_messages,
                )
            )
        return assemble_transmission(sentences, self._decode(self.opening), self._decode(self.closing), self.config)

    def report(self, plan: TransmissionPlan, rendered: TransmissionAudio | None = None) -> dict:
        document = {
            "status": plan.status,
            "segments": [segment.as_json(self.audio_root) for segment in plan.segments],
            "dynamic_requests": plan.dynamic_requests,
        }
        if rendered is not None:
            document.update(
                {
                    "duration_s": round(len(rendered.samples) / audio.RATE, 3),
                    "speech_gain_db": round(rendered.speech_gain_db, 2),
                    "peak_limited": rendered.peak_limited,
                    "boundaries_s": {
                        name: [round(start / audio.RATE, 3), round(end / audio.RATE, 3)]
                        for name, (start, end) in rendered.boundaries.items()
                    },
                    "joins": [join.as_json() for sentence in rendered.sentences for join in sentence.joins],
                    "clip_flags": {
                        clip.unit_id: list(clip.flags)
                        for sentence in rendered.sentences
                        for clip in sentence.clips
                        if clip.flags
                    },
                    "needs_review": rendered.needs_review,
                }
            )
        return document
