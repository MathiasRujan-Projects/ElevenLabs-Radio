"""Join speech fragments into sentences and wrap a transmission in the radio effects."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import audio


@dataclass(frozen=True)
class AssemblyConfig:
    trim_relative_db: float = -40.0
    trim_floor_db: float = -55.0
    trim_pad_ms: float = 15.0
    edge_fade_ms: float = 4.0
    word_gap_ms: float = 20.0
    cut_crossfade_ms: float = 15.0
    cut_join_gap_ms: float = -15.0
    stray_gap_ms: float = 200.0
    stray_max_ms: float = 60.0
    second_burst_gap_ms: float = 400.0
    sentence_gap_ms: float = 350.0
    after_opening_ms: float = 80.0
    before_closing_ms: float = 120.0
    effect_trim_floor_db: float = -70.0
    effect_gain_db: float = 0.0
    fragment_tolerance_db: float = 1.5
    fragment_max_correction_db: float = 6.0
    speech_target_db: float = -20.0
    speech_max_gain_db: float = 12.0
    peak_ceiling_db: float = -1.0
    join_level_jump_db: float = 9.0
    join_pitch_jump_semitones: float = 4.0


@dataclass(frozen=True)
class PreparedClip:
    unit_id: str
    samples: np.ndarray
    level_db: float
    correction_db: float
    start_hot: bool
    end_hot: bool
    flags: tuple[str, ...]


@dataclass(frozen=True)
class JoinReport:
    left: str
    right: str
    level_jump_db: float
    pitch_jump_semitones: float | None
    flags: tuple[str, ...]
    transition: str = "gap"

    @property
    def needs_review(self) -> bool:
        return bool(self.flags)

    def as_json(self) -> dict:
        return {
            "left": self.left,
            "right": self.right,
            "transition": self.transition,
            "level_jump_db": round(self.level_jump_db, 2),
            "pitch_jump_semitones": None if self.pitch_jump_semitones is None else round(self.pitch_jump_semitones, 2),
            "flags": list(self.flags),
            "verdict": "review" if self.flags else "ok",
        }


@dataclass
class SentenceAudio:
    samples: np.ndarray
    clips: list[PreparedClip]
    joins: list[JoinReport]


@dataclass
class TransmissionAudio:
    samples: np.ndarray
    speech_gain_db: float
    peak_limited: bool
    boundaries: dict[str, tuple[int, int]] = field(default_factory=dict)
    sentences: list[SentenceAudio] = field(default_factory=list)

    @property
    def needs_review(self) -> bool:
        return any(join.needs_review for sentence in self.sentences for join in sentence.joins) or any(
            clip.flags for sentence in self.sentences for clip in sentence.clips
        )


def prepare_sentence(
    units: list[tuple[str, np.ndarray]], config: AssemblyConfig, *, strip_stray: bool = False
) -> SentenceAudio:
    """``strip_stray`` is for short fragments only; full messages have real pauses between sentences."""
    trimmed = []
    for unit_id, samples in units:
        cut, info = audio.trim(
            samples,
            relative_db=config.trim_relative_db,
            floor_db=config.trim_floor_db,
            pad_ms=config.trim_pad_ms,
            fade_ms=0.0,
            stray_gap_ms=config.stray_gap_ms if strip_stray else None,
            stray_max_ms=config.stray_max_ms,
        )
        if info.empty:
            raise audio.AudioError(f"{unit_id} contains no speech above the silence threshold.")
        cut = audio.fade(
            cut,
            config.cut_crossfade_ms if info.start_hot else config.edge_fade_ms,
            config.cut_crossfade_ms if info.end_hot else config.edge_fade_ms,
        )
        trimmed.append((unit_id, cut, info, audio.active_rms_db(cut)))
    reference = float(np.median([level for *_rest, level in trimmed]))
    clips: list[PreparedClip] = []
    for unit_id, cut, info, level in trimmed:
        deviation = level - reference
        correction = 0.0
        flags = []
        if abs(deviation) > config.fragment_tolerance_db:
            correction = -(deviation - math.copysign(config.fragment_tolerance_db, deviation))
            if abs(correction) > config.fragment_max_correction_db:
                flags.append(
                    f"level differs from the sentence by {deviation:+.1f} dB, "
                    f"more than the {config.fragment_max_correction_db:.0f} dB correction limit"
                )
                correction = math.copysign(config.fragment_max_correction_db, correction)
        if strip_stray and audio.longest_pause_ms(cut) >= config.second_burst_gap_ms:
            flags.append("speech continues after a long pause; the clip may contain extra words and should be re-recorded")
        if info.start_hot:
            flags.append("speech starts at the first sample, so the clip may be cut")
        if info.end_hot:
            flags.append("speech runs to the last sample, so the clip may be cut")
        clips.append(
            PreparedClip(
                unit_id,
                audio.gain(cut, correction) if correction else cut,
                level + correction,
                correction,
                info.start_hot,
                info.end_hot,
                tuple(flags),
            )
        )
    joins = [analyse_join(left, right, config) for left, right in zip(clips, clips[1:])]
    gaps = [config.cut_join_gap_ms if join.transition == "crossfade" else config.word_gap_ms for join in joins]
    samples = audio.concatenate([clip.samples for clip in clips], gaps)
    return SentenceAudio(samples, clips, joins)


def analyse_join(left: PreparedClip, right: PreparedClip, config: AssemblyConfig) -> JoinReport:
    left_level = audio.edge_rms_db(left.samples, "end")
    right_level = audio.edge_rms_db(right.samples, "start")
    jump = right_level - left_level
    flags = []
    if abs(jump) > config.join_level_jump_db:
        flags.append(f"loudness changes by {jump:+.1f} dB across the join")
    left_pitch = audio.edge_pitch_hz(left.samples, "end")
    right_pitch = audio.edge_pitch_hz(right.samples, "start")
    semitones = None
    if left_pitch and right_pitch:
        semitones = 12.0 * math.log2(right_pitch / left_pitch)
        if abs(semitones) > config.join_pitch_jump_semitones:
            flags.append(f"pitch jumps {semitones:+.1f} semitones across the join")
    if left.end_hot:
        flags.append(f"{left.unit_id} ends without silence")
    if right.start_hot:
        flags.append(f"{right.unit_id} starts without silence")
    transition = "crossfade" if left.end_hot or right.start_hot else "gap"
    return JoinReport(left.unit_id, right.unit_id, jump, semitones, tuple(flags), transition)


def prepare_effect(samples: np.ndarray, config: AssemblyConfig) -> np.ndarray:
    cut, info = audio.trim(
        samples,
        relative_db=-120.0,
        floor_db=config.effect_trim_floor_db,
        pad_ms=0.0,
        fade_ms=1.0,
    )
    if info.empty:
        raise audio.AudioError("A radio effect file is silent.")
    return audio.gain(cut, config.effect_gain_db) if config.effect_gain_db else cut


def assemble_transmission(
    sentences: list[SentenceAudio],
    opening: np.ndarray,
    closing: np.ndarray,
    config: AssemblyConfig,
) -> TransmissionAudio:
    """Opening once, every sentence, closing once. Speech is levelled as one block."""
    if not sentences:
        raise audio.AudioError("A transmission needs at least one sentence.")
    speech = audio.concatenate([sentence.samples for sentence in sentences], [config.sentence_gap_ms] * (len(sentences) - 1))
    level = audio.active_rms_db(speech)
    shift = max(-config.speech_max_gain_db, min(config.speech_max_gain_db, config.speech_target_db - level))
    limited = False
    if audio.peak_db(speech) + shift > config.peak_ceiling_db:
        shift = config.peak_ceiling_db - audio.peak_db(speech)
        limited = True
    speech = audio.gain(speech, shift)
    head = prepare_effect(opening, config)
    tail = prepare_effect(closing, config)
    lead = audio.silence(config.after_opening_ms)
    trail = audio.silence(config.before_closing_ms)
    samples = np.concatenate([head, lead, speech, trail, tail], axis=0).astype(np.float32)
    speech_start = len(head) + len(lead)
    closing_start = speech_start + len(speech) + len(trail)
    boundaries = {
        "opening": (0, len(head)),
        "speech": (speech_start, speech_start + len(speech)),
        "closing": (closing_start, closing_start + len(tail)),
    }
    return TransmissionAudio(samples, shift, limited, boundaries, sentences)
