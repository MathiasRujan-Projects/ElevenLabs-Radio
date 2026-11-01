"""Tests for the assembled numerical radio engine. No test calls ElevenLabs."""

from __future__ import annotations

import hashlib
import json
import sys
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import generate_fragments as gf
from config import Settings
from radio_assembly import audio
from radio_assembly.assembler import AssemblyConfig, assemble_transmission, prepare_sentence
from radio_assembly.catalog import PlanError, build_catalog, calls_from_plan
from radio_assembly.engine import MessageCall, NotReady, RadioEngine, TemplateCall, verified_fragments
from radio_assembly.numbers import NumberError, decimal_words, integer_words, to_decimal
from radio_assembly.readings import Reading, ReadingError
from radio_assembly.templates import example_readings, render_template
from radio_assembly.vocabulary import (
    Fragment,
    VocabularyError,
    build_vocabulary,
    fragment_tts_text,
    load_overrides,
    vocabulary_document,
)

RATE = audio.RATE


def tone(freq=150.0, amp=0.2, ms=300, lead_ms=60, tail_ms=60) -> np.ndarray:
    count = int(RATE * ms / 1000)
    t = np.arange(count) / RATE
    body = (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    signal = np.concatenate([np.zeros(int(RATE * lead_ms / 1000), np.float32), body, np.zeros(int(RATE * tail_ms / 1000), np.float32)])
    return np.repeat(signal[:, None], 2, axis=1)


def telemetry(quantity, unit, value, source="telemetry", validated=True):
    return Reading(quantity, value, unit, source, validated, reference="lap 12")


def plan_ids(template_id, **slots):
    readings = {name: telemetry(*spec) for name, spec in slots.items()}
    return render_template(template_id, readings)


# Numbers


def test_integer_and_decimal_words():
    assert integer_words(0) == "zero"
    assert integer_words(13) == "thirteen"
    assert integer_words(20) == "twenty"
    assert integer_words(23) == "twenty-three"
    assert integer_words(48) == "forty-eight"
    assert integer_words(100) == "one hundred"
    assert integer_words(105) == "one hundred and five"
    assert integer_words(1234) == "one thousand two hundred and thirty-four"
    assert decimal_words(Decimal("2.4")) == "two point four"
    assert decimal_words(to_decimal(0.05)) == "zero point one"
    assert decimal_words(to_decimal(2.45)) == "two point five"
    assert decimal_words(Decimal("12.04")) == "twelve point zero"


@pytest.mark.parametrize("bad", [True, float("nan"), float("inf"), "2.4", None])
def test_non_numbers_are_refused(bad):
    with pytest.raises(NumberError):
        to_decimal(bad)


# Templates


EXPECTED = {
    "GAP_AHEAD": (("P_GAP_AHEAD_IS", "N_SEC_2_4"), "Gap ahead is 2.4 seconds.", "Gap ahead is two point four seconds."),
    "GAP_BEHIND": (("P_GAP_BEHIND_IS", "N_SEC_1_7"), "Gap behind is 1.7 seconds.", "Gap behind is one point seven seconds."),
    "PACE_GAIN_RATE": (("P_YOURE_GAINING", "N_TENTHS_LAP_3"), "You're gaining three tenths per lap.", "You're gaining three tenths per lap."),
    "GAINED_OVER_LAPS": (
        ("N_WINDOW_005", "P_YOUVE_GAINED_AFTER", "N_SEC_3_5"),
        "Over the last five laps, you've gained 3.5 seconds.",
        "Over the last five laps, you've gained three point five seconds.",
    ),
    "FUEL_LAPS_LEFT": (("P_FUEL_FOR", "N_FUEL_LAPS_012"), "We have fuel for 12 more laps.", "We have fuel for twelve more laps."),
    "FUEL_MARGIN": (("P_FUEL_MARGIN_PLUS", "N_FUEL_PLUS_0_3"), "Fuel margin is plus 0.3 laps.", "Fuel margin is plus zero point three laps."),
    "TYRE_WEAR": (("P_TYRE_WEAR_IS", "N_PCT_048"), "Tyre wear is 48 percent.", "Tyre wear is forty-eight percent."),
    "PIT_WINDOW_OPENS": (("P_PIT_WINDOW_OPENS_ON_LAP", "N_INT_023_END"), "Pit window opens on lap 23.", "Pit window opens on lap twenty-three."),
    "LAPS_REMAINING": (("N_LAPS_REM_005",), "Five laps remaining.", "Five laps remaining."),
}


def test_examples_render_deterministically():
    vocabulary = {fragment.id for fragment in build_vocabulary()}
    for template_id, readings in example_readings():
        first = render_template(template_id, readings, allow_preview=True)
        second = render_template(template_id, readings, allow_preview=True)
        assert first == second
        ids, display, spoken = EXPECTED[template_id]
        assert first.fragment_ids == ids
        assert first.display_text == display
        assert first.spoken_text == spoken
        assert set(first.fragment_ids) <= vocabulary


def test_rounding_and_ranges():
    assert plan_ids("GAP_AHEAD", gap=("gap_ahead", "s", 12.36)).display_text == "Gap ahead is 12 seconds."
    assert plan_ids("GAP_AHEAD", gap=("gap_ahead", "s", 9.96)).fragment_ids[1] == "N_SEC_010"
    assert plan_ids("GAP_AHEAD", gap=("gap_ahead", "s", 9.94)).fragment_ids[1] == "N_SEC_9_9"
    one_tenth = plan_ids("PACE_GAIN_RATE", rate=("time_gained_per_lap", "s/lap", 0.1))
    assert one_tenth.spoken_text == "You're gaining one tenth per lap."
    fast = plan_ids("PACE_LOSS_RATE", rate=("time_lost_per_lap", "s/lap", 1.24))
    assert fast.fragment_ids == ("P_YOURE_LOSING", "N_SEC_LAP_1_2")
    assert fast.display_text == "You're losing 1.2 seconds per lap."
    one = plan_ids("LAPS_REMAINING", laps=("laps_remaining", "laps", 1))
    assert one.display_text == one.spoken_text == "One lap remaining."
    assert plan_ids("LAPS_REMAINING", laps=("laps_remaining", "laps", 12)).display_text == "12 laps remaining."
    assert plan_ids("FUEL_LAPS_LEFT", laps=("fuel_laps_left", "laps", 1.99)).spoken_text == "We have fuel for one more lap."
    assert plan_ids("FUEL_LAPS_LEFT", laps=("fuel_laps_left", "laps", 12.8)).display_text == "We have fuel for 12 more laps."
    critical = plan_ids("FUEL_LAPS_LEFT", laps=("fuel_laps_left", "laps", 0.7))
    assert critical.fragment_ids == ("FUEL_007",)
    assert critical.spoken_text == "Fuel is critical. Save fuel now."
    assert plan_ids("FUEL_MARGIN", margin=("fuel_margin_laps", "laps", 0.04)).fragment_ids == ("P_FUEL_ON_TARGET",)
    short = plan_ids("FUEL_MARGIN", margin=("fuel_margin_laps", "laps", -0.41))
    assert short.fragment_ids == ("P_WE_ARE", "N_FUEL_SHORT_0_5")
    assert short.display_text == "We are 0.5 laps short on fuel."
    assert plan_ids("FUEL_MARGIN", margin=("fuel_margin_laps", "laps", -0.01)).spoken_text == "We are zero point one laps short on fuel."
    lost = plan_ids("LOST_OVER_LAPS", time=("time_lost_over_window", "s", 12.2), laps=("window_laps", "laps", 10))
    assert lost.display_text == "Over the last 10 laps, you've lost 12 seconds."
    values = dict(plan_ids("GAP_AHEAD", gap=("gap_ahead", "s", 2.43)).values)
    assert values["gap"]["measured"] == "2.43" and values["gap"]["spoken"] == "2.4"
    with pytest.raises(ReadingError, match="rounds to zero"):
        plan_ids("GAP_AHEAD", gap=("gap_ahead", "s", 0.04))


@pytest.mark.parametrize(
    "reading, message",
    [
        (2.4, "bare float"),
        (Reading("gap_ahead", 2.4, "s", "telemetry", False), "not been validated"),
        (Reading("gap_ahead", 2.4, "s", "simulation", True), "not telemetry"),
        (Reading("gap_ahead", 2.4, "s", "preview", True), "preview value"),
        (Reading("gap_behind", 2.4, "s", "telemetry", True), "expects gap_ahead"),
        (Reading("gap_ahead", 2.4, "ms", "telemetry", True), "expects s"),
        (Reading("gap_ahead", -1.0, "s", "telemetry", True), "plausible range"),
        (Reading("gap_ahead", float("nan"), "s", "telemetry", True), "not finite"),
    ],
)
def test_readings_must_be_validated_measurements(reading, message):
    with pytest.raises(ReadingError, match=message):
        render_template("GAP_AHEAD", {"gap": reading})


def test_slot_shape_is_checked():
    with pytest.raises(ReadingError, match="whole number"):
        render_template("PIT_WINDOW_OPENS", {"lap": telemetry("pit_window_open_lap", "lap", 23.5)})
    with pytest.raises(ReadingError, match="missing"):
        render_template("GAINED_OVER_LAPS", {"time": telemetry("time_gained_over_window", "s", 3.5)})
    with pytest.raises(ReadingError, match="does not use"):
        render_template("GAP_AHEAD", {"gap": telemetry("gap_ahead", "s", 2.4), "extra": telemetry("gap_ahead", "s", 1)})
    prediction = Reading("pit_window_open_lap", 23, "lap", "prediction", True)
    assert render_template("PIT_WINDOW_OPENS", {"lap": prediction}).display_text == "Pit window opens on lap 23."
    fuel = Reading("fuel_laps_left", 12.8, "laps", "prediction", True)
    assert render_template("FUEL_LAPS_LEFT", {"laps": fuel}).display_text == "We have fuel for 12 more laps."
    with pytest.raises(ReadingError, match="Unknown template"):
        render_template("FUEL_REMAINING", {"fuel": telemetry("fuel_remaining", "kg", 51)})


# Vocabulary


def test_vocabulary_file_and_shape():
    base = build_vocabulary()
    document = json.loads((ROOT / "fragments.json").read_text(encoding="utf-8"))
    assert document == vocabulary_document(base)
    ids = [fragment.id for fragment in base]
    assert len(ids) == len(set(ids)) == 874
    assert sum(fragment.kind == "number" for fragment in base) == 861
    assert "N_FUEL_LAPS_012" in ids and "P_FUEL_FOR" in ids
    assert "N_FUEL_LAPS_000" not in ids
    assert "FUEL_007" not in ids
    assert all(fragment.filename.startswith("FRAGMENTS/") for fragment in base)
    assert not any(fragment.next_text for fragment in base)
    messages = json.loads((ROOT / "messages.json").read_text(encoding="utf-8"))
    assert not {fragment.id for fragment in base} & {message["id"] for message in messages}
    assert load_overrides(ROOT / "overrides.json", base) == []


def test_radio_catalog_lists_messages_and_templates_not_fragments():
    messages = json.loads((ROOT / "messages.json").read_text(encoding="utf-8"))
    catalog = json.loads((ROOT / "radio_catalog.json").read_text(encoding="utf-8"))
    assert catalog == build_catalog(messages)
    assert catalog["counts"]["messages"] == 96
    assert catalog["counts"]["templates"] == 11
    assert catalog["counts"]["fragments_hidden"] is True
    assert catalog["no_data"] == "COMMS_008"
    assert catalog["standby"] == ["COMMS_001", "COMMS_003", "COMMS_004"]
    ids = {row["id"] for row in catalog["messages"]}
    assert ids == {row["id"] for row in messages}
    assert {row["id"] for row in catalog["templates"]} == set(EXPECTED) | {"PACE_LOSS_RATE", "LOST_OVER_LAPS"}
    dumped = json.dumps(catalog)
    assert "FRAGMENTS/" not in dumped
    assert not any(key.startswith("N_") for key in ids)
    snapshot = {
        "fuel_laps_left": Reading("fuel_laps_left", 12.8, "laps", "prediction", True),
    }
    calls = calls_from_plan(
        [{"message": "COMMS_004"}, {"template": "FUEL_LAPS_LEFT", "from": {"laps": "fuel_laps_left"}}],
        snapshot,
        message_ids=ids,
    )
    assert isinstance(calls[0], MessageCall) and calls[0].message_id == "COMMS_004"
    assert isinstance(calls[1], TemplateCall) and calls[1].template_id == "FUEL_LAPS_LEFT"
    with pytest.raises(PlanError, match="not a number"):
        calls_from_plan([{"template": "FUEL_LAPS_LEFT", "from": {"laps": 12.8}}], snapshot, message_ids=ids)
    with pytest.raises(PlanError, match="COMMS_008"):
        calls_from_plan([{"template": "GAP_AHEAD", "from": {"gap": "gap_ahead"}}], snapshot, message_ids=ids)
    with pytest.raises(PlanError, match="Unknown message"):
        calls_from_plan([{"message": "N_SEC_2_4"}], snapshot, message_ids=ids)


GAP_OVERRIDE = {"id": "O_GAP_AHEAD_2_4", "text": "Gap ahead is two point four seconds.", "replaces": ["P_GAP_AHEAD_IS", "N_SEC_2_4"]}


def test_bad_overrides_are_refused(tmp_path):
    base = build_vocabulary()
    path = tmp_path / "overrides.json"
    path.write_text(json.dumps([GAP_OVERRIDE]))
    assert [override.id for override in load_overrides(path, base)] == ["O_GAP_AHEAD_2_4"]
    path.write_text(json.dumps([dict(GAP_OVERRIDE, text="Gap ahead is two point five seconds.")]))
    with pytest.raises(VocabularyError, match="does not match"):
        load_overrides(path, base)
    path.write_text(json.dumps([dict(GAP_OVERRIDE, replaces=["P_GAP_AHEAD_IS", "U_NOPE"])]))
    with pytest.raises(VocabularyError, match="unknown"):
        load_overrides(path, base)


# Audio assembly


CONFIG = AssemblyConfig()


def test_trim_keeps_short_pad_and_fades():
    clip = tone(ms=300, lead_ms=100, tail_ms=200)
    cut, info = audio.trim(clip, relative_db=-40, floor_db=-55, pad_ms=15, fade_ms=4)
    assert not info.start_hot and not info.end_hot
    assert abs(len(cut) / RATE - 0.33) < 0.025
    assert abs(cut[0, 0]) < 1e-3 and abs(cut[-1, 0]) < 1e-3


def test_clicks_after_a_pause_are_cut_but_extra_words_are_flagged():
    word = tone(150, 0.2, ms=400, lead_ms=50, tail_ms=0)
    click = tone(150, 0.2, ms=10, lead_ms=280, tail_ms=0)
    clip = np.concatenate([word, click])
    fragment = prepare_sentence([("N_X", clip)], CONFIG, strip_stray=True)
    assert abs(len(fragment.samples) / RATE - 0.43) < 0.03
    assert not fragment.clips[0].end_hot and not fragment.clips[0].flags
    message = prepare_sentence([("MSG", clip)], CONFIG)
    assert len(message.samples) > len(fragment.samples) + RATE * 0.25
    extra = np.concatenate([word, tone(150, 0.2, ms=400, lead_ms=700, tail_ms=0)])
    kept = prepare_sentence([("N_X", extra)], CONFIG, strip_stray=True)
    assert len(kept.samples) / RATE > 1.4
    assert any("extra words" in flag for flag in kept.clips[0].flags)
    two_sentences = np.concatenate([word, tone(150, 0.2, ms=400, lead_ms=400, tail_ms=60)])
    kept = prepare_sentence([("MSG", two_sentences)], CONFIG)
    assert len(kept.samples) / RATE > 1.1


def test_fragment_levels_are_evened_within_limits():
    sentence = prepare_sentence([("A", tone(amp=0.3)), ("B", tone(amp=0.2))], CONFIG)
    levels = [audio.active_rms_db(clip.samples) for clip in sentence.clips]
    assert abs(levels[0] - levels[1]) <= 2 * CONFIG.fragment_tolerance_db + 0.2
    loud_quiet = prepare_sentence([("A", tone(amp=0.5)), ("B", tone(amp=0.02))], CONFIG)
    assert all(abs(clip.correction_db) <= CONFIG.fragment_max_correction_db + 1e-6 for clip in loud_quiet.clips)
    assert any("correction limit" in flag for clip in loud_quiet.clips for flag in clip.flags)


def test_join_detector_flags_pitch_level_and_cut_edges():
    smooth = prepare_sentence([("A", tone(150)), ("B", tone(150))], CONFIG)
    assert not smooth.joins[0].needs_review
    jump = prepare_sentence([("A", tone(120)), ("B", tone(240))], CONFIG)
    assert any("pitch jumps" in flag for flag in jump.joins[0].flags)
    cut = prepare_sentence([("A", tone(150, tail_ms=0)), ("B", tone(150))], CONFIG)
    assert any("ends without silence" in flag for flag in cut.joins[0].flags)
    assert smooth.joins[0].transition == "gap" and cut.joins[0].transition == "crossfade"


def test_cut_edges_are_crossfaded_without_a_gap():
    left, right = tone(150, tail_ms=0), tone(150)
    cut = prepare_sentence([("A", left), ("B", right)], CONFIG)
    clips = cut.clips
    overlap = int(round(RATE * CONFIG.cut_crossfade_ms / 1000))
    assert len(cut.samples) == len(clips[0].samples) + len(clips[1].samples) - overlap
    tail = clips[0].samples[-overlap:, 0]
    assert abs(tail[-1]) < 1e-3 and np.max(np.abs(tail[: overlap // 4])) > 0.05
    smooth = prepare_sentence([("A", tone(150)), ("B", tone(150))], CONFIG)
    gap = int(round(RATE * CONFIG.word_gap_ms / 1000))
    assert len(smooth.samples) == sum(len(clip.samples) for clip in smooth.clips) + gap


def test_transmission_boundaries_and_levels():
    opening = tone(1000, 0.1, ms=200, lead_ms=0, tail_ms=0)
    closing = tone(2000, 0.1, ms=150, lead_ms=0, tail_ms=0)
    sentences = [prepare_sentence([("A", tone(amp=0.05))], CONFIG), prepare_sentence([("B", tone(amp=0.05))], CONFIG)]
    result = assemble_transmission(sentences, opening, closing, CONFIG)
    start, end = result.boundaries["opening"]
    assert start == 0 and end == pytest.approx(len(opening), abs=2)
    assert result.boundaries["closing"][1] == len(result.samples)
    speech = result.samples[slice(*result.boundaries["speech"])]
    assert abs(audio.active_rms_db(speech) - CONFIG.speech_target_db) < 0.6
    assert audio.peak_db(result.samples) <= 0.0
    gap = result.boundaries["speech"][0] - result.boundaries["opening"][1]
    assert gap == pytest.approx(RATE * CONFIG.after_opening_ms / 1000, abs=1)


# Engine


ENGINE_IDS = ("P_GAP_AHEAD_IS", "N_SEC_2_4", "N_WINDOW_005", "P_YOUVE_GAINED_AFTER", "N_SEC_3_5")


def make_engine(tmp_path, *, available=ENGINE_IDS, messages=("PIT_001",), override_rows=()):
    base = build_vocabulary()
    overrides_file = tmp_path / "overrides.json"
    tmp_path.mkdir(parents=True, exist_ok=True)
    overrides_file.write_text(json.dumps(list(override_rows)), encoding="utf-8")
    overrides = load_overrides(overrides_file, base)
    vocabulary = {fragment.id: fragment for fragment in base + overrides}
    fragments = {}
    for index, fragment_id in enumerate(available):
        path = tmp_path / "audio" / f"{fragment_id}.wav"
        audio.write_wav(tone(140 + index * 2, 0.2), path)
        fragments[fragment_id] = path
    message_paths = {}
    entries = {
        "PIT_001": {"text": "Box, box.", "tts_text": "[firm, decisive, controlled] Box, box."},
        "PIT_002": {"text": "Box this lap. Box, box.", "tts_text": "[firm, decisive, controlled] Box this lap. Box, box."},
        "FUEL_007": {
            "text": "Fuel is critical. Save fuel now.",
            "tts_text": "[firm, decisive, controlled] Fuel is critical. Save fuel now.",
        },
    }
    for message_id in messages:
        path = tmp_path / "audio" / f"{message_id}.wav"
        audio.write_wav(tone(130, 0.25, ms=600), path)
        message_paths[message_id] = path
    opening = tmp_path / "audio" / "OPENING.wav"
    closing = tmp_path / "audio" / "CLOSING.wav"
    audio.write_wav(tone(1000, 0.1, ms=200, lead_ms=0, tail_ms=0), opening)
    audio.write_wav(tone(2000, 0.1, ms=150, lead_ms=0, tail_ms=0), closing)
    return RadioEngine(
        audio_root=tmp_path / "audio",
        messages=message_paths,
        message_entries=entries,
        fragments=fragments,
        vocabulary=vocabulary,
        overrides=overrides,
        opening=opening,
        closing=closing,
    )


GAP = TemplateCall("GAP_AHEAD", {"gap": Reading("gap_ahead", 2.4, "s", "telemetry", True)})


def test_hybrid_transmission_wraps_effects_once(tmp_path):
    engine = make_engine(tmp_path)
    plan = engine.plan([MessageCall("PIT_001"), GAP])
    assert plan.status == "ready"
    assert [segment.status for segment in plan.segments] == ["prerecorded", "assembled"]
    rendered = engine.render(plan)
    opening_len = len(audio.trim(audio.decode(engine.opening), relative_db=-120, floor_db=-70, pad_ms=0, fade_ms=1)[0])
    closing_len = len(audio.trim(audio.decode(engine.closing), relative_db=-120, floor_db=-70, pad_ms=0, fade_ms=1)[0])
    expected = opening_len + closing_len + int(RATE * 0.080) + int(RATE * 0.120)
    speech_start, speech_end = rendered.boundaries["speech"]
    assert len(rendered.samples) == expected + (speech_end - speech_start)
    assert rendered.boundaries["opening"] == (0, opening_len)
    assert rendered.boundaries["closing"] == (len(rendered.samples) - closing_len, len(rendered.samples))
    assert len(rendered.sentences) == 2 and len(rendered.sentences[1].joins) == 1
    gained = TemplateCall(
        "GAINED_OVER_LAPS",
        {
            "time": Reading("time_gained_over_window", 3.5, "s", "telemetry", True),
            "laps": Reading("window_laps", 5, "laps", "telemetry", True),
        },
    )
    three = engine.render(engine.plan([GAP, gained]))
    assert [len(sentence.joins) for sentence in three.sentences] == [1, 2]
    again = engine.render(engine.plan([MessageCall("PIT_001"), GAP]))
    assert np.array_equal(rendered.samples, again.samples)
    first, second = tmp_path / "a.wav", tmp_path / "b.wav"
    audio.write_wav(rendered.samples, first)
    audio.write_wav(again.samples, second)
    assert first.read_bytes() == second.read_bytes()


def test_missing_fragment_needs_dynamic_tts_and_no_audio(tmp_path):
    engine = make_engine(tmp_path, available=("P_GAP_AHEAD_IS",))
    plan = engine.plan([MessageCall("PIT_001"), GAP])
    assert plan.status == "needs_dynamic_tts"
    segment = plan.segments[1]
    assert segment.missing == [{"id": "N_SEC_2_4", "reason": "not generated yet"}]
    assert segment.tts_text == "[focused, concise] Gap ahead is two point four seconds."
    assert plan.dynamic_requests[0]["segment"] == 1
    with pytest.raises(NotReady):
        engine.render(plan)


def test_out_of_vocabulary_and_missing_message(tmp_path):
    engine = make_engine(tmp_path, messages=())
    far = TemplateCall("GAP_AHEAD", {"gap": Reading("gap_ahead", 150.0, "s", "telemetry", True)})
    segment = engine.plan([far]).segments[0]
    assert segment.status == "needs_dynamic_tts"
    assert {"id": "N_SEC_150", "reason": "outside the recorded vocabulary"} in segment.missing
    assert segment.tts_text.endswith("Gap ahead is one hundred and fifty seconds.")
    message = engine.plan([MessageCall("PIT_002")]).segments[0]
    assert message.status == "needs_dynamic_tts"
    assert message.tts_text == "[firm, decisive, controlled] Box this lap. Box, box."
    assert engine.plan([MessageCall("NOPE_001")]).status == "rejected"


def test_rejected_reading_blocks_the_transmission(tmp_path):
    engine = make_engine(tmp_path)
    bad = TemplateCall("GAP_AHEAD", {"gap": 2.4})
    plan = engine.plan([MessageCall("PIT_001"), bad])
    assert plan.status == "rejected"
    with pytest.raises(NotReady):
        engine.render(plan)


def test_override_preferred_when_recorded(tmp_path):
    recorded = ENGINE_IDS + ("O_GAP_AHEAD_2_4",)
    with_override = make_engine(tmp_path / "a", available=recorded, override_rows=[GAP_OVERRIDE]).plan([GAP]).segments[0]
    assert with_override.units == ["O_GAP_AHEAD_2_4"]
    assert with_override.overrides_used == ["O_GAP_AHEAD_2_4"]
    without = make_engine(tmp_path / "b", override_rows=[GAP_OVERRIDE]).plan([GAP]).segments[0]
    assert without.units == ["P_GAP_AHEAD_IS", "N_SEC_2_4"]
    assert without.status == "assembled"


def test_fuel_under_one_lap_plays_existing_message(tmp_path):
    engine = make_engine(tmp_path, messages=("PIT_001", "FUEL_007"))
    call = TemplateCall("FUEL_LAPS_LEFT", {"laps": Reading("fuel_laps_left", 0.7, "laps", "prediction", True)})
    segment = engine.plan([call]).segments[0]
    assert segment.status == "prerecorded"
    assert segment.units == ["FUEL_007"]
    assert segment.spoken_text == "Fuel is critical. Save fuel now."
    rendered = engine.render(engine.plan([call]))
    assert rendered.boundaries["opening"][0] == 0


def test_preview_values_need_preview_mode(tmp_path):
    engine = make_engine(tmp_path)
    preview = TemplateCall("GAP_AHEAD", {"gap": Reading("gap_ahead", 2.4, "s", "preview", True)})
    assert engine.plan([preview]).status == "rejected"
    engine.allow_preview_values = True
    assert engine.plan([preview]).status == "ready"


# Fragment manifest verification and generation


def make_settings(tmp_path: Path, **overrides) -> Settings:
    values = dict(
        api_key="sk_unitonly",
        voice_id="voice-test",
        model_id="eleven_v4",
        stability=0.75,
        similarity_boost=0.75,
        output_format="mp3_44100_128",
        language_code="en",
        seed=26,
        apply_text_normalization="off",
        max_batch_credits=1000,
        credit_per_character=1.0,
        usd_per_1k_characters=0.08,
        max_retries=2,
        retry_base_delay_seconds=1.0,
        retry_max_delay_seconds=60.0,
        request_interval_seconds=0.0,
        audio_root=tmp_path / "audio",
        manifest_path=tmp_path / "metadata" / "manifest.json",
        messages_path=ROOT / "messages.json",
    )
    values.update(overrides)
    return Settings(**values)


class FakeFragmentClient:
    def __init__(self, cost=None, failures=()):
        self.calls: list[tuple[str, str | None, str | None]] = []
        self.cost = cost
        self.failures = list(failures)

    def convert_fragment(self, settings, text, previous_text, next_text):
        self.calls.append((text, previous_text, next_text))
        if self.failures:
            raise self.failures.pop(0)
        marker = hashlib.sha256(text.encode()).digest()
        cost = self.cost(text) if self.cost else len(text)
        return b"ID3" + marker + b"\x00" * 200, f"req-{len(self.calls)}", cost


def fragment_project(tmp_path):
    paths = gf.project_paths(tmp_path)
    (tmp_path / "overrides.json").write_text((ROOT / "overrides.json").read_text(encoding="utf-8"), encoding="utf-8")
    fragments = gf.all_fragments(paths)
    return paths, fragments


def run(settings, paths, fragments, selected, **kwargs):
    defaults = dict(force=False, dry_run=False, confirmed=True, sleeper=lambda _d: None, printer=lambda _m: None)
    defaults.update(kwargs)
    return gf.run_fragments(settings, paths, fragments, selected, "", **defaults)


def test_pilot_selection_covers_examples(tmp_path):
    _paths, fragments = fragment_project(tmp_path)
    ids = gf.pilot_ids(fragments)
    for expected_ids, *_ in EXPECTED.values():
        assert set(expected_ids) <= set(ids)
    assert "P_FUEL_FOR" in ids and "N_FUEL_LAPS_012" in ids


def test_fragment_dry_run_budget_and_confirmation(tmp_path):
    paths, fragments = fragment_project(tmp_path)
    selected = fragments[:3]

    class Explode:
        def convert_fragment(self, *_args):
            raise AssertionError("API called")

    dry = run(make_settings(tmp_path), paths, fragments, selected, dry_run=True, client=Explode())
    assert dry.send_characters == sum(len(fragment.text) for fragment in selected)
    assert not paths.manifest.exists()
    broke = run(make_settings(tmp_path, max_batch_credits=1), paths, fragments, selected, client=Explode())
    assert "budget" in broke.refused
    unconfirmed = run(make_settings(tmp_path), paths, fragments, selected, confirmed=False, client=Explode())
    assert "not confirmed" in unconfirmed.refused


def test_fragment_generation_context_skip_and_regenerate(tmp_path):
    paths, fragments = fragment_project(tmp_path)
    by_id = {fragment.id: fragment for fragment in fragments}
    selected = [by_id["N_SEC_2_4"], by_id["P_GAP_AHEAD_IS"]]
    client = FakeFragmentClient()
    settings = make_settings(tmp_path)
    first = run(settings, paths, fragments, selected, client=client)
    assert client.calls == [
        ("two point four seconds.", "Gap ahead is", None),
        ("Gap ahead is", None, None),
    ]
    assert not any(fragment.next_text for fragment in fragments)
    assert first.actual_credits == len("two point four seconds.") + len("Gap ahead is")
    manifest = json.loads(paths.manifest.read_text(encoding="utf-8"))
    entry = manifest["fragments"]["N_SEC_2_4"]
    assert entry["available"] and entry["request_id"] == "req-1" and entry["character_cost"] == 23
    assert entry["generated_previous_text"] == "Gap ahead is"
    assert "sk_unitonly" not in paths.manifest.read_text(encoding="utf-8")
    run(settings, paths, fragments, selected, client=client)
    assert len(client.calls) == 2
    run(settings, paths, fragments, [by_id["N_SEC_2_4"]], client=client, force=True)
    assert len(client.calls) == 3


def test_actual_cost_above_estimate_stops_batch(tmp_path):
    paths, fragments = fragment_project(tmp_path)
    client = FakeFragmentClient(cost=lambda text: len(text) * 3)
    batch = run(make_settings(tmp_path), paths, fragments, fragments[:4], client=client)
    assert len(client.calls) == 1
    assert [status for _fid, status, _d in batch.outcomes].count("not_attempted") == 3


def test_reported_cap_stops_before_it_can_be_passed(tmp_path):
    paths, fragments = fragment_project(tmp_path)
    selected = fragments[:5]
    cap = len(selected[0].text) + len(selected[1].text) + 1
    client = FakeFragmentClient()
    batch = run(make_settings(tmp_path), paths, fragments, selected, client=client, reported_cap=cap)
    assert len(client.calls) == 2
    assert batch.actual_credits <= cap
    assert [status for _fid, status, _d in batch.outcomes].count("not_attempted") == 3


def test_fragment_rate_limit_retries_are_bounded(tmp_path):
    from generate import SpeechError

    paths, fragments = fragment_project(tmp_path)
    limited = [SpeechError("HTTP 429", status_code=429, retryable=True)] * 5
    client = FakeFragmentClient(failures=limited)
    delays = []
    batch = run(make_settings(tmp_path, max_retries=2), paths, fragments, fragments[:1], client=client, sleeper=delays.append)
    assert len(client.calls) == 3
    assert delays == [1.0, 2.0]
    assert batch.outcomes[0][1] == "failed"
    assert not (paths.audio_root / fragments[0].filename).exists()


def test_engine_only_trusts_matching_fragment_metadata(tmp_path):
    paths, fragments = fragment_project(tmp_path)
    by_id = {fragment.id: fragment for fragment in fragments}
    settings = make_settings(tmp_path)
    run(settings, paths, fragments, [by_id["N_SEC_2_4"]], client=FakeFragmentClient())
    doc = json.loads(paths.manifest.read_text(encoding="utf-8"))
    reference = {"voice_id": "voice-test", "model_id": "eleven_v4", "settings_signature": settings.settings_signature()}
    available, problems = verified_fragments(paths.audio_root, doc, reference, by_id)
    assert set(available) == {"N_SEC_2_4"}
    other_voice = dict(reference, voice_id="someone-else")
    available, problems = verified_fragments(paths.audio_root, doc, other_voice, by_id)
    assert not available and "voice_id" in problems["N_SEC_2_4"]
    changed = dict(by_id)
    changed["N_SEC_2_4"] = Fragment("N_SEC_2_4", "number", "two point five seconds.", "Gap ahead is", None, by_id["N_SEC_2_4"].filename)
    available, problems = verified_fragments(paths.audio_root, doc, reference, changed)
    assert not available and "text differs" in problems["N_SEC_2_4"]
    (paths.audio_root / by_id["N_SEC_2_4"].filename).write_bytes(b"ID3" + b"\x01" * 300)
    available, problems = verified_fragments(paths.audio_root, doc, reference, by_id)
    assert not available and "checksum" in problems["N_SEC_2_4"]


def test_fragment_tag_option_changes_text_only():
    fragment = build_vocabulary()[0]
    assert fragment_tts_text(fragment, "") == "Gap ahead is"
    assert fragment_tts_text(fragment, "[focused, concise]") == "[focused, concise] Gap ahead is"
