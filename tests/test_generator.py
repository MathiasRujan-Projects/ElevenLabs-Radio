"""Tests for the F1 26 radio library. No test calls ElevenLabs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import generate
from config import CATEGORIES, Settings
from generate import (
    LISTENING_TEST,
    RemoteModel,
    ask_confirmation,
    audit_tags,
    available_audio_path,
    build_convert_kwargs,
    load_messages,
    lookup_message,
    parse_message_list,
    redact,
    run_batch,
    validate_manifest,
)

SPEC = """
START_001 | [neutral, brief] Radio check. Can you hear me? | 1
START_002 | [calm, measured] We are ready. Focus on the start. | 2
START_003 | [focused, concise] Formation lap. Bring the tyres up to temperature. | 3
START_004 | [firm, controlled] Launch procedure as planned. | 4
START_005 | [firm, decisive, controlled] Lights out. Execute the launch. | 5
START_006 | [calm, measured] Good start. Keep it clean. | 2
START_007 | [calm, measured] Settle into the rhythm. | 2
START_008 | [calm, measured] First lap complete. Hold this pace. | 2
RACE_001 | [calm, measured] Pace is good. Maintain it. | 2
RACE_002 | [calm, measured] That lap was tidy. Continue. | 2
RACE_003 | [calm, measured] The car is stable. Continue. | 2
RACE_004 | [focused, concise] We are on target. Maintain this pace. | 3
RACE_005 | [calm, measured] Keep it tidy. | 2
RACE_006 | [firm, controlled] No unnecessary risks. | 3
RACE_007 | [calm, measured] The race is under control. | 2
RACE_008 | [firm, controlled] Final lap. No extra risk. | 4
PIT_001 | [firm, decisive, controlled] Box, box. | 5
PIT_002 | [firm, decisive, controlled] Box this lap. Box, box. | 5
PIT_003 | [firm, decisive, controlled] Stay out. Stay out. | 5
PIT_004 | [firm, decisive, controlled] Cancel the stop. Stay out. | 5
PIT_005 | [focused, concise] Pit window is open. | 3
PIT_006 | [firm, controlled] Pit window is closing. Be ready. | 4
PIT_007 | [firm, controlled] Watch your speed on pit entry. | 4
PIT_008 | [calm, measured] Pit stop complete. Resume the rhythm. | 2
STRAT_001 | [focused, concise] We are staying on plan A. | 3
STRAT_002 | [firm, controlled] Switching to plan B. | 4
STRAT_003 | [focused, concise] We are extending this stint. | 3
STRAT_004 | [focused, concise] An earlier stop is being considered. | 3
STRAT_005 | [focused, concise] Undercut opportunity. Stand by. | 4
STRAT_006 | [firm, controlled] We are covering the car behind. | 4
STRAT_007 | [focused, concise] The overcut is available. | 3
STRAT_008 | [focused, concise] Strategy is under review. Stand by. | 3
TYRE_001 | [calm, measured] Tyres are in good condition. | 2
TYRE_002 | [focused, concise] Tyre degradation is as expected. | 2
TYRE_003 | [focused, concise] Tyre degradation is higher than expected. | 4
TYRE_004 | [focused, concise] Tyre wear is lower than expected. | 2
TYRE_005 | [firm, controlled] Look after the front tyres. | 4
TYRE_006 | [firm, controlled] Look after the rear tyres. | 4
TYRE_007 | [firm, controlled] Protect these tyres. | 4
TYRE_008 | [firm, decisive, controlled] Tyre life is critical. We need to stop. | 5
TEMP_001 | [calm, measured] Tyre temperatures are in the window. | 2
TEMP_002 | [focused, concise] Front temperatures are climbing. | 3
TEMP_003 | [focused, concise] Rear temperatures are climbing. | 3
TEMP_004 | [firm, controlled] Cool the tyres. | 4
TEMP_005 | [calm, measured] Temperatures are under control. | 2
TEMP_006 | [focused, concise] Front grip is limited. | 3
TEMP_007 | [focused, concise] Rear traction is limited. | 3
TEMP_008 | [calm, measured] Grip is recovering. Maintain the pace. | 2
FUEL_001 | [calm, measured] Fuel level is sufficient. | 2
FUEL_002 | [focused, concise] Fuel consumption is on target. | 2
FUEL_003 | [focused, concise] Fuel use is above the plan. | 3
FUEL_004 | [firm, controlled] Fuel saving now. | 4
FUEL_005 | [firm, controlled] Lift and coast where possible. | 4
FUEL_006 | [calm, measured] The fuel margin is recovering. | 2
FUEL_007 | [firm, decisive, controlled] Fuel is critical. Save fuel now. | 5
FUEL_008 | [focused, concise] Fuel target met. Normal pace. | 2
PACE_001 | [firm, controlled] Push now. | 4
PACE_002 | [focused, concise] More pace is required. | 3
PACE_003 | [calm, measured] Pace is consistent. Maintain it. | 2
PACE_004 | [calm, measured] Manage the gap. No extra push. | 3
PACE_005 | [focused, concise] Keep the laps clean. | 3
PACE_006 | [focused, concise] Pace is improving. Maintain it. | 2
PACE_007 | [calm, measured] The pace can be managed. | 3
PACE_008 | [firm, controlled] Push now. Maximum pace. | 4
TRAFFIC_001 | [focused, concise] Car ahead is within range. | 3
TRAFFIC_002 | [focused, concise] The gap ahead is closing. | 3
TRAFFIC_003 | [focused, concise] The car behind is gaining. | 3
TRAFFIC_004 | [firm, controlled] Defend your position. | 4
TRAFFIC_005 | [focused, concise] Use the exit to set up the overtake. | 3
TRAFFIC_006 | [calm, measured] Good overtake. Well done. | 2
TRAFFIC_007 | [focused, concise] Traffic is costing time. | 3
TRAFFIC_008 | [focused, concise] Stay close. An opportunity may come. | 3
FLAG_001 | [firm, decisive, controlled] Yellow flags. Be careful. | 5
FLAG_002 | [firm, decisive, controlled] Safety car deployed. Safety car. | 5
FLAG_003 | [firm, decisive, controlled] Virtual safety car. Reduce your pace. | 5
FLAG_004 | [firm, decisive, controlled] Safety car ending. Prepare for the restart. | 5
FLAG_005 | [firm, controlled] Green flag. Racing has resumed. | 4
FLAG_006 | [firm, decisive, controlled] Red flag. Session stopped. | 5
FLAG_007 | [focused, concise] Race control has issued a penalty. | 4
FLAG_008 | [calm, measured] Chequered flag. The race is complete. | 2
CAR_001 | [focused, concise] Car damage detected. We are assessing it. | 4
CAR_002 | [focused, concise] Front wing damage confirmed. | 4
CAR_003 | [focused, concise] Rear wing damage detected. | 4
CAR_004 | [focused, concise] The damage is costing performance. | 4
CAR_005 | [firm, decisive, controlled] Significant damage. Box, box. | 5
CAR_006 | [firm, controlled] Car temperatures are too high. | 4
CAR_007 | [focused, concise] Technical issue detected. Stand by. | 4
CAR_008 | [calm, measured] The car is stable again. | 2
COMMS_001 | [neutral, brief] Copy that. | 1
COMMS_002 | [neutral, brief] Understood. | 1
COMMS_003 | [neutral, brief] Stand by. | 1
COMMS_004 | [neutral, brief] We are checking. | 1
COMMS_005 | [neutral, brief] We will update you. | 1
COMMS_006 | [firm, controlled] Negative. Stay on the current plan. | 3
COMMS_007 | [neutral, brief] Confirmed. | 1
COMMS_008 | [focused, concise] No reliable data on that yet. | 2
"""


def records_from_spec(spec: str) -> list[dict]:
    records = []
    for line in spec.strip().splitlines():
        message_id, rest = line.split(" | ", 1)
        tag, remainder = rest.split("] ", 1)
        text, priority = remainder.rsplit(" | ", 1)
        tag = tag + "]"
        category = message_id.split("_", 1)[0]
        records.append(
            {
                "id": message_id,
                "category": category,
                "text": text,
                "audio_tag": tag,
                "tts_text": f"{tag} {text}",
                "filename": f"{category}/{message_id}.mp3",
                "priority": int(priority),
            }
        )
    return records


def write_messages_json(path: Path | None = None) -> None:
    destination = path or ROOT / "messages.json"
    records = records_from_spec(SPEC)
    destination.write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


class HttpFailure(Exception):
    def __init__(self, status: int, retry_after: str | None = None):
        super().__init__(f"HTTP {status}")
        self.status_code = status
        self.headers = {}
        if retry_after is not None:
            self.headers["retry-after"] = retry_after


class Sleeper:
    def __init__(self):
        self.delays: list[float] = []

    def __call__(self, delay: float) -> None:
        self.delays.append(delay)


class FakeClient:
    def __init__(self, effects=None, models=None):
        self.calls: list[str] = []
        self.effects = list(effects or [])
        self.models = models
        self.voice = {"name": "Test Engineer", "labels": {"accent": "british"}, "sharing_rate": None}

    def convert(self, settings, text: str) -> bytes:
        self.calls.append(text)
        if self.effects:
            effect = self.effects.pop(0)
            if isinstance(effect, Exception):
                raise effect
            return effect
        marker = bytes([len(self.calls) % 256])
        return b"ID3" + marker + b"\x00" * 200

    def list_tts_models(self):
        if self.models is None:
            return [RemoteModel("eleven_v4", "Eleven v4", True, 1.0, 1.0, ("en",))]
        return list(self.models)

    def get_voice(self, voice_id: str) -> dict:
        return dict(self.voice, voice_id=voice_id)


def make_settings(tmp_path: Path, **overrides) -> Settings:
    values = dict(
        api_key="sk_unitonly",
        voice_id="voice-test",
        model_id="eleven_v4",
        stability=0.5,
        similarity_boost=0.75,
        output_format="mp3_44100_128",
        language_code="en",
        seed=26,
        apply_text_normalization="off",
        max_batch_credits=250,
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


def library() -> list:
    return load_messages(ROOT / "messages.json")


def by_id(messages):
    return {message.id: message for message in messages}


def test_library_matches_spec():
    messages = library()
    expected = records_from_spec(SPEC)
    assert len(messages) == 96
    assert len({message.id for message in messages}) == 96
    assert [message.id for message in messages] == [record["id"] for record in expected]
    for message, record in zip(messages, expected):
        assert message.category == record["category"]
        assert message.text == record["text"]
        assert message.audio_tag == record["audio_tag"]
        assert message.tts_text == record["tts_text"]
        assert message.filename == record["filename"]
        assert "\\" not in message.filename
        assert message.priority == record["priority"]
        assert message.tts_text == f"{message.audio_tag} {message.text}"
        assert len(message.text.split()) <= 15
        assert message.audio_tag in generate.APPROVED_TAGS


def test_categories_and_priorities():
    messages = library()
    for category in CATEGORIES:
        group = [message for message in messages if message.category == category]
        assert len(group) == 8
        assert [message.id for message in group] == [f"{category}_{index:03d}" for index in range(1, 9)]
    priorities = {message.id: message.priority for message in messages}
    assert priorities["PIT_001"] == 5
    assert priorities["PIT_003"] == 5
    assert priorities["TYRE_008"] == 5
    assert priorities["FUEL_007"] == 5
    assert priorities["FLAG_002"] == 5
    assert priorities["FLAG_003"] == 5
    assert priorities["FLAG_006"] == 5
    assert priorities["CAR_005"] == 5
    assert priorities["FUEL_004"] == 4
    assert priorities["TYRE_001"] == 2
    assert priorities["COMMS_001"] == 1
    assert priorities["START_001"] == 1
    assert all(1 <= message.priority <= 5 for message in messages)
    assert all(message.priority < 5 for message in messages if message.category == "COMMS")


def test_duplicate_and_missing_messages():
    raw = records_from_spec(SPEC)
    raw.append(dict(raw[0]))
    _messages, errors = parse_message_list(raw, expect_complete=True)
    assert any("Duplicate message id START_001" in error for error in errors)
    shortened = [record for record in records_from_spec(SPEC) if record["id"] != "COMMS_008"]
    _messages, errors = parse_message_list(shortened, expect_complete=True)
    assert any("Missing message COMMS_008" in error for error in errors)


def test_manifest_validation_and_lookup(tmp_path):
    messages = library()
    settings = make_settings(tmp_path)
    selected = [by_id(messages)[message_id] for message_id in LISTENING_TEST]
    result = run_batch(
        settings,
        messages,
        selected,
        force=False,
        dry_run=False,
        confirmed=True,
        client=FakeClient(),
        printer=lambda _message: None,
    )
    assert [status for _mid, status, _detail in result.outcomes if status == "generated"] == ["generated"] * 3
    manifest = json.loads(settings.manifest_path.read_text(encoding="utf-8"))
    assert validate_manifest(manifest, messages, settings) == []
    assert manifest["playback_rule"].startswith("Priority does not authorize playback.")
    entry = lookup_message(manifest, "PIT_001")
    assert entry["text"] == "Box, box."
    assert entry["priority"] == 5
    assert entry["available"] is True
    assert entry["voice_id"] == "voice-test"
    assert entry["model_id"] == "eleven_v4"
    assert entry["generated_tts_text"] == "[firm, decisive, controlled] Box, box."
    assert entry["settings_signature"] == settings.settings_signature()
    assert "sk_unitonly" not in settings.manifest_path.read_text(encoding="utf-8")
    audio = available_audio_path(manifest, "PIT_001", tmp_path)
    assert audio is not None and audio.is_file()
    assert available_audio_path(manifest, "RACE_001", tmp_path) is None
    assert list(settings.audio_root.rglob("*.json")) == []
    audio.write_bytes(b"ID3" + b"\x11" * 200)
    errors = validate_manifest(manifest, messages, settings)
    assert any("PIT_001" in error and "checksum" in error for error in errors)


def test_dry_run_does_not_call_api(tmp_path):
    messages = library()
    settings = make_settings(tmp_path)
    client = FakeClient()

    def explode(settings, text):
        raise AssertionError("API convert was called")

    client.convert = explode
    result = run_batch(
        settings,
        messages,
        messages,
        force=False,
        dry_run=True,
        confirmed=True,
        client=client,
        printer=lambda _message: None,
    )
    assert result.dry_run
    assert settings.manifest_path.exists() is False
    assert "Dry-run" in generate.format_report(result, settings)


def test_skip_resume_and_regenerate(tmp_path):
    messages = library()
    settings = make_settings(tmp_path)
    pit = by_id(messages)["PIT_001"]
    client = FakeClient()
    first = run_batch(
        settings, messages, [pit], force=False, dry_run=False, confirmed=True, client=client, printer=lambda _m: None
    )
    assert len(client.calls) == 1
    assert first.outcomes[0][1] == "generated"
    original = (settings.audio_root / "PIT" / "PIT_001.mp3").read_bytes()
    second = run_batch(
        settings, messages, [pit], force=False, dry_run=False, confirmed=True, client=client, printer=lambda _m: None
    )
    assert len(client.calls) == 1
    assert any(status == "skipped" for _mid, status, _detail in second.outcomes)
    third = run_batch(
        settings, messages, [pit], force=True, dry_run=False, confirmed=True, client=client, printer=lambda _m: None
    )
    assert len(client.calls) == 2
    assert third.outcomes[0][1] == "generated"
    assert (settings.audio_root / "PIT" / "PIT_001.mp3").read_bytes() != original


def test_resume_after_failure(tmp_path):
    messages = library()
    settings = make_settings(tmp_path, max_retries=0)
    pit = by_id(messages)["PIT_001"]
    client = FakeClient(effects=[HttpFailure(400)])
    failed = run_batch(
        settings, messages, [pit], force=False, dry_run=False, confirmed=True, client=client, printer=lambda _m: None
    )
    assert failed.outcomes[0][1] == "failed"
    assert not (settings.audio_root / "PIT" / "PIT_001.mp3").exists()
    recovered = run_batch(
        settings, messages, [pit], force=False, dry_run=False, confirmed=True, client=client, printer=lambda _m: None
    )
    assert len(client.calls) == 2
    assert recovered.outcomes[0][1] == "generated"


def test_separate_files_are_not_concatenated(tmp_path):
    messages = library()
    settings = make_settings(tmp_path)
    selected = [by_id(messages)[message_id] for message_id in ("PIT_001", "TYRE_001")]
    client = FakeClient()
    run_batch(
        settings, messages, selected, force=False, dry_run=False, confirmed=True, client=client, printer=lambda _m: None
    )
    assert client.calls == [
        "[firm, decisive, controlled] Box, box.",
        "[calm, measured] Tyres are in good condition.",
    ]
    first = (settings.audio_root / "PIT" / "PIT_001.mp3").read_bytes()
    second = (settings.audio_root / "TYRE" / "TYRE_001.mp3").read_bytes()
    assert first != second
    assert first.startswith(b"ID3") and second.startswith(b"ID3")


def test_rate_limit_retries_then_succeeds(tmp_path):
    messages = library()
    settings = make_settings(tmp_path, max_retries=2, retry_base_delay_seconds=1)
    pit = by_id(messages)["PIT_001"]
    audio = b"ID3" + b"\x00" * 200
    client = FakeClient(effects=[HttpFailure(429, "0"), HttpFailure(429, "0"), audio])
    sleeper = Sleeper()
    result = run_batch(
        settings,
        messages,
        [pit],
        force=False,
        dry_run=False,
        confirmed=True,
        client=client,
        sleeper=sleeper,
        printer=lambda _m: None,
    )
    assert sleeper.delays == [1, 2]
    assert len(client.calls) == 3
    assert result.outcomes[0][1] == "generated"


def test_retry_limit_stops(tmp_path):
    messages = library()
    settings = make_settings(tmp_path, max_retries=2, retry_base_delay_seconds=1)
    pit = by_id(messages)["PIT_001"]
    client = FakeClient(effects=[HttpFailure(429)] * 5)
    sleeper = Sleeper()
    result = run_batch(
        settings,
        messages,
        [pit],
        force=False,
        dry_run=False,
        confirmed=True,
        client=client,
        sleeper=sleeper,
        printer=lambda _m: None,
    )
    assert len(client.calls) == 3
    assert sleeper.delays == [1, 2]
    assert result.outcomes[0][1] == "failed"
    assert not (settings.audio_root / "PIT" / "PIT_001.mp3").exists()


def test_auth_error_stops_the_batch(tmp_path):
    messages = library()
    settings = make_settings(tmp_path, max_retries=2)
    selected = [by_id(messages)[message_id] for message_id in ("PIT_001", "TYRE_001")]
    client = FakeClient(effects=[HttpFailure(401)])
    result = run_batch(
        settings, messages, selected, force=False, dry_run=False, confirmed=True, client=client, printer=lambda _m: None
    )
    assert len(client.calls) == 1
    assert [status for _mid, status, _detail in result.outcomes[:2]] == ["failed", "not_attempted"]


def test_empty_audio_is_not_kept(tmp_path):
    messages = library()
    settings = make_settings(tmp_path, max_retries=1)
    pit = by_id(messages)["PIT_001"]
    client = FakeClient(effects=[b"", b"not-an-mp3" + b"x" * 200])
    result = run_batch(
        settings, messages, [pit], force=False, dry_run=False, confirmed=True, client=client, printer=lambda _m: None
    )
    assert len(client.calls) == 2
    assert result.outcomes[0][1] == "failed"
    assert not (settings.audio_root / "PIT" / "PIT_001.mp3").exists()


def test_unverified_file_is_not_replaced(tmp_path):
    messages = library()
    settings = make_settings(tmp_path)
    pit = by_id(messages)["PIT_001"]
    path = settings.audio_root / "PIT" / "PIT_001.mp3"
    path.parent.mkdir(parents=True)
    original = b"ID3" + b"\x22" * 200
    path.write_bytes(original)
    client = FakeClient()
    result = run_batch(
        settings, messages, [pit], force=False, dry_run=False, confirmed=True, client=client, printer=lambda _m: None
    )
    assert client.calls == []
    assert result.outcomes[0][1] == "held"
    assert path.read_bytes() == original


def test_budget_blocks_even_with_confirm(tmp_path):
    messages = library()
    settings = make_settings(tmp_path, max_batch_credits=1)
    client = FakeClient()
    result = run_batch(
        settings,
        messages,
        [by_id(messages)["PIT_001"]],
        force=False,
        dry_run=False,
        confirmed=True,
        client=client,
        printer=lambda _m: None,
    )
    assert result.refused
    assert "budget" in result.refused
    assert client.calls == []


def test_confirmation_is_required(tmp_path):
    messages = library()
    settings = make_settings(tmp_path)
    client = FakeClient()
    result = run_batch(
        settings,
        messages,
        [by_id(messages)["PIT_001"]],
        force=False,
        dry_run=False,
        confirmed=False,
        client=client,
        printer=lambda _m: None,
    )
    assert result.refused
    assert client.calls == []
    assert ask_confirmation(False, True, lambda _prompt: "no")[0] is False
    assert ask_confirmation(False, True, lambda _prompt: "yes")[0] is True
    assert ask_confirmation(False, False, lambda _prompt: "yes")[0] is False
    assert ask_confirmation(True, False, lambda _prompt: "no")[0] is True


def test_incompatible_model_refuses_without_fallback(tmp_path):
    messages = library()
    settings = make_settings(tmp_path, model_id="eleven_flash_v2_5")
    client = FakeClient()
    result = run_batch(
        settings,
        messages,
        [by_id(messages)["PIT_001"]],
        force=False,
        dry_run=False,
        confirmed=True,
        client=client,
        printer=lambda _m: None,
    )
    assert result.refused
    assert "eleven_flash_v2_5" in result.refused
    assert "No substitute model" in result.refused
    assert client.calls == []
    audit = audit_tags("eleven_v4", {"[urgent]", "[calm]", "[excited]"})
    assert audit.blocking is False
    assert any(finding.tag == "[urgent]" for finding in audit.findings)


def test_missing_account_model_does_not_fall_back(tmp_path):
    messages = library()
    settings = make_settings(tmp_path)
    client = FakeClient(models=[RemoteModel("eleven_flash_v2_5", "Flash", True, 0.5, 0.5, ("en",))])
    result = run_batch(
        settings,
        messages,
        [by_id(messages)["PIT_001"]],
        force=False,
        dry_run=False,
        confirmed=True,
        client=client,
        check_account=True,
        printer=lambda _m: None,
    )
    assert result.refused
    assert "eleven_v4" in result.refused
    assert "No other model was selected" in result.refused
    assert client.calls == []


def test_higher_account_cost_requires_a_new_confirmation(tmp_path):
    messages = library()
    settings = make_settings(tmp_path, max_batch_credits=250, credit_per_character=1)
    client = FakeClient(models=[RemoteModel("eleven_v4", "Eleven v4", True, 2.0, 2.0, ("en",))])
    result = run_batch(
        settings,
        messages,
        [by_id(messages)["PIT_001"]],
        force=False,
        dry_run=False,
        confirmed=True,
        client=client,
        check_account=True,
        printer=lambda _m: None,
    )
    assert result.refused
    assert client.calls == []


def test_convert_kwargs_omit_effects_and_style():
    settings = make_settings(Path("."))
    kwargs = build_convert_kwargs(settings, "[firm] We need some fuel saving now.")
    assert kwargs["model_id"] == "eleven_v4"
    assert kwargs["voice_id"] == "voice-test"
    assert set(kwargs["voice_settings"]) == {"stability", "similarity_boost"}
    assert "audio_effects" not in kwargs
    assert "style" not in kwargs
    assert "speed" not in kwargs
    assert kwargs["apply_text_normalization"] == "off"


def test_missing_credentials_and_dry_run_cli(monkeypatch, tmp_path, capsys):
    settings = make_settings(tmp_path, api_key="", voice_id="")

    def boom(*_args, **_kwargs):
        raise AssertionError("client constructed")

    monkeypatch.setattr(generate, "load_settings", lambda: settings)
    monkeypatch.setattr(generate, "ElevenLabsSpeechClient", boom)
    assert generate.main(["--dry-run", "--generate", "PIT_001"]) == 0
    dry_out = capsys.readouterr().out
    assert "Dry-run: no ElevenLabs request was made." in dry_out
    assert "sk_" not in dry_out
    assert generate.main(["--generate", "PIT_001", "--confirm"]) == 2
    paid_out = capsys.readouterr().out
    assert "ELEVENLABS_API_KEY" in paid_out
    assert "sk_" not in paid_out


def test_confirm_cannot_bypass_budget_or_validation(monkeypatch, capsys):
    def boom(*_args, **_kwargs):
        raise AssertionError("client constructed")

    monkeypatch.setattr(generate, "ElevenLabsSpeechClient", boom)
    assert generate.main(["--regenerate", "PIT_001", "--confirm", "--budget", "1"]) == 2
    output = capsys.readouterr().out
    assert "budget" in output
    assert "sk_" not in output
    assert generate.main(["--validate", "--confirm"]) in {0, 2}


def test_malformed_env_line_does_not_print_its_value(tmp_path):
    from config import malformed_env_warnings

    env_file = tmp_path / ".env"
    env_file.write_text("ELEVENLABS_VOICE_IDsecretvalue\n", encoding="utf-8")
    warnings = malformed_env_warnings(env_file)
    assert len(warnings) == 1
    assert "missing" not in warnings[0].lower() or "no '='" in warnings[0]
    assert "secretvalue" not in warnings[0]


def test_redact_removes_key_shaped_values():
    assert "sk_" not in redact("failed sk_abc123 for request").split("[REDACTED]")[-1]
    assert redact("failed sk_abc123", "sk_abc123") == "failed [REDACTED]"


def test_adapter_sends_one_message_without_effects(monkeypatch, tmp_path):
    pytest.importorskip("elevenlabs")
    captured = {}

    class FakeVoiceSettings:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class FakeTTS:
        def convert(self, **kwargs):
            captured.update(kwargs)
            return [b"ID3" + b"\x00" * 200]

    class FakeEleven:
        def __init__(self, api_key):
            assert api_key == "sk_unitonly"
            self.text_to_speech = FakeTTS()

    import elevenlabs
    import elevenlabs.client

    monkeypatch.setattr(elevenlabs, "VoiceSettings", FakeVoiceSettings)
    monkeypatch.setattr(elevenlabs.client, "ElevenLabs", FakeEleven)
    client = generate.ElevenLabsSpeechClient("sk_unitonly")
    data = client.convert(make_settings(tmp_path), "[urgent] Box, box.")
    assert data.startswith(b"ID3")
    assert captured["text"] == "[urgent] Box, box."
    assert captured["model_id"] == "eleven_v4"
    assert "audio_effects" not in captured
    assert set(captured["voice_settings"].kwargs) == {"stability", "similarity_boost"}


if __name__ == "__main__":
    write_messages_json()
