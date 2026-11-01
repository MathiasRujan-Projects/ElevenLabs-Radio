"""Settings for the F1 26 race-engineer radio generator.

Values come from the project ``.env`` file or the process environment.
This module never prints the API key.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent

CATEGORIES = (
    "START",
    "RACE",
    "PIT",
    "STRAT",
    "TYRE",
    "TEMP",
    "FUEL",
    "PACE",
    "TRAFFIC",
    "FLAG",
    "CAR",
    "COMMS",
)

# ElevenLabs documents audio tags for these speech models.
TAG_CAPABLE_MODELS = frozenset({"eleven_v3", "eleven_v4", "eleven_v4_turbo"})

# Older speech models do not treat [brackets] as delivery direction.
TAG_INCOMPATIBLE_MODELS = frozenset(
    {
        "eleven_monolingual_v1",
        "eleven_multilingual_v1",
        "eleven_multilingual_v2",
        "eleven_turbo_v2",
        "eleven_turbo_v2_5",
        "eleven_flash_v2",
        "eleven_flash_v2_5",
        "eleven_english_sts_v2",
    }
)

MESSAGES_PER_CATEGORY = 8


class MissingCredentials(RuntimeError):
    """Raised when a paid or account call is missing its configuration."""


def _number(value: str, name: str, kind: type) -> float | int:
    try:
        return kind(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a {kind.__name__}, got {value!r}") from exc


@dataclass(frozen=True)
class Settings:
    api_key: str
    voice_id: str
    model_id: str
    stability: float
    similarity_boost: float
    output_format: str
    language_code: str
    seed: int | None
    apply_text_normalization: str
    max_batch_credits: float
    credit_per_character: float
    usd_per_1k_characters: float
    max_retries: int
    retry_base_delay_seconds: float
    retry_max_delay_seconds: float
    request_interval_seconds: float
    audio_root: Path
    manifest_path: Path
    messages_path: Path

    def require_credentials(self) -> None:
        missing = []
        if not self.api_key.strip():
            missing.append("ELEVENLABS_API_KEY")
        if not self.voice_id.strip():
            missing.append("ELEVENLABS_VOICE_ID")
        if not self.model_id.strip():
            missing.append("ELEVENLABS_MODEL_ID")
        if missing:
            joined = ", ".join(missing)
            raise MissingCredentials(
                f"Missing {joined}. Add them to .env before a paid or account request. "
                "The API key is never printed."
            )

    def generation_settings(self) -> dict:
        """JSON-serialisable settings that must match before a file can be skipped."""
        return {
            "apply_text_normalization": self.apply_text_normalization,
            "language_code": self.language_code,
            "model_id": self.model_id,
            "output_format": self.output_format,
            "seed": self.seed,
            "similarity_boost": self.similarity_boost,
            "stability": self.stability,
        }

    def settings_signature(self) -> str:
        payload = json.dumps(
            self.generation_settings(),
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def malformed_env_warnings(path: Path) -> list[str]:
    """Warn when an assignment is missing '=', without printing the line's value."""
    if not path.is_file():
        return []
    warnings = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" in line:
            continue
        if stripped.startswith("ELEVENLABS_") or stripped.startswith("MAX_") or stripped.startswith("CREDIT_"):
            warnings.append(
                f"{path.name}:{line_number} has no '=' so that line was ignored. "
                "The line's value was not printed."
            )
    return warnings


def load_settings(env_file: Path | None = None, root: Path | None = None) -> Settings:
    project_root = (root or ROOT).resolve()
    path = env_file if env_file is not None else project_root / ".env"
    file_values = dotenv_values(path) if path.is_file() else {}

    def pick(name: str, default: str = "") -> str:
        if name in file_values and file_values[name] is not None:
            return str(file_values[name]).strip()
        from_env = os.environ.get(name)
        if from_env is not None:
            return from_env.strip()
        return default

    seed_raw = pick("ELEVENLABS_SEED", "26")
    if seed_raw.lower() in {"", "none"}:
        seed: int | None = None
    else:
        seed = int(_number(seed_raw, "ELEVENLABS_SEED", int))
        if not 0 <= seed <= 4_294_967_295:
            raise ValueError("ELEVENLABS_SEED must be between 0 and 4294967295, or 'none'")

    # 0.75 keeps Eddie Stirling flatter and more consistent. Eleven v4 uses this
    # instead of a style control. Lower it only if the delivery tags stop registering.
    stability = float(_number(pick("ELEVENLABS_STABILITY", "0.75"), "ELEVENLABS_STABILITY", float))
    similarity = float(
        _number(pick("ELEVENLABS_SIMILARITY_BOOST", "0.75"), "ELEVENLABS_SIMILARITY_BOOST", float)
    )
    for name, value in (("ELEVENLABS_STABILITY", stability), ("ELEVENLABS_SIMILARITY_BOOST", similarity)):
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be between 0 and 1")

    normalization = pick("ELEVENLABS_TEXT_NORMALIZATION", "off").lower()
    if normalization not in {"auto", "on", "off"}:
        raise ValueError("ELEVENLABS_TEXT_NORMALIZATION must be auto, on, or off")

    max_retries = int(_number(pick("ELEVENLABS_MAX_RETRIES", "3"), "ELEVENLABS_MAX_RETRIES", int))
    if max_retries < 0:
        raise ValueError("ELEVENLABS_MAX_RETRIES cannot be negative")

    budget = float(_number(pick("MAX_BATCH_CREDITS", "250"), "MAX_BATCH_CREDITS", float))
    if budget < 0:
        raise ValueError("MAX_BATCH_CREDITS cannot be negative")

    credit_rate = float(_number(pick("CREDIT_PER_CHARACTER", "1"), "CREDIT_PER_CHARACTER", float))
    if credit_rate <= 0:
        raise ValueError("CREDIT_PER_CHARACTER must be greater than 0")

    usd_rate = float(_number(pick("USD_PER_1K_CHARACTERS", "0.08"), "USD_PER_1K_CHARACTERS", float))
    if usd_rate < 0:
        raise ValueError("USD_PER_1K_CHARACTERS cannot be negative")

    base_delay = float(_number(pick("ELEVENLABS_RETRY_BASE_DELAY", "1"), "ELEVENLABS_RETRY_BASE_DELAY", float))
    max_delay = float(_number(pick("ELEVENLABS_RETRY_MAX_DELAY", "60"), "ELEVENLABS_RETRY_MAX_DELAY", float))
    interval = float(_number(pick("ELEVENLABS_REQUEST_INTERVAL", "0.35"), "ELEVENLABS_REQUEST_INTERVAL", float))
    if base_delay < 0 or max_delay < 0 or interval < 0:
        raise ValueError("Retry delays and the request interval cannot be negative")
    if max_delay < base_delay:
        raise ValueError("ELEVENLABS_RETRY_MAX_DELAY must be at least ELEVENLABS_RETRY_BASE_DELAY")

    output_format = pick("ELEVENLABS_OUTPUT_FORMAT", "mp3_44100_128")
    if not output_format:
        raise ValueError("ELEVENLABS_OUTPUT_FORMAT cannot be empty")

    return Settings(
        api_key=pick("ELEVENLABS_API_KEY"),
        voice_id=pick("ELEVENLABS_VOICE_ID"),
        model_id=pick("ELEVENLABS_MODEL_ID", "eleven_v4"),
        stability=stability,
        similarity_boost=similarity,
        output_format=output_format,
        language_code=pick("ELEVENLABS_LANGUAGE_CODE", "en"),
        seed=seed,
        apply_text_normalization=normalization,
        max_batch_credits=budget,
        credit_per_character=credit_rate,
        usd_per_1k_characters=usd_rate,
        max_retries=max_retries,
        retry_base_delay_seconds=base_delay,
        retry_max_delay_seconds=max_delay,
        request_interval_seconds=interval,
        audio_root=project_root / "audio",
        manifest_path=project_root / "metadata" / "manifest.json",
        messages_path=project_root / "messages.json",
    )
