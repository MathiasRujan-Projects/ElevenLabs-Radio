"""PCM helpers for assembling radio audio.

Everything is processed as float32 stereo at 44.1 kHz. Gain changes are plain
scaling with a peak ceiling, so nothing is compressed or clipped.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

RATE = 44100
CHANNELS = 2
FRAME_SECONDS = 0.010


class AudioError(RuntimeError):
    pass


def ffmpeg_executable() -> str | None:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg")


def _read_wav(path: Path) -> np.ndarray | None:
    with wave.open(str(path), "rb") as handle:
        if handle.getsampwidth() != 2 or handle.getframerate() != RATE or handle.getnchannels() not in (1, 2):
            return None
        channels = handle.getnchannels()
        raw = handle.readframes(handle.getnframes())
    data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    data = data.reshape(-1, channels)
    if channels == 1:
        data = np.repeat(data, 2, axis=1)
    return np.ascontiguousarray(data)


def decode(path: Path) -> np.ndarray:
    path = Path(path)
    if not path.is_file():
        raise AudioError(f"{path} does not exist.")
    if path.suffix.lower() == ".wav":
        data = _read_wav(path)
        if data is not None:
            if not len(data):
                raise AudioError(f"{path.name} contains no audio.")
            return data
    exe = ffmpeg_executable()
    if exe is None:
        raise AudioError("ffmpeg is not available, so MP3 files cannot be decoded. Install imageio-ffmpeg.")
    command = [
        exe, "-v", "error", "-nostdin", "-i", str(path),
        "-f", "f32le", "-acodec", "pcm_f32le", "-ac", str(CHANNELS), "-ar", str(RATE), "-",
    ]
    result = subprocess.run(command, capture_output=True, check=False)
    if result.returncode != 0:
        message = result.stderr.decode("utf-8", "replace").strip() or "unknown decoder error"
        raise AudioError(f"{path.name} could not be decoded: {message}")
    data = np.frombuffer(result.stdout, dtype="<f4")
    if not data.size:
        raise AudioError(f"{path.name} decoded to no audio.")
    return np.ascontiguousarray(data.reshape(-1, CHANNELS).astype(np.float32))


def write_wav(samples: np.ndarray, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.round(np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    temporary = path.with_name(path.name + ".partial")
    with wave.open(str(temporary), "wb") as handle:
        handle.setnchannels(CHANNELS)
        handle.setsampwidth(2)
        handle.setframerate(RATE)
        handle.writeframes(pcm.tobytes())
    os.replace(temporary, path)


def write_mp3(samples: np.ndarray, path: Path, bitrate: str = "192k") -> None:
    exe = ffmpeg_executable()
    if exe is None:
        raise AudioError("ffmpeg is not available, so MP3 cannot be written. Write a .wav file instead.")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".partial.mp3")
    command = [
        exe, "-v", "error", "-nostdin", "-y",
        "-f", "f32le", "-ar", str(RATE), "-ac", str(CHANNELS), "-i", "-",
        "-codec:a", "libmp3lame", "-b:a", bitrate,
        "-map_metadata", "-1", "-fflags", "+bitexact", "-flags:a", "+bitexact",
        str(temporary),
    ]
    payload = np.clip(samples, -1.0, 1.0).astype("<f4").tobytes()
    result = subprocess.run(command, input=payload, capture_output=True, check=False)
    if result.returncode != 0:
        temporary.unlink(missing_ok=True)
        raise AudioError("MP3 encoding failed: " + result.stderr.decode("utf-8", "replace").strip())
    os.replace(temporary, path)


def write_audio(samples: np.ndarray, path: Path) -> None:
    if Path(path).suffix.lower() == ".mp3":
        write_mp3(samples, path)
    else:
        write_wav(samples, path)


def mono(samples: np.ndarray) -> np.ndarray:
    return samples.mean(axis=1) if samples.ndim == 2 else samples


def frame_size(rate: int = RATE) -> int:
    return max(1, int(round(rate * FRAME_SECONDS)))


def frame_db(samples: np.ndarray, rate: int = RATE) -> np.ndarray:
    signal = mono(samples)
    size = frame_size(rate)
    count = len(signal) // size
    if count == 0:
        power = np.array([np.mean(signal**2) if len(signal) else 0.0])
    else:
        frames = signal[: count * size].reshape(count, size)
        power = np.mean(frames**2, axis=1)
    return 10.0 * np.log10(power + 1e-12)


def peak_db(samples: np.ndarray) -> float:
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    return 20.0 * np.log10(peak + 1e-12)


def active_frames(samples: np.ndarray, relative_db: float) -> np.ndarray:
    levels = frame_db(samples)
    return np.flatnonzero(levels >= levels.max() + relative_db)


def active_rms_db(samples: np.ndarray, relative_db: float = -30.0) -> float:
    levels = frame_db(samples)
    active = levels[levels >= levels.max() + relative_db]
    power = np.mean(10.0 ** (active / 10.0)) if active.size else 1e-12
    return float(10.0 * np.log10(power + 1e-12))


def edge_rms_db(samples: np.ndarray, side: str, window_ms: float = 120.0, relative_db: float = -30.0) -> float:
    levels = frame_db(samples)
    active = np.flatnonzero(levels >= levels.max() + relative_db)
    if not active.size:
        return -120.0
    count = max(1, int(window_ms / (FRAME_SECONDS * 1000)))
    chosen = active[:count] if side == "start" else active[-count:]
    return float(10.0 * np.log10(np.mean(10.0 ** (levels[chosen] / 10.0)) + 1e-12))


def gain(samples: np.ndarray, db: float) -> np.ndarray:
    return (samples * np.float32(10.0 ** (db / 20.0))).astype(np.float32)


def silence(milliseconds: float, rate: int = RATE) -> np.ndarray:
    return np.zeros((int(round(rate * milliseconds / 1000.0)), CHANNELS), dtype=np.float32)


def fade(samples: np.ndarray, fade_in_ms: float, fade_out_ms: float, rate: int = RATE) -> np.ndarray:
    out = samples.copy()
    for milliseconds, at_start in ((fade_in_ms, True), (fade_out_ms, False)):
        length = min(len(out), int(round(rate * milliseconds / 1000.0)))
        if length <= 0:
            continue
        ramp = (0.5 - 0.5 * np.cos(np.pi * np.arange(length) / length)).astype(np.float32)
        if at_start:
            out[:length] *= ramp[:, None]
        else:
            out[-length:] *= ramp[::-1][:, None]
    return out


@dataclass(frozen=True)
class TrimInfo:
    start_hot: bool
    end_hot: bool
    removed_start_ms: float
    removed_end_ms: float
    empty: bool
    stray_removed_ms: float = 0.0


def longest_pause_ms(samples: np.ndarray, relative_db: float = -40.0, rate: int = RATE) -> float:
    """Longest silence between two stretches of sound inside a clip."""
    levels = frame_db(samples, rate)
    active = np.flatnonzero(levels >= levels.max() + relative_db) if levels.size else levels
    if active.size < 2:
        return 0.0
    gaps = np.diff(active) - 1
    return float(gaps.max()) * frame_size(rate) * 1000.0 / rate


def _drop_stray_runs(active: np.ndarray, gap_frames: int, max_frames: int) -> tuple[np.ndarray, int]:
    """Remove short bursts at either edge that are separated from the main speech by a pause."""
    runs = np.split(active, np.flatnonzero(np.diff(active) > 1) + 1)
    dropped = 0
    while len(runs) > 1:
        first, second = runs[0], runs[1]
        last, before_last = runs[-1], runs[-2]
        if last[0] - before_last[-1] - 1 >= gap_frames and len(last) <= max_frames:
            dropped += len(last)
            runs.pop()
        elif second[0] - first[-1] - 1 >= gap_frames and len(first) <= max_frames:
            dropped += len(first)
            runs.pop(0)
        else:
            break
    return np.concatenate(runs), dropped


def trim(
    samples: np.ndarray,
    *,
    relative_db: float,
    floor_db: float,
    pad_ms: float,
    fade_ms: float,
    rate: int = RATE,
    stray_gap_ms: float | None = None,
    stray_max_ms: float = 60.0,
) -> tuple[np.ndarray, TrimInfo]:
    """Cut leading and trailing silence, keep a short pad, and fade the cut points.

    With ``stray_gap_ms``, clicks no longer than ``stray_max_ms`` that are separated
    from the main speech by at least that pause are cut as well. Longer sound is
    never cut, because it may be the words that were asked for.
    """
    levels = frame_db(samples, rate)
    threshold = max(floor_db, float(levels.max()) + relative_db)
    active = np.flatnonzero(levels >= threshold)
    if not active.size:
        return samples[:0], TrimInfo(False, False, len(samples) * 1000.0 / rate, 0.0, True)
    size = frame_size(rate)
    stray_frames = 0
    if stray_gap_ms is not None:
        frame_ms = size * 1000.0 / rate
        active, stray_frames = _drop_stray_runs(
            active, int(round(stray_gap_ms / frame_ms)), int(round(stray_max_ms / frame_ms))
        )
    pad = int(round(rate * pad_ms / 1000.0))
    start = max(0, int(active[0]) * size - pad)
    end = min(len(samples), (int(active[-1]) + 1) * size + pad)
    info = TrimInfo(
        start_hot=bool(active[0] == 0),
        end_hot=bool(active[-1] >= len(levels) - 1),
        removed_start_ms=start * 1000.0 / rate,
        removed_end_ms=(len(samples) - end) * 1000.0 / rate,
        empty=False,
        stray_removed_ms=stray_frames * size * 1000.0 / rate,
    )
    return fade(samples[start:end], fade_ms, fade_ms, rate), info


def edge_pitch_hz(samples: np.ndarray, side: str, window_ms: float = 200.0, rate: int = RATE) -> float | None:
    """Median fundamental frequency near one edge of a clip, or None when it is not voiced."""
    levels = frame_db(samples, rate)
    active = np.flatnonzero(levels >= levels.max() - 30.0)
    if not active.size:
        return None
    size = frame_size(rate)
    span = int(round(rate * window_ms / 1000.0))
    signal = mono(samples)
    if side == "start":
        begin = int(active[0]) * size
        region = signal[begin : begin + span]
    else:
        finish = (int(active[-1]) + 1) * size
        region = signal[max(0, finish - span) : finish]
    window = int(round(rate * 0.040))
    hop = int(round(rate * 0.010))
    if len(region) < window:
        return None
    region_peak = float(np.max(np.abs(region))) or 1.0
    taper = np.hanning(window).astype(np.float64)
    low_lag = int(rate / 350.0)
    high_lag = int(rate / 70.0)
    estimates = []
    for offset in range(0, len(region) - window + 1, hop):
        frame = region[offset : offset + window].astype(np.float64)
        if np.sqrt(np.mean(frame**2)) < region_peak * 0.05:
            continue
        frame = (frame - frame.mean()) * taper
        spectrum = np.fft.rfft(frame, 2 * window)
        correlation = np.fft.irfft(np.abs(spectrum) ** 2)[:window]
        if correlation[0] <= 0:
            continue
        correlation = correlation / correlation[0]
        segment = correlation[low_lag : min(high_lag, window - 1)]
        if not segment.size:
            continue
        lag = int(np.argmax(segment)) + low_lag
        if correlation[lag] >= 0.45:
            estimates.append(rate / lag)
    if len(estimates) < 3:
        return None
    return float(np.median(estimates))


def concatenate(parts: list[np.ndarray], gaps_ms: list[float], rate: int = RATE) -> np.ndarray:
    """Join parts with silence between them. A negative gap overlaps and sums the parts instead."""
    if not parts:
        return np.zeros((0, CHANNELS), dtype=np.float32)
    out = parts[0].astype(np.float32)
    for gap_ms, part in zip(gaps_ms, parts[1:]):
        if gap_ms >= 0:
            out = np.concatenate([out, silence(gap_ms, rate), part], axis=0)
            continue
        overlap = min(len(out), len(part), int(round(rate * -gap_ms / 1000.0)))
        head = out[: len(out) - overlap]
        mixed = out[len(out) - overlap :] + part[:overlap]
        out = np.concatenate([head, mixed, part[overlap:]], axis=0)
    return out.astype(np.float32)
