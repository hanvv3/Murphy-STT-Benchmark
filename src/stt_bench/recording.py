from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any


def build_recording_path(output_dir: str | Path, prefix: str = "utterance") -> Path:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f"{prefix}-{timestamp}.wav"


def record_wav(
    output_path: str | Path,
    seconds: float | None = None,
    sample_rate: int = 16000,
    channels: int = 1,
) -> Path:
    try:
        import numpy as np
        import sounddevice as sd
        import soundfile as sf
    except ImportError as exc:
        raise RuntimeError(
            "Recording requires numpy, sounddevice, and soundfile. Install with: uv sync --extra record"
        ) from exc

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if seconds and seconds > 0:
        frames = int(seconds * sample_rate)
        audio = sd.rec(frames, samplerate=sample_rate, channels=channels, dtype="float32")
        sd.wait()
        sf.write(path, audio, sample_rate)
        return path

    chunks: list[Any] = []

    def callback(indata, frames, time_info, status):
        if status:
            print(status)
        chunks.append(indata.copy())

    input("Press Enter to start recording...")
    with sd.InputStream(samplerate=sample_rate, channels=channels, dtype="float32", callback=callback):
        input("Recording. Press Enter to stop...")

    if not chunks:
        raise RuntimeError("No audio was recorded")

    audio = np.concatenate(chunks, axis=0)
    sf.write(path, audio, sample_rate)
    return path
