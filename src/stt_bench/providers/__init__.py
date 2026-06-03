from __future__ import annotations

from typing import Any

from .base import TranscriptionProvider


def create_provider(provider_name: str, options: dict[str, Any] | None = None) -> TranscriptionProvider:
    options = options or {}
    normalized = provider_name.strip().lower().replace("-", "_")

    if normalized == "openai":
        from .openai_api import OpenAITranscriptionProvider

        return OpenAITranscriptionProvider(**options)
    if normalized == "faster_whisper":
        from .faster_whisper import FasterWhisperProvider

        return FasterWhisperProvider(**options)
    if normalized == "transformers":
        from .transformers_asr import TransformersASRProvider

        return TransformersASRProvider(**options)
    if normalized == "azure":
        from .azure_speech import AzureSpeechProvider

        return AzureSpeechProvider(**options)

    raise ValueError(f"Unknown provider: {provider_name}")
