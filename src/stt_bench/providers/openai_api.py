from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from ..env import load_dotenv
from .base import MissingProviderDependency, TranscriptResult


class OpenAITranscriptionProvider:
    def __init__(
        self,
        api_key_env: str = "OPENAI_API_KEY",
        dotenv_path: str | Path = ".env",
        **_: Any,
    ):
        load_dotenv(dotenv_path)
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise MissingProviderDependency("openai", "openai", "openai") from exc

        api_key = os.getenv(api_key_env)
        if not api_key:
            raise RuntimeError(f"Missing OpenAI API key environment variable: {api_key_env}")

        self._client = OpenAI(api_key=api_key)

    def transcribe(
        self,
        audio_path: str | Path,
        model: str,
        language: str | None = None,
        prompt: str | None = None,
        reference_text: str | None = None,
    ) -> TranscriptResult:
        request: dict[str, Any] = {
            "model": model,
            "response_format": "json",
        }
        if language:
            request["language"] = language
        if prompt:
            request["prompt"] = prompt

        with Path(audio_path).open("rb") as audio_file:
            response = self._client.audio.transcriptions.create(file=audio_file, **request)

        if hasattr(response, "model_dump"):
            raw_response = response.model_dump()
        elif isinstance(response, dict):
            raw_response = dict(response)
        else:
            raw_response = {"text": getattr(response, "text", "")}

        text = str(raw_response.get("text") or getattr(response, "text", "")).strip()
        return TranscriptResult(text=text, language=language, raw_response=raw_response)
