from __future__ import annotations

from pathlib import Path
from typing import Any

from .base import MissingProviderDependency, TranscriptResult


class TransformersASRProvider:
    def __init__(
        self,
        device: str | int = "cuda",
        trust_remote_code: bool = False,
        **_: Any,
    ):
        try:
            from transformers import pipeline
        except ImportError as exc:
            raise MissingProviderDependency("transformers", "hf", "transformers") from exc

        self._pipeline = pipeline
        self._device = 0 if device == "cuda" else device
        self._trust_remote_code = trust_remote_code
        self._cache: dict[str, Any] = {}

    def transcribe(
        self,
        audio_path: str | Path,
        model: str,
        language: str | None = None,
        prompt: str | None = None,
        reference_text: str | None = None,
    ) -> TranscriptResult:
        pipe = self._cache.get(model)
        if pipe is None:
            pipe = self._pipeline(
                "automatic-speech-recognition",
                model=model,
                device=self._device,
                trust_remote_code=self._trust_remote_code,
            )
            self._cache[model] = pipe

        kwargs: dict[str, Any] = {}
        generate_kwargs: dict[str, Any] = {}
        if language:
            generate_kwargs["language"] = language
        if prompt:
            generate_kwargs["prompt"] = prompt
        if generate_kwargs:
            kwargs["generate_kwargs"] = generate_kwargs

        response = pipe(str(audio_path), **kwargs)
        if isinstance(response, dict):
            text = str(response.get("text", "")).strip()
            raw_response = response
        else:
            text = str(response).strip()
            raw_response = {"text": text}
        return TranscriptResult(text=text, language=language, raw_response=raw_response)
