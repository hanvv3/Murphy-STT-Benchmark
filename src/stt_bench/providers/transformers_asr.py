from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .base import MissingProviderDependency, TranscriptResult

COHERE_TRANSCRIBE_MODELS = {"CohereLabs/cohere-transcribe-03-2026"}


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
        self._device_name = device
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
        if model in COHERE_TRANSCRIBE_MODELS:
            return self._transcribe_cohere(audio_path, model, language)

        pipe = self._cache.get(model)
        if pipe is None:
            try:
                pipe = self._pipeline(
                    "automatic-speech-recognition",
                    model=model,
                    device=self._device,
                    trust_remote_code=self._trust_remote_code,
                )
            except ImportError as exc:
                raise MissingProviderDependency(
                    "transformers",
                    "hf",
                    _missing_package_name(exc),
                ) from exc
            self._cache[model] = pipe

        kwargs: dict[str, Any] = {}
        generate_kwargs: dict[str, Any] = {}
        if language:
            generate_kwargs["language"] = language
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

    def _transcribe_cohere(
        self,
        audio_path: str | Path,
        model: str,
        language: str | None = None,
    ) -> TranscriptResult:
        try:
            from transformers import AutoProcessor, CohereAsrForConditionalGeneration
            from transformers.audio_utils import load_audio
        except ImportError as exc:
            raise MissingProviderDependency(
                "transformers",
                "hf",
                _missing_package_name(exc),
            ) from exc

        cache_key = f"cohere::{model}"
        cached = self._cache.get(cache_key)
        if cached is None:
            processor = AutoProcessor.from_pretrained(
                model,
                trust_remote_code=self._trust_remote_code,
            )
            model_kwargs: dict[str, Any] = {"trust_remote_code": self._trust_remote_code}
            if self._device_name == "cuda" or self._device == 0:
                model_kwargs["device_map"] = "auto"
            cohere_model = CohereAsrForConditionalGeneration.from_pretrained(model, **model_kwargs)
            cached = (processor, cohere_model, load_audio)
            self._cache[cache_key] = cached

        processor, cohere_model, load_audio = cached
        cohere_language = "en" if language in (None, "auto") else language
        audio = load_audio(str(audio_path), sampling_rate=16000)
        inputs = processor(
            audio,
            sampling_rate=16000,
            return_tensors="pt",
            language=cohere_language,
        )
        audio_chunk_index = inputs.get("audio_chunk_index")
        if hasattr(inputs, "to"):
            inputs.to(cohere_model.device, dtype=getattr(cohere_model, "dtype", None))

        generate_inputs = {}
        if "input_features" in inputs:
            input_features = inputs["input_features"]
            shape = getattr(input_features, "shape", ())
            if getattr(input_features, "ndim", None) == 3 and len(shape) >= 2 and shape[1] == 128:
                input_features = input_features.transpose(1, 2)
            generate_inputs["input_features"] = input_features
        if "attention_mask" in inputs:
            generate_inputs["attention_mask"] = inputs["attention_mask"]
        outputs = cohere_model.generate(**generate_inputs, max_new_tokens=256)
        decode_kwargs: dict[str, Any] = {"skip_special_tokens": True}
        if audio_chunk_index is not None:
            decode_kwargs["audio_chunk_index"] = audio_chunk_index
            decode_kwargs["language"] = cohere_language

        decoded = processor.decode(outputs, **decode_kwargs)
        if isinstance(decoded, list):
            text = str(decoded[0] if decoded else "").strip()
        else:
            text = str(decoded).strip()
        return TranscriptResult(text=text, language=cohere_language, raw_response={})


def _missing_package_name(exc: ImportError) -> str:
    if getattr(exc, "name", None):
        return str(exc.name)

    message = str(exc)
    match = re.search(r"not found[^:]*:\s*([A-Za-z0-9_.-]+)", message)
    if match:
        return match.group(1)
    match = re.search(r"No module named ['\"]([^'\"]+)['\"]", message)
    if match:
        return match.group(1)
    return "a Hugging Face ASR dependency"
