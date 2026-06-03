from __future__ import annotations

from pathlib import Path
from typing import Any

from ..cuda_runtime import ensure_project_cuda12_runtime
from .base import MissingProviderDependency, TranscriptResult


class FasterWhisperProvider:
    def __init__(
        self,
        device: str = "cuda",
        compute_type: str = "float16",
        beam_size: int = 1,
        word_timestamps: bool = True,
        **_: Any,
    ):
        if device == "cuda":
            ensure_project_cuda12_runtime()
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise MissingProviderDependency("faster_whisper", "whisper", "faster-whisper") from exc

        self._model_cls = WhisperModel
        self._device = device
        self._compute_type = compute_type
        self._beam_size = beam_size
        self._word_timestamps = word_timestamps
        self._cache: dict[str, Any] = {}

    def transcribe(
        self,
        audio_path: str | Path,
        model: str,
        language: str | None = None,
        prompt: str | None = None,
        reference_text: str | None = None,
    ) -> TranscriptResult:
        whisper_model = self._cache.get(model)
        if whisper_model is None:
            try:
                whisper_model = self._model_cls(model, device=self._device, compute_type=self._compute_type)
            except RuntimeError as exc:
                raise _with_cuda_runtime_hint(exc, self._device) from exc
            self._cache[model] = whisper_model

        try:
            segments_iter, info = whisper_model.transcribe(
                str(audio_path),
                language=language,
                initial_prompt=prompt,
                beam_size=self._beam_size,
                word_timestamps=self._word_timestamps,
            )
        except RuntimeError as exc:
            raise _with_cuda_runtime_hint(exc, self._device) from exc
        segments = []
        words = []
        text_parts = []

        for segment in segments_iter:
            segment_words = []
            for word in getattr(segment, "words", None) or []:
                word_data = {
                    "word": word.word,
                    "start": word.start,
                    "end": word.end,
                    "probability": getattr(word, "probability", None),
                }
                segment_words.append(word_data)
                words.append(word_data)
            segment_data = {
                "start": segment.start,
                "end": segment.end,
                "text": segment.text.strip(),
                "words": segment_words,
            }
            segments.append(segment_data)
            text_parts.append(segment.text.strip())

        detected_language = getattr(info, "language", None) or language
        return TranscriptResult(
            text=" ".join(part for part in text_parts if part).strip(),
            language=detected_language,
            segments=segments,
            words=words,
            raw_response={"language_probability": getattr(info, "language_probability", None)},
        )


def _with_cuda_runtime_hint(exc: RuntimeError, device: str) -> RuntimeError:
    message = str(exc)
    lower_message = message.lower()
    is_cuda_runtime_error = any(
        marker in lower_message
        for marker in ("cublas64", "cudnn", "cuda", "cublas")
    )
    if device != "cuda" or not is_cuda_runtime_error:
        return exc

    return RuntimeError(
        f"{message}\n\n"
        "The selected faster-whisper model is configured for CUDA, but the CUDA runtime "
        "libraries required by CTranslate2 are not available on PATH.\n"
        "For this workstation, run the CPU model:\n"
        "  uv run stt-bench record --model whisper-large-v3-turbo-cpu\n"
        "For RTX 4070/4090 GPU execution, install the project-local CUDA 12 runtime wheels:\n"
        "  uv sync --extra record --extra whisper --extra cuda12\n"
        "Then retry whisper-large-v3-turbo-local."
    )
