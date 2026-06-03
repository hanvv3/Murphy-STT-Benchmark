from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from ..env import load_dotenv
from .base import MissingProviderDependency, TranscriptResult


class AzureSpeechProvider:
    def __init__(
        self,
        key_env: str = "AZURE_SPEECH_KEY",
        region_env: str = "AZURE_SPEECH_REGION",
        grading_system: str = "HundredMark",
        granularity: str = "Phoneme",
        phoneme_alphabet: str = "IPA",
        dotenv_path: str | Path = ".env",
        **_: Any,
    ):
        load_dotenv(dotenv_path)
        try:
            import azure.cognitiveservices.speech as speechsdk
        except ImportError as exc:
            raise MissingProviderDependency("azure", "azure", "azure-cognitiveservices-speech") from exc

        key = os.getenv(key_env)
        region = os.getenv(region_env)
        if not key:
            raise RuntimeError(f"Missing Azure Speech key environment variable: {key_env}")
        if not region:
            raise RuntimeError(f"Missing Azure Speech region environment variable: {region_env}")

        self._speechsdk = speechsdk
        self._key = key
        self._region = region
        self._grading_system = grading_system
        self._granularity = granularity
        self._phoneme_alphabet = phoneme_alphabet

    def transcribe(
        self,
        audio_path: str | Path,
        model: str,
        language: str | None = None,
        prompt: str | None = None,
        reference_text: str | None = None,
    ) -> TranscriptResult:
        speechsdk = self._speechsdk
        speech_config = speechsdk.SpeechConfig(subscription=self._key, region=self._region)
        speech_config.speech_recognition_language = language or "en-US"
        audio_config = speechsdk.audio.AudioConfig(filename=str(audio_path))
        recognizer = speechsdk.SpeechRecognizer(speech_config=speech_config, audio_config=audio_config)

        if reference_text:
            pronunciation_config = speechsdk.PronunciationAssessmentConfig(
                reference_text=reference_text,
                grading_system=self._grading_system,
                granularity=self._granularity,
                phoneme_alphabet=self._phoneme_alphabet,
            )
            pronunciation_config.apply_to(recognizer)

        result = recognizer.recognize_once_async().get()
        raw_json = result.properties.get(
            speechsdk.PropertyId.SpeechServiceResponse_JsonResult
        )
        return TranscriptResult(
            text=result.text.strip(),
            language=language,
            raw_response={"azure_json": raw_json, "reason": str(result.reason)},
        )
