from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol


@dataclass
class TranscriptResult:
    text: str
    language: str | None = None
    segments: list[dict[str, Any]] = field(default_factory=list)
    words: list[dict[str, Any]] = field(default_factory=list)
    raw_response: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TranscriptionProvider(Protocol):
    def transcribe(
        self,
        audio_path: str | Path,
        model: str,
        language: str | None = None,
        prompt: str | None = None,
        reference_text: str | None = None,
    ) -> TranscriptResult:
        ...


class MissingProviderDependency(RuntimeError):
    def __init__(self, provider: str, extra: str, package: str):
        super().__init__(
            f"{provider} provider requires '{package}'. Install it with: uv sync --extra {extra}"
        )
