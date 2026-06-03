from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ManifestItem:
    audio_path: Path
    reference_text: str | None = None
    language: str | None = None
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


def load_manifest(path: str | Path) -> list[ManifestItem]:
    manifest_path = Path(path)
    items: list[ManifestItem] = []

    with manifest_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                data = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{manifest_path}:{line_number} is not valid JSON") from exc
            items.append(_item_from_dict(data, manifest_path.parent, line_number))

    if not items:
        raise ValueError(f"Manifest is empty: {manifest_path}")
    return items


def _item_from_dict(data: dict[str, Any], root: Path, line_number: int) -> ManifestItem:
    audio_value = data.get("audio_path") or data.get("audio")
    if not audio_value:
        raise ValueError(f"Manifest line {line_number} is missing 'audio_path'")

    audio_path = Path(str(audio_value))
    if not audio_path.is_absolute():
        audio_path = (root / audio_path).resolve()

    tags_value = data.get("tags") or []
    if isinstance(tags_value, str):
        tags = [tags_value]
    elif isinstance(tags_value, list):
        tags = [str(tag) for tag in tags_value]
    else:
        raise ValueError(f"Manifest line {line_number} tags must be a string or list")

    metadata = {key: value for key, value in data.items() if key not in {"audio_path", "audio", "reference_text", "reference", "text", "language", "tags"}}

    return ManifestItem(
        audio_path=audio_path,
        reference_text=data.get("reference_text") or data.get("reference") or data.get("text"),
        language=data.get("language"),
        tags=tags,
        metadata=metadata,
    )
