from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ModelSpec:
    id: str
    provider: str
    model: str
    language: str | None = None
    prompt: str | None = None
    options: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelSpec":
        missing = [key for key in ("id", "provider", "model") if not data.get(key)]
        if missing:
            raise ValueError(f"Model spec is missing required fields: {', '.join(missing)}")

        language = data.get("language")
        if language == "auto":
            language = None

        options = data.get("options") or {}
        if not isinstance(options, dict):
            raise ValueError(f"Model spec {data['id']} options must be an object")

        return cls(
            id=str(data["id"]),
            provider=str(data["provider"]),
            model=str(data["model"]),
            language=language,
            prompt=data.get("prompt"),
            options=dict(options),
        )


def load_model_specs(path: str | Path) -> list[ModelSpec]:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    return load_model_specs_from_data(data)


def load_model_specs_from_data(data: dict[str, Any]) -> list[ModelSpec]:
    models = data.get("models")
    if not isinstance(models, list) or not models:
        raise ValueError("Model config must contain a non-empty 'models' list")
    return [ModelSpec.from_dict(model) for model in models]


def select_model_specs(specs: list[ModelSpec], model_ids: list[str] | None) -> list[ModelSpec]:
    if not model_ids:
        return specs

    by_id = {spec.id: spec for spec in specs}
    missing = [model_id for model_id in model_ids if model_id not in by_id]
    if missing:
        available = ", ".join(sorted(by_id))
        raise ValueError(f"Unknown model id(s): {', '.join(missing)}. Available: {available}")

    return [by_id[model_id] for model_id in model_ids]


load_model_specs.from_data = load_model_specs_from_data  # type: ignore[attr-defined]
