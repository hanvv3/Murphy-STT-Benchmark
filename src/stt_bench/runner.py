from __future__ import annotations

import csv
import json
import time
import wave
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from .config import load_model_specs, select_model_specs
from .manifest import ManifestItem, load_manifest
from .metrics import score_transcript
from .providers import create_provider
from .providers.base import TranscriptionProvider
from .reporting import generate_markdown_report

ProviderFactory = Callable[[str, dict[str, Any]], TranscriptionProvider]


def run_benchmark(
    manifest_path: str | Path,
    config_path: str | Path,
    output_dir: str | Path = "runs",
    model_ids: list[str] | None = None,
    provider_factory: ProviderFactory = create_provider,
) -> Path:
    items = load_manifest(manifest_path)
    specs = select_model_specs(load_model_specs(config_path), model_ids)
    run_dir = Path(output_dir) / datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    for spec in specs:
        provider = provider_factory(spec.provider, spec.options)
        for item in items:
            results.append(_run_one(provider, spec, item))

    _write_jsonl(run_dir / "results.jsonl", results)
    _write_csv(run_dir / "results.csv", results)
    (run_dir / "report.md").write_text(generate_markdown_report(results), encoding="utf-8")
    return run_dir


def _run_one(provider: TranscriptionProvider, spec, item: ManifestItem) -> dict[str, Any]:
    duration_s = audio_duration_seconds(item.audio_path)
    started = time.perf_counter()
    transcript = provider.transcribe(
        item.audio_path,
        model=spec.model,
        language=item.language or spec.language,
        prompt=spec.prompt,
        reference_text=item.reference_text,
    )
    latency_s = time.perf_counter() - started
    metrics = (
        score_transcript(item.reference_text, transcript.text)
        if item.reference_text is not None
        else None
    )

    return {
        "model_id": spec.id,
        "provider": spec.provider,
        "model": spec.model,
        "audio_path": str(item.audio_path),
        "reference_text": item.reference_text,
        "text": transcript.text,
        "language": transcript.language or item.language or spec.language,
        "tags": item.tags,
        "duration_s": duration_s,
        "latency_s": latency_s,
        "real_time_factor": latency_s / duration_s if duration_s and duration_s > 0 else None,
        "metrics": metrics,
        "segments": transcript.segments,
        "words": transcript.words,
        "raw_response": transcript.raw_response,
    }


def audio_duration_seconds(path: str | Path) -> float | None:
    audio_path = Path(path)
    if audio_path.suffix.lower() != ".wav" or not audio_path.exists():
        return None
    try:
        with wave.open(str(audio_path), "rb") as handle:
            frames = handle.getnframes()
            rate = handle.getframerate()
        return frames / float(rate) if rate else None
    except wave.Error:
        return None


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "model_id",
        "provider",
        "model",
        "audio_path",
        "reference_text",
        "text",
        "language",
        "duration_s",
        "latency_s",
        "real_time_factor",
        "raw_wer",
        "normalized_wer",
        "raw_cer",
        "normalized_cer",
        "correction_gap",
        "broken_english_preservation",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            metrics = row.get("metrics") or {}
            flat = {key: row.get(key) for key in fieldnames}
            flat.update({key: metrics.get(key) for key in metrics})
            writer.writerow({key: flat.get(key) for key in fieldnames})
