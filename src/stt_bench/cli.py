from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .config import ModelSpec, load_model_specs, select_model_specs
from .env import load_dotenv
from .providers import create_provider
from .recording import build_recording_path, record_wav
from .reporting import report_from_results_file
from .runner import run_benchmark

DEFAULT_CONFIG = Path("configs/models.json")


def main(argv: list[str] | None = None) -> int:
    configure_stdio()
    load_dotenv()
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "models":
            return _models(args)
        if args.command == "record":
            return _record(args)
        if args.command == "run":
            return _run(args)
        if args.command == "report":
            return _report(args)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    parser.print_help()
    return 1


def configure_stdio(stdout=sys.stdout, stderr=sys.stderr) -> None:
    for stream in (stdout, stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure:
            reconfigure(errors="replace")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="stt-bench")
    subparsers = parser.add_subparsers(dest="command")

    models = subparsers.add_parser("models", help="List configured model candidates.")
    models.add_argument("--config", default=str(DEFAULT_CONFIG))

    record = subparsers.add_parser("record", help="Record WAV input and immediately transcribe it.")
    record.add_argument("--config", default=str(DEFAULT_CONFIG))
    record.add_argument("--model", default="whisper-large-v3-turbo-cpu", help="Model config id.")
    record.add_argument("--provider", help="Provider override for ad hoc models.")
    record.add_argument("--model-name", help="Provider model name override.")
    record.add_argument("--language", help="Language override such as en, en-US, ko, or ko-KR.")
    record.add_argument("--prompt", help="Prompt override for providers that support prompts.")
    record.add_argument("--reference-text", help="Reference text for pronunciation assessment providers.")
    record.add_argument("--seconds", type=float, help="Timed recording length. Omit for Enter-to-stop mode.")
    record.add_argument("--sample-rate", type=int, default=16000)
    record.add_argument("--channels", type=int, default=1)
    record.add_argument("--output-dir", default="recordings")

    run = subparsers.add_parser("run", help="Benchmark configured models over a JSONL manifest.")
    run.add_argument("--config", default=str(DEFAULT_CONFIG))
    run.add_argument("--manifest", required=True)
    run.add_argument("--models", nargs="*", help="Optional model ids to run in this order.")
    run.add_argument("--output-dir", default="runs")

    report = subparsers.add_parser("report", help="Print a Markdown report from results.jsonl.")
    report.add_argument("--results", required=True)

    return parser


def _models(args) -> int:
    specs = load_model_specs(args.config)
    for spec in specs:
        language = spec.language or "auto"
        print(f"{spec.id}\tprovider={spec.provider}\tmodel={spec.model}\tlanguage={language}")
    return 0


def _record(args) -> int:
    spec = _resolve_record_spec(args)
    audio_path = build_recording_path(args.output_dir)
    print(f"Recording to {audio_path}")
    record_wav(audio_path, seconds=args.seconds, sample_rate=args.sample_rate, channels=args.channels)

    provider = create_provider(spec.provider, spec.options)
    started = time.perf_counter()
    result = provider.transcribe(
        audio_path,
        model=spec.model,
        language=args.language or spec.language,
        prompt=args.prompt if args.prompt is not None else spec.prompt,
        reference_text=args.reference_text,
    )
    latency_s = time.perf_counter() - started

    sidecar = audio_path.with_suffix(".json")
    sidecar.write_text(
        json.dumps(
            {
                "audio_path": str(audio_path),
                "model_id": spec.id,
                "provider": spec.provider,
                "model": spec.model,
                "language": result.language or args.language or spec.language,
                "latency_s": latency_s,
                "text": result.text,
                "segments": result.segments,
                "words": result.words,
                "raw_response": result.raw_response,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\nTranscript:")
    print(result.text)
    print(f"\nSaved: {audio_path}")
    print(f"Metadata: {sidecar}")
    return 0


def _run(args) -> int:
    run_dir = run_benchmark(
        manifest_path=args.manifest,
        config_path=args.config,
        output_dir=args.output_dir,
        model_ids=args.models,
    )
    print(run_dir)
    return 0


def _report(args) -> int:
    print(report_from_results_file(args.results))
    return 0


def _resolve_record_spec(args) -> ModelSpec:
    if args.provider:
        return ModelSpec(
            id=args.model,
            provider=args.provider,
            model=args.model_name or args.model,
            language=args.language,
            prompt=args.prompt,
            options={},
        )

    specs = load_model_specs(args.config)
    selected = select_model_specs(specs, [args.model])
    spec = selected[0]
    if args.model_name or args.language or args.prompt:
        return ModelSpec(
            id=spec.id,
            provider=spec.provider,
            model=args.model_name or spec.model,
            language=args.language or spec.language,
            prompt=args.prompt if args.prompt is not None else spec.prompt,
            options=spec.options,
        )
    return spec


if __name__ == "__main__":
    raise SystemExit(main())
