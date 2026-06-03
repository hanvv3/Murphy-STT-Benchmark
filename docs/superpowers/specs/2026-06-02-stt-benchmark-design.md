# STT Benchmark Design

## Goal

Build a `uv` managed STT benchmark project for Murphy In America that can record a user utterance as WAV, immediately transcribe it to text, and reuse the same transcription pipeline to compare local GPU models and API fallback models.

## Scope

The MVP covers batch-style recording: press Enter to start, press Enter to stop, save a WAV file, then transcribe it immediately. The benchmark runner processes existing WAV files from a JSONL manifest and records transcript quality, latency, and real-time factor.

Streaming partial transcription is out of scope for the MVP. The provider interface leaves room to add realtime adapters later.

## Model Set

MVP models:

- `whisper-large-v3-turbo` via `faster-whisper` for local RTX 4090 execution and cost control.
- `gpt-4o-mini-transcribe` via OpenAI Transcription API for API fallback and quality comparison.

Quality and feature candidates:

- `gpt-4o-transcribe` for higher API quality.
- Azure Speech with Pronunciation Assessment when reference text is available.
- NVIDIA `parakeet-tdt-0.6b-v2` for English-specialized local comparison.
- Cohere `cohere-transcribe-03-2026` for multilingual local comparison including English and Korean.
- Korean-only fine-tuned models such as `kresnik/wav2vec2-large-xlsr-korean` for Korean baseline comparison.

## Architecture

The project exposes a small CLI:

- `stt-bench record`: record microphone input, save a WAV file, transcribe it, print text, and save sidecar JSON.
- `stt-bench run`: run models from a config file over a JSONL manifest of WAV files.
- `stt-bench report`: summarize a run into a Markdown report.
- `stt-bench models`: print configured model candidates.

Each provider implements the same `transcribe()` method and returns a `TranscriptResult`. Local, API, and pronunciation-assessment providers are loaded lazily so the base test suite can run without GPU packages or API SDKs.

## Data Flow

For recording:

1. The CLI selects a model spec from `configs/models.json`.
2. `record_wav()` captures microphone input to `recordings/*.wav`.
3. The provider transcribes the WAV file.
4. The CLI prints the transcript and writes a JSON sidecar with the model, latency, and text.

For benchmarking:

1. `load_manifest()` reads JSONL rows containing `audio_path`, optional `reference_text`, `language`, and tags.
2. `load_model_specs()` reads model definitions from `configs/models.json`.
3. The runner calls each provider for each manifest item.
4. Results are written to `runs/<timestamp>/results.jsonl`, `results.csv`, and `report.md`.

## Metrics

The benchmark computes:

- Raw WER and CER against the exact reference.
- Normalized WER and CER after case, punctuation, and whitespace normalization.
- Latency and real-time factor when WAV duration is available.
- A correction gap, defined as the difference between raw and normalized WER, to highlight models that may normalize or prettify broken English instead of preserving the utterance.

Broken English evaluation should prioritize raw transcript accuracy over grammar-corrected readability.

## Error Handling

Provider dependencies are optional. If a user tries a provider without installing its extra, the CLI reports the exact `uv sync --extra ...` command to install it.

API providers read credentials from environment variables and fail with explicit variable names when missing.

## Testing

Tests cover metrics, config loading, manifest loading, and benchmark runner output using a fake provider. Provider integrations are intentionally lazy and are not required for the base test suite.

## Notes

This directory is not currently a git repository, so this spec cannot be committed unless git is initialized later.
