# STT Benchmark Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a `uv` managed STT benchmark CLI that records WAV input, immediately transcribes it, and benchmarks multiple local/API STT models.

**Architecture:** The CLI uses stdlib `argparse` and delegates to focused modules for config, manifest loading, metrics, recording, providers, runner, and reporting. Provider implementations are lazy imports so base tests run without API keys, GPU packages, or microphone packages.

**Tech Stack:** Python 3.11+, `uv`, stdlib base package, optional extras for `sounddevice`, `soundfile`, `numpy`, `openai`, `faster-whisper`, `transformers`, `torch`, and Azure Speech SDK.

---

### Task 1: Test Core Behavior

**Files:**
- Create: `tests/test_metrics.py`
- Create: `tests/test_config.py`
- Create: `tests/test_manifest.py`
- Create: `tests/test_runner.py`

- [ ] **Step 1: Write failing tests**

Tests import the intended package API, verify metrics, config selection, manifest path resolution, and benchmark output using a fake provider.

- [ ] **Step 2: Run tests to verify failure**

Run: `python -m unittest discover -s tests`

Expected: FAIL because `stt_bench` modules do not exist yet.

### Task 2: Scaffold uv Project

**Files:**
- Create: `pyproject.toml`
- Create: `README.md`
- Create: `configs/models.json`
- Create: `data/manifests/example.jsonl`

- [ ] **Step 1: Add project metadata and optional extras**

Define the `stt-bench` console script and optional extras for recording, OpenAI, local Whisper, Hugging Face, Azure, and development tests.

- [ ] **Step 2: Add default model config**

Include MVP models and future candidates with provider names, model IDs, prompts, language defaults, and provider options.

### Task 3: Implement Core Modules

**Files:**
- Create: `src/stt_bench/__init__.py`
- Create: `src/stt_bench/config.py`
- Create: `src/stt_bench/manifest.py`
- Create: `src/stt_bench/metrics.py`
- Create: `src/stt_bench/runner.py`
- Create: `src/stt_bench/reporting.py`

- [ ] **Step 1: Implement dataclasses and loaders**

Implement `ModelSpec`, `ManifestItem`, JSON loading, model selection, and path resolution.

- [ ] **Step 2: Implement metrics**

Implement Levenshtein-based WER/CER without external dependencies.

- [ ] **Step 3: Implement runner outputs**

Write JSONL, CSV, and Markdown report files under `runs/<timestamp>/`.

### Task 4: Implement Providers and Recording

**Files:**
- Create: `src/stt_bench/providers/__init__.py`
- Create: `src/stt_bench/providers/base.py`
- Create: `src/stt_bench/providers/openai_api.py`
- Create: `src/stt_bench/providers/faster_whisper.py`
- Create: `src/stt_bench/providers/transformers_asr.py`
- Create: `src/stt_bench/providers/azure_speech.py`
- Create: `src/stt_bench/recording.py`

- [ ] **Step 1: Add common provider interface**

Define `TranscriptResult` and provider factory.

- [ ] **Step 2: Add lazy provider adapters**

Each provider imports its SDK inside the provider class and raises a clear install message when missing.

- [ ] **Step 3: Add microphone recording**

Implement timed and Enter-to-stop WAV recording using optional recording dependencies.

### Task 5: Implement CLI and Verify

**Files:**
- Create: `src/stt_bench/cli.py`
- Create: `src/stt_bench/__main__.py`

- [ ] **Step 1: Add CLI commands**

Implement `models`, `record`, `run`, and `report`.

- [ ] **Step 2: Run base tests**

Run: `python -m unittest discover -s tests`

Expected: all tests pass.

- [ ] **Step 3: Smoke test CLI**

Run: `python -m stt_bench models --config configs/models.json`

Expected: configured model IDs are printed.

## Self-Review

The plan covers model recommendation, local/API benchmarking, recording-to-transcription flow, broken English raw scoring, English/Korean candidate models, and `uv` project management. No placeholders or unresolved file paths remain.
