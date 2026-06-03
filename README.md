# STT Benchmark

Murphy In America용 STT 벤치마크 프로젝트입니다. 마이크로 발화를 녹음하면 WAV로 저장하고, 선택한 STT 모델로 즉시 텍스트를 출력합니다. 같은 provider 인터페이스를 사용해서 여러 WAV 샘플에 대한 모델별 WER, CER, latency, real-time factor도 비교합니다.

## Quick Start

기본 CLI와 테스트는 외부 패키지 없이 동작합니다.

```powershell
uv run python -m unittest discover -s tests
uv run stt-bench models --config configs/models.json
```

마이크 녹음과 로컬 Whisper를 사용하려면:

```powershell
uv sync --extra record --extra whisper
uv run stt-bench record --model whisper-large-v3-turbo-cpu
```

RTX 4070/4090처럼 CUDA를 쓸 수 있는 환경에서는 프로젝트 `.venv`에 CUDA 12 runtime wheel을 설치한 뒤 GPU 모델을 사용합니다. 이 방식은 시스템 CUDA 13 PATH를 전역으로 바꾸지 않습니다.

```powershell
uv sync --extra record --extra whisper --extra cuda12
uv run stt-bench record --model whisper-large-v3-turbo-local
```

OpenAI fallback을 사용하려면:

```powershell
Copy-Item .env.example .env
# .env 파일에 OPENAI_API_KEY를 입력하세요.
uv sync --extra openai --extra record
uv run stt-bench record --model gpt-4o-mini-transcribe
```

Azure Pronunciation Assessment를 쓰려면 같은 `.env` 파일에 `AZURE_SPEECH_KEY`와 `AZURE_SPEECH_REGION`도 채웁니다.

## Commands

```powershell
uv run stt-bench models --config configs/models.json
uv run stt-bench record --model whisper-large-v3-turbo-local --seconds 5
uv run stt-bench run --manifest data/manifests/example.jsonl --models whisper-large-v3-turbo-local gpt-4o-mini-transcribe
uv run stt-bench report --results runs/<timestamp>/results.jsonl
```

## Manifest Format

`data/manifests/*.jsonl`은 한 줄에 하나의 JSON 객체를 둡니다.

```json
{"audio_path":"../audio/sample.wav","reference_text":"I go school","language":"en","tags":["broken-english"]}
```

`reference_text`가 있으면 raw/normalized WER와 CER를 계산합니다. broken English는 raw metric을 우선해서 봐야 모델이 문법을 고쳐 쓰지 않고 실제 발화를 그대로 받아쓰는지 확인할 수 있습니다.

## Recommended MVP Models

- Local/cost: `whisper-large-v3-turbo-local`
- Workstation smoke test: `whisper-large-v3-turbo-cpu`
- API fallback: `gpt-4o-mini-transcribe`
- Quality API: `gpt-4o-transcribe`
- Pronunciation feedback: `azure-pronunciation`
- English local comparison: `parakeet-tdt-0.6b-v2`
- English/Korean multilingual local comparison: `cohere-transcribe-03-2026`
