import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stt_bench.providers.base import TranscriptResult
from stt_bench.runner import run_benchmark


class FakeProvider:
    def transcribe(self, audio_path, model, language=None, prompt=None, reference_text=None):
        return TranscriptResult(text="I go school", language=language or "en")


class RunnerTest(unittest.TestCase):
    def test_run_benchmark_writes_jsonl_csv_and_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio = root / "sample.wav"
            audio.write_bytes(b"fake wav")
            manifest = root / "manifest.jsonl"
            manifest.write_text(
                json.dumps(
                    {
                        "audio_path": str(audio),
                        "reference_text": "I go school",
                        "language": "en",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            config = root / "models.json"
            config.write_text(
                json.dumps(
                    {
                        "models": [
                            {
                                "id": "fake-model",
                                "provider": "fake",
                                "model": "fake-asr",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            run_dir = run_benchmark(
                manifest_path=manifest,
                config_path=config,
                output_dir=root / "runs",
                provider_factory=lambda provider_name, options: FakeProvider(),
            )

            rows = [
                json.loads(line)
                for line in (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
            ]

            self.assertEqual(rows[0]["model_id"], "fake-model")
            self.assertEqual(rows[0]["text"], "I go school")
            self.assertEqual(rows[0]["metrics"]["raw_wer"], 0.0)
            self.assertTrue((run_dir / "results.csv").exists())
            self.assertTrue((run_dir / "report.md").exists())


if __name__ == "__main__":
    unittest.main()
