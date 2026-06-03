import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stt_bench.manifest import load_manifest


class ManifestTest(unittest.TestCase):
    def test_loads_jsonl_and_resolves_relative_audio_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio = root / "sample.wav"
            audio.write_bytes(b"fake wav")
            manifest = root / "manifest.jsonl"
            manifest.write_text(
                json.dumps(
                    {
                        "audio_path": "sample.wav",
                        "reference_text": "I go school",
                        "language": "en",
                        "tags": ["broken-english"],
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            items = load_manifest(manifest)

        self.assertEqual(items[0].audio_path, audio)
        self.assertEqual(items[0].reference_text, "I go school")
        self.assertEqual(items[0].tags, ["broken-english"])


if __name__ == "__main__":
    unittest.main()
