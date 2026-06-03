import os
import sys
import tempfile
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


class OpenAIProviderTest(unittest.TestCase):
    def tearDown(self):
        os.environ.pop("OPENAI_API_KEY", None)
        sys.modules.pop("openai", None)

    def test_constructor_loads_api_key_from_dotenv(self):
        fake_openai = types.ModuleType("openai")

        class FakeOpenAI:
            def __init__(self, api_key):
                self.api_key = api_key

        fake_openai.OpenAI = FakeOpenAI
        sys.modules["openai"] = fake_openai

        with tempfile.TemporaryDirectory() as tmp:
            dotenv = Path(tmp) / ".env"
            dotenv.write_text("OPENAI_API_KEY=file-key\n", encoding="utf-8")

            from stt_bench.providers.openai_api import OpenAITranscriptionProvider

            provider = OpenAITranscriptionProvider(dotenv_path=dotenv)

        self.assertEqual(provider._client.api_key, "file-key")


if __name__ == "__main__":
    unittest.main()
