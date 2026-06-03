import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stt_bench.env import load_dotenv


class EnvTest(unittest.TestCase):
    def tearDown(self):
        for key in ("OPENAI_API_KEY", "AZURE_SPEECH_KEY", "AZURE_SPEECH_REGION"):
            os.environ.pop(key, None)

    def test_loads_dotenv_values_without_overriding_existing_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            dotenv = Path(tmp) / ".env"
            dotenv.write_text(
                "\n".join(
                    [
                        "# STT credentials",
                        "OPENAI_API_KEY=file-key",
                        'AZURE_SPEECH_REGION="koreacentral"',
                        "AZURE_SPEECH_KEY='azure-key'",
                    ]
                ),
                encoding="utf-8",
            )
            os.environ["OPENAI_API_KEY"] = "existing-key"

            values = load_dotenv(dotenv)

        self.assertEqual(values["OPENAI_API_KEY"], "file-key")
        self.assertEqual(os.environ["OPENAI_API_KEY"], "existing-key")
        self.assertEqual(os.environ["AZURE_SPEECH_REGION"], "koreacentral")
        self.assertEqual(os.environ["AZURE_SPEECH_KEY"], "azure-key")

    def test_override_replaces_existing_environment_value(self):
        with tempfile.TemporaryDirectory() as tmp:
            dotenv = Path(tmp) / ".env"
            dotenv.write_text("OPENAI_API_KEY=file-key\n", encoding="utf-8")
            os.environ["OPENAI_API_KEY"] = "existing-key"

            load_dotenv(dotenv, override=True)

        self.assertEqual(os.environ["OPENAI_API_KEY"], "file-key")

    def test_missing_dotenv_is_noop(self):
        with tempfile.TemporaryDirectory() as tmp:
            values = load_dotenv(Path(tmp) / ".env")

        self.assertEqual(values, {})


if __name__ == "__main__":
    unittest.main()
