import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


class FasterWhisperProviderTest(unittest.TestCase):
    def tearDown(self):
        sys.modules.pop("faster_whisper", None)

    def test_cuda_runtime_error_suggests_cpu_model_and_cuda_runtime(self):
        fake_module = types.ModuleType("faster_whisper")

        class FakeWhisperModel:
            def __init__(self, model, device, compute_type):
                raise RuntimeError("Library cublas64_12.dll is not found or cannot be loaded")

        fake_module.WhisperModel = FakeWhisperModel
        sys.modules["faster_whisper"] = fake_module

        from stt_bench.providers.faster_whisper import FasterWhisperProvider

        provider = FasterWhisperProvider(device="cuda", compute_type="float16")

        with self.assertRaisesRegex(RuntimeError, "whisper-large-v3-turbo-cpu"):
            provider.transcribe("sample.wav", model="large-v3-turbo")


if __name__ == "__main__":
    unittest.main()
