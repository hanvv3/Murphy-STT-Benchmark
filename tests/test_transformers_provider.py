import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stt_bench.providers.base import MissingProviderDependency


class TransformersProviderTest(unittest.TestCase):
    def tearDown(self):
        sys.modules.pop("transformers", None)
        sys.modules.pop("transformers.audio_utils", None)

    def test_pipeline_import_error_reports_hf_extra_install_hint(self):
        fake_module = types.ModuleType("transformers")

        def fake_pipeline(*args, **kwargs):
            raise ImportError("This modeling file requires packages not found: librosa")

        fake_module.pipeline = fake_pipeline
        sys.modules["transformers"] = fake_module

        from stt_bench.providers.transformers_asr import TransformersASRProvider

        provider = TransformersASRProvider(device="cpu", trust_remote_code=True)

        with self.assertRaisesRegex(MissingProviderDependency, "uv sync --extra hf"):
            provider.transcribe("sample.wav", model="CohereLabs/cohere-transcribe-03-2026")

    def test_transcribe_does_not_send_prompt_to_transformers_generate_kwargs(self):
        fake_module = types.ModuleType("transformers")
        calls = []

        class FakePipe:
            def __call__(self, audio_path, **kwargs):
                calls.append({"audio_path": audio_path, "kwargs": kwargs})
                return {"text": "hello"}

        def fake_pipeline(*args, **kwargs):
            return FakePipe()

        fake_module.pipeline = fake_pipeline
        sys.modules["transformers"] = fake_module

        from stt_bench.providers.transformers_asr import TransformersASRProvider

        provider = TransformersASRProvider(device="cpu", trust_remote_code=True)
        result = provider.transcribe(
            "sample.wav",
            model="nvidia/parakeet-tdt-0.6b-v2",
            language="en",
            prompt="Preserve broken English.",
        )

        self.assertEqual(result.text, "hello")
        self.assertEqual(calls[0]["kwargs"], {"generate_kwargs": {"language": "en"}})

    def test_cohere_transcribe_uses_processor_language_not_generate_language(self):
        fake_module = types.ModuleType("transformers")
        fake_audio_utils = types.ModuleType("transformers.audio_utils")
        calls = []

        class FakeInputs(dict):
            def to(self, device, dtype=None):
                calls.append({"inputs_to": {"device": device, "dtype": dtype}})
                return self

        class FakeFeatures:
            ndim = 3
            shape = (1, 128, 201)

            def transpose(self, first_dim, second_dim):
                calls.append({"transpose": {"first_dim": first_dim, "second_dim": second_dim}})
                return "features-transposed"

        class FakeProcessor:
            @classmethod
            def from_pretrained(cls, model, trust_remote_code=False):
                calls.append(
                    {
                        "processor_from_pretrained": {
                            "model": model,
                            "trust_remote_code": trust_remote_code,
                        }
                    }
                )
                return cls()

            def __call__(self, audio, sampling_rate, return_tensors, language):
                calls.append(
                    {
                        "processor_call": {
                            "audio": audio,
                            "sampling_rate": sampling_rate,
                            "return_tensors": return_tensors,
                            "language": language,
                        }
                    }
                )
                return FakeInputs(input_features=FakeFeatures(), length="ignored-length")

            def decode(self, outputs, skip_special_tokens=True, **kwargs):
                calls.append(
                    {
                        "decode": {
                            "outputs": outputs,
                            "skip_special_tokens": skip_special_tokens,
                            "kwargs": kwargs,
                        }
                    }
                )
                return "hello"

        class FakeModel:
            device = "cuda:0"
            dtype = "float16"

            @classmethod
            def from_pretrained(cls, model, trust_remote_code=False, **kwargs):
                calls.append(
                    {
                        "model_from_pretrained": {
                            "model": model,
                            "trust_remote_code": trust_remote_code,
                            "kwargs": kwargs,
                        }
                    }
                )
                return cls()

            def generate(self, **kwargs):
                calls.append({"generate": kwargs})
                return [[1]]

        def fake_pipeline(*args, **kwargs):
            raise AssertionError("Cohere should not use the generic pipeline path")

        def fake_load_audio(audio_path, sampling_rate):
            calls.append({"load_audio": {"audio_path": audio_path, "sampling_rate": sampling_rate}})
            return "audio-array"

        fake_module.pipeline = fake_pipeline
        fake_module.AutoProcessor = FakeProcessor
        fake_module.CohereAsrForConditionalGeneration = FakeModel
        fake_audio_utils.load_audio = fake_load_audio
        sys.modules["transformers"] = fake_module
        sys.modules["transformers.audio_utils"] = fake_audio_utils

        from stt_bench.providers.transformers_asr import TransformersASRProvider

        provider = TransformersASRProvider(device="cuda", trust_remote_code=True)
        result = provider.transcribe(
            "sample.wav",
            model="CohereLabs/cohere-transcribe-03-2026",
            language=None,
            prompt="ignored",
        )

        self.assertEqual(result.text, "hello")
        self.assertIn(
            {
                "processor_call": {
                    "audio": "audio-array",
                    "sampling_rate": 16000,
                    "return_tensors": "pt",
                    "language": "en",
                }
            },
            calls,
        )
        self.assertIn({"transpose": {"first_dim": 1, "second_dim": 2}}, calls)
        self.assertIn(
            {"generate": {"input_features": "features-transposed", "max_new_tokens": 256}},
            calls,
        )


if __name__ == "__main__":
    unittest.main()
