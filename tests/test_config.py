import json
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stt_bench.config import load_model_specs, select_model_specs


class ConfigTest(unittest.TestCase):
    def test_loads_model_specs_from_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "models.json"
            path.write_text(
                json.dumps(
                    {
                        "models": [
                            {
                                "id": "local",
                                "provider": "faster_whisper",
                                "model": "large-v3-turbo",
                                "language": "en",
                                "prompt": "verbatim",
                                "options": {"device": "cuda"},
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            specs = load_model_specs(path)

        self.assertEqual(specs[0].id, "local")
        self.assertEqual(specs[0].provider, "faster_whisper")
        self.assertEqual(specs[0].options["device"], "cuda")

    def test_selects_requested_models_in_requested_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "models.json"
            path.write_text(
                json.dumps(
                    {
                        "models": [
                            {"id": "a", "provider": "openai", "model": "gpt-4o-mini-transcribe"},
                            {"id": "b", "provider": "openai", "model": "gpt-4o-transcribe"},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            specs = load_model_specs(path)

            selected = select_model_specs(specs, ["b", "a"])

        self.assertEqual([spec.id for spec in selected], ["b", "a"])

    def test_raises_for_unknown_model_id(self):
        specs = load_model_specs.from_data(
            {"models": [{"id": "a", "provider": "openai", "model": "gpt-4o-mini-transcribe"}]}
        )

        with self.assertRaises(ValueError):
            select_model_specs(specs, ["missing"])

    def test_default_config_includes_cpu_whisper_for_non_cuda_machines(self):
        specs = load_model_specs(Path(__file__).resolve().parents[1] / "configs" / "models.json")

        selected = select_model_specs(specs, ["whisper-large-v3-turbo-cpu"])[0]

        self.assertEqual(selected.provider, "faster_whisper")
        self.assertEqual(selected.options["device"], "cpu")
        self.assertEqual(selected.options["compute_type"], "int8")

    def test_default_config_sets_cohere_language_because_model_has_no_auto_detection(self):
        specs = load_model_specs(Path(__file__).resolve().parents[1] / "configs" / "models.json")

        selected = select_model_specs(specs, ["cohere-transcribe-03-2026"])[0]

        self.assertEqual(selected.provider, "transformers")
        self.assertEqual(selected.language, "en")

    def test_hf_extra_includes_cohere_transformers_dependencies(self):
        pyproject = tomllib.loads(
            (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
        )
        dependencies = pyproject["project"]["dependencies"]
        extras = pyproject["project"]["optional-dependencies"]
        hf_packages = {_package_name(requirement) for requirement in extras["hf"]}
        all_packages = {_package_name(requirement) for requirement in extras["all"]}

        expected = {
            "accelerate",
            "huggingface_hub",
            "librosa",
            "protobuf",
            "sentencepiece",
            "soundfile",
            "torch",
            "transformers",
        }
        self.assertTrue(expected.issubset(hf_packages))
        self.assertTrue(expected.issubset(all_packages))
        self.assertNotIn("librosa", {_package_name(requirement) for requirement in dependencies})

    def test_torch_uses_cuda_pytorch_index_on_windows_and_linux(self):
        pyproject = tomllib.loads(
            (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
        )

        torch_sources = pyproject["tool"]["uv"]["sources"]["torch"]
        indexes = {index["name"]: index for index in pyproject["tool"]["uv"]["index"]}

        self.assertIn(
            {
                "index": "pytorch-cu130",
                "marker": "sys_platform == 'linux' or sys_platform == 'win32'",
            },
            torch_sources,
        )
        self.assertEqual(indexes["pytorch-cu130"]["url"], "https://download.pytorch.org/whl/cu130")
        self.assertTrue(indexes["pytorch-cu130"]["explicit"])


def _package_name(requirement: str) -> str:
    for separator in ("[", "<", ">", "=", "!", "~", ";"):
        requirement = requirement.split(separator, 1)[0]
    return requirement.strip().replace("-", "_")


if __name__ == "__main__":
    unittest.main()
