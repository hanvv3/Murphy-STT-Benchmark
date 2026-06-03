import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stt_bench.cuda_runtime import discover_nvidia_cuda12_dll_dirs


class CudaRuntimeTest(unittest.TestCase):
    def test_discovers_project_local_nvidia_dll_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            site_packages = root / "Lib" / "site-packages"
            cublas = site_packages / "nvidia" / "cublas" / "bin"
            cudnn = site_packages / "nvidia" / "cudnn" / "bin"
            nvrtc = site_packages / "nvidia" / "cuda_nvrtc" / "bin"
            cublas.mkdir(parents=True)
            cudnn.mkdir(parents=True)
            nvrtc.mkdir(parents=True)
            (cublas / "cublas64_12.dll").write_text("", encoding="utf-8")
            (cudnn / "cudnn64_9.dll").write_text("", encoding="utf-8")
            (nvrtc / "nvrtc64_120_0.dll").write_text("", encoding="utf-8")

            discovered = discover_nvidia_cuda12_dll_dirs(site_packages)

        self.assertEqual(discovered, [cublas, cudnn, nvrtc])


if __name__ == "__main__":
    unittest.main()
