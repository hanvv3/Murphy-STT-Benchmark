import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stt_bench.cli import build_parser


class CliTest(unittest.TestCase):
    def test_record_defaults_to_cpu_whisper_for_workstation_smoke_tests(self):
        args = build_parser().parse_args(["record"])

        self.assertEqual(args.model, "whisper-large-v3-turbo-cpu")


if __name__ == "__main__":
    unittest.main()
