"""Prompt loading and result summary checks. No model, network or GPU."""
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sg_utils import load_prompts


class PromptTests(unittest.TestCase):
    def test_load_prompts_skips_blank_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prompts.txt"
            path.write_text("a\n\nb\n")
            self.assertEqual(load_prompts(path), ["a", "b"])


if __name__ == "__main__":
    unittest.main()
